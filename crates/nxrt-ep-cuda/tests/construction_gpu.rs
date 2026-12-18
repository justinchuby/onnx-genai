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
//! CUDA conformance tests for movement/construction operators and `Where`.

use nxrt_ep_api::{
    CaptureSupport, DeviceBuffer, DevicePtr, DevicePtrMut, ExecutionProvider, Kernel, TensorMut,
    TensorView,
};
use nxrt_ep_cuda::CudaExecutionProvider;
use nxrt_ep_cuda::runtime::cuptr;
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, compute_contiguous_strides, static_shape};
use nxrt_loader::Model;

#[derive(Clone)]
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

fn require_cuda() -> CudaExecutionProvider {
    CudaExecutionProvider::new_default().expect("CUDA runtime must be available")
}

#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
fn raw_capture_refuses_cold_workspace_admission_without_consuming_the_old_owner() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    runtime.set_defer_eager_sync(true);
    let role = nxrt_memory_api::MemoryRole::Workspace { step_scoped: false };
    let mut old = Some(
        ep.allocate_workspace(nxrt_ep_api::CapacityRange::exact(128), 256, role)
            .unwrap(),
    );
    let address = old.as_ref().unwrap().as_ptr();
    let manager = ep.process_memory_manager();
    let fingerprint = || {
        manager
            .snapshot()
            .unwrap()
            .allocations
            .into_iter()
            .map(|allocation| {
                (
                    allocation.identity,
                    allocation.state,
                    allocation.charged_bytes,
                    allocation.process_reserved_bytes,
                )
            })
            .collect::<Vec<_>>()
    };
    let before = fingerprint();
    let counts = runtime.allocation_counts();
    let syncs = runtime.forced_synchronization_count();
    runtime
        .stream()
        .begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .unwrap();
    let error = ep
        .allocate_workspace(nxrt_ep_api::CapacityRange::exact(256), 256, role)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("cannot allocate workspace") && error.contains("eagerly prepare"),
        "{error}"
    );
    let error = ep
        .replace_workspace(&mut old, nxrt_ep_api::CapacityRange::exact(256), 256, role)
        .unwrap_err()
        .to_string();
    assert!(error.contains("cannot replace workspace"), "{error}");
    let mut empty = None;
    assert!(
        ep.replace_workspace(
            &mut empty,
            nxrt_ep_api::CapacityRange::exact(256),
            256,
            role
        )
        .is_err()
    );
    assert!(empty.is_none());
    assert_eq!(old.as_ref().unwrap().as_ptr(), address);
    assert_eq!(old.as_ref().unwrap().len(), 128);
    assert_eq!(runtime.allocation_counts(), counts);
    assert_eq!(
        runtime.forced_synchronization_count(),
        syncs,
        "capture refusal must precede replacement synchronization"
    );
    assert_eq!(
        fingerprint(),
        before,
        "capture refusal must not admit or retire manager allocations"
    );
    runtime.test_end_unregistered_graph_capture().unwrap();
    let fresh = ep
        .replace_workspace(&mut old, nxrt_ep_api::CapacityRange::exact(256), 256, role)
        .unwrap();
    assert!(old.is_none());
    assert_eq!(fresh.len(), 256);
    ep.deallocate_workspace(fresh).unwrap();
}

fn run(
    ep: &CudaExecutionProvider,
    op: &str,
    opset: u64,
    inputs: &[Tensor],
    outputs: &[(DataType, Vec<usize>)],
    attrs: &[(&str, Attribute)],
) -> Vec<Vec<u8>> {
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
        input_values.iter().copied().map(Some).collect(),
        output_values.clone(),
    );
    for (name, value) in attrs {
        node.attributes.insert((*name).into(), value.clone());
    }
    let node_id = graph.insert_node(node);
    for output in output_values {
        graph.add_output(output);
    }
    let model = Model::new(&graph);
    let kernel = ep
        .get_kernel(model.graph.node(node_id), &[], opset)
        .unwrap();

    let input_buffers = inputs
        .iter()
        .map(|input| {
            let buffer = ep.allocate(input.bytes.len(), 256).unwrap();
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
            ep.allocate(dtype.storage_bytes(shape.iter().product()), 256)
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
    let output_views = outputs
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
    kernel
        .execute(
            &input_views,
            &mut output_views.into_iter().collect::<Vec<_>>(),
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
    for buffer in input_buffers {
        ep.deallocate(buffer).unwrap();
    }
    for buffer in output_buffers {
        ep.deallocate(buffer).unwrap();
    }
    result
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
        .collect()
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn concat_negative_axis_and_multiple_inputs() {
    let ep = require_cuda();
    let inputs = [
        tensor(DataType::Float32, &[2, 1], &[1_f32, 2.]),
        tensor(DataType::Float32, &[2, 2], &[3_f32, 4., 5., 6.]),
        tensor(DataType::Float32, &[2, 1], &[7_f32, 8.]),
    ];
    let out = run(
        &ep,
        "Concat",
        13,
        &inputs,
        &[(DataType::Float32, vec![2, 4])],
        &[("axis", Attribute::Int(-1))],
    );
    assert_eq!(f32s(&out[0]), vec![1., 3., 4., 7., 2., 5., 6., 8.]);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn expand_right_aligned_broadcast() {
    let ep = require_cuda();
    let inputs = [
        tensor(DataType::Int64, &[3], &[7_i64, 8, 9]),
        tensor(DataType::Int64, &[2], &[2_i64, 1]),
    ];
    let out = run(
        &ep,
        "Expand",
        13,
        &inputs,
        &[(DataType::Int64, vec![2, 3])],
        &[],
    );
    assert_eq!(out[0], raw(&[7_i64, 8, 9, 7, 8, 9]));
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn reshape_preserves_dtype_agnostic_bytes() {
    let ep = require_cuda();
    let inputs = [
        tensor(DataType::Int64, &[2, 3], &[1_i64, 2, 3, 4, 5, 6]),
        tensor(DataType::Int64, &[2], &[3_i64, 2]),
    ];
    let out = run(
        &ep,
        "Reshape",
        13,
        &inputs,
        &[(DataType::Int64, vec![3, 2])],
        &[],
    );
    assert_eq!(out[0], raw(&[1_i64, 2, 3, 4, 5, 6]));
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn slice_multi_axis_negative_axis_and_step() {
    let ep = require_cuda();
    let data = (0..24).map(|v| v as f32).collect::<Vec<_>>();
    let inputs = [
        tensor(DataType::Float32, &[2, 3, 4], &data),
        tensor(DataType::Int64, &[2], &[2_i64, 3]),
        tensor(DataType::Int64, &[2], &[1_i64, 0]),
        tensor(DataType::Int64, &[2], &[1_i64, -1]),
        tensor(DataType::Int64, &[2], &[-1_i64, -2]),
    ];
    let out = run(
        &ep,
        "Slice",
        13,
        &inputs,
        &[(DataType::Float32, vec![2, 1, 2])],
        &[],
    );
    assert_eq!(f32s(&out[0]), vec![11., 9., 23., 21.]);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn split_negative_axis_via_split_input() {
    let ep = require_cuda();
    let inputs = [
        tensor(
            DataType::Float32,
            &[2, 4],
            &[1_f32, 2., 3., 4., 5., 6., 7., 8.],
        ),
        tensor(DataType::Int64, &[2], &[1_i64, 3]),
    ];
    let out = run(
        &ep,
        "Split",
        13,
        &inputs,
        &[
            (DataType::Float32, vec![2, 1]),
            (DataType::Float32, vec![2, 3]),
        ],
        &[("axis", Attribute::Int(-1))],
    );
    assert_eq!(f32s(&out[0]), vec![1., 5.]);
    assert_eq!(f32s(&out[1]), vec![2., 3., 4., 6., 7., 8.]);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn squeeze_axes_input_preserves_bytes() {
    let ep = require_cuda();
    let inputs = [
        tensor(DataType::Int64, &[1, 3, 1], &[7_i64, 8, 9]),
        tensor(DataType::Int64, &[2], &[0_i64, 2]),
    ];
    let out = run(
        &ep,
        "Squeeze",
        13,
        &inputs,
        &[(DataType::Int64, vec![3])],
        &[],
    );
    assert_eq!(out[0], raw(&[7_i64, 8, 9]));
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn tile_multi_axis_repeats() {
    let ep = require_cuda();
    let inputs = [
        tensor(DataType::Float32, &[2, 1], &[1_f32, 2.]),
        tensor(DataType::Int64, &[2], &[2_i64, 3]),
    ];
    let out = run(
        &ep,
        "Tile",
        13,
        &inputs,
        &[(DataType::Float32, vec![4, 3])],
        &[],
    );
    assert_eq!(
        f32s(&out[0]),
        vec![1., 1., 1., 2., 2., 2., 1., 1., 1., 2., 2., 2.]
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn transpose_explicit_three_axis_permutation() {
    let ep = require_cuda();
    let inputs = [tensor(
        DataType::Float32,
        &[2, 1, 3],
        &[1_f32, 2., 3., 4., 5., 6.],
    )];
    let out = run(
        &ep,
        "Transpose",
        13,
        &inputs,
        &[(DataType::Float32, vec![3, 2, 1])],
        &[("perm", Attribute::Ints(vec![2, 0, 1]))],
    );
    assert_eq!(f32s(&out[0]), vec![1., 4., 2., 5., 3., 6.]);
}

fn transpose_reference<T: Copy>(data: &[T], shape: &[usize], perm: &[usize]) -> Vec<T> {
    let rank = shape.len();
    let mut strides = vec![1usize; rank];
    for axis in (0..rank.saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    let out_shape = perm.iter().map(|&axis| shape[axis]).collect::<Vec<_>>();
    (0..data.len())
        .map(|out| {
            let (mut rem, mut src) = (out, 0);
            for axis in (0..rank).rev() {
                src += (rem % out_shape[axis]) * strides[perm[axis]];
                rem /= out_shape[axis];
            }
            data[src]
        })
        .collect()
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn transpose_tiled_strided_and_generic_plans_match_reference() {
    let ep = require_cuda();
    fn check<T: Copy + PartialEq + std::fmt::Debug>(
        ep: &CudaExecutionProvider,
        dtype: DataType,
        shape: &[usize],
        perm: &[usize],
        make: impl Fn(usize) -> T,
    ) {
        let data = (0..shape.iter().product::<usize>())
            .map(&make)
            .collect::<Vec<_>>();
        let out_shape = perm.iter().map(|&axis| shape[axis]).collect::<Vec<_>>();
        let perm_attr = perm.iter().map(|&axis| axis as i64).collect();
        let out = run(
            ep,
            "Transpose",
            13,
            &[tensor(dtype, shape, &data)],
            &[(dtype, out_shape)],
            &[("perm", Attribute::Ints(perm_attr))],
        );
        assert_eq!(
            out[0],
            raw(&transpose_reference(&data, shape, perm)),
            "{dtype:?} {shape:?} perm {perm:?}"
        );
    }
    // Batched and plain 2D transposes with partial 32x32 tiles, per width.
    check(&ep, DataType::Float32, &[3, 37, 70], &[0, 2, 1], |i| {
        i as u32
    });
    check(&ep, DataType::Float16, &[70, 37], &[1, 0], |i| i as u16);
    check(&ep, DataType::Uint8, &[2, 33, 65], &[0, 2, 1], |i| i as u8);
    check(&ep, DataType::Int64, &[33, 40], &[1, 0], |i| i as u64 * 3);
    // A rank-3 permutation without a contiguous second axis, a rank-5
    // reversal (metadata-table fallback) and a permutation that is a
    // contiguous copy once unit axes are dropped.
    check(&ep, DataType::Float32, &[4, 5, 6], &[2, 0, 1], |i| i as u32);
    check(
        &ep,
        DataType::Float32,
        &[2, 3, 2, 3, 2],
        &[4, 3, 2, 1, 0],
        |i| i as u32,
    );
    check(&ep, DataType::Float32, &[8, 1, 64], &[1, 0, 2], |i| {
        i as u32
    });
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn transpose_moving_only_unit_axes_is_a_zero_copy_view() {
    let ep = require_cuda();
    let view_of = |shape: &[usize], perm: &[i64]| {
        let out_shape = perm
            .iter()
            .map(|&axis| shape[axis as usize])
            .collect::<Vec<_>>();
        let kernel = build_movement_kernel(
            &ep,
            "Transpose",
            &[shape.to_vec()],
            std::slice::from_ref(&out_shape),
            &[("perm", Attribute::Ints(perm.to_vec()))],
        );
        let strides = nxrt_ir::compute_contiguous_strides(shape).unwrap();
        let input = TensorView::new(
            nxrt_ep_api::DevicePtr(0x1000 as *const std::ffi::c_void),
            DataType::Float32,
            shape,
            &strides,
            ep.device_id(),
        );
        kernel.view_outputs(std::slice::from_ref(&input), &[out_shape], 1)
    };
    // Decode-time [1, 1, C] -> [1, C, 1]: same bytes, contiguous output.
    let views = view_of(&[1, 1, 6], &[0, 2, 1]).expect("unit-axis transpose aliases");
    assert_eq!(views[0].shape, vec![1, 6, 1]);
    assert_eq!(views[0].strides, vec![6, 1, 1]);
    assert_eq!(views[0].byte_offset, 0);
    // Reordering two non-unit axes moves data.
    assert!(view_of(&[1, 2, 3], &[0, 2, 1]).is_none());
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn slice_widened_scalar_and_reversed_plans_match_reference() {
    let ep = require_cuda();
    let (rows, cols) = (5usize, 96usize);
    let data = (0..rows * cols).map(|i| i as u32).collect::<Vec<_>>();
    // (start, end, step) on the last axis: 16-byte units, 4-byte units and a
    // reversed run.
    for (start, end, step) in [(32i64, 64i64, 1i64), (1, 66, 1), (90, 3, -3)] {
        let picked = if step > 0 {
            (start..end).step_by(step as usize).collect::<Vec<_>>()
        } else {
            let mut v = Vec::new();
            let mut i = start;
            while i > end {
                v.push(i);
                i += step;
            }
            v
        };
        let expected = (0..rows)
            .flat_map(|r| picked.iter().map(move |&c| (r * cols) as u32 + c as u32))
            .collect::<Vec<_>>();
        let out = run(
            &ep,
            "Slice",
            13,
            &[
                tensor(DataType::Float32, &[rows, cols], &data),
                tensor(DataType::Int64, &[1], &[start]),
                tensor(DataType::Int64, &[1], &[end]),
                tensor(DataType::Int64, &[1], &[1_i64]),
                tensor(DataType::Int64, &[1], &[step]),
            ],
            &[(DataType::Float32, vec![rows, picked.len()])],
            &[],
        );
        assert_eq!(out[0], raw(&expected), "slice {start}..{end} step {step}");
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn unsqueeze_multiple_axes_input_preserves_bytes() {
    let ep = require_cuda();
    let inputs = [
        tensor(DataType::Int64, &[2], &[5_i64, 9]),
        tensor(DataType::Int64, &[2], &[0_i64, 2]),
    ];
    let out = run(
        &ep,
        "Unsqueeze",
        13,
        &inputs,
        &[(DataType::Int64, vec![1, 2, 1])],
        &[],
    );
    assert_eq!(out[0], raw(&[5_i64, 9]));
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn where_broadcasts_all_three_inputs() {
    let ep = require_cuda();
    let inputs = [
        tensor(DataType::Bool, &[2, 1], &[1_u8, 0]),
        tensor(DataType::Int64, &[1, 3], &[1_i64, 2, 3]),
        tensor(DataType::Int64, &[], &[9_i64]),
    ];
    let out = run(
        &ep,
        "Where",
        13,
        &inputs,
        &[(DataType::Int64, vec![2, 3])],
        &[],
    );
    assert_eq!(out[0], raw(&[1_i64, 2, 3, 9, 9, 9]));
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
#[test]
fn where_metadata_rewarm_is_transactional_and_preserves_captured_payload() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    runtime.set_defer_eager_sync(true);
    let condition = ep.allocate(2, 256).unwrap();
    let x = ep.allocate(24, 256).unwrap();
    let y = ep.allocate(8, 256).unwrap();
    let output = ep.allocate(48, 256).unwrap();
    // SAFETY: each live buffer covers its complete synchronous upload.
    unsafe {
        runtime.htod(&[1u8, 0], cuptr(condition.as_ptr())).unwrap();
        runtime
            .htod(&raw(&[1i64, 2, 3]), cuptr(x.as_ptr()))
            .unwrap();
        runtime.htod(&raw(&[9i64]), cuptr(y.as_ptr())).unwrap();
    }
    let kernel = ep
        .get_kernel(&Node::new(NodeId(0), "Where", vec![], vec![]), &[], 13)
        .unwrap();
    let execute = |condition_shape: &[usize], x_shape: &[usize], out_shape: &[usize]| {
        let condition_strides = compute_contiguous_strides(condition_shape)
            .expect("fixture shape has representable contiguous strides");
        let x_strides = compute_contiguous_strides(x_shape)
            .expect("fixture shape has representable contiguous strides");
        let out_strides = compute_contiguous_strides(out_shape)
            .expect("fixture shape has representable contiguous strides");
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(condition.as_ptr()),
                    DataType::Bool,
                    condition_shape,
                    &condition_strides,
                    ep.device_id(),
                ),
                TensorView::new(
                    DevicePtr(x.as_ptr()),
                    DataType::Int64,
                    x_shape,
                    &x_strides,
                    ep.device_id(),
                ),
                TensorView::new(
                    DevicePtr(y.as_ptr()),
                    DataType::Int64,
                    &[],
                    &[],
                    ep.device_id(),
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(output.as_ptr() as *mut _),
                DataType::Int64,
                out_shape,
                &out_strides,
                ep.device_id(),
            )],
        )
    };
    execute(&[2, 1], &[1, 3], &[2, 3]).unwrap();
    let identity_a = kernel.device_graph_resources()[0].identity();
    let allocations = runtime.allocation_counts();
    let transfers = runtime.transfer_counts();
    let syncs = runtime.forced_synchronization_count();
    for _ in 0..8 {
        execute(&[2, 1], &[1, 3], &[2, 3]).unwrap();
    }
    assert_eq!(runtime.allocation_counts(), allocations);
    assert_eq!(runtime.transfer_counts(), transfers);
    assert_eq!(runtime.forced_synchronization_count(), syncs);
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    execute(&[2, 1], &[1, 3], &[2, 3]).unwrap();
    runtime.end_graph_capture().unwrap();
    let syncs = runtime.forced_synchronization_count();
    execute(&[1, 2], &[3, 1], &[3, 2]).unwrap();
    assert_eq!(
        runtime.forced_synchronization_count(),
        syncs,
        "Where immutable owner replacement must not add an explicit reader drain"
    );
    let identity_b = kernel.device_graph_resources()[0].identity();
    assert_ne!(identity_b, identity_a);
    #[cfg(feature = "gpu-tests")]
    {
        runtime.fail_warm_transaction_at_for_test(1);
        assert!(
            execute(&[2, 1], &[1, 3], &[2, 3])
                .unwrap_err()
                .to_string()
                .contains("injected staged warm-cache failure")
        );
        assert_eq!(kernel.device_graph_resources()[0].identity(), identity_b);
        assert!(kernel.cuda_graph_compatible());
    }
    // Failed candidates retire asynchronously. Settle prior work before
    // measuring the empty call, rather than attributing old frees to it.
    ep.wait_for_deferred_releases().unwrap();
    let counts = (
        runtime.allocation_counts(),
        runtime.transfer_counts(),
        runtime.forced_synchronization_count(),
    );
    execute(&[0, 1], &[1, 3], &[0, 3]).unwrap();
    assert_eq!(
        (
            runtime.allocation_counts(),
            runtime.transfer_counts(),
            runtime.forced_synchronization_count()
        ),
        counts,
        "empty Where changes its signature without preparing or consuming metadata"
    );
    assert_eq!(kernel.device_graph_resources()[0].identity(), identity_b);
    runtime
        .begin_graph_capture_in(nxrt_ep_api::DeviceGraphSlot::Verify, &[kernel.as_ref()])
        .unwrap();
    let mismatch = execute(&[1, 2], &[3, 1], &[3, 2]).unwrap_err().to_string();
    runtime
        .abort_graph_capture_in(nxrt_ep_api::DeviceGraphSlot::Verify)
        .unwrap();
    assert!(mismatch.contains("dtype or shape changed"), "{mismatch}");
    assert_eq!(
        (
            runtime.allocation_counts(),
            runtime.transfer_counts(),
            runtime.forced_synchronization_count()
        ),
        counts
    );
    execute(&[1, 2], &[3, 1], &[3, 2]).unwrap();
    drop(kernel);
    runtime.replay_graph().unwrap();
    let mut observed = [0u8; 48];
    // SAFETY: output is live and covers the complete captured result.
    unsafe { runtime.dtoh(&mut observed, cuptr(output.as_ptr())).unwrap() };
    assert_eq!(observed.as_slice(), raw(&[1i64, 2, 3, 9, 9, 9]));
    assert!(runtime.reset_graph().unwrap());
    for buffer in [condition, x, y, output] {
        ep.deallocate(buffer).unwrap();
    }
}

/// Build a `Split` kernel for a single data input of `data_shape` producing
/// `output_shapes`, with an optional runtime split-sizes input. Returns the
/// kernel so a test can inspect its device-graph capture eligibility. The
/// resolved input shapes are forwarded to `get_kernel` so the kernel can plan
/// the static, capturable form at build time exactly as the executor does.
fn build_split_kernel(
    ep: &CudaExecutionProvider,
    data_shape: &[usize],
    output_shapes: &[Vec<usize>],
    attrs: &[(&str, Attribute)],
    runtime_split_shape: Option<&[usize]>,
) -> Box<dyn Kernel> {
    let opset = 13;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), opset);
    let data = graph.create_named_value(
        "data",
        DataType::Float32,
        static_shape(data_shape.iter().copied()),
    );
    graph.add_input(data);
    let mut node_inputs = vec![Some(data)];
    let mut input_shapes = vec![data_shape.to_vec()];
    if let Some(split_shape) = runtime_split_shape {
        let split = graph.create_named_value(
            "split_sizes",
            DataType::Int64,
            static_shape(split_shape.iter().copied()),
        );
        graph.add_input(split);
        node_inputs.push(Some(split));
        input_shapes.push(split_shape.to_vec());
    }
    let outputs = output_shapes
        .iter()
        .enumerate()
        .map(|(i, shape)| {
            graph.create_named_value(
                format!("output_{i}"),
                DataType::Float32,
                static_shape(shape.iter().copied()),
            )
        })
        .collect::<Vec<_>>();
    let mut node = Node::new(NodeId(0), "Split", node_inputs, outputs.clone());
    for (name, value) in attrs {
        node.attributes.insert((*name).into(), value.clone());
    }
    let node_id = graph.insert_node(node);
    for output in outputs {
        graph.add_output(output);
    }
    let model = Model::new(&graph);
    ep.get_kernel(model.graph.node(node_id), &input_shapes, opset)
        .unwrap()
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn split_static_even_num_outputs_is_capture_supported() {
    // The GLM-4 fused-MLP activation split: single data input, num_outputs=2,
    // axis=-1, statically resolved even halves. This must be capturable.
    let ep = require_cuda();
    let kernel = build_split_kernel(
        &ep,
        &[1, 4, 8],
        &[vec![1, 4, 4], vec![1, 4, 4]],
        &[
            ("axis", Attribute::Int(-1)),
            ("num_outputs", Attribute::Int(2)),
        ],
        None,
    );
    assert_eq!(kernel.capture_support(), CaptureSupport::Supported);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn split_static_explicit_split_attribute_is_capture_supported() {
    // Explicit, uneven but statically known split sizes are also capturable.
    let ep = require_cuda();
    let kernel = build_split_kernel(
        &ep,
        &[2, 5],
        &[vec![2, 2], vec![2, 3]],
        &[
            ("axis", Attribute::Int(1)),
            ("split", Attribute::Ints(vec![2, 3])),
        ],
        None,
    );
    assert_eq!(kernel.capture_support(), CaptureSupport::Supported);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn split_dynamic_runtime_sizes_is_not_capture_supported() {
    // A wired runtime split-sizes input keeps the host-read-plus-synchronize
    // path and must never be admitted to capture.
    let ep = require_cuda();
    let kernel = build_split_kernel(
        &ep,
        &[2, 4],
        &[vec![2, 1], vec![2, 3]],
        &[("axis", Attribute::Int(-1))],
        Some(&[2]),
    );
    assert!(matches!(
        kernel.capture_support(),
        CaptureSupport::Unsupported { .. }
    ));
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn split_static_even_num_outputs_matches_eager_bytes() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    let device = ep.device_id();
    let input_shape = [1, 2, 4];
    let output_shapes = [vec![1, 2, 2], vec![1, 2, 2]];
    let initial = raw(&[1_f32, 2., 3., 4., 5., 6., 7., 8.]);
    let mutated = raw(&[9_f32, 10., 11., 12., 13., 14., 15., 16.]);
    let kernel = build_split_kernel(
        &ep,
        &input_shape,
        &output_shapes,
        &[
            ("axis", Attribute::Int(-1)),
            ("num_outputs", Attribute::Int(2)),
        ],
        None,
    );
    assert_eq!(
        kernel.capture_support(),
        CaptureSupport::Supported,
        "concrete input shapes must select the static Split plan"
    );

    let input_buffer = ep.allocate(initial.len(), 256).unwrap();
    unsafe {
        runtime
            .htod(&initial, cuptr(input_buffer.as_ptr()))
            .unwrap();
    };
    let input_strides = compute_contiguous_strides(&input_shape)
        .expect("fixture shape has representable contiguous strides");
    let input = TensorView::new(
        DevicePtr(input_buffer.as_ptr()),
        DataType::Float32,
        &input_shape,
        &input_strides,
        device,
    );
    let mut output_buffers = output_shapes
        .iter()
        .map(|shape| {
            ep.allocate(DataType::Float32.storage_bytes(shape.iter().product()), 256)
                .unwrap()
        })
        .collect::<Vec<_>>();
    let output_strides = output_shapes
        .iter()
        .map(|shape| {
            compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();

    macro_rules! execute {
        () => {{
            let mut outputs = output_buffers
                .iter_mut()
                .zip(&output_shapes)
                .zip(&output_strides)
                .map(|((buffer, shape), strides)| {
                    TensorMut::new(
                        DevicePtrMut(buffer.as_mut_ptr()),
                        DataType::Float32,
                        shape,
                        strides,
                        device,
                    )
                })
                .collect::<Vec<_>>();
            kernel.execute(&[input], &mut outputs).unwrap();
        }};
    }

    execute!();
    unsafe {
        runtime
            .htod(&mutated, cuptr(input_buffer.as_ptr()))
            .unwrap();
    };
    execute!();
    let eager = output_buffers
        .iter()
        .map(|buffer| {
            let mut bytes = vec![0; 4 * 4];
            unsafe {
                runtime.dtoh(&mut bytes, cuptr(buffer.as_ptr())).unwrap();
            };
            bytes
        })
        .collect::<Vec<_>>();
    assert_eq!(eager[0], raw(&[9_f32, 10., 13., 14.]));
    assert_eq!(eager[1], raw(&[11_f32, 12., 15., 16.]));

    unsafe {
        runtime
            .htod(&initial, cuptr(input_buffer.as_ptr()))
            .unwrap();
    };
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    execute!();
    runtime.end_graph_capture().unwrap();
    assert!(runtime.has_graph_executable().unwrap());

    unsafe {
        runtime
            .htod(&mutated, cuptr(input_buffer.as_ptr()))
            .unwrap();
    };
    runtime.replay_graph().unwrap();
    let replayed = output_buffers
        .iter()
        .map(|buffer| {
            let mut bytes = vec![0; 4 * 4];
            unsafe {
                runtime.dtoh(&mut bytes, cuptr(buffer.as_ptr())).unwrap();
            };
            bytes
        })
        .collect::<Vec<_>>();
    assert_eq!(replayed, eager);
    assert!(runtime.reset_graph().unwrap());

    ep.deallocate(input_buffer).unwrap();
    for buffer in output_buffers {
        ep.deallocate(buffer).unwrap();
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn split_constant_input_warms_and_captures() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    let device = ep.device_id();
    // DeepSeek-V2-Lite decode: [B,S,16,192] -> [B,S,16,128] + [B,S,16,64].
    let data_shape = [1, 1, 16, 192];
    let split_shape = [2];
    let output_shapes = [vec![1, 1, 16, 128], vec![1, 1, 16, 64]];
    let data = (0..16 * 192).map(|value| value as f32).collect::<Vec<_>>();
    let data_bytes = raw(&data);
    let split_bytes = raw(&[128_i64, 64]);
    let mut kernel = build_split_kernel(
        &ep,
        &data_shape,
        &output_shapes,
        &[("axis", Attribute::Int(-1))],
        Some(&split_shape),
    );
    kernel.set_constant_inputs(&[false, true]);
    assert!(matches!(
        kernel.capture_support(),
        CaptureSupport::Unsupported { .. }
    ));

    let data_buffer = ep.allocate(data_bytes.len(), 256).unwrap();
    let split_buffer = ep.allocate(split_bytes.len(), 256).unwrap();
    unsafe {
        runtime
            .htod(&data_bytes, cuptr(data_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(&split_bytes, cuptr(split_buffer.as_ptr()))
            .unwrap();
    }
    let data_strides = compute_contiguous_strides(&data_shape)
        .expect("fixture shape has representable contiguous strides");
    let split_strides = compute_contiguous_strides(&split_shape)
        .expect("fixture shape has representable contiguous strides");
    let inputs = [
        TensorView::new(
            DevicePtr(data_buffer.as_ptr()),
            DataType::Float32,
            &data_shape,
            &data_strides,
            device,
        ),
        TensorView::new(
            DevicePtr(split_buffer.as_ptr()),
            DataType::Int64,
            &split_shape,
            &split_strides,
            device,
        ),
    ];
    let mut output_buffers = output_shapes
        .iter()
        .map(|shape| {
            ep.allocate(DataType::Float32.storage_bytes(shape.iter().product()), 256)
                .unwrap()
        })
        .collect::<Vec<_>>();
    let output_strides = output_shapes
        .iter()
        .map(|shape| {
            compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();

    let mut execute = || {
        let mut outputs = output_buffers
            .iter_mut()
            .zip(&output_shapes)
            .zip(&output_strides)
            .map(|((buffer, shape), strides)| {
                TensorMut::new(
                    DevicePtrMut(buffer.as_mut_ptr()),
                    DataType::Float32,
                    shape,
                    strides,
                    device,
                )
            })
            .collect::<Vec<_>>();
        kernel.execute(&inputs, &mut outputs).unwrap();
    };
    execute();
    assert_eq!(kernel.capture_support(), CaptureSupport::Supported);
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    execute();
    runtime.end_graph_capture().unwrap();
    runtime.replay_graph().unwrap();

    let mut first = vec![0; 16 * 128 * std::mem::size_of::<f32>()];
    let mut second = vec![0; 16 * 64 * std::mem::size_of::<f32>()];
    unsafe {
        runtime
            .dtoh(&mut first, cuptr(output_buffers[0].as_ptr()))
            .unwrap();
        runtime
            .dtoh(&mut second, cuptr(output_buffers[1].as_ptr()))
            .unwrap();
    }
    let expected_first = data
        .chunks_exact(192)
        .flat_map(|head| &head[..128])
        .copied()
        .collect::<Vec<_>>();
    let expected_second = data
        .chunks_exact(192)
        .flat_map(|head| &head[128..])
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(first, raw(&expected_first));
    assert_eq!(second, raw(&expected_second));
    assert!(runtime.reset_graph().unwrap());

    ep.deallocate(data_buffer).unwrap();
    ep.deallocate(split_buffer).unwrap();
    for buffer in output_buffers {
        ep.deallocate(buffer).unwrap();
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn split_runtime_sizes_with_resolved_outputs_warms_and_captures() {
    // The GatedDeltaNet decode Split (C3 of the GDN capture fix): a *runtime*
    // split-sizes input that is NOT flagged constant (its sizes come from a
    // `Constant` node the default `OptimizationLevel::None` never folds into an
    // initializer). The old path host-read the sizes and synchronized every
    // step, de-capturing the surrounding decode block. Because the executor
    // pre-allocates each output at its statically-inferred shape, the sizes are
    // fully determined by the output shapes — so after warmup the kernel derives
    // a static plan and becomes capture-safe with byte-identical results.
    let ep = require_cuda();
    let runtime = ep.runtime();
    let device = ep.device_id();
    // Qwen3.5 GatedDeltaNet split: [1,1,H,320] -> [1,1,H,128] + [1,1,H,128] +
    // [1,1,H,64] (q/k/v-style fan-out), axis=-1.
    let heads = 4usize;
    let data_shape = [1, 1, heads, 320];
    let split_shape = [3];
    let output_shapes = [
        vec![1, 1, heads, 128],
        vec![1, 1, heads, 128],
        vec![1, 1, heads, 64],
    ];
    let data = (0..heads * 320)
        .map(|value| value as f32)
        .collect::<Vec<_>>();
    let data_bytes = raw(&data);
    let split_bytes = raw(&[128_i64, 128, 64]);
    // NOTE: no `set_constant_inputs` — constant_split_input stays false, which is
    // exactly the GDN case the C3 fix targets.
    let kernel = build_split_kernel(
        &ep,
        &data_shape,
        &output_shapes,
        &[("axis", Attribute::Int(-1))],
        Some(&split_shape),
    );
    // Before warmup the kernel has no static plan, so it must decline capture
    // (the dynamic host-read/synchronize path).
    assert!(
        matches!(kernel.capture_support(), CaptureSupport::Unsupported { .. }),
        "a cold runtime-split Split must decline capture until warmed"
    );

    let data_buffer = ep.allocate(data_bytes.len(), 256).unwrap();
    let split_buffer = ep.allocate(split_bytes.len(), 256).unwrap();
    unsafe {
        runtime
            .htod(&data_bytes, cuptr(data_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(&split_bytes, cuptr(split_buffer.as_ptr()))
            .unwrap();
    }
    let data_strides = compute_contiguous_strides(&data_shape)
        .expect("fixture shape has representable contiguous strides");
    let split_strides = compute_contiguous_strides(&split_shape)
        .expect("fixture shape has representable contiguous strides");
    let inputs = [
        TensorView::new(
            DevicePtr(data_buffer.as_ptr()),
            DataType::Float32,
            &data_shape,
            &data_strides,
            device,
        ),
        TensorView::new(
            DevicePtr(split_buffer.as_ptr()),
            DataType::Int64,
            &split_shape,
            &split_strides,
            device,
        ),
    ];
    let mut output_buffers = output_shapes
        .iter()
        .map(|shape| {
            ep.allocate(DataType::Float32.storage_bytes(shape.iter().product()), 256)
                .unwrap()
        })
        .collect::<Vec<_>>();
    let output_strides = output_shapes
        .iter()
        .map(|shape| {
            compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();

    macro_rules! execute {
        () => {{
            let mut outputs = output_buffers
                .iter_mut()
                .zip(&output_shapes)
                .zip(&output_strides)
                .map(|((buffer, shape), strides)| {
                    TensorMut::new(
                        DevicePtrMut(buffer.as_mut_ptr()),
                        DataType::Float32,
                        shape,
                        strides,
                        device,
                    )
                })
                .collect::<Vec<_>>();
            kernel.execute(&inputs, &mut outputs).unwrap();
        }};
    }

    // Warm eagerly: the output-derived plan is cached, flipping capture_support
    // to Supported WITHOUT ever host-reading the split-size input.
    execute!();
    assert_eq!(
        kernel.capture_support(),
        CaptureSupport::Supported,
        "after warmup the output-derived static plan must admit capture"
    );

    let eager = output_buffers
        .iter()
        .zip(&output_shapes)
        .map(|(buffer, shape)| {
            let mut bytes = vec![0; DataType::Float32.storage_bytes(shape.iter().product())];
            unsafe {
                runtime.dtoh(&mut bytes, cuptr(buffer.as_ptr())).unwrap();
            };
            bytes
        })
        .collect::<Vec<_>>();

    // Capture + replay must succeed (no host-read/sync in the captured region)
    // and reproduce the eager bytes exactly.
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    execute!();
    runtime.end_graph_capture().unwrap();
    assert!(runtime.has_graph_executable().unwrap());
    runtime.replay_graph().unwrap();
    let replayed = output_buffers
        .iter()
        .zip(&output_shapes)
        .map(|(buffer, shape)| {
            let mut bytes = vec![0; DataType::Float32.storage_bytes(shape.iter().product())];
            unsafe {
                runtime.dtoh(&mut bytes, cuptr(buffer.as_ptr())).unwrap();
            };
            bytes
        })
        .collect::<Vec<_>>();
    assert_eq!(replayed, eager, "replayed Split bytes must equal eager");

    // Byte-exact vs the reference chunking.
    let expected: Vec<Vec<f32>> = {
        let bounds = [(0usize, 128usize), (128, 256), (256, 320)];
        bounds
            .iter()
            .map(|&(lo, hi)| {
                data.chunks_exact(320)
                    .flat_map(|head| &head[lo..hi])
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    for (idx, want) in expected.iter().enumerate() {
        assert_eq!(eager[idx], raw(want), "output {idx} byte mismatch");
    }
    assert!(runtime.reset_graph().unwrap());

    ep.deallocate(data_buffer).unwrap();
    ep.deallocate(split_buffer).unwrap();
    for buffer in output_buffers {
        ep.deallocate(buffer).unwrap();
    }
}

fn build_movement_kernel(
    ep: &CudaExecutionProvider,
    op: &str,
    input_shapes: &[Vec<usize>],
    output_shapes: &[Vec<usize>],
    attrs: &[(&str, Attribute)],
) -> Box<dyn Kernel> {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let inputs = input_shapes
        .iter()
        .enumerate()
        .map(|(index, shape)| {
            graph.create_named_value(
                format!("input_{index}"),
                if (index == 1 && matches!(op, "Expand" | "Reshape" | "Tile"))
                    || (op == "Slice" && index > 0)
                {
                    DataType::Int64
                } else {
                    DataType::Float32
                },
                static_shape(shape.iter().copied()),
            )
        })
        .collect::<Vec<_>>();
    let outputs = output_shapes
        .iter()
        .enumerate()
        .map(|(index, shape)| {
            graph.create_named_value(
                format!("output_{index}"),
                DataType::Float32,
                static_shape(shape.iter().copied()),
            )
        })
        .collect::<Vec<_>>();
    let mut node = Node::new(
        NodeId(0),
        op,
        inputs.iter().copied().map(Some).collect(),
        outputs,
    );
    for (name, value) in attrs {
        node.attributes.insert((*name).into(), value.clone());
    }
    let node_id = graph.insert_node(node);
    let model = Model::new(&graph);
    ep.get_kernel(model.graph.node(node_id), input_shapes, 13)
        .unwrap()
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn concat_fixed_shape_captures_and_matches_eager() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    let device = ep.device_id();
    // DeepSeek-V2-Lite decode: concatenate per-head q_nope and q_rope.
    let input_shapes = [vec![1, 1, 16, 128], vec![1, 1, 16, 64]];
    let output_shape = [1, 1, 16, 192];
    let kernel = build_movement_kernel(
        &ep,
        "Concat",
        &input_shapes,
        &[output_shape.to_vec()],
        &[("axis", Attribute::Int(-1))],
    );
    assert_eq!(kernel.capture_support(), CaptureSupport::Supported);

    let first = (0..16 * 128).map(|value| value as f32).collect::<Vec<_>>();
    let second = (0..16 * 64)
        .map(|value| 10_000.0 + value as f32)
        .collect::<Vec<_>>();
    let input_bytes = [raw(&first), raw(&second)];
    let input_buffers = input_bytes
        .iter()
        .map(|bytes| {
            let buffer = ep.allocate(bytes.len(), 256).unwrap();
            unsafe { runtime.htod(bytes, cuptr(buffer.as_ptr())).unwrap() };
            buffer
        })
        .collect::<Vec<_>>();
    let input_strides = input_shapes
        .iter()
        .map(|shape| {
            compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let inputs = input_buffers
        .iter()
        .zip(&input_shapes)
        .zip(&input_strides)
        .map(|((buffer, shape), strides)| {
            TensorView::new(
                DevicePtr(buffer.as_ptr()),
                DataType::Float32,
                shape,
                strides,
                device,
            )
        })
        .collect::<Vec<_>>();
    let mut output_buffer = ep
        .allocate(16 * 192 * std::mem::size_of::<f32>(), 256)
        .unwrap();
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let mut execute = || {
        let mut output = [TensorMut::new(
            DevicePtrMut(output_buffer.as_mut_ptr()),
            DataType::Float32,
            &output_shape,
            &output_strides,
            device,
        )];
        kernel.execute(&inputs, &mut output).unwrap();
    };
    execute();
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    execute();
    runtime.end_graph_capture().unwrap();
    runtime.replay_graph().unwrap();

    let mut actual = vec![0; 16 * 192 * std::mem::size_of::<f32>()];
    unsafe {
        runtime
            .dtoh(&mut actual, cuptr(output_buffer.as_ptr()))
            .unwrap()
    };
    let mut expected = Vec::with_capacity(16 * 192);
    for head in 0..16 {
        expected.extend_from_slice(&first[head * 128..(head + 1) * 128]);
        expected.extend_from_slice(&second[head * 64..(head + 1) * 64]);
    }
    assert_eq!(actual, raw(&expected));
    assert!(runtime.reset_graph().unwrap());
    for buffer in input_buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(output_buffer).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn reshape_exact_signature_captures_async_copy() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    let device = ep.device_id();
    // DeepSeek-V2-Lite decode projection reshape.
    let input_shape = [1, 1, 3072];
    let shape_shape = [4];
    let output_shape = [1, 1, 16, 192];
    let kernel = build_movement_kernel(
        &ep,
        "Reshape",
        &[input_shape.to_vec(), shape_shape.to_vec()],
        &[output_shape.to_vec()],
        &[],
    );
    assert!(matches!(
        kernel.capture_support(),
        CaptureSupport::Unsupported { .. }
    ));

    let data = (0..3072).map(|value| value as f32).collect::<Vec<_>>();
    let data_bytes = raw(&data);
    let shape_bytes = raw(&[0_i64, 0, 16, 192]);
    let data_buffer = ep.allocate(data_bytes.len(), 256).unwrap();
    let shape_buffer = ep.allocate(shape_bytes.len(), 256).unwrap();
    unsafe {
        runtime
            .htod(&data_bytes, cuptr(data_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(&shape_bytes, cuptr(shape_buffer.as_ptr()))
            .unwrap();
    }
    let input_strides = compute_contiguous_strides(&input_shape)
        .expect("fixture shape has representable contiguous strides");
    let shape_strides = compute_contiguous_strides(&shape_shape)
        .expect("fixture shape has representable contiguous strides");
    let inputs = [
        TensorView::new(
            DevicePtr(data_buffer.as_ptr()),
            DataType::Float32,
            &input_shape,
            &input_strides,
            device,
        ),
        TensorView::new(
            DevicePtr(shape_buffer.as_ptr()),
            DataType::Int64,
            &shape_shape,
            &shape_strides,
            device,
        ),
    ];
    let mut output_buffer = ep.allocate(data_bytes.len(), 256).unwrap();
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let mut execute = || {
        let mut outputs = [TensorMut::new(
            DevicePtrMut(output_buffer.as_mut_ptr()),
            DataType::Float32,
            &output_shape,
            &output_strides,
            device,
        )];
        kernel.execute(&inputs, &mut outputs).unwrap();
    };
    execute();
    assert_eq!(kernel.capture_support(), CaptureSupport::Supported);
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    execute();
    runtime.end_graph_capture().unwrap();

    let replay_data = data
        .iter()
        .map(|value| value + 10_000.0)
        .collect::<Vec<_>>();
    let replay_bytes = raw(&replay_data);
    unsafe {
        runtime
            .htod(&replay_bytes, cuptr(data_buffer.as_ptr()))
            .unwrap()
    };
    runtime.replay_graph().unwrap();
    let mut copied = vec![0; replay_bytes.len()];
    unsafe {
        runtime
            .dtoh(&mut copied, cuptr(output_buffer.as_ptr()))
            .unwrap()
    };
    assert_eq!(copied, replay_bytes);
    assert!(runtime.reset_graph().unwrap());

    let changed_output_shape = [1, 1, 8, 384];
    let changed_output_strides = compute_contiguous_strides(&changed_output_shape)
        .expect("fixture shape has representable contiguous strides");
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    let mut changed_output = [TensorMut::new(
        DevicePtrMut(output_buffer.as_mut_ptr()),
        DataType::Float32,
        &changed_output_shape,
        &changed_output_strides,
        device,
    )];
    let error = kernel.execute(&inputs, &mut changed_output).unwrap_err();
    assert!(error.to_string().contains("warm the exact signature first"));
    runtime.abort_graph_capture().unwrap();

    ep.deallocate(data_buffer).unwrap();
    ep.deallocate(shape_buffer).unwrap();
    ep.deallocate(output_buffer).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn expand_warmed_metadata_captures_and_matches_eager() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    let device = ep.device_id();
    // DeepSeek-V2-Lite decode broadcasts one rotary-key head across 16 heads.
    let input_shape = [1, 1, 1, 64];
    let shape_shape = [4];
    let output_shape = [1, 1, 16, 64];
    let kernel = build_movement_kernel(
        &ep,
        "Expand",
        &[input_shape.to_vec(), shape_shape.to_vec()],
        &[output_shape.to_vec()],
        &[],
    );

    let data = (0..64).map(|value| value as f32).collect::<Vec<_>>();
    let data_bytes = raw(&data);
    let shape_bytes = raw(&[1_i64, 1, 16, 1]);
    let data_buffer = ep.allocate(data_bytes.len(), 256).unwrap();
    let shape_buffer = ep.allocate(shape_bytes.len(), 256).unwrap();
    unsafe {
        runtime
            .htod(&data_bytes, cuptr(data_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(&shape_bytes, cuptr(shape_buffer.as_ptr()))
            .unwrap();
    }
    let input_strides = compute_contiguous_strides(&input_shape)
        .expect("fixture shape has representable contiguous strides");
    let shape_strides = compute_contiguous_strides(&shape_shape)
        .expect("fixture shape has representable contiguous strides");
    let inputs = [
        TensorView::new(
            DevicePtr(data_buffer.as_ptr()),
            DataType::Float32,
            &input_shape,
            &input_strides,
            device,
        ),
        TensorView::new(
            DevicePtr(shape_buffer.as_ptr()),
            DataType::Int64,
            &shape_shape,
            &shape_strides,
            device,
        ),
    ];
    let mut output_buffer = ep
        .allocate(16 * 64 * std::mem::size_of::<f32>(), 256)
        .unwrap();
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let mut execute = || {
        let mut output = [TensorMut::new(
            DevicePtrMut(output_buffer.as_mut_ptr()),
            DataType::Float32,
            &output_shape,
            &output_strides,
            device,
        )];
        kernel.execute(&inputs, &mut output).unwrap();
    };
    assert!(matches!(
        kernel.capture_support(),
        CaptureSupport::Unsupported { .. }
    ));
    execute();
    assert_eq!(kernel.capture_support(), CaptureSupport::Supported);
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    execute();
    runtime.end_graph_capture().unwrap();
    runtime.replay_graph().unwrap();

    let mut actual = vec![0; 16 * 64 * std::mem::size_of::<f32>()];
    unsafe {
        runtime
            .dtoh(&mut actual, cuptr(output_buffer.as_ptr()))
            .unwrap()
    };
    assert_eq!(actual, raw(&data.repeat(16)));
    assert!(runtime.reset_graph().unwrap());
    ep.deallocate(data_buffer).unwrap();
    ep.deallocate(shape_buffer).unwrap();
    ep.deallocate(output_buffer).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn transpose_warmed_metadata_captures_and_matches_eager() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    let device = ep.device_id();
    // LinearAttention decode transposes carry a fixed perm on a fixed decode
    // shape, so the permutation metadata is stable and must survive capture.
    let input_shape = [2usize, 1, 3];
    let output_shape = [3usize, 2, 1];
    let kernel = build_movement_kernel(
        &ep,
        "Transpose",
        &[input_shape.to_vec()],
        &[output_shape.to_vec()],
        &[("perm", Attribute::Ints(vec![2, 0, 1]))],
    );

    let data = vec![1_f32, 2., 3., 4., 5., 6.];
    let data_bytes = raw(&data);
    let data_buffer = ep.allocate(data_bytes.len(), 256).unwrap();
    unsafe {
        runtime
            .htod(&data_bytes, cuptr(data_buffer.as_ptr()))
            .unwrap();
    }
    let input_strides = compute_contiguous_strides(&input_shape)
        .expect("fixture shape has representable contiguous strides");
    let inputs = [TensorView::new(
        DevicePtr(data_buffer.as_ptr()),
        DataType::Float32,
        &input_shape,
        &input_strides,
        device,
    )];
    let mut output_buffer = ep.allocate(6 * std::mem::size_of::<f32>(), 256).unwrap();
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let mut execute = || {
        let mut output = [TensorMut::new(
            DevicePtrMut(output_buffer.as_mut_ptr()),
            DataType::Float32,
            &output_shape,
            &output_strides,
            device,
        )];
        kernel.execute(&inputs, &mut output).unwrap();
    };
    // Unwarmed: the kernel must decline capture until a fixed shape is seen.
    assert!(matches!(
        kernel.capture_support(),
        CaptureSupport::Unsupported { .. }
    ));
    // First eager run warms the fixed shape/perm signature.
    execute();
    assert_eq!(kernel.capture_support(), CaptureSupport::Supported);
    // Re-running eagerly reuses the cached metadata (no realloc/sync) and must
    // still produce identical bytes.
    execute();
    // Capture + replay must equal the eager result byte-for-byte.
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    execute();
    runtime.end_graph_capture().unwrap();
    runtime.replay_graph().unwrap();

    let mut actual = vec![0; 6 * std::mem::size_of::<f32>()];
    unsafe {
        runtime
            .dtoh(&mut actual, cuptr(output_buffer.as_ptr()))
            .unwrap()
    };
    assert_eq!(actual, raw(&[1_f32, 4., 2., 5., 3., 6.]));
    assert!(runtime.reset_graph().unwrap());
    ep.deallocate(data_buffer).unwrap();
    ep.deallocate(output_buffer).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn transpose_packed_cuda_replays_odd_tail_exactly() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    let device = ep.device_id();
    let input_shape = [3, 5];
    let output_shape = [5, 3];
    let mut node = Node::new(NodeId(0), "Transpose", vec![], vec![]);
    node.attributes
        .insert("perm".into(), Attribute::Ints(vec![1, 0]));
    let kernel = ep.get_kernel(&node, &[input_shape.to_vec()], 25).unwrap();
    let data = ep.allocate(4, 256).unwrap();
    let mut output = ep.allocate(4, 256).unwrap();
    unsafe {
        runtime
            .htod(&[0xac, 0xc1, 0x1a, 0xec], cuptr(data.as_ptr()))
            .unwrap();
    }
    let input_strides = compute_contiguous_strides(&input_shape)
        .expect("fixture shape has representable contiguous strides");
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let inputs = [TensorView::new(
        DevicePtr(data.as_ptr()),
        DataType::Uint2,
        &input_shape,
        &input_strides,
        device,
    )];
    let execute = |output: &mut DeviceBuffer| {
        kernel
            .execute(
                &inputs,
                &mut [TensorMut::new(
                    DevicePtrMut(output.as_mut_ptr()),
                    DataType::Uint2,
                    &output_shape,
                    &output_strides,
                    device,
                )],
            )
            .unwrap();
    };
    execute(&mut output);
    assert_eq!(kernel.capture_support(), CaptureSupport::Supported);
    assert_eq!(kernel.device_graph_resources().len(), 1);
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    execute(&mut output);
    runtime.end_graph_capture().unwrap();
    // Poison the warm output so an omitted replay launch cannot pass.
    unsafe {
        runtime.htod(&[0xff; 4], cuptr(output.as_ptr())).unwrap();
    }
    runtime.replay_graph().unwrap();
    let mut actual = [0; 4];
    unsafe {
        runtime.dtoh(&mut actual, cuptr(output.as_ptr())).unwrap();
    }
    assert_eq!(actual, [0xd0, 0xe0, 0xe8, 0x29]);
    assert!(runtime.reset_graph().unwrap());
    ep.deallocate(data).unwrap();
    ep.deallocate(output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn transpose_captured_metadata_outlives_rewarm_and_kernel_drop() {
    #[cfg(feature = "gpu-tests")]
    transpose_captured_metadata_outlives_rewarm_and_kernel_drop_gpu();
}

#[cfg(feature = "gpu-tests")]
fn transpose_captured_metadata_outlives_rewarm_and_kernel_drop_gpu() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    runtime.set_defer_eager_sync(true);
    let device = ep.device_id();
    let perm = [2_i64, 0, 1];
    let a_input_shape = [2usize, 1, 3];
    let a_output_shape = [3usize, 2, 1];
    let kernel = build_movement_kernel(
        &ep,
        "Transpose",
        &[a_input_shape.to_vec()],
        &[a_output_shape.to_vec()],
        &[("perm", Attribute::Ints(perm.to_vec()))],
    );

    let a_data = [1_f32, 2., 3., 4., 5., 6.];
    let a_data_buffer = ep.allocate(std::mem::size_of_val(&a_data), 256).unwrap();
    let mut a_output_buffer = ep.allocate(std::mem::size_of_val(&a_data), 256).unwrap();
    unsafe {
        runtime
            .htod(&raw(&a_data), cuptr(a_data_buffer.as_ptr()))
            .unwrap();
    }
    let a_input_strides = compute_contiguous_strides(&a_input_shape)
        .expect("fixture shape has representable contiguous strides");
    let a_output_strides = compute_contiguous_strides(&a_output_shape)
        .expect("fixture shape has representable contiguous strides");
    let a_inputs = [TensorView::new(
        DevicePtr(a_data_buffer.as_ptr()),
        DataType::Float32,
        &a_input_shape,
        &a_input_strides,
        device,
    )];
    let mut run_a = || {
        kernel.execute(
            &a_inputs,
            &mut [TensorMut::new(
                DevicePtrMut(a_output_buffer.as_mut_ptr()),
                DataType::Float32,
                &a_output_shape,
                &a_output_strides,
                device,
            )],
        )
    };

    run_a().unwrap();
    let warm_allocations = runtime.allocation_counts();
    let warm_transfers = runtime.transfer_counts();
    let warm_syncs = runtime.forced_synchronization_count();
    for _ in 0..8 {
        run_a().unwrap();
    }
    assert_eq!(runtime.allocation_counts(), warm_allocations);
    assert_eq!(runtime.transfer_counts(), warm_transfers);
    assert_eq!(runtime.forced_synchronization_count(), warm_syncs);
    let a_resource = kernel.device_graph_resources();
    assert_eq!(a_resource.len(), 1);
    let a_resource_id = a_resource[0].identity();
    drop(a_resource);

    let b_input_shape = [2usize, 2, 3];
    let b_output_shape = [3usize, 2, 2];
    let b_data = (0..12).map(|value| value as f32).collect::<Vec<_>>();
    let b_data_buffer = ep.allocate(b_data.len() * 4, 256).unwrap();
    let mut b_output_buffer = ep.allocate(b_data.len() * 4, 256).unwrap();
    unsafe {
        runtime
            .htod(&raw(&b_data), cuptr(b_data_buffer.as_ptr()))
            .unwrap();
    }
    let b_input_strides = compute_contiguous_strides(&b_input_shape)
        .expect("fixture shape has representable contiguous strides");
    let b_output_strides = compute_contiguous_strides(&b_output_shape)
        .expect("fixture shape has representable contiguous strides");
    let b_inputs = [TensorView::new(
        DevicePtr(b_data_buffer.as_ptr()),
        DataType::Float32,
        &b_input_shape,
        &b_input_strides,
        device,
    )];
    ep.wait_for_deferred_releases().unwrap();
    let counts_before_failure = runtime.allocation_counts();

    let syncs_before_failure = runtime.forced_synchronization_count();
    runtime.fail_warm_transaction_at_for_test(1);
    let failure = kernel
        .execute(
            &b_inputs,
            &mut [TensorMut::new(
                DevicePtrMut(b_output_buffer.as_mut_ptr()),
                DataType::Float32,
                &b_output_shape,
                &b_output_strides,
                device,
            )],
        )
        .expect_err("valid shape-B metadata upload must hit the injected post-mutation failure");
    assert!(
        failure
            .to_string()
            .contains("injected staged warm-cache failure after Transpose metadata"),
        "{failure}"
    );
    assert_eq!(
        kernel.device_graph_resources()[0].identity(),
        a_resource_id,
        "failed Transpose rewarm must retain shape A's metadata owner"
    );
    assert_eq!(
        runtime.forced_synchronization_count(),
        syncs_before_failure,
        "failed immutable metadata replacement must use native retirement without an explicit reader drain"
    );
    ep.wait_for_deferred_releases().unwrap();
    let counts_after_failure = runtime.allocation_counts();
    assert!(
        counts_after_failure.frees > counts_before_failure.frees,
        "the rejected Transpose candidate must return its staged allocation exactly once"
    );

    run_a().unwrap();
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    run_a().unwrap();
    runtime.end_graph_capture().unwrap();
    let syncs_before_rewarm = runtime.forced_synchronization_count();

    kernel
        .execute(
            &b_inputs,
            &mut [TensorMut::new(
                DevicePtrMut(b_output_buffer.as_mut_ptr()),
                DataType::Float32,
                &b_output_shape,
                &b_output_strides,
                device,
            )],
        )
        .unwrap();
    assert_eq!(
        runtime.forced_synchronization_count(),
        syncs_before_rewarm,
        "successful immutable replacement must use native retirement without an explicit reader drain"
    );
    let b_resource = kernel.device_graph_resources();
    assert_eq!(b_resource.len(), 1);
    assert_ne!(
        b_resource[0].identity(),
        a_resource_id,
        "rewarming must install a new eager metadata owner"
    );
    drop(b_resource);

    ep.wait_for_deferred_releases().unwrap();

    let counts_before_drop = runtime.allocation_counts();

    drop(kernel);
    ep.wait_for_deferred_releases().unwrap();
    assert!(
        runtime.allocation_counts().frees > counts_before_drop.frees,
        "dropping the kernel must release only its newer eager metadata owner"
    );

    runtime.replay_graph().unwrap();
    let mut actual = vec![0; std::mem::size_of_val(&a_data)];
    unsafe {
        runtime
            .dtoh(&mut actual, cuptr(a_output_buffer.as_ptr()))
            .unwrap()
    };
    assert_eq!(actual, raw(&[1_f32, 4., 2., 5., 3., 6.]));

    ep.wait_for_deferred_releases().unwrap();

    let counts_before_reset = runtime.allocation_counts();

    assert!(runtime.reset_graph().unwrap());
    ep.wait_for_deferred_releases().unwrap();
    assert!(
        runtime.allocation_counts().frees > counts_before_reset.frees,
        "reset must release the older metadata owner retained by the graph"
    );

    for buffer in [
        a_data_buffer,
        a_output_buffer,
        b_data_buffer,
        b_output_buffer,
    ] {
        ep.deallocate(buffer).unwrap();
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn slice_captured_metadata_outlives_rewarm_and_kernel_drop() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    runtime.set_defer_eager_sync(true);
    let device = ep.device_id();
    let a_data_shape = [3usize, 4];
    let a_output_shape = [2usize, 2];
    let bounds_shape = [2usize];
    let kernel = build_movement_kernel(
        &ep,
        "Slice",
        &[
            a_data_shape.to_vec(),
            bounds_shape.to_vec(),
            bounds_shape.to_vec(),
            bounds_shape.to_vec(),
            bounds_shape.to_vec(),
        ],
        &[a_output_shape.to_vec()],
        &[],
    );

    let a_data = (0..12).map(|value| value as f32).collect::<Vec<_>>();
    let a_metadata = [
        raw(&[0_i64, 3]),
        raw(&[3_i64, -5]),
        raw(&[0_i64, 1]),
        raw(&[2_i64, -2]),
    ];
    let a_data_buffer = ep.allocate(a_data.len() * 4, 256).unwrap();
    let a_metadata_buffers = a_metadata
        .iter()
        .map(|bytes| {
            let buffer = ep.allocate(bytes.len(), 256).unwrap();
            unsafe { runtime.htod(bytes, cuptr(buffer.as_ptr())).unwrap() };
            buffer
        })
        .collect::<Vec<_>>();
    let mut a_output_buffer = ep
        .allocate(a_output_shape.iter().product::<usize>() * 4, 256)
        .unwrap();
    unsafe {
        runtime
            .htod(&raw(&a_data), cuptr(a_data_buffer.as_ptr()))
            .unwrap();
    }
    let a_data_strides = compute_contiguous_strides(&a_data_shape)
        .expect("fixture shape has representable contiguous strides");
    let bounds_strides = compute_contiguous_strides(&bounds_shape)
        .expect("fixture shape has representable contiguous strides");
    let a_output_strides = compute_contiguous_strides(&a_output_shape)
        .expect("fixture shape has representable contiguous strides");
    let a_inputs = std::iter::once(TensorView::new(
        DevicePtr(a_data_buffer.as_ptr()),
        DataType::Float32,
        &a_data_shape,
        &a_data_strides,
        device,
    ))
    .chain(a_metadata_buffers.iter().map(|buffer| {
        TensorView::new(
            DevicePtr(buffer.as_ptr()),
            DataType::Int64,
            &bounds_shape,
            &bounds_strides,
            device,
        )
    }))
    .collect::<Vec<_>>();
    let mut run_a = || {
        kernel.execute(
            &a_inputs,
            &mut [TensorMut::new(
                DevicePtrMut(a_output_buffer.as_mut_ptr()),
                DataType::Float32,
                &a_output_shape,
                &a_output_strides,
                device,
            )],
        )
    };

    let cold_allocations = runtime.allocation_counts();
    let cold_transfers = runtime.transfer_counts();
    run_a().unwrap();
    assert_eq!(
        runtime.allocation_counts().allocations,
        cold_allocations.allocations + 1,
        "Slice tables must share one cold owner"
    );
    assert_eq!(
        runtime.transfer_counts().host_to_device,
        cold_transfers.host_to_device + 1,
        "Slice tables must share one cold upload"
    );
    let warm_allocations = runtime.allocation_counts();
    let warm_transfers = runtime.transfer_counts();
    let warm_syncs = runtime.forced_synchronization_count();
    for _ in 0..8 {
        run_a().unwrap();
    }
    assert_eq!(runtime.allocation_counts(), warm_allocations);
    assert_eq!(
        runtime.transfer_counts().host_to_device,
        warm_transfers.host_to_device
    );
    assert_eq!(
        runtime.transfer_counts().device_to_host,
        warm_transfers.device_to_host + 32,
        "eager Slice still validates its four dynamic bounds tensors each time"
    );
    assert_eq!(
        runtime.forced_synchronization_count(),
        warm_syncs + 32,
        "fixed metadata must add no drain beyond the four control D2H barriers per call"
    );
    let mut a_resource_ids = kernel
        .device_graph_resources()
        .into_iter()
        .map(|resource| resource.identity())
        .collect::<Vec<_>>();
    a_resource_ids.sort_unstable();
    assert_eq!(a_resource_ids.len(), 1);
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    let recording_transfers = runtime.transfer_counts();
    run_a().unwrap();
    assert_eq!(
        runtime.transfer_counts(),
        recording_transfers,
        "capture must reuse the warmed complete payload without control readback or upload"
    );
    runtime.end_graph_capture().unwrap();

    let b_data_shape = [2usize, 6];
    let b_output_shape = [1usize, 3];
    let b_data = (100..112).map(|value| value as f32).collect::<Vec<_>>();
    let b_metadata = [
        raw(&[1_i64, 0]),
        raw(&[2_i64, 6]),
        raw(&[0_i64, 1]),
        raw(&[1_i64, 2]),
    ];
    let b_data_buffer = ep.allocate(b_data.len() * 4, 256).unwrap();
    let b_metadata_buffers = b_metadata
        .iter()
        .map(|bytes| {
            let buffer = ep.allocate(bytes.len(), 256).unwrap();
            unsafe { runtime.htod(bytes, cuptr(buffer.as_ptr())).unwrap() };
            buffer
        })
        .collect::<Vec<_>>();
    let mut b_output_buffer = ep
        .allocate(b_output_shape.iter().product::<usize>() * 4, 256)
        .unwrap();
    unsafe {
        runtime
            .htod(&raw(&b_data), cuptr(b_data_buffer.as_ptr()))
            .unwrap();
    }
    let b_data_strides = compute_contiguous_strides(&b_data_shape)
        .expect("fixture shape has representable contiguous strides");
    let b_output_strides = compute_contiguous_strides(&b_output_shape)
        .expect("fixture shape has representable contiguous strides");
    let b_inputs = std::iter::once(TensorView::new(
        DevicePtr(b_data_buffer.as_ptr()),
        DataType::Float32,
        &b_data_shape,
        &b_data_strides,
        device,
    ))
    .chain(b_metadata_buffers.iter().map(|buffer| {
        TensorView::new(
            DevicePtr(buffer.as_ptr()),
            DataType::Int64,
            &bounds_shape,
            &bounds_strides,
            device,
        )
    }))
    .collect::<Vec<_>>();
    let mut run_b = || {
        kernel.execute(
            &b_inputs,
            &mut [TensorMut::new(
                DevicePtrMut(b_output_buffer.as_mut_ptr()),
                DataType::Float32,
                &b_output_shape,
                &b_output_strides,
                device,
            )],
        )
    };
    #[cfg(feature = "gpu-tests")]
    {
        runtime.fail_warm_transaction_at_for_test(1);
        assert!(
            run_b()
                .unwrap_err()
                .to_string()
                .contains("injected staged warm-cache failure after Slice metadata")
        );
        let retained = kernel
            .device_graph_resources()
            .into_iter()
            .map(|resource| resource.identity())
            .collect::<Vec<_>>();
        assert_eq!(
            retained, a_resource_ids,
            "failed combined upload must retain the entire original payload"
        );
        assert!(kernel.cuda_graph_compatible());
    }
    let allocations_before_rewarm = runtime.allocation_counts().allocations;
    let hits_before_rewarm = runtime.raw_pool_hits();
    let transfers_before_rewarm = runtime.transfer_counts();
    let syncs_before_rewarm = runtime.forced_synchronization_count();
    run_b().unwrap();
    assert_eq!(
        (runtime.allocation_counts().allocations - allocations_before_rewarm)
            + (runtime.raw_pool_hits() - hits_before_rewarm),
        1,
        "rewarm must acquire one owner from the pool or driver"
    );
    assert_eq!(
        runtime.transfer_counts().host_to_device,
        transfers_before_rewarm.host_to_device + 1
    );
    assert_eq!(
        runtime.forced_synchronization_count(),
        syncs_before_rewarm + 4,
        "rewarm keeps four control-read barriers; immutable native payload retirement adds no explicit drain"
    );
    let mut b_resource_ids = kernel
        .device_graph_resources()
        .into_iter()
        .map(|resource| resource.identity())
        .collect::<Vec<_>>();
    b_resource_ids.sort_unstable();
    assert_eq!(b_resource_ids.len(), 1);
    assert!(
        a_resource_ids
            .iter()
            .all(|identity| !b_resource_ids.contains(identity)),
        "Slice dimensions and signed strides must be replaced as one payload"
    );

    drop(kernel);
    runtime.replay_graph().unwrap();
    let mut actual = vec![0; a_output_shape.iter().product::<usize>() * 4];
    unsafe {
        runtime
            .dtoh(&mut actual, cuptr(a_output_buffer.as_ptr()))
            .unwrap()
    };
    assert_eq!(actual, raw(&[3_f32, 1., 11., 9.]));

    ep.wait_for_deferred_releases().unwrap();

    let counts_before_reset = runtime.allocation_counts();

    assert!(runtime.reset_graph().unwrap());
    ep.wait_for_deferred_releases().unwrap();
    assert_eq!(
        runtime.allocation_counts().frees - counts_before_reset.frees,
        1,
        "graph retirement must settle exactly one native metadata owner"
    );

    ep.deallocate(a_data_buffer).unwrap();
    ep.deallocate(a_output_buffer).unwrap();
    for buffer in a_metadata_buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(b_data_buffer).unwrap();
    ep.deallocate(b_output_buffer).unwrap();
    for buffer in b_metadata_buffers {
        ep.deallocate(buffer).unwrap();
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn transpose_rejects_signature_change_during_capture() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    let device = ep.device_id();
    // Signature A is the warmed decode shape; the persistent-metadata guard must
    // refuse any DIFFERENT shape once a CUDA graph capture is in flight so a
    // stale metadata buffer can never be replayed against the wrong geometry.
    let perm = [2_i64, 0, 1];
    let a_input_shape = [2usize, 1, 3];
    let a_output_shape = [3usize, 2, 1];
    let kernel = build_movement_kernel(
        &ep,
        "Transpose",
        &[a_input_shape.to_vec()],
        &[a_output_shape.to_vec()],
        &[("perm", Attribute::Ints(perm.to_vec()))],
    );

    let a_data = vec![1_f32, 2., 3., 4., 5., 6.];
    let a_data_bytes = raw(&a_data);
    let a_data_buffer = ep.allocate(a_data_bytes.len(), 256).unwrap();
    let mut a_output_buffer = ep.allocate(6 * std::mem::size_of::<f32>(), 256).unwrap();
    unsafe {
        runtime
            .htod(&a_data_bytes, cuptr(a_data_buffer.as_ptr()))
            .unwrap();
    }
    let a_input_strides = compute_contiguous_strides(&a_input_shape)
        .expect("fixture shape has representable contiguous strides");
    let a_output_strides = compute_contiguous_strides(&a_output_shape)
        .expect("fixture shape has representable contiguous strides");
    let a_inputs = [TensorView::new(
        DevicePtr(a_data_buffer.as_ptr()),
        DataType::Float32,
        &a_input_shape,
        &a_input_strides,
        device,
    )];
    let mut run_a = || {
        let mut output = [TensorMut::new(
            DevicePtrMut(a_output_buffer.as_mut_ptr()),
            DataType::Float32,
            &a_output_shape,
            &a_output_strides,
            device,
        )];
        kernel.execute(&a_inputs, &mut output)
    };

    // A larger, genuinely different signature B (input/output shape both change).
    let b_input_shape = [2usize, 2, 3];
    let b_output_shape = [3usize, 2, 2];
    let b_data = (0..12).map(|value| value as f32).collect::<Vec<_>>();
    let b_data_bytes = raw(&b_data);
    let b_data_buffer = ep.allocate(b_data_bytes.len(), 256).unwrap();
    let mut b_output_buffer = ep.allocate(12 * std::mem::size_of::<f32>(), 256).unwrap();
    unsafe {
        runtime
            .htod(&b_data_bytes, cuptr(b_data_buffer.as_ptr()))
            .unwrap();
    }
    let b_input_strides = compute_contiguous_strides(&b_input_shape)
        .expect("fixture shape has representable contiguous strides");
    let b_output_strides = compute_contiguous_strides(&b_output_shape)
        .expect("fixture shape has representable contiguous strides");
    let b_inputs = [TensorView::new(
        DevicePtr(b_data_buffer.as_ptr()),
        DataType::Float32,
        &b_input_shape,
        &b_input_strides,
        device,
    )];
    let mut run_b = || {
        let mut output = [TensorMut::new(
            DevicePtrMut(b_output_buffer.as_mut_ptr()),
            DataType::Float32,
            &b_output_shape,
            &b_output_strides,
            device,
        )];
        kernel.execute(&b_inputs, &mut output)
    };

    // Warm signature A eagerly, then open a capture keyed on that warmed kernel.
    run_a().unwrap();
    assert_eq!(kernel.capture_support(), CaptureSupport::Supported);
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    // Recording the warmed signature A into the graph is fine.
    run_a().unwrap();
    // Feeding a DIFFERENT signature mid-capture must be rejected, not silently
    // replayed against the stale metadata buffer.
    let err = run_b().expect_err("signature change during capture must be rejected");
    assert!(
        err.to_string()
            .contains("changed during CUDA graph capture"),
        "unexpected error message: {err}"
    );
    // Close the capture cleanly (it recorded only the warmed A op) and reset.
    runtime.end_graph_capture().unwrap();
    assert!(runtime.reset_graph().unwrap());

    ep.deallocate(a_data_buffer).unwrap();
    ep.deallocate(a_output_buffer).unwrap();
    ep.deallocate(b_data_buffer).unwrap();
    ep.deallocate(b_output_buffer).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn tile_warmed_metadata_captures_and_matches_eager() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    let device = ep.device_id();
    // Fixed decode-shape Tile: the repeats/geometry are stable, so the persistent
    // metadata must survive capture with no per-call host read or sync.
    let input_shape = [2usize, 1];
    let repeats_shape = [2usize];
    let output_shape = [4usize, 3];
    let kernel = build_movement_kernel(
        &ep,
        "Tile",
        &[input_shape.to_vec(), repeats_shape.to_vec()],
        &[output_shape.to_vec()],
        &[],
    );

    let data = vec![1_f32, 2.];
    let data_bytes = raw(&data);
    let repeats_bytes = raw(&[2_i64, 3]);
    let data_buffer = ep.allocate(data_bytes.len(), 256).unwrap();
    let repeats_buffer = ep.allocate(repeats_bytes.len(), 256).unwrap();
    unsafe {
        runtime
            .htod(&data_bytes, cuptr(data_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(&repeats_bytes, cuptr(repeats_buffer.as_ptr()))
            .unwrap();
    }
    let input_strides = compute_contiguous_strides(&input_shape)
        .expect("fixture shape has representable contiguous strides");
    let repeats_strides = compute_contiguous_strides(&repeats_shape)
        .expect("fixture shape has representable contiguous strides");
    let inputs = [
        TensorView::new(
            DevicePtr(data_buffer.as_ptr()),
            DataType::Float32,
            &input_shape,
            &input_strides,
            device,
        ),
        TensorView::new(
            DevicePtr(repeats_buffer.as_ptr()),
            DataType::Int64,
            &repeats_shape,
            &repeats_strides,
            device,
        ),
    ];
    let mut output_buffer = ep.allocate(12 * std::mem::size_of::<f32>(), 256).unwrap();
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let mut execute = || {
        let mut output = [TensorMut::new(
            DevicePtrMut(output_buffer.as_mut_ptr()),
            DataType::Float32,
            &output_shape,
            &output_strides,
            device,
        )];
        kernel.execute(&inputs, &mut output).unwrap();
    };
    // Unwarmed: the kernel must decline capture until a fixed shape is seen.
    assert!(matches!(
        kernel.capture_support(),
        CaptureSupport::Unsupported { .. }
    ));
    // First eager run reads/validates repeats once and warms the signature.
    execute();
    assert_eq!(kernel.capture_support(), CaptureSupport::Supported);
    // Re-running eagerly reuses cached metadata with no host read/sync and must
    // still produce identical bytes.
    execute();
    // Capture + replay must equal the eager result byte-for-byte.
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    execute();
    runtime.end_graph_capture().unwrap();
    runtime.replay_graph().unwrap();

    let mut actual = vec![0; 12 * std::mem::size_of::<f32>()];
    unsafe {
        runtime
            .dtoh(&mut actual, cuptr(output_buffer.as_ptr()))
            .unwrap()
    };
    assert_eq!(
        actual,
        raw(&[1_f32, 1., 1., 2., 2., 2., 1., 1., 1., 2., 2., 2.])
    );
    assert!(runtime.reset_graph().unwrap());
    ep.deallocate(data_buffer).unwrap();
    ep.deallocate(repeats_buffer).unwrap();
    ep.deallocate(output_buffer).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn tile_rejects_signature_change_during_capture() {
    let ep = require_cuda();
    let runtime = ep.runtime();
    let device = ep.device_id();
    // Signature A is the warmed decode shape; feeding a different tiled geometry
    // mid-capture must be rejected, not replayed against the stale metadata.
    let input_shape = [2usize, 1];
    let repeats_shape = [2usize];
    let a_output_shape = [4usize, 3];
    let kernel = build_movement_kernel(
        &ep,
        "Tile",
        &[input_shape.to_vec(), repeats_shape.to_vec()],
        &[a_output_shape.to_vec()],
        &[],
    );

    let data = vec![1_f32, 2.];
    let data_bytes = raw(&data);
    let data_buffer = ep.allocate(data_bytes.len(), 256).unwrap();
    let a_repeats_bytes = raw(&[2_i64, 3]);
    let a_repeats_buffer = ep.allocate(a_repeats_bytes.len(), 256).unwrap();
    let b_repeats_bytes = raw(&[2_i64, 2]);
    let b_repeats_buffer = ep.allocate(b_repeats_bytes.len(), 256).unwrap();
    unsafe {
        runtime
            .htod(&data_bytes, cuptr(data_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(&a_repeats_bytes, cuptr(a_repeats_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(&b_repeats_bytes, cuptr(b_repeats_buffer.as_ptr()))
            .unwrap();
    }
    let input_strides = compute_contiguous_strides(&input_shape)
        .expect("fixture shape has representable contiguous strides");
    let repeats_strides = compute_contiguous_strides(&repeats_shape)
        .expect("fixture shape has representable contiguous strides");
    let a_inputs = [
        TensorView::new(
            DevicePtr(data_buffer.as_ptr()),
            DataType::Float32,
            &input_shape,
            &input_strides,
            device,
        ),
        TensorView::new(
            DevicePtr(a_repeats_buffer.as_ptr()),
            DataType::Int64,
            &repeats_shape,
            &repeats_strides,
            device,
        ),
    ];
    let b_inputs = [
        TensorView::new(
            DevicePtr(data_buffer.as_ptr()),
            DataType::Float32,
            &input_shape,
            &input_strides,
            device,
        ),
        TensorView::new(
            DevicePtr(b_repeats_buffer.as_ptr()),
            DataType::Int64,
            &repeats_shape,
            &repeats_strides,
            device,
        ),
    ];
    let mut a_output_buffer = ep.allocate(12 * std::mem::size_of::<f32>(), 256).unwrap();
    let a_output_strides = compute_contiguous_strides(&a_output_shape)
        .expect("fixture shape has representable contiguous strides");
    let b_output_shape = [4usize, 2];
    let mut b_output_buffer = ep.allocate(8 * std::mem::size_of::<f32>(), 256).unwrap();
    let b_output_strides = compute_contiguous_strides(&b_output_shape)
        .expect("fixture shape has representable contiguous strides");
    let mut run_a = || {
        let mut output = [TensorMut::new(
            DevicePtrMut(a_output_buffer.as_mut_ptr()),
            DataType::Float32,
            &a_output_shape,
            &a_output_strides,
            device,
        )];
        kernel.execute(&a_inputs, &mut output)
    };
    let mut run_b = || {
        let mut output = [TensorMut::new(
            DevicePtrMut(b_output_buffer.as_mut_ptr()),
            DataType::Float32,
            &b_output_shape,
            &b_output_strides,
            device,
        )];
        kernel.execute(&b_inputs, &mut output)
    };

    // Warm signature A eagerly, then open a capture keyed on that warmed kernel.
    run_a().unwrap();
    assert_eq!(kernel.capture_support(), CaptureSupport::Supported);
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    // Recording the warmed signature A into the graph is fine.
    run_a().unwrap();
    // A DIFFERENT tiled output geometry mid-capture must be rejected.
    let err = run_b().expect_err("signature change during capture must be rejected");
    assert!(
        err.to_string()
            .contains("changed during CUDA graph capture"),
        "unexpected error message: {err}"
    );
    runtime.end_graph_capture().unwrap();
    assert!(runtime.reset_graph().unwrap());

    ep.deallocate(data_buffer).unwrap();
    ep.deallocate(a_repeats_buffer).unwrap();
    ep.deallocate(b_repeats_buffer).unwrap();
    ep.deallocate(a_output_buffer).unwrap();
    ep.deallocate(b_output_buffer).unwrap();
}

#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
fn binary_metadata_and_signature_publish_together_and_preserve_old_graph() {
    assert_broadcast_metadata_replacement(
        &Node::new(NodeId(0), "Add", vec![], vec![]),
        13,
        DataType::Float32,
        [&raw(&[1_f32, 2., 3.]), &raw(&[10_f32, 20., 30.])],
        [
            &raw(&[11_f32, 21., 31., 12., 22., 32.]),
            &raw(&[11_f32, 12., 21., 22., 31., 32.]),
        ],
    );
}

#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
fn bitshift_metadata_and_signature_publish_together_and_preserve_old_graph() {
    let mut node = Node::new(NodeId(0), "BitShift", vec![], vec![]);
    node.attributes
        .insert("direction".into(), Attribute::String(b"RIGHT".to_vec()));
    assert_broadcast_metadata_replacement(
        &node,
        28,
        DataType::Int32,
        [&raw(&[-8_i32, 16, 0]), &raw(&[0_i32, 1, 3])],
        [
            &raw(&[-8_i32, -4, -1, 16, 8, 2]),
            &raw(&[-8_i32, 16, -4, 8, -1, 2]),
        ],
    );
}

fn assert_broadcast_metadata_replacement(
    node: &Node,
    opset: u64,
    dtype: DataType,
    inputs: [&[u8]; 2],
    expected: [&[u8]; 2],
) {
    let ep = require_cuda();
    let runtime = ep.runtime();
    runtime.set_defer_eager_sync(true);
    let a = ep.allocate(inputs[0].len(), 256).unwrap();
    let b = ep.allocate(inputs[1].len(), 256).unwrap();
    let output = ep.allocate(expected[0].len(), 256).unwrap();
    // SAFETY: each allocation covers exactly its three input values.
    unsafe {
        runtime.htod(inputs[0], cuptr(a.as_ptr())).unwrap();
        runtime.htod(inputs[1], cuptr(b.as_ptr())).unwrap();
    }
    let mut kernel = ep.get_kernel(node, &[], opset).unwrap();
    kernel.configure_shape_facts(nxrt_ep_api::KernelShapeFacts {
        capture_eligible: true,
        ..Default::default()
    });
    let execute = |a_shape: &[usize], b_shape: &[usize], out_shape: &[usize]| {
        let a_strides = compute_contiguous_strides(a_shape)
            .expect("fixture shape has representable contiguous strides");
        let b_strides = compute_contiguous_strides(b_shape)
            .expect("fixture shape has representable contiguous strides");
        let out_strides = compute_contiguous_strides(out_shape)
            .expect("fixture shape has representable contiguous strides");
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(a.as_ptr()),
                    dtype,
                    a_shape,
                    &a_strides,
                    ep.device_id(),
                ),
                TensorView::new(
                    DevicePtr(b.as_ptr()),
                    dtype,
                    b_shape,
                    &b_strides,
                    ep.device_id(),
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(output.as_ptr().cast_mut()),
                dtype,
                out_shape,
                &out_strides,
                ep.device_id(),
            )],
        )
    };
    let shape_a = (&[2usize, 1][..], &[1usize, 3][..], &[2usize, 3][..]);
    let shape_b = (&[1usize, 2][..], &[3usize, 1][..], &[3usize, 2][..]);
    execute(shape_a.0, shape_a.1, shape_a.2).unwrap();
    assert!(kernel.cuda_graph_compatible());
    let identity_a = kernel.device_graph_resources()[0].identity();
    let counts = (
        runtime.allocation_counts(),
        runtime.transfer_counts(),
        runtime.forced_synchronization_count(),
    );
    for _ in 0..8 {
        execute(shape_a.0, shape_a.1, shape_a.2).unwrap();
    }
    assert_eq!(
        (
            runtime.allocation_counts(),
            runtime.transfer_counts(),
            runtime.forced_synchronization_count()
        ),
        counts
    );
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    execute(shape_a.0, shape_a.1, shape_a.2).unwrap();
    runtime.end_graph_capture().unwrap();
    #[cfg(feature = "gpu-tests")]
    {
        runtime.fail_warm_transaction_at_for_test(1);
        let failure = execute(shape_b.0, shape_b.1, shape_b.2)
            .unwrap_err()
            .to_string();
        assert!(
            failure.contains("injected staged warm-cache failure"),
            "{failure}"
        );
        assert_eq!(kernel.device_graph_resources()[0].identity(), identity_a);
        assert!(
            kernel.cuda_graph_compatible(),
            "a failed candidate preserves the successful A proof"
        );
    }
    // Quiesce the failed B candidate before the capture-refusal counters.
    ep.wait_for_deferred_releases().unwrap();
    runtime
        .begin_graph_capture_in(nxrt_ep_api::DeviceGraphSlot::Verify, &[kernel.as_ref()])
        .unwrap();
    let before = (
        runtime.allocation_counts(),
        runtime.transfer_counts(),
        runtime.forced_synchronization_count(),
    );
    let mismatch = execute(shape_b.0, shape_b.1, shape_b.2)
        .unwrap_err()
        .to_string();
    runtime
        .abort_graph_capture_in(nxrt_ep_api::DeviceGraphSlot::Verify)
        .unwrap();
    assert!(
        mismatch.contains("dtype or shape changed"),
        "old signature must remain A: {mismatch}"
    );
    assert_eq!(
        (
            runtime.allocation_counts(),
            runtime.transfer_counts(),
            runtime.forced_synchronization_count()
        ),
        before
    );
    execute(shape_b.0, shape_b.1, shape_b.2).unwrap();
    assert_ne!(kernel.device_graph_resources()[0].identity(), identity_a);
    assert!(kernel.cuda_graph_compatible());
    runtime
        .begin_graph_capture_in(nxrt_ep_api::DeviceGraphSlot::Verify, &[kernel.as_ref()])
        .unwrap();
    execute(shape_b.0, shape_b.1, shape_b.2).unwrap();
    runtime
        .end_graph_capture_in(nxrt_ep_api::DeviceGraphSlot::Verify)
        .unwrap();
    // Cold policy changes revoke warm capture readiness even if the concrete
    // shape is unchanged. Already captured graphs retain their immutable owner.
    let before_reconfigure = (
        runtime.allocation_counts(),
        runtime.transfer_counts(),
        runtime.forced_synchronization_count(),
    );
    kernel.configure_shape_facts(nxrt_ep_api::KernelShapeFacts {
        evolution: nxrt_ep_api::ShapeEvolution::Growing,
        capture_eligible: false,
    });
    assert!(!kernel.cuda_graph_compatible());
    kernel.configure_shape_facts(nxrt_ep_api::KernelShapeFacts {
        evolution: nxrt_ep_api::ShapeEvolution::Stable,
        capture_eligible: true,
    });
    assert!(
        !kernel.cuda_graph_compatible(),
        "enabling capture requires a new successful warm execution"
    );
    assert_eq!(
        (
            runtime.allocation_counts(),
            runtime.transfer_counts(),
            runtime.forced_synchronization_count(),
        ),
        before_reconfigure,
        "cold shape facts must not allocate, transfer or synchronize"
    );
    drop(kernel);
    let mut actual = vec![0u8; expected[0].len()];
    runtime.replay_graph().unwrap();
    // SAFETY: the live output allocation covers the expected result.
    unsafe {
        runtime.dtoh(&mut actual, cuptr(output.as_ptr())).unwrap();
    }
    assert_eq!(actual.as_slice(), expected[0]);
    runtime
        .replay_graph_in(nxrt_ep_api::DeviceGraphSlot::Verify)
        .unwrap();
    // SAFETY: the same output allocation is still live for graph B.
    unsafe {
        runtime.dtoh(&mut actual, cuptr(output.as_ptr())).unwrap();
    }
    assert_eq!(actual.as_slice(), expected[1]);
    runtime.reset_graph().unwrap();
    runtime
        .reset_graph_in(nxrt_ep_api::DeviceGraphSlot::Verify)
        .unwrap();
    for buffer in [a, b, output] {
        ep.deallocate(buffer).unwrap();
    }
}
