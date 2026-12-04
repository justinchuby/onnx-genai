#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::type_complexity
)]

mod common;

use std::ffi::c_void;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use common::{Tensor, decode_floats, float_input, input, run_cuda};
use cudarc::driver::result::event;
use cudarc::driver::sys::CUevent_flags;
use half::{bf16, f16};
use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut, ExecutionProvider, TensorMut, TensorView};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ep_cuda::blas::CublasLtReductionScheme;
use onnx_runtime_ep_cuda::runtime::cuptr;
use onnx_runtime_ep_cuda::{
    CudaExecutionProvider, EinsumRouteOverride, build_cuda_registry_descriptors,
    cuda_supported_dtypes_for_op, einsum_execution_stats, execute_einsum_with_route,
    reset_einsum_execution_stats,
};
use onnx_runtime_ir::{
    Attribute, DataType, DeviceId, TensorLayout, compute_contiguous_strides, static_shape,
};
use onnx_runtime_loader::Model;

fn suite_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

fn require_cuda() -> CudaExecutionProvider {
    CudaExecutionProvider::new_default().expect("CUDA runtime must be available")
}

fn quantize(values: &[f32], dtype: DataType) -> Vec<f64> {
    match dtype {
        DataType::Float32 => values.iter().map(|&value| value as f64).collect(),
        DataType::Float16 => values
            .iter()
            .map(|&value| f16::from_f32(value).to_f32() as f64)
            .collect(),
        DataType::BFloat16 => values
            .iter()
            .map(|&value| bf16::from_f32(value).to_f32() as f64)
            .collect(),
        other => panic!("unsupported test dtype {other:?}"),
    }
}

fn f64_gemm_reference(
    a: &[f64],
    b: &[f64],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    transpose_a: bool,
    transpose_b: bool,
    a_batch_stride: usize,
    b_batch_stride: usize,
) -> Vec<f64> {
    let mut output = vec![0.0; batch * m * n];
    for batch_index in 0..batch {
        let a_base = batch_index * a_batch_stride;
        let b_base = batch_index * b_batch_stride;
        for row in 0..m {
            for column in 0..n {
                let mut sum = 0.0;
                for reduction in 0..k {
                    let a_index = if transpose_a {
                        a_base + reduction * m + row
                    } else {
                        a_base + row * k + reduction
                    };
                    let b_index = if transpose_b {
                        b_base + column * k + reduction
                    } else {
                        b_base + reduction * n + column
                    };
                    sum += a[a_index] * b[b_index];
                }
                output[batch_index * m * n + row * n + column] = sum;
            }
        }
    }
    output
}

fn tolerance(dtype: DataType) -> (f64, f64) {
    match dtype {
        DataType::Float32 => (3e-5, 3e-5),
        DataType::Float16 => (2e-2, 3e-3),
        DataType::BFloat16 => (8e-2, 1e-2),
        _ => unreachable!(),
    }
}

fn assert_close(got: &[f32], expected: &[f64], dtype: DataType, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: output length");
    let (atol, rtol) = tolerance(dtype);
    for (index, (&got, &expected)) in got.iter().zip(expected).enumerate() {
        let error = (got as f64 - expected).abs();
        let allowed = atol + rtol * expected.abs();
        assert!(
            error <= allowed,
            "{label}: element {index}: got {got}, expected {expected}, \
             error {error} > {allowed} for {dtype:?}"
        );
    }
}

fn make_typed_einsum_kernel(
    ep: &CudaExecutionProvider,
    equation: &str,
    opset: u64,
    dtype: DataType,
    input_shapes: &[Vec<usize>],
    output_shape: &[usize],
) -> Box<dyn onnx_runtime_ep_api::Kernel> {
    let inputs = input_shapes
        .iter()
        .map(|shape| Tensor {
            dtype,
            shape: shape.clone(),
            bytes: vec![0; dtype.storage_bytes(shape.iter().product())],
            absent: false,
        })
        .collect::<Vec<_>>();
    let (graph, node) = common::build_graph(
        "Einsum",
        "",
        opset,
        &inputs,
        &[(dtype, output_shape.to_vec())],
        &[("equation", Attribute::String(equation.as_bytes().to_vec()))],
    );
    let model = Model::new(&graph);
    ep.get_kernel(model.graph.node(node), input_shapes, opset)
        .unwrap()
}

#[derive(Clone, Copy)]
enum FirstInputIdentity {
    BaseWithOffset,
    ShiftedBase,
}

struct SemanticIdentityFixture<'a> {
    caller: common::EinsumCallerLane<'a>,
    kernel: Box<dyn onnx_runtime_ep_api::Kernel>,
    inputs: Vec<Tensor>,
    buffers: Vec<onnx_runtime_ep_api::DeviceBuffer>,
    prefixed_first: onnx_runtime_ep_api::DeviceBuffer,
    output: onnx_runtime_ep_api::DeviceBuffer,
    input_strides: Vec<Vec<i64>>,
    output_shape: Vec<usize>,
    output_strides: Vec<i64>,
    route: EinsumRouteOverride,
    device: DeviceId,
}

impl<'a> SemanticIdentityFixture<'a> {
    fn new(ep: &'a CudaExecutionProvider, route: EinsumRouteOverride) -> Self {
        let (equation, input_shapes, output_shape) = match route {
            EinsumRouteOverride::GenericNative => ("ij->i", vec![vec![2usize, 3]], vec![2usize]),
            EinsumRouteOverride::Optimized => (
                "i,ij,j->",
                vec![vec![2usize], vec![2usize, 2], vec![2usize]],
                Vec::new(),
            ),
            other => panic!("semantic identity fixture does not support {other:?}"),
        };
        let (kernel, inputs, buffers, output) =
            make_direct_kernel(ep, equation, &input_shapes, &output_shape);
        let prefix_bytes = std::mem::size_of::<f32>();
        let mut payload = vec![0u8; prefix_bytes];
        payload.extend_from_slice(&inputs[0].bytes);
        let prefixed_first = ep.allocate(payload.len(), 256).unwrap();
        unsafe {
            ep.runtime()
                .htod(&payload, cuptr(prefixed_first.as_ptr()))
                .unwrap();
        }
        let input_strides = inputs
            .iter()
            .map(|input| {
                compute_contiguous_strides(&input.shape)
                    .expect("fixture shape has representable contiguous strides")
            })
            .collect();
        let output_strides = compute_contiguous_strides(&output_shape)
            .expect("fixture shape has representable contiguous strides");
        Self {
            caller: common::EinsumCallerLane::new(ep),
            kernel,
            inputs,
            buffers,
            prefixed_first,
            output,
            input_strides,
            output_shape,
            output_strides,
            route,
            device: ep.device_id(),
        }
    }

    fn execute(
        &mut self,
        first_identity: FirstInputIdentity,
        first_device: DeviceId,
        output_device: DeviceId,
        alias_output: bool,
    ) -> onnx_runtime_ep_api::Result<()> {
        let prefix_bytes = std::mem::size_of::<f32>();
        let base = self.prefixed_first.as_ptr() as *const u8;
        let (first_pointer, first_offset) = match first_identity {
            FirstInputIdentity::BaseWithOffset => (base, prefix_bytes),
            FirstInputIdentity::ShiftedBase => (base.wrapping_add(prefix_bytes), 0),
        };
        let mut views = Vec::with_capacity(self.inputs.len());
        for (index, ((input, buffer), strides)) in self
            .inputs
            .iter()
            .zip(&self.buffers)
            .zip(&self.input_strides)
            .enumerate()
        {
            if index == 0 {
                views.push(
                    TensorView::new(
                        DevicePtr(first_pointer.cast()),
                        input.dtype,
                        &input.shape,
                        strides,
                        first_device,
                    )
                    .with_byte_offset(first_offset),
                );
            } else {
                views.push(TensorView::new(
                    DevicePtr(buffer.as_ptr()),
                    input.dtype,
                    &input.shape,
                    strides,
                    self.device,
                ));
            }
        }
        let output_pointer = if alias_output {
            first_pointer.wrapping_add(first_offset).cast_mut().cast()
        } else {
            self.output.as_mut_ptr()
        };
        self.caller.execute(
            self.kernel.as_ref(),
            &views,
            &mut [TensorMut::new(
                DevicePtrMut(output_pointer),
                DataType::Float32,
                &self.output_shape,
                &self.output_strides,
                output_device,
            )],
            self.route,
            None,
        )
    }

    fn resources(&self) -> Vec<usize> {
        self.kernel
            .device_graph_resources()
            .into_iter()
            .map(|resource| resource.identity())
            .collect()
    }

    fn deallocate(self, ep: &CudaExecutionProvider) {
        drop(self.caller);
        for buffer in self.buffers {
            ep.deallocate(buffer).unwrap();
        }
        ep.deallocate(self.prefixed_first).unwrap();
        ep.deallocate(self.output).unwrap();
    }
}

fn values(count: usize, salt: usize) -> Vec<f32> {
    (0..count)
        .map(|index| {
            let integer = (index.wrapping_mul(37 + salt) + 11 * salt + 3) % 97;
            (integer as f32 - 48.0) / 17.0
        })
        .collect()
}

fn run_gemm_case(
    ep: &CudaExecutionProvider,
    equation: &str,
    dtype: DataType,
    a_shape: &[usize],
    b_shape: &[usize],
    output_shape: &[usize],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    transpose_a: bool,
    transpose_b: bool,
    a_batch_stride: usize,
    b_batch_stride: usize,
) {
    let a_values = values(a_shape.iter().product(), 1);
    let b_values = values(b_shape.iter().product(), 5);
    let outputs = run_cuda(
        ep,
        "Einsum",
        "",
        12,
        &[
            float_input(dtype, a_shape, &a_values),
            float_input(dtype, b_shape, &b_values),
        ],
        &[(dtype, output_shape.to_vec())],
        &[("equation", Attribute::String(equation.as_bytes().to_vec()))],
    );
    let got = decode_floats(&outputs[0], dtype);
    let expected = f64_gemm_reference(
        &quantize(&a_values, dtype),
        &quantize(&b_values, dtype),
        batch,
        m,
        k,
        n,
        transpose_a,
        transpose_b,
        a_batch_stride,
        b_batch_stride,
    );
    assert_close(&got, &expected, dtype, equation);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn registry_reachability_and_claim_declines_are_intentional() {
    let _lock = suite_lock();
    let ep = require_cuda();
    assert!(
        onnx_runtime_ep_cuda::CUDA_COVERED_OPS.contains(&"Einsum"),
        "coverage census must expose Einsum"
    );
    let descriptors = build_cuda_registry_descriptors(ep.registry());
    let entries = descriptors
        .iter()
        .filter(|descriptor| descriptor.domain.is_empty() && descriptor.op_type == "Einsum")
        .collect::<Vec<_>>();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].since_version, 12);
    assert_eq!(
        cuda_supported_dtypes_for_op("Einsum", ""),
        &[
            DataType::Float16,
            DataType::Float32,
            DataType::Float64,
            DataType::BFloat16,
            DataType::Uint8,
            DataType::Uint16,
            DataType::Uint32,
            DataType::Uint64,
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
        ]
    );

    let valid_inputs = [
        float_input(DataType::Float32, &[2, 3], &[0.0; 6]),
        float_input(DataType::Float32, &[3, 4], &[0.0; 12]),
    ];
    let (graph, node) = common::build_graph(
        "Einsum",
        "",
        12,
        &valid_inputs,
        &[(DataType::Float32, vec![2, 4])],
        &[("equation", Attribute::String(b"ik,kj->ij".to_vec()))],
    );
    let model = Model::new(&graph);
    let shapes = [static_shape([2, 3]), static_shape([3, 4])];
    let dtypes = [DataType::Float32, DataType::Float32];
    let supported = ep.supports_op(model.graph.node(node), 12, &shapes, &dtypes, &[]);
    assert!(supported.is_supported(), "{:?}", supported.reason());
    assert!(
        !ep.supports_op(model.graph.node(node), 11, &shapes, &dtypes, &[])
            .is_supported(),
        "Einsum is introduced in opset 12"
    );
    let cpu = CpuExecutionProvider::new().unwrap();
    assert!(
        cpu.supports_op(model.graph.node(node), 12, &shapes, &dtypes, &[])
            .is_supported(),
        "CPU and CUDA must both consume the shared canonical Einsum plan after CPU support landed"
    );

    reset_einsum_execution_stats();
    for (equation, shapes) in [
        (
            "ik,kj->ji",
            vec![static_shape([2, 3]), static_shape([3, 4])],
        ),
        (
            "...mk,...kn->...mn",
            vec![static_shape([2, 1, 3, 4]), static_shape([2, 5, 4, 6])],
        ),
        ("ij->i", vec![static_shape([2, 3])]),
    ] {
        let inputs = shapes
            .iter()
            .map(|shape| {
                let concrete = onnx_runtime_ir::as_static_shape(shape).unwrap();
                float_input(
                    DataType::Float32,
                    &concrete,
                    &vec![0.0; concrete.iter().product()],
                )
            })
            .collect::<Vec<_>>();
        let (graph, node) = common::build_graph(
            "Einsum",
            "",
            12,
            &inputs,
            &[(DataType::Float32, vec![1])],
            &[("equation", Attribute::String(equation.as_bytes().to_vec()))],
        );
        let model = Model::new(&graph);
        let dtypes = vec![DataType::Float32; shapes.len()];
        let claim = ep.supports_op(model.graph.node(node), 12, &shapes, &dtypes, &[]);
        assert!(claim.is_supported(), "{equation}: {:?}", claim.reason());
    }
    let fallback_stats = einsum_execution_stats();
    assert_eq!(fallback_stats.claim_fallbacks, 0);
    assert_eq!(fallback_stats.last_fallback_reason, None);

    let strided = [
        TensorLayout::strided(vec![1, 2]),
        TensorLayout::contiguous(),
    ];
    let claim = ep.supports_op(model.graph.node(node), 12, &shapes, &dtypes, &strided);
    assert!(claim.is_supported(), "{:?}", claim.reason());
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn descriptor_transpose_contractions_match_f64_reference() {
    let _lock = suite_lock();
    let ep = require_cuda();
    for (equation, a_shape, b_shape, transpose_a, transpose_b) in [
        ("ik,kj->ij", &[3, 5][..], &[5, 4][..], false, false),
        ("ki,kj->ij", &[5, 3][..], &[5, 4][..], true, false),
        ("ik,jk->ij", &[3, 5][..], &[4, 5][..], false, true),
        ("ki,jk->ij", &[5, 3][..], &[4, 5][..], true, true),
    ] {
        reset_einsum_execution_stats();
        run_gemm_case(
            &ep,
            equation,
            DataType::Float32,
            a_shape,
            b_shape,
            &[3, 4],
            1,
            3,
            5,
            4,
            transpose_a,
            transpose_b,
            0,
            0,
        );
        let stats = einsum_execution_stats();
        assert_eq!(stats.gemm_launches, 1, "{equation}");
        if transpose_a || transpose_b {
            assert_eq!(stats.descriptor_transpose_gemm_launches, 1, "{equation}");
            assert_eq!(stats.canonical_gemm_launches, 0, "{equation}");
        } else {
            assert_eq!(stats.descriptor_transpose_gemm_launches, 0, "{equation}");
            assert_eq!(stats.canonical_gemm_launches, 1, "{equation}");
        }
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn dtypes_bmm_stride_zero_and_flattened_groups_match_f64_reference() {
    let _lock = suite_lock();
    let ep = require_cuda();
    for dtype in [DataType::Float32, DataType::Float16] {
        run_gemm_case(
            &ep,
            "bij,bjk->bik",
            dtype,
            &[3, 2, 5],
            &[3, 5, 4],
            &[3, 2, 4],
            3,
            2,
            5,
            4,
            false,
            false,
            10,
            20,
        );
        run_gemm_case(
            &ep,
            "mk,...kn->...mn",
            dtype,
            &[2, 5],
            &[3, 5, 4],
            &[3, 2, 4],
            3,
            2,
            5,
            4,
            false,
            false,
            0,
            20,
        );
        run_gemm_case(
            &ep,
            "abxy,xycd->abcd",
            dtype,
            &[2, 3, 2, 2],
            &[2, 2, 2, 3],
            &[2, 3, 2, 3],
            1,
            6,
            4,
            6,
            false,
            false,
            0,
            0,
        );
    }

    let bf16_inputs = [
        float_input(DataType::BFloat16, &[2, 3], &[0.0; 6]),
        float_input(DataType::BFloat16, &[3, 4], &[0.0; 12]),
    ];
    let (graph, node) = common::build_graph(
        "Einsum",
        "",
        12,
        &bf16_inputs,
        &[(DataType::BFloat16, vec![2, 4])],
        &[("equation", Attribute::String(b"ik,kj->ij".to_vec()))],
    );
    let model = Model::new(&graph);
    let claim = ep.supports_op(
        model.graph.node(node),
        12,
        &[static_shape([2, 3]), static_shape([3, 4])],
        &[DataType::BFloat16, DataType::BFloat16],
        &[],
    );
    assert!(
        claim.is_supported(),
        "native CUDA placement must admit executable BFloat16 at Einsum-12: {:?}",
        claim.reason()
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn ort_plugin_claim_keeps_official_einsum_dtype_boundary() {
    let ep = CudaExecutionProvider::new_for_ort_plugin().expect("construct ORT-plugin CUDA EP");
    let inputs = [
        float_input(DataType::BFloat16, &[2, 3], &[0.0; 6]),
        float_input(DataType::BFloat16, &[3, 4], &[0.0; 12]),
    ];
    let (graph, node) = common::build_graph(
        "Einsum",
        "",
        27,
        &inputs,
        &[(DataType::BFloat16, vec![2, 4])],
        &[("equation", Attribute::String(b"ik,kj->ij".to_vec()))],
    );
    let model = Model::new(&graph);
    let claim = ep.supports_op(
        model.graph.node(node),
        27,
        &[static_shape([2, 3]), static_shape([3, 4])],
        &[DataType::BFloat16, DataType::BFloat16],
        &[],
    );
    let reason = claim
        .reason()
        .expect("ORT plugin must retain the official Einsum-12 dtype boundary");
    assert!(reason.contains("not admitted by Einsum-12"), "{reason}");
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn dot_and_zero_dimensions_have_exact_metadata_and_values() {
    let _lock = suite_lock();
    let ep = require_cuda();
    run_gemm_case(
        &ep,
        "i,i->",
        DataType::Float32,
        &[7],
        &[7],
        &[],
        1,
        1,
        7,
        1,
        false,
        false,
        0,
        0,
    );
    run_gemm_case(
        &ep,
        "i,ij->j",
        DataType::Float32,
        &[7],
        &[7, 5],
        &[5],
        1,
        1,
        7,
        5,
        false,
        false,
        0,
        0,
    );
    run_gemm_case(
        &ep,
        "ij,j->i",
        DataType::Float32,
        &[5, 7],
        &[7],
        &[5],
        1,
        5,
        7,
        1,
        false,
        false,
        0,
        0,
    );

    reset_einsum_execution_stats();
    let zero_k = run_cuda(
        &ep,
        "Einsum",
        "",
        12,
        &[
            float_input(DataType::Float32, &[2, 0], &[]),
            float_input(DataType::Float32, &[0, 3], &[]),
        ],
        &[(DataType::Float32, vec![2, 3])],
        &[("equation", Attribute::String(b"ik,kj->ij".to_vec()))],
    );
    assert_eq!(decode_floats(&zero_k[0], DataType::Float32), vec![0.0; 6]);
    assert_eq!(einsum_execution_stats().zero_fill_launches, 1);

    reset_einsum_execution_stats();
    let zero_output = run_cuda(
        &ep,
        "Einsum",
        "",
        12,
        &[
            float_input(DataType::Float32, &[0, 4], &[]),
            float_input(DataType::Float32, &[4, 3], &[1.0; 12]),
        ],
        &[(DataType::Float32, vec![0, 3])],
        &[("equation", Attribute::String(b"ik,kj->ij".to_vec()))],
    );
    assert!(zero_output[0].is_empty());
    assert_eq!(einsum_execution_stats().gemm_launches, 0);
    assert_eq!(einsum_execution_stats().zero_fill_launches, 0);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn generic_reduction_multilinear_and_integer_routes_execute_natively() {
    let _lock = suite_lock();
    let ep = require_cuda();

    reset_einsum_execution_stats();
    let reduced = run_cuda(
        &ep,
        "Einsum",
        "",
        12,
        &[float_input(
            DataType::Float32,
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )],
        &[(DataType::Float32, vec![2])],
        &[("equation", Attribute::String(b"ij->i".to_vec()))],
    );
    assert_eq!(
        decode_floats(&reduced[0], DataType::Float32),
        vec![6.0, 15.0]
    );
    assert_eq!(
        einsum_execution_stats().last_route,
        Some(onnx_runtime_ep_cuda::CudaEinsumRoute::GenericNative)
    );

    reset_einsum_execution_stats();
    let multilinear = run_cuda(
        &ep,
        "Einsum",
        "",
        12,
        &[
            float_input(DataType::Float32, &[2], &[2.0, 3.0]),
            float_input(DataType::Float32, &[2, 2], &[1.0, 2.0, 3.0, 4.0]),
            float_input(DataType::Float32, &[2], &[5.0, 7.0]),
        ],
        &[(DataType::Float32, vec![])],
        &[("equation", Attribute::String(b"i,ij,j->".to_vec()))],
    );
    assert_eq!(
        decode_floats(&multilinear[0], DataType::Float32),
        vec![167.0]
    );
    assert_eq!(
        einsum_execution_stats().last_route,
        Some(onnx_runtime_ep_cuda::CudaEinsumRoute::OptimizedDp)
    );
    assert!(einsum_execution_stats().optimized_step_launches >= 2);
    assert!(
        einsum_execution_stats().optimized_cublas_launches > 0,
        "the f32 multilinear tree must contain a real cuBLASLt contraction step"
    );

    reset_einsum_execution_stats();
    let integer = run_cuda(
        &ep,
        "Einsum",
        "",
        12,
        &[
            input(DataType::Int8, &[4], &[127i8, -128, -1, 2]),
            input(DataType::Int8, &[4], &[2i8, 2, -1, 100]),
        ],
        &[(DataType::Int8, vec![4])],
        &[("equation", Attribute::String(b"i,i->i".to_vec()))],
    );
    assert_eq!(
        integer[0],
        common::raw(&[-2i8, 0, 1, -56]),
        "integer arithmetic is modular at the declared width"
    );
    assert_eq!(
        einsum_execution_stats().last_route,
        Some(onnx_runtime_ep_cuda::CudaEinsumRoute::OptimizedDp)
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn integer_generic_multiply_is_exact_width_without_signed_overflow() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();

    let run = |equation: &str,
               dtype: DataType,
               input_shape: &[usize],
               a_bytes: Vec<u8>,
               b_bytes: Vec<u8>,
               output_shape: &[usize]| {
        let kernel = make_typed_einsum_kernel(
            &ep,
            equation,
            12,
            dtype,
            &[input_shape.to_vec(), input_shape.to_vec()],
            output_shape,
        );
        let a = ep.allocate(a_bytes.len(), 256).unwrap();
        let b = ep.allocate(b_bytes.len(), 256).unwrap();
        let mut output = ep
            .allocate(
                dtype.storage_bytes(output_shape.iter().product()).max(1),
                256,
            )
            .unwrap();
        unsafe {
            runtime.htod(&a_bytes, cuptr(a.as_ptr())).unwrap();
            runtime.htod(&b_bytes, cuptr(b.as_ptr())).unwrap();
        }
        let input_strides = compute_contiguous_strides(input_shape)
            .expect("fixture shape has representable contiguous strides");
        let output_strides = compute_contiguous_strides(output_shape)
            .expect("fixture shape has representable contiguous strides");
        caller
            .execute(
                kernel.as_ref(),
                &[
                    TensorView::new(
                        DevicePtr(a.as_ptr()),
                        dtype,
                        input_shape,
                        &input_strides,
                        ep.device_id(),
                    ),
                    TensorView::new(
                        DevicePtr(b.as_ptr()),
                        dtype,
                        input_shape,
                        &input_strides,
                        ep.device_id(),
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(output.as_mut_ptr()),
                    dtype,
                    output_shape,
                    &output_strides,
                    ep.device_id(),
                )],
                EinsumRouteOverride::GenericNative,
                None,
            )
            .unwrap();
        runtime.synchronize().unwrap();
        let mut bytes = vec![0u8; dtype.storage_bytes(output_shape.iter().product())];
        unsafe { runtime.dtoh(&mut bytes, cuptr(output.as_ptr())).unwrap() };
        ep.deallocate(a).unwrap();
        ep.deallocate(b).unwrap();
        ep.deallocate(output).unwrap();
        bytes
    };

    let u16_reduction = run(
        "i,i->",
        DataType::Uint16,
        &[2],
        common::raw(&[u16::MAX, u16::MAX]),
        common::raw(&[u16::MAX, 1u16]),
        &[],
    );
    assert_eq!(
        u16_reduction,
        common::raw(&[0u16]),
        "0xffff*0xffff exceeds INT_MAX before narrowing, and 1+0xffff must wrap to zero"
    );

    let signed = run(
        "i,i->i",
        DataType::Int16,
        &[3],
        common::raw(&[-1i16, i16::MIN, i16::MAX]),
        common::raw(&[-1i16, -1i16, i16::MAX]),
        &[3],
    );
    assert_eq!(
        signed,
        common::raw(&[1i16, i16::MIN, 1i16]),
        "negative signed inputs use their exact two's-complement modular products"
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn misaligned_contiguous_subviews_use_a_proven_cublaslt_alignment_contract() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let a_shape = [2usize, 3];
    let b_shape = [3usize, 2];
    let output_shape = [2usize, 2];
    let kernel = make_typed_einsum_kernel(
        &ep,
        "ik,kj->ij",
        12,
        DataType::Float32,
        &[a_shape.to_vec(), b_shape.to_vec()],
        &output_shape,
    );
    let a_values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b_values = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
    let offset = std::mem::size_of::<f32>();
    let mut a_payload = vec![0u8; offset];
    a_payload.extend(common::raw(&a_values));
    let mut b_payload = vec![0u8; offset];
    b_payload.extend(common::raw(&b_values));
    let a = ep.allocate(a_payload.len(), 256).unwrap();
    let b = ep.allocate(b_payload.len(), 256).unwrap();
    let mut output = ep
        .allocate(offset + output_shape.iter().product::<usize>() * 4, 256)
        .unwrap();
    unsafe {
        runtime.htod(&a_payload, cuptr(a.as_ptr())).unwrap();
        runtime.htod(&b_payload, cuptr(b.as_ptr())).unwrap();
    }
    let a_strides = compute_contiguous_strides(&a_shape)
        .expect("fixture shape has representable contiguous strides");
    let b_strides = compute_contiguous_strides(&b_shape)
        .expect("fixture shape has representable contiguous strides");
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let views = [
        TensorView::new(
            DevicePtr(a.as_ptr()),
            DataType::Float32,
            &a_shape,
            &a_strides,
            ep.device_id(),
        )
        .with_byte_offset(offset),
        TensorView::new(
            DevicePtr(b.as_ptr()),
            DataType::Float32,
            &b_shape,
            &b_strides,
            ep.device_id(),
        )
        .with_byte_offset(offset),
    ];
    let execute = |output: &mut onnx_runtime_ep_api::DeviceBuffer| {
        caller
            .execute(
                kernel.as_ref(),
                &views,
                &mut [TensorMut::new(
                    DevicePtrMut(output.as_mut_ptr()),
                    DataType::Float32,
                    &output_shape,
                    &output_strides,
                    ep.device_id(),
                )
                .with_byte_offset(offset)],
                EinsumRouteOverride::CudaCublas,
                None,
            )
            .unwrap();
    };

    reset_einsum_execution_stats();
    execute(&mut output);
    assert!(kernel.capture_support().is_supported());
    runtime
        .begin_graph_capture_with_resources(&[kernel.as_ref()], caller.resources())
        .unwrap();
    execute(&mut output);
    runtime.end_graph_capture().unwrap();
    runtime.replay_graph().unwrap();
    runtime.synchronize().unwrap();

    let stats = einsum_execution_stats();
    assert_eq!(
        stats.last_route,
        Some(onnx_runtime_ep_cuda::CudaEinsumRoute::CudaCublas)
    );
    let contract = stats
        .cublas_algorithm_contract
        .expect("forced cuBLASLt route must report its algorithm contract");
    assert!(
        contract.a_min_alignment_bytes <= offset as u32
            && contract.b_min_alignment_bytes <= offset as u32
            && contract.c_min_alignment_bytes <= offset as u32,
        "selected contract {contract:?} exceeds the actual 4-byte subview alignment"
    );
    eprintln!("CUDA_EINSUM_MISALIGNED_CONTRACT {contract:?}");

    let mut bytes = vec![0u8; offset + output_shape.iter().product::<usize>() * 4];
    unsafe { runtime.dtoh(&mut bytes, cuptr(output.as_ptr())).unwrap() };
    assert_eq!(
        decode_floats(&bytes[offset..], DataType::Float32),
        [58.0, 64.0, 139.0, 154.0]
    );
    assert!(runtime.reset_graph().unwrap());
    ep.deallocate(a).unwrap();
    ep.deallocate(b).unwrap();
    ep.deallocate(output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn forced_f16_cublaslt_narrows_once_and_rejects_unregistered_workspace_capture() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let k = 4096usize;
    let a_shape = [1usize, k];
    let b_shape = [k, 1usize];
    let output_shape = [1usize, 1];
    let kernel = make_typed_einsum_kernel(
        &ep,
        "ik,kj->ij",
        12,
        DataType::Float16,
        &[a_shape.to_vec(), b_shape.to_vec()],
        &output_shape,
    );
    let mut a_values = vec![f16::from_f32(0.0); k];
    a_values[0] = f16::from_f32(2048.0);
    a_values[1] = f16::from_f32(1.0);
    a_values[k / 2] = f16::from_f32(-2048.0);
    a_values[k / 2 + 1] = f16::from_f32(1.0);
    let b_values = vec![f16::from_f32(1.0); k];
    let a_bytes = common::raw(&a_values);
    let b_bytes = common::raw(&b_values);
    let a = ep.allocate(a_bytes.len(), 256).unwrap();
    let b = ep.allocate(b_bytes.len(), 256).unwrap();
    let mut generic_output = ep.allocate(2, 256).unwrap();
    let mut cublas_output = ep.allocate(2, 256).unwrap();
    unsafe {
        runtime.htod(&a_bytes, cuptr(a.as_ptr())).unwrap();
        runtime.htod(&b_bytes, cuptr(b.as_ptr())).unwrap();
    }
    let a_strides = compute_contiguous_strides(&a_shape)
        .expect("fixture shape has representable contiguous strides");
    let b_strides = compute_contiguous_strides(&b_shape)
        .expect("fixture shape has representable contiguous strides");
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let views = [
        TensorView::new(
            DevicePtr(a.as_ptr()),
            DataType::Float16,
            &a_shape,
            &a_strides,
            ep.device_id(),
        ),
        TensorView::new(
            DevicePtr(b.as_ptr()),
            DataType::Float16,
            &b_shape,
            &b_strides,
            ep.device_id(),
        ),
    ];
    let execute = |route: EinsumRouteOverride, output: &mut onnx_runtime_ep_api::DeviceBuffer| {
        caller.execute(
            kernel.as_ref(),
            &views,
            &mut [TensorMut::new(
                DevicePtrMut(output.as_mut_ptr()),
                DataType::Float16,
                &output_shape,
                &output_strides,
                ep.device_id(),
            )],
            route,
            None,
        )
    };

    execute(EinsumRouteOverride::GenericNative, &mut generic_output).unwrap();
    let output_view = || {
        TensorMut::new(
            DevicePtrMut(cublas_output.as_ptr() as *mut c_void),
            DataType::Float16,
            &output_shape,
            &output_strides,
            ep.device_id(),
        )
    };
    let planning_counts = runtime.allocation_counts();
    let requirement = onnx_runtime_ep_cuda::einsum_workspace_requirement_for_route(
        kernel.as_ref(),
        &views,
        &[output_view()],
        EinsumRouteOverride::CudaCublas,
        None,
    )
    .unwrap()
    .require_ready()
    .unwrap();
    assert_eq!(
        runtime.allocation_counts(),
        planning_counts,
        "actual-address direct preparation must allocate no private device scratch"
    );
    assert!(
        kernel.device_graph_resources().len() <= 1,
        "only the previous generic snapshot may still own immutable metadata"
    );
    if requirement.capacity.minimum() != 0 {
        let missing = execute_einsum_with_route(
            kernel.as_ref(),
            &views,
            &mut [output_view()],
            EinsumRouteOverride::CudaCublas,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            missing.contains("workspace needs") && missing.contains("prepare and pass"),
            "{missing}"
        );
        assert!(!kernel.capture_support().is_supported());
    }
    reset_einsum_execution_stats();
    execute(EinsumRouteOverride::CudaCublas, &mut cublas_output).unwrap();
    runtime.synchronize().unwrap();

    let mut generic_bytes = vec![0u8; 2];
    let mut cublas_bytes = vec![0u8; 2];
    unsafe {
        runtime
            .dtoh(&mut generic_bytes, cuptr(generic_output.as_ptr()))
            .unwrap();
        runtime
            .dtoh(&mut cublas_bytes, cuptr(cublas_output.as_ptr()))
            .unwrap();
    }
    let narrow_once = f16::from_f32(2.0).to_bits();
    let output_type_partials =
        f16::from_f32(f16::from_f32(2049.0).to_f32() + f16::from_f32(-2047.0).to_f32()).to_bits();
    assert_ne!(
        narrow_once, output_type_partials,
        "the fixture must distinguish F32 narrow-once from F16 partial storage"
    );
    assert_eq!(
        u16::from_ne_bytes(generic_bytes.try_into().unwrap()),
        narrow_once
    );
    assert_eq!(
        u16::from_ne_bytes(cublas_bytes.try_into().unwrap()),
        narrow_once
    );

    let contract = einsum_execution_stats()
        .cublas_algorithm_contract
        .expect("forced F16 cuBLASLt route must report its algorithm contract");
    assert!(
        contract.reduction_scheme.preserves_f32_intermediates(),
        "unsafe F16 reduction contract selected: {contract:?}"
    );
    if contract.split_k > 1 {
        assert_eq!(
            contract.reduction_scheme,
            CublasLtReductionScheme::ComputeType,
            "split-K F16 must store partials in compute type"
        );
    }
    eprintln!(
        "CUDA_EINSUM_F16_CONTRACT {contract:?} narrow_once=0x{narrow_once:04x} \
         output_type_partials=0x{output_type_partials:04x}"
    );

    #[cfg(feature = "gpu-tests")]
    if einsum_execution_stats().workspace_bytes != 0 {
        assert_eq!(
            caller.resources().len(),
            1,
            "the caller must expose its real cuBLASLt workspace owner"
        );
        runtime.test_begin_unregistered_graph_capture().unwrap();
        let error = execute(EinsumRouteOverride::CudaCublas, &mut cublas_output)
            .expect_err("unregistered capture must reject borrowed scratch without its real owner");
        assert!(
            error.to_string().contains("real workspace owner"),
            "{error}"
        );
        runtime.test_end_unregistered_graph_capture().unwrap();
        execute(EinsumRouteOverride::CudaCublas, &mut cublas_output).unwrap();
        runtime
            .stream()
            .begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .unwrap();
        let error = execute(EinsumRouteOverride::CudaCublas, &mut cublas_output)
            .unwrap_err()
            .to_string();
        assert!(error.contains("real workspace owner"), "{error}");
        runtime.test_end_unregistered_graph_capture().unwrap();
        assert!(!kernel.capture_support().is_supported());
        execute(EinsumRouteOverride::CudaCublas, &mut cublas_output).unwrap();

        runtime
            .begin_graph_capture_with_resources(&[kernel.as_ref()], caller.resources())
            .unwrap();
        execute(EinsumRouteOverride::CudaCublas, &mut cublas_output).unwrap();
        runtime.end_graph_capture().unwrap();
        ep.wait_for_deferred_releases().unwrap();
        let counts_before_drop = runtime.allocation_counts();
        drop(caller);
        drop(kernel);
        assert_eq!(
            runtime.allocation_counts(),
            counts_before_drop,
            "the installed graph must retain the direct cuBLASLt workspace after kernel drop"
        );
        runtime.replay_graph().unwrap();
        runtime.synchronize().unwrap();
        let mut replay_bytes = vec![0u8; 2];
        unsafe {
            runtime
                .dtoh(&mut replay_bytes, cuptr(cublas_output.as_ptr()))
                .unwrap();
        }
        assert_eq!(
            u16::from_ne_bytes(replay_bytes.try_into().unwrap()),
            narrow_once
        );
        assert!(runtime.reset_graph().unwrap());
        eprintln!(
            "CUDA_EINSUM_DIRECT_WORKSPACE_CAPTURE workspace_bytes={} \
             unregistered=rejected registered_replay_after_drop=ok",
            einsum_execution_stats().workspace_bytes
        );
    }

    ep.deallocate(a).unwrap();
    ep.deallocate(b).unwrap();
    ep.deallocate(generic_output).unwrap();
    ep.deallocate(cublas_output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn auto_fallback_snapshot_is_reused_for_capture_and_replay() {
    #[cfg(feature = "gpu-tests")]
    auto_fallback_snapshot_is_reused_for_capture_and_replay_gpu();
}

#[cfg(feature = "gpu-tests")]
fn auto_fallback_snapshot_is_reused_for_capture_and_replay_gpu() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let input_shapes = [vec![16usize, 64], vec![64usize, 8]];
    let output_shape = [16usize, 8];
    let (kernel, inputs, buffers, mut output) =
        make_direct_kernel(&ep, "ik,kj->ij", &input_shapes, &output_shape);
    let input_strides = inputs
        .iter()
        .map(|input| {
            compute_contiguous_strides(&input.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let views = inputs
        .iter()
        .zip(&buffers)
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
    let execute = |output: &mut onnx_runtime_ep_api::DeviceBuffer| {
        caller.execute_auto(
            kernel.as_ref(),
            &views,
            &mut [TensorMut::new(
                DevicePtrMut(output.as_mut_ptr()),
                DataType::Float32,
                &output_shape,
                &output_strides,
                ep.device_id(),
            )],
        )
    };

    reset_einsum_execution_stats();
    runtime.fail_warm_transaction_at_for_test(1);
    execute(&mut output).unwrap();
    let warm = einsum_execution_stats();
    let fallback_route = warm
        .last_route
        .expect("Auto fallback warm must publish a route");
    assert_ne!(
        fallback_route,
        onnx_runtime_ep_cuda::CudaEinsumRoute::CudaCublas,
        "faulted direct planning must publish the semantic fallback route"
    );
    assert_eq!(warm.plan_builds, 1);
    assert!(kernel.capture_support().is_supported());

    runtime
        .begin_graph_capture_with_resources(&[kernel.as_ref()], caller.resources())
        .unwrap();
    execute(&mut output).unwrap();
    runtime.end_graph_capture().unwrap();
    runtime.replay_graph().unwrap();
    runtime.synchronize().unwrap();
    let captured = einsum_execution_stats();
    assert_eq!(captured.last_route, Some(fallback_route));
    assert_eq!(
        captured.plan_builds, 1,
        "capture must consume the warmed Auto fallback snapshot"
    );
    assert!(captured.plan_cache_hits >= 1);
    eprintln!(
        "CUDA_EINSUM_AUTO_FALLBACK_CAPTURE route={fallback_route:?} \
         builds={} cache_hits={}",
        captured.plan_builds, captured.plan_cache_hits
    );

    let mut bytes = vec![0u8; output_shape.iter().product::<usize>() * 4];
    unsafe { runtime.dtoh(&mut bytes, cuptr(output.as_ptr())).unwrap() };
    let expected = f64_gemm_reference(
        &quantize(
            &decode_floats(&inputs[0].bytes, DataType::Float32),
            DataType::Float32,
        ),
        &quantize(
            &decode_floats(&inputs[1].bytes, DataType::Float32),
            DataType::Float32,
        ),
        1,
        16,
        64,
        8,
        false,
        false,
        0,
        0,
    );
    assert_close(
        &decode_floats(&bytes, DataType::Float32),
        &expected,
        DataType::Float32,
        "captured Auto fallback replay",
    );
    assert!(runtime.reset_graph().unwrap());

    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(output).unwrap();
}

fn execute_layout_matrix(
    ep: &CudaExecutionProvider,
    kernel: &dyn onnx_runtime_ep_api::Kernel,
    a: &onnx_runtime_ep_api::DeviceBuffer,
    a_strides: &[i64],
    a_byte_offset: usize,
    b: &onnx_runtime_ep_api::DeviceBuffer,
    output: &mut onnx_runtime_ep_api::DeviceBuffer,
    output_strides: &[i64],
    caller: &common::EinsumCallerLane<'_>,
) -> onnx_runtime_ep_api::Result<()> {
    let a_shape = [2usize, 3];
    let b_shape = [3usize, 2];
    let output_shape = [2usize, 2];
    let b_strides = compute_contiguous_strides(&b_shape)
        .expect("fixture shape has representable contiguous strides");
    caller.execute_auto(
        kernel,
        &[
            TensorView::new(
                DevicePtr(a.as_ptr()),
                DataType::Float32,
                &a_shape,
                a_strides,
                ep.device_id(),
            )
            .with_byte_offset(a_byte_offset),
            TensorView::new(
                DevicePtr(b.as_ptr()),
                DataType::Float32,
                &b_shape,
                &b_strides,
                ep.device_id(),
            ),
        ],
        &mut [TensorMut::new(
            DevicePtrMut(output.as_mut_ptr()),
            DataType::Float32,
            &output_shape,
            output_strides,
            ep.device_id(),
        )],
    )
}

fn assert_auto_reselects_for_input_layout(
    ep: &CudaExecutionProvider,
    label: &str,
    physical_a: &[f32],
    a_strides: &[i64],
    a_byte_offset: usize,
    logical_a: &[f32],
) {
    let caller = common::EinsumCallerLane::new(ep);
    let runtime = ep.runtime();
    let a_shape = [2usize, 3];
    let b_shape = [3usize, 2];
    let output_shape = [2usize, 2];
    let (kernel, inputs, buffers, mut output) = make_direct_kernel(
        ep,
        "ik,kj->ij",
        &[a_shape.to_vec(), b_shape.to_vec()],
        &output_shape,
    );
    let a_contiguous_strides = compute_contiguous_strides(&a_shape)
        .expect("fixture shape has representable contiguous strides");
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");

    reset_einsum_execution_stats();
    execute_layout_matrix(
        ep,
        kernel.as_ref(),
        &buffers[0],
        &a_contiguous_strides,
        0,
        &buffers[1],
        &mut output,
        &output_strides,
        &caller,
    )
    .expect("contiguous warm must select direct cuBLASLt");
    let warm = einsum_execution_stats();
    assert_eq!(
        warm.last_route,
        Some(onnx_runtime_ep_cuda::CudaEinsumRoute::CudaCublas)
    );
    assert_eq!(warm.plan_builds, 1);
    assert_eq!(warm.gemm_launches, 1);

    let physical_bytes = common::raw(physical_a);
    let strided_a = ep.allocate(physical_bytes.len(), 256).unwrap();
    unsafe {
        runtime
            .htod(&physical_bytes, cuptr(strided_a.as_ptr()))
            .unwrap()
    };
    execute_layout_matrix(
        ep,
        kernel.as_ref(),
        &strided_a,
        a_strides,
        a_byte_offset,
        &buffers[1],
        &mut output,
        &output_strides,
        &caller,
    )
    .unwrap_or_else(|error| panic!("{label}: Auto semantic reselection failed: {error}"));
    runtime.synchronize().unwrap();
    let reselected = einsum_execution_stats();
    assert_ne!(
        reselected.last_route,
        Some(onnx_runtime_ep_cuda::CudaEinsumRoute::CudaCublas),
        "{label}: stale direct snapshot must not consume a strided view"
    );
    assert_eq!(reselected.plan_builds, 2, "{label}");
    assert_eq!(reselected.plan_rewarms, 1, "{label}");
    assert_eq!(
        reselected.gemm_launches, 1,
        "{label}: only the original contiguous warm may use the direct GEMM"
    );

    let mut bytes = vec![0u8; output_shape.iter().product::<usize>() * 4];
    unsafe { runtime.dtoh(&mut bytes, cuptr(output.as_ptr())).unwrap() };
    let b = quantize(
        &decode_floats(&inputs[1].bytes, DataType::Float32),
        DataType::Float32,
    );
    let expected = f64_gemm_reference(
        &quantize(logical_a, DataType::Float32),
        &b,
        1,
        2,
        3,
        2,
        false,
        false,
        0,
        0,
    );
    assert_close(
        &decode_floats(&bytes, DataType::Float32),
        &expected,
        DataType::Float32,
        label,
    );

    ep.deallocate(strided_a).unwrap();
    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn direct_snapshot_reselects_semantic_for_positive_and_negative_strides() {
    let _lock = suite_lock();
    let ep = require_cuda();

    assert_auto_reselects_for_input_layout(
        &ep,
        "positive-strided input after contiguous warm",
        &[1.0, 91.0, 2.0, 92.0, 3.0, 93.0, 4.0, 94.0, 5.0, 95.0, 6.0],
        &[6, 2],
        0,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    );
    assert_auto_reselects_for_input_layout(
        &ep,
        "negative-stride input after contiguous warm",
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[-3, -1],
        5 * std::mem::size_of::<f32>(),
        &[6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn direct_snapshot_reselects_semantic_for_output_layout_change() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let a_shape = [2usize, 3];
    let b_shape = [3usize, 2];
    let output_shape = [2usize, 2];
    let (kernel, inputs, buffers, mut contiguous_output) = make_direct_kernel(
        &ep,
        "ik,kj->ij",
        &[a_shape.to_vec(), b_shape.to_vec()],
        &output_shape,
    );
    let input_strides = [
        compute_contiguous_strides(&a_shape)
            .expect("fixture shape has representable contiguous strides"),
        compute_contiguous_strides(&b_shape)
            .expect("fixture shape has representable contiguous strides"),
    ];
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");

    reset_einsum_execution_stats();
    execute_layout_matrix(
        &ep,
        kernel.as_ref(),
        &buffers[0],
        &input_strides[0],
        0,
        &buffers[1],
        &mut contiguous_output,
        &output_strides,
        &caller,
    )
    .unwrap();
    assert_eq!(
        einsum_execution_stats().last_route,
        Some(onnx_runtime_ep_cuda::CudaEinsumRoute::CudaCublas)
    );

    let strided_output_strides = [3i64, 1];
    let mut strided_output = ep.allocate(5 * std::mem::size_of::<f32>(), 256).unwrap();
    unsafe {
        runtime
            .htod(
                &common::raw(&[0.0f32, 0.0, 123.0, 0.0, 0.0]),
                cuptr(strided_output.as_ptr()),
            )
            .unwrap()
    };
    execute_layout_matrix(
        &ep,
        kernel.as_ref(),
        &buffers[0],
        &input_strides[0],
        0,
        &buffers[1],
        &mut strided_output,
        &strided_output_strides,
        &caller,
    )
    .unwrap();
    runtime.synchronize().unwrap();
    let stats = einsum_execution_stats();
    assert_ne!(
        stats.last_route,
        Some(onnx_runtime_ep_cuda::CudaEinsumRoute::CudaCublas)
    );
    assert_eq!(stats.plan_builds, 2);
    assert_eq!(stats.plan_rewarms, 1);
    assert_eq!(
        stats.gemm_launches, 1,
        "the stale direct snapshot must not write the strided output as contiguous"
    );

    let mut bytes = vec![0u8; 5 * std::mem::size_of::<f32>()];
    unsafe {
        runtime
            .dtoh(&mut bytes, cuptr(strided_output.as_ptr()))
            .unwrap()
    };
    let physical = decode_floats(&bytes, DataType::Float32);
    assert_eq!(physical[2], 123.0, "output stride gap must stay untouched");
    let got = [physical[0], physical[1], physical[3], physical[4]];
    let a = quantize(
        &decode_floats(&inputs[0].bytes, DataType::Float32),
        DataType::Float32,
    );
    let b = quantize(
        &decode_floats(&inputs[1].bytes, DataType::Float32),
        DataType::Float32,
    );
    let expected = f64_gemm_reference(&a, &b, 1, 2, 3, 2, false, false, 0, 0);
    assert_close(
        &got,
        &expected,
        DataType::Float32,
        "strided output after contiguous warm",
    );

    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(contiguous_output).unwrap();
    ep.deallocate(strided_output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn direct_zero_fill_snapshot_reselects_semantic_for_output_layout_change() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let a_shape = [2usize, 0];
    let b_shape = [0usize, 2];
    let output_shape = [2usize, 2];
    let (kernel, _inputs, buffers, mut contiguous_output) = make_direct_kernel(
        &ep,
        "ik,kj->ij",
        &[a_shape.to_vec(), b_shape.to_vec()],
        &output_shape,
    );
    let a_strides = compute_contiguous_strides(&a_shape)
        .expect("fixture shape has representable contiguous strides");
    let b_strides = compute_contiguous_strides(&b_shape)
        .expect("fixture shape has representable contiguous strides");
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");

    reset_einsum_execution_stats();
    caller
        .execute_auto(
            kernel.as_ref(),
            &[
                TensorView::new(
                    DevicePtr(buffers[0].as_ptr()),
                    DataType::Float32,
                    &a_shape,
                    &a_strides,
                    ep.device_id(),
                ),
                TensorView::new(
                    DevicePtr(buffers[1].as_ptr()),
                    DataType::Float32,
                    &b_shape,
                    &b_strides,
                    ep.device_id(),
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(contiguous_output.as_mut_ptr()),
                DataType::Float32,
                &output_shape,
                &output_strides,
                ep.device_id(),
            )],
        )
        .unwrap();
    let warm = einsum_execution_stats();
    assert_eq!(
        warm.last_route,
        Some(onnx_runtime_ep_cuda::CudaEinsumRoute::CudaCublas)
    );
    assert_eq!(warm.zero_fill_launches, 1);

    let strided_output_strides = [3i64, 1];
    let mut strided_output = ep.allocate(5 * std::mem::size_of::<f32>(), 256).unwrap();
    unsafe {
        runtime
            .htod(
                &common::raw(&[9.0f32, 9.0, 123.0, 9.0, 9.0]),
                cuptr(strided_output.as_ptr()),
            )
            .unwrap()
    };
    caller
        .execute_auto(
            kernel.as_ref(),
            &[
                TensorView::new(
                    DevicePtr(buffers[0].as_ptr()),
                    DataType::Float32,
                    &a_shape,
                    &a_strides,
                    ep.device_id(),
                ),
                TensorView::new(
                    DevicePtr(buffers[1].as_ptr()),
                    DataType::Float32,
                    &b_shape,
                    &b_strides,
                    ep.device_id(),
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(strided_output.as_mut_ptr()),
                DataType::Float32,
                &output_shape,
                &strided_output_strides,
                ep.device_id(),
            )],
        )
        .unwrap();
    runtime.synchronize().unwrap();
    let stats = einsum_execution_stats();
    assert_ne!(
        stats.last_route,
        Some(onnx_runtime_ep_cuda::CudaEinsumRoute::CudaCublas)
    );
    assert_eq!(stats.plan_builds, 2);
    assert_eq!(stats.plan_rewarms, 1);
    assert_eq!(
        stats.zero_fill_launches, 1,
        "the warmed dense memset must not be reused for a strided output"
    );

    let mut bytes = vec![0u8; 5 * std::mem::size_of::<f32>()];
    unsafe {
        runtime
            .dtoh(&mut bytes, cuptr(strided_output.as_ptr()))
            .unwrap()
    };
    assert_eq!(
        decode_floats(&bytes, DataType::Float32),
        [0.0, 0.0, 123.0, 0.0, 0.0],
        "semantic zero reduction must honor output strides and preserve the gap"
    );

    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(contiguous_output).unwrap();
    ep.deallocate(strided_output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn direct_snapshot_layout_mismatch_fails_closed_during_capture() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let a_shape = [2usize, 3];
    let b_shape = [3usize, 2];
    let output_shape = [2usize, 2];
    let (kernel, _inputs, buffers, mut output) = make_direct_kernel(
        &ep,
        "ik,kj->ij",
        &[a_shape.to_vec(), b_shape.to_vec()],
        &output_shape,
    );
    let contiguous_a_strides = compute_contiguous_strides(&a_shape)
        .expect("fixture shape has representable contiguous strides");
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let strided_bytes = common::raw(&[
        1.0f32, 91.0, 2.0, 92.0, 3.0, 93.0, 4.0, 94.0, 5.0, 95.0, 6.0,
    ]);
    let strided_a = ep.allocate(strided_bytes.len(), 256).unwrap();
    unsafe {
        runtime
            .htod(&strided_bytes, cuptr(strided_a.as_ptr()))
            .unwrap()
    };
    let strided_a_strides = [6i64, 2];

    reset_einsum_execution_stats();
    execute_layout_matrix(
        &ep,
        kernel.as_ref(),
        &buffers[0],
        &contiguous_a_strides,
        0,
        &buffers[1],
        &mut output,
        &output_strides,
        &caller,
    )
    .unwrap();
    runtime
        .begin_graph_capture_with_resources(&[kernel.as_ref()], caller.resources())
        .unwrap();
    execute_layout_matrix(
        &ep,
        kernel.as_ref(),
        &buffers[0],
        &contiguous_a_strides,
        0,
        &buffers[1],
        &mut output,
        &output_strides,
        &caller,
    )
    .unwrap();
    let launches_before_mismatch = einsum_execution_stats().gemm_launches;
    let error = execute_layout_matrix(
        &ep,
        kernel.as_ref(),
        &strided_a,
        &strided_a_strides,
        0,
        &buffers[1],
        &mut output,
        &output_strides,
        &caller,
    )
    .expect_err("capture must reject a layout that was not warmed");
    let message = error.to_string();
    assert!(message.contains("cannot reuse the warmed arithmetic snapshot"));
    assert!(message.contains("direct input #0"));
    assert!(message.contains("strides [6, 2]"));
    assert_eq!(
        einsum_execution_stats().gemm_launches,
        launches_before_mismatch,
        "capture mismatch must fail before launching stale cuBLASLt"
    );
    runtime.end_graph_capture().unwrap();
    assert!(runtime.reset_graph().unwrap());
    assert_eq!(
        einsum_execution_stats().plan_builds,
        1,
        "capture mismatch must not replan or mutate the warmed snapshot"
    );

    ep.deallocate(strided_a).unwrap();
    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn failed_layout_rewarm_preserves_complete_direct_snapshot() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let a_shape = [2usize, 3];
    let b_shape = [3usize, 2];
    let output_shape = [2usize, 2];
    let (kernel, _inputs, buffers, mut output) = make_direct_kernel(
        &ep,
        "ik,kj->ij",
        &[a_shape.to_vec(), b_shape.to_vec()],
        &output_shape,
    );
    let contiguous_a_strides = compute_contiguous_strides(&a_shape)
        .expect("fixture shape has representable contiguous strides");
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let strided_bytes = common::raw(&[
        1.0f32, 91.0, 2.0, 92.0, 3.0, 93.0, 4.0, 94.0, 5.0, 95.0, 6.0,
    ]);
    let strided_a = ep.allocate(strided_bytes.len(), 256).unwrap();
    unsafe {
        runtime
            .htod(&strided_bytes, cuptr(strided_a.as_ptr()))
            .unwrap()
    };
    let strided_a_strides = [6i64, 2];

    reset_einsum_execution_stats();
    execute_layout_matrix(
        &ep,
        kernel.as_ref(),
        &buffers[0],
        &contiguous_a_strides,
        0,
        &buffers[1],
        &mut output,
        &output_strides,
        &caller,
    )
    .unwrap();
    assert!(kernel.capture_support().is_supported());
    let resources_before = kernel
        .device_graph_resources()
        .into_iter()
        .map(|resource| resource.identity())
        .collect::<Vec<_>>();

    #[cfg(feature = "gpu-tests")]
    runtime.fail_warm_transaction_at_for_test(1);
    let error = execute_layout_matrix(
        &ep,
        kernel.as_ref(),
        &strided_a,
        &strided_a_strides,
        0,
        &buffers[1],
        &mut output,
        &output_strides,
        &caller,
    )
    .expect_err("injected semantic rewarm failure must be reported");
    assert!(
        error
            .to_string()
            .contains("injected staged warm-cache failure"),
        "{error}"
    );
    assert_eq!(einsum_execution_stats().plan_builds, 1);
    assert_eq!(einsum_execution_stats().plan_rewarms, 0);
    assert_eq!(
        kernel
            .device_graph_resources()
            .into_iter()
            .map(|resource| resource.identity())
            .collect::<Vec<_>>(),
        resources_before,
        "failed rewarm must retain the complete prior resource snapshot"
    );

    execute_layout_matrix(
        &ep,
        kernel.as_ref(),
        &buffers[0],
        &contiguous_a_strides,
        0,
        &buffers[1],
        &mut output,
        &output_strides,
        &caller,
    )
    .unwrap();
    runtime
        .begin_graph_capture_with_resources(&[kernel.as_ref()], caller.resources())
        .unwrap();
    execute_layout_matrix(
        &ep,
        kernel.as_ref(),
        &buffers[0],
        &contiguous_a_strides,
        0,
        &buffers[1],
        &mut output,
        &output_strides,
        &caller,
    )
    .unwrap();
    runtime.end_graph_capture().unwrap();
    runtime.replay_graph().unwrap();
    runtime.synchronize().unwrap();
    assert_eq!(
        einsum_execution_stats().last_route,
        Some(onnx_runtime_ep_cuda::CudaEinsumRoute::CudaCublas)
    );
    assert!(runtime.reset_graph().unwrap());

    ep.deallocate(strided_a).unwrap();
    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn optimizer_memory_ceiling_selects_generic_native_without_intermediates() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let shapes = [vec![2], vec![2, 2], vec![2]];
    let output_shape: [usize; 0] = [];
    let (kernel, inputs, buffers, mut output) =
        make_direct_kernel(&ep, "i,ij,j->", &shapes, &output_shape);
    let strides = inputs
        .iter()
        .map(|input| {
            compute_contiguous_strides(&input.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let views = inputs
        .iter()
        .zip(&buffers)
        .zip(&strides)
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
    reset_einsum_execution_stats();
    caller
        .execute(
            kernel.as_ref(),
            &views,
            &mut [TensorMut::new(
                DevicePtrMut(output.as_mut_ptr()),
                DataType::Float32,
                &output_shape,
                &output_strides,
                ep.device_id(),
            )],
            EinsumRouteOverride::Auto,
            Some(0),
        )
        .unwrap();
    let stats = einsum_execution_stats();
    assert_eq!(
        stats.last_route,
        Some(onnx_runtime_ep_cuda::CudaEinsumRoute::GenericNative)
    );
    assert_eq!(stats.workspace_bytes, 0);
    assert_eq!(stats.generic_native_launches, 1);
    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn generic_native_consumes_strided_and_negative_stride_views() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();

    let vector_shape = [3usize];
    let vector_output_shape = [3usize];
    let (reverse, reverse_inputs, reverse_buffers, mut reverse_output) =
        make_direct_kernel(&ep, "i->i", &[vector_shape.to_vec()], &vector_output_shape);
    let reverse_stride = [-1i64];
    let output_strides = compute_contiguous_strides(&vector_output_shape)
        .expect("fixture shape has representable contiguous strides");
    let reverse_view = TensorView::new(
        DevicePtr(reverse_buffers[0].as_ptr()),
        DataType::Float32,
        &vector_shape,
        &reverse_stride,
        ep.device_id(),
    )
    .with_byte_offset(2 * std::mem::size_of::<f32>());
    caller
        .execute(
            reverse.as_ref(),
            std::slice::from_ref(&reverse_view),
            &mut [TensorMut::new(
                DevicePtrMut(reverse_output.as_mut_ptr()),
                DataType::Float32,
                &vector_output_shape,
                &output_strides,
                ep.device_id(),
            )],
            EinsumRouteOverride::GenericNative,
            None,
        )
        .unwrap();
    runtime.synchronize().unwrap();
    let mut reverse_bytes = vec![0u8; 3 * 4];
    unsafe {
        runtime
            .dtoh(&mut reverse_bytes, cuptr(reverse_output.as_ptr()))
            .unwrap()
    };
    let source = decode_floats(&reverse_inputs[0].bytes, DataType::Float32);
    assert_eq!(
        decode_floats(&reverse_bytes, DataType::Float32),
        [source[2], source[1], source[0]]
    );

    let diagonal_shape = [2usize, 2];
    let diagonal_output_shape = [2usize];
    let diagonal_inputs = [float_input(DataType::Float32, &diagonal_shape, &[0.0; 4])];
    let (graph, node) = common::build_graph(
        "Einsum",
        "",
        12,
        &diagonal_inputs,
        &[(DataType::Float32, diagonal_output_shape.to_vec())],
        &[("equation", Attribute::String(b"ii->i".to_vec()))],
    );
    let model = Model::new(&graph);
    let diagonal = ep
        .get_kernel(model.graph.node(node), &[diagonal_shape.to_vec()], 12)
        .unwrap();
    let diagonal_values = [1.0f32, 2.0, 3.0, 99.0, 4.0];
    let diagonal_bytes = common::raw(&diagonal_values);
    let diagonal_buffer = ep.allocate(diagonal_bytes.len(), 256).unwrap();
    let mut diagonal_output = ep.allocate(2 * 4, 256).unwrap();
    unsafe {
        runtime
            .htod(&diagonal_bytes, cuptr(diagonal_buffer.as_ptr()))
            .unwrap()
    };
    let diagonal_strides = [3i64, 1];
    let diagonal_output_strides = compute_contiguous_strides(&diagonal_output_shape)
        .expect("fixture shape has representable contiguous strides");
    caller
        .execute(
            diagonal.as_ref(),
            &[TensorView::new(
                DevicePtr(diagonal_buffer.as_ptr()),
                DataType::Float32,
                &diagonal_shape,
                &diagonal_strides,
                ep.device_id(),
            )],
            &mut [TensorMut::new(
                DevicePtrMut(diagonal_output.as_mut_ptr()),
                DataType::Float32,
                &diagonal_output_shape,
                &diagonal_output_strides,
                ep.device_id(),
            )],
            EinsumRouteOverride::GenericNative,
            None,
        )
        .unwrap();
    runtime.synchronize().unwrap();
    let mut diagonal_result = vec![0u8; 8];
    unsafe {
        runtime
            .dtoh(&mut diagonal_result, cuptr(diagonal_output.as_ptr()))
            .unwrap()
    };
    assert_eq!(
        decode_floats(&diagonal_result, DataType::Float32),
        [1.0, 4.0]
    );

    for buffer in reverse_buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(reverse_output).unwrap();
    ep.deallocate(diagonal_buffer).unwrap();
    ep.deallocate(diagonal_output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn permutation_and_diagonal_use_zero_copy_views_and_materialize_correctly() {
    let _lock = suite_lock();
    let ep = require_cuda();
    reset_einsum_execution_stats();

    let input = float_input(DataType::Float32, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let (graph, node) = common::build_graph(
        "Einsum",
        "",
        12,
        std::slice::from_ref(&input),
        &[(DataType::Float32, vec![3, 2])],
        &[("equation", Attribute::String(b"ij->ji".to_vec()))],
    );
    let model = Model::new(&graph);
    let kernel = ep
        .get_kernel(model.graph.node(node), &[vec![2, 3]], 12)
        .unwrap();
    let buffer = ep.allocate(input.bytes.len(), 256).unwrap();
    unsafe {
        ep.runtime()
            .htod(&input.bytes, cuptr(buffer.as_ptr()))
            .unwrap()
    };
    let input_strides = compute_contiguous_strides(&input.shape)
        .expect("fixture shape has representable contiguous strides");
    let view = TensorView::new(
        DevicePtr(buffer.as_ptr()),
        input.dtype,
        &input.shape,
        &input_strides,
        ep.device_id(),
    );
    let views = kernel
        .view_outputs(std::slice::from_ref(&view), &[vec![3, 2]], 1)
        .expect("permutation must be a zero-copy view");
    assert_eq!(views[0].shape, vec![3, 2]);
    assert_eq!(views[0].strides, vec![1, 3]);
    assert_eq!(views[0].byte_offset, 0);
    assert!(kernel.capture_support().is_supported());
    assert_eq!(einsum_execution_stats().view_aliases, 1);
    assert_eq!(einsum_execution_stats().materialization_bytes, 0);
    ep.deallocate(buffer).unwrap();

    let transpose = run_cuda(
        &ep,
        "Einsum",
        "",
        12,
        &[input],
        &[(DataType::Float32, vec![3, 2])],
        &[("equation", Attribute::String(b"ij->ji".to_vec()))],
    );
    assert_eq!(
        decode_floats(&transpose[0], DataType::Float32),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );

    let diagonal = run_cuda(
        &ep,
        "Einsum",
        "",
        12,
        &[float_input(
            DataType::Float32,
            &[3, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        )],
        &[(DataType::Float32, vec![3])],
        &[("equation", Attribute::String(b"ii->i".to_vec()))],
    );
    assert_eq!(
        decode_floats(&diagonal[0], DataType::Float32),
        vec![1.0, 5.0, 9.0]
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn explicit_transpose_reports_production_materialization_counters() {
    let _lock = suite_lock();
    let ep = require_cuda();
    onnx_runtime_ep_cuda::reset_movement_execution_stats();
    let output = run_cuda(
        &ep,
        "Transpose",
        "",
        13,
        &[float_input(
            DataType::Float32,
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )],
        &[(DataType::Float32, vec![3, 2])],
        &[("perm", Attribute::Ints(vec![1, 0]))],
    );
    assert_eq!(
        decode_floats(&output[0], DataType::Float32),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
    let stats = onnx_runtime_ep_cuda::movement_execution_stats();
    assert_eq!(stats.transpose_launches, 1);
    assert_eq!(stats.capture_recordings, 0);
    assert_eq!(
        stats.persistent_metadata_bytes,
        4 * std::mem::size_of::<u64>() as u64
    );
    assert_eq!(
        stats.materialization_bytes,
        6 * std::mem::size_of::<f32>() as u64
    );
}

fn make_direct_kernel(
    ep: &CudaExecutionProvider,
    equation: &str,
    input_shapes: &[Vec<usize>],
    output_shape: &[usize],
) -> (
    Box<dyn onnx_runtime_ep_api::Kernel>,
    Vec<Tensor>,
    Vec<onnx_runtime_ep_api::DeviceBuffer>,
    onnx_runtime_ep_api::DeviceBuffer,
) {
    let inputs = input_shapes
        .iter()
        .enumerate()
        .map(|(index, shape)| {
            let data = values(shape.iter().product(), index + 2);
            float_input(DataType::Float32, shape, &data)
        })
        .collect::<Vec<_>>();
    let (graph, node) = common::build_graph(
        "Einsum",
        "",
        12,
        &inputs,
        &[(DataType::Float32, output_shape.to_vec())],
        &[("equation", Attribute::String(equation.as_bytes().to_vec()))],
    );
    let model = Model::new(&graph);
    let kernel = ep
        .get_kernel(model.graph.node(node), input_shapes, 12)
        .unwrap();
    let buffers = inputs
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
    let output = ep
        .allocate(
            DataType::Float32
                .storage_bytes(output_shape.iter().product())
                .max(1),
            256,
        )
        .unwrap();
    (kernel, inputs, buffers, output)
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn warm_plan_is_allocation_free_with_stable_workspace_through_capture_and_replay() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let input_shapes = [vec![32, 64], vec![4, 64, 48]];
    let output_shape = [4, 32, 48];
    let (kernel, inputs, buffers, mut output) =
        make_direct_kernel(&ep, "mk,...kn->...mn", &input_shapes, &output_shape);
    assert!(!kernel.capture_support().is_supported());
    assert!(kernel.capture_support().reason().unwrap().contains("warm"));
    let input_strides = inputs
        .iter()
        .map(|input| {
            compute_contiguous_strides(&input.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let views = inputs
        .iter()
        .zip(&buffers)
        .zip(&input_strides)
        .map(|((input, buffer), strides)| {
            TensorView::new(
                DevicePtr(buffer.as_ptr()),
                DataType::Float32,
                &input.shape,
                strides,
                ep.device_id(),
            )
        })
        .collect::<Vec<_>>();
    let execute = |output: &mut onnx_runtime_ep_api::DeviceBuffer| {
        caller
            .execute_auto(
                kernel.as_ref(),
                &views,
                &mut [TensorMut::new(
                    DevicePtrMut(output.as_mut_ptr()),
                    DataType::Float32,
                    &output_shape,
                    &output_strides,
                    ep.device_id(),
                )],
            )
            .unwrap();
    };

    reset_einsum_execution_stats();
    execute(&mut output);
    let warm = einsum_execution_stats();
    assert_eq!(warm.plan_builds, 1);
    assert_eq!(warm.gemm_launches, 1);
    assert_eq!(warm.materialization_bytes, 0);
    assert!(warm.setup_ns > 0);
    assert!(kernel.capture_support().is_supported());
    let allocations = runtime.allocation_counts();
    let workspace = (warm.workspace_ptr, warm.workspace_bytes);

    execute(&mut output);
    let repeated = einsum_execution_stats();
    assert_eq!(repeated.plan_builds, 1);
    assert_eq!(repeated.plan_cache_hits, 1);
    assert_eq!(
        (repeated.workspace_ptr, repeated.workspace_bytes),
        workspace
    );
    assert_eq!(runtime.allocation_counts(), allocations);

    let graph_before = runtime.graph_execution_counts();
    runtime
        .begin_graph_capture_with_resources(&[kernel.as_ref()], caller.resources())
        .unwrap();
    execute(&mut output);
    assert!(runtime.is_capturing().unwrap());
    assert_eq!(runtime.allocation_counts(), allocations);
    let recorded = einsum_execution_stats();
    assert_eq!(recorded.capture_recordings, 1);
    assert_eq!(
        (recorded.workspace_ptr, recorded.workspace_bytes),
        workspace
    );
    runtime.end_graph_capture().unwrap();
    for _ in 0..5 {
        runtime.replay_graph().unwrap();
    }
    runtime.synchronize().unwrap();
    let graph_after = runtime.graph_execution_counts();
    assert_eq!(graph_after.captures - graph_before.captures, 1);
    assert_eq!(graph_after.replays - graph_before.replays, 5);
    assert_eq!(runtime.allocation_counts(), allocations);
    assert!(runtime.reset_graph().unwrap());

    let mut bytes = vec![0u8; output_shape.iter().product::<usize>() * 4];
    unsafe { runtime.dtoh(&mut bytes, cuptr(output.as_ptr())).unwrap() };
    let got = decode_floats(&bytes, DataType::Float32);
    let a = quantize(
        &decode_floats(&inputs[0].bytes, DataType::Float32),
        DataType::Float32,
    );
    let b = quantize(
        &decode_floats(&inputs[1].bytes, DataType::Float32),
        DataType::Float32,
    );
    let expected = f64_gemm_reference(&a, &b, 4, 32, 64, 48, false, false, 0, 64 * 48);
    assert_close(&got, &expected, DataType::Float32, "captured replay");

    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn captured_einsum_resources_outlive_kernel_and_caller_owners() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();

    let gemm_shapes = [vec![32, 64], vec![4, 64, 48]];
    let gemm_output_shape = [4, 32, 48];
    let (gemm, gemm_inputs, gemm_buffers, mut gemm_output) =
        make_direct_kernel(&ep, "mk,...kn->...mn", &gemm_shapes, &gemm_output_shape);
    let gemm_input_strides = gemm_inputs
        .iter()
        .map(|input| {
            compute_contiguous_strides(&input.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let gemm_output_strides = compute_contiguous_strides(&gemm_output_shape)
        .expect("fixture shape has representable contiguous strides");
    let gemm_views = gemm_inputs
        .iter()
        .zip(&gemm_buffers)
        .zip(&gemm_input_strides)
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
    let execute_gemm = |kernel: &dyn onnx_runtime_ep_api::Kernel,
                        output: &mut onnx_runtime_ep_api::DeviceBuffer| {
        caller
            .execute_auto(
                kernel,
                &gemm_views,
                &mut [TensorMut::new(
                    DevicePtrMut(output.as_mut_ptr()),
                    DataType::Float32,
                    &gemm_output_shape,
                    &gemm_output_strides,
                    ep.device_id(),
                )],
            )
            .unwrap();
    };

    let view_shape = [2, 3];
    let view_output_shape = [3, 2];
    let (view, view_inputs, view_buffers, mut view_output) =
        make_direct_kernel(&ep, "ij->ji", &[view_shape.to_vec()], &view_output_shape);
    let view_input_strides = compute_contiguous_strides(&view_shape)
        .expect("fixture shape has representable contiguous strides");
    let view_output_strides = compute_contiguous_strides(&view_output_shape)
        .expect("fixture shape has representable contiguous strides");
    let view_input = TensorView::new(
        DevicePtr(view_buffers[0].as_ptr()),
        DataType::Float32,
        &view_shape,
        &view_input_strides,
        ep.device_id(),
    );
    let execute_view = |kernel: &dyn onnx_runtime_ep_api::Kernel,
                        output: &mut onnx_runtime_ep_api::DeviceBuffer| {
        caller
            .execute_auto(
                kernel,
                std::slice::from_ref(&view_input),
                &mut [TensorMut::new(
                    DevicePtrMut(output.as_mut_ptr()),
                    DataType::Float32,
                    &view_output_shape,
                    &view_output_strides,
                    ep.device_id(),
                )],
            )
            .unwrap();
    };

    reset_einsum_execution_stats();
    execute_gemm(gemm.as_ref(), &mut gemm_output);
    execute_view(view.as_ref(), &mut view_output);
    let workspace_bytes = einsum_execution_stats().workspace_bytes;
    assert!(gemm.device_graph_resources().is_empty());
    assert_eq!(caller.resources().len(), usize::from(workspace_bytes != 0));
    assert_eq!(
        view.device_graph_resources().len(),
        1,
        "materialized view metadata must expose one immutable graph owner"
    );
    assert!(gemm.capture_support().is_supported());
    assert!(view.capture_support().is_supported());

    runtime
        .begin_graph_capture_with_resources(&[gemm.as_ref(), view.as_ref()], caller.resources())
        .unwrap();
    execute_gemm(gemm.as_ref(), &mut gemm_output);
    execute_view(view.as_ref(), &mut view_output);
    runtime.end_graph_capture().unwrap();

    ep.wait_for_deferred_releases().unwrap();

    let counts_before_drop = runtime.allocation_counts();

    drop(caller);
    drop(gemm);
    drop(view);
    assert_eq!(
        runtime.allocation_counts(),
        counts_before_drop,
        "dropping kernels must not free addresses embedded in a live graph"
    );

    runtime.replay_graph().unwrap();
    runtime.synchronize().unwrap();

    let mut gemm_bytes = vec![0u8; gemm_output_shape.iter().product::<usize>() * 4];
    unsafe {
        runtime
            .dtoh(&mut gemm_bytes, cuptr(gemm_output.as_ptr()))
            .unwrap()
    };
    let gemm_actual = decode_floats(&gemm_bytes, DataType::Float32);
    let gemm_a = quantize(
        &decode_floats(&gemm_inputs[0].bytes, DataType::Float32),
        DataType::Float32,
    );
    let gemm_b = quantize(
        &decode_floats(&gemm_inputs[1].bytes, DataType::Float32),
        DataType::Float32,
    );
    let gemm_expected =
        f64_gemm_reference(&gemm_a, &gemm_b, 4, 32, 64, 48, false, false, 0, 64 * 48);
    assert_close(
        &gemm_actual,
        &gemm_expected,
        DataType::Float32,
        "replay after GEMM kernel drop",
    );

    let mut view_bytes = vec![0u8; view_output_shape.iter().product::<usize>() * 4];
    unsafe {
        runtime
            .dtoh(&mut view_bytes, cuptr(view_output.as_ptr()))
            .unwrap()
    };
    let source = decode_floats(&view_inputs[0].bytes, DataType::Float32);
    assert_eq!(
        decode_floats(&view_bytes, DataType::Float32),
        vec![
            source[0], source[3], source[1], source[4], source[2], source[5]
        ]
    );

    ep.wait_for_deferred_releases().unwrap();

    let counts_before_reset = runtime.allocation_counts();

    assert!(runtime.reset_graph().unwrap());
    ep.wait_for_deferred_releases().unwrap();
    let counts_after_reset = runtime.allocation_counts();

    assert!(
        counts_after_reset.frees > counts_before_reset.frees,
        "destroying the graph must release its caller workspace and immutable metadata owners"
    );

    for buffer in gemm_buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(gemm_output).unwrap();
    for buffer in view_buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(view_output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn materialized_view_failed_rewarm_preserves_capture_ready_snapshot() {
    #[cfg(feature = "gpu-tests")]
    materialized_view_failed_rewarm_preserves_capture_ready_snapshot_gpu();
}

#[cfg(feature = "gpu-tests")]
fn materialized_view_failed_rewarm_preserves_capture_ready_snapshot_gpu() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let shape = [2usize, 3];
    let output_shape = [3usize, 2];
    let (kernel, inputs, buffers, mut a_output) =
        make_direct_kernel(&ep, "ij->ji", &[shape.to_vec()], &output_shape);
    let a_strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let a_view = TensorView::new(
        DevicePtr(buffers[0].as_ptr()),
        DataType::Float32,
        &shape,
        &a_strides,
        ep.device_id(),
    );
    let run_a = |output: &mut onnx_runtime_ep_api::DeviceBuffer| {
        caller.execute_auto(
            kernel.as_ref(),
            std::slice::from_ref(&a_view),
            &mut [TensorMut::new(
                DevicePtrMut(output.as_mut_ptr()),
                DataType::Float32,
                &output_shape,
                &output_strides,
                ep.device_id(),
            )],
        )
    };
    run_a(&mut a_output).unwrap();
    let a_resource_id = kernel.device_graph_resources()[0].identity();

    let b_values = [10_f32, 11., 12., 0., 20., 21., 22., 0.];
    let b_bytes = b_values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    let b_buffer = ep.allocate(b_bytes.len(), 256).unwrap();
    let mut b_output = ep
        .allocate(output_shape.iter().product::<usize>() * 4, 256)
        .unwrap();
    unsafe {
        runtime.htod(&b_bytes, cuptr(b_buffer.as_ptr())).unwrap();
    }
    let b_strides = [4_i64, 1];
    let b_view = TensorView::new(
        DevicePtr(b_buffer.as_ptr()),
        DataType::Float32,
        &shape,
        &b_strides,
        ep.device_id(),
    );
    let run_b = |output: &mut onnx_runtime_ep_api::DeviceBuffer| {
        caller.execute_auto(
            kernel.as_ref(),
            std::slice::from_ref(&b_view),
            &mut [TensorMut::new(
                DevicePtrMut(output.as_mut_ptr()),
                DataType::Float32,
                &output_shape,
                &output_strides,
                ep.device_id(),
            )],
        )
    };

    ep.wait_for_deferred_releases().unwrap();

    let counts_before_failure = runtime.allocation_counts();

    runtime.fail_warm_transaction_at_for_test(1);
    let failure = run_b(&mut b_output)
        .expect_err("valid strided view B must fail after staging new metadata");
    assert!(
        failure
            .to_string()
            .contains("injected staged warm-cache failure after Einsum view metadata"),
        "{failure}"
    );
    assert_eq!(
        kernel.device_graph_resources()[0].identity(),
        a_resource_id,
        "failed Einsum view rewarm must retain A's metadata owner"
    );
    ep.wait_for_deferred_releases().unwrap();
    let counts_after_failure = runtime.allocation_counts();
    assert!(
        counts_after_failure.frees > counts_before_failure.frees,
        "the rejected Einsum candidate must return its staged allocation exactly once"
    );

    run_a(&mut a_output).unwrap();
    runtime
        .begin_graph_capture_with_resources(&[kernel.as_ref()], caller.resources())
        .unwrap();
    run_a(&mut a_output).unwrap();
    runtime.end_graph_capture().unwrap();

    run_b(&mut b_output).unwrap();
    assert_ne!(
        kernel.device_graph_resources()[0].identity(),
        a_resource_id,
        "successful eager B must publish its own metadata owner"
    );
    runtime.replay_graph().unwrap();
    runtime.synchronize().unwrap();
    let mut replay = vec![0u8; inputs[0].bytes.len()];
    unsafe {
        runtime.dtoh(&mut replay, cuptr(a_output.as_ptr())).unwrap();
    }
    let source = decode_floats(&inputs[0].bytes, DataType::Float32);
    assert_eq!(
        decode_floats(&replay, DataType::Float32),
        vec![
            source[0], source[3], source[1], source[4], source[2], source[5]
        ]
    );
    assert!(runtime.reset_graph().unwrap());

    ep.deallocate(buffers.into_iter().next().unwrap()).unwrap();
    ep.deallocate(a_output).unwrap();
    ep.deallocate(b_buffer).unwrap();
    ep.deallocate(b_output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn generic_failed_rewarm_preserves_capture_ready_snapshot() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let shape = [2usize, 3];
    let output_shape = [2usize];
    let (kernel, inputs, buffers, mut a_output) =
        make_direct_kernel(&ep, "ij->i", &[shape.to_vec()], &output_shape);
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let a_view = TensorView::new(
        DevicePtr(buffers[0].as_ptr()),
        DataType::Float32,
        &shape,
        &strides,
        ep.device_id(),
    );
    let run = |input: &TensorView, output: &mut onnx_runtime_ep_api::DeviceBuffer| {
        caller.execute(
            kernel.as_ref(),
            std::slice::from_ref(input),
            &mut [TensorMut::new(
                DevicePtrMut(output.as_mut_ptr()),
                DataType::Float32,
                &output_shape,
                &output_strides,
                ep.device_id(),
            )],
            EinsumRouteOverride::GenericNative,
            None,
        )
    };
    run(&a_view, &mut a_output).unwrap();
    let resource = kernel.device_graph_resources()[0].identity();

    let b_values = [10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];
    let b_bytes = common::raw(&b_values);
    let b_buffer = ep.allocate(b_bytes.len(), 256).unwrap();
    let mut b_output = ep.allocate(2 * 4, 256).unwrap();
    unsafe {
        runtime.htod(&b_bytes, cuptr(b_buffer.as_ptr())).unwrap();
        runtime
            .htod(&common::raw(&[123.0f32, 456.0]), cuptr(b_output.as_ptr()))
            .unwrap();
    }
    let b_view = TensorView::new(
        DevicePtr(b_buffer.as_ptr()),
        DataType::Float32,
        &shape,
        &strides,
        ep.device_id(),
    );
    #[cfg(feature = "gpu-tests")]
    runtime.fail_warm_transaction_at_for_test(2);
    ep.wait_for_deferred_releases().unwrap();
    let counts_before_failure = runtime.allocation_counts();
    let failure = run(&b_view, &mut b_output).expect_err("rewarm fault must fail");
    assert!(
        failure
            .to_string()
            .contains("injected staged warm-cache failure after Einsum metadata"),
        "{failure}"
    );
    assert_eq!(kernel.device_graph_resources()[0].identity(), resource);
    ep.wait_for_deferred_releases().unwrap();
    assert!(
        runtime.allocation_counts().frees > counts_before_failure.frees,
        "the failed candidate must release or pool its native metadata owner"
    );
    let mut untouched = vec![0u8; 8];
    unsafe {
        runtime
            .dtoh(&mut untouched, cuptr(b_output.as_ptr()))
            .unwrap()
    };
    assert_eq!(decode_floats(&untouched, DataType::Float32), [123.0, 456.0]);

    run(&a_view, &mut a_output).unwrap();
    runtime
        .begin_graph_capture_with_resources(&[kernel.as_ref()], caller.resources())
        .unwrap();
    run(&a_view, &mut a_output).unwrap();
    runtime.end_graph_capture().unwrap();
    runtime.replay_graph().unwrap();
    runtime.synchronize().unwrap();
    assert!(runtime.reset_graph().unwrap());
    let mut replay = vec![0u8; 8];
    unsafe { runtime.dtoh(&mut replay, cuptr(a_output.as_ptr())).unwrap() };
    let source = decode_floats(&inputs[0].bytes, DataType::Float32);
    assert_eq!(
        decode_floats(&replay, DataType::Float32),
        [
            source[..3].iter().sum::<f32>(),
            source[3..].iter().sum::<f32>(),
        ]
    );

    ep.deallocate(buffers.into_iter().next().unwrap()).unwrap();
    ep.deallocate(a_output).unwrap();
    ep.deallocate(b_buffer).unwrap();
    ep.deallocate(b_output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn semantic_signatures_bind_raw_base_offset_and_rewarm_transactionally() {
    let _lock = suite_lock();
    let ep = require_cuda();
    for route in [
        EinsumRouteOverride::GenericNative,
        EinsumRouteOverride::Optimized,
    ] {
        let mut fixture = SemanticIdentityFixture::new(&ep, route);
        reset_einsum_execution_stats();
        fixture
            .execute(
                FirstInputIdentity::BaseWithOffset,
                ep.device_id(),
                ep.device_id(),
                false,
            )
            .unwrap();
        let warm_resources = fixture.resources();
        let warm = einsum_execution_stats();
        assert_eq!(warm.plan_builds, 1, "{route:?}");

        fixture
            .execute(
                FirstInputIdentity::ShiftedBase,
                ep.device_id(),
                ep.device_id(),
                false,
            )
            .unwrap();
        let rewarm = einsum_execution_stats();
        assert_eq!(
            rewarm.plan_builds, 2,
            "{route:?}: a different raw base plus byte_offset must not alias the warmed identity"
        );
        assert_eq!(rewarm.plan_rewarms, 1, "{route:?}");
        if rewarm.persistent_metadata_bytes != 0 {
            assert_ne!(
                fixture.resources(),
                warm_resources,
                "{route:?}: address-bearing metadata must publish a fresh owner"
            );
        } else {
            assert!(fixture.resources().is_empty());
        }
        fixture.deallocate(&ep);
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn semantic_signatures_reject_device_and_alias_mismatch_before_launch() {
    let _lock = suite_lock();
    let ep = require_cuda();
    for route in [
        EinsumRouteOverride::GenericNative,
        EinsumRouteOverride::Optimized,
    ] {
        let mut fixture = SemanticIdentityFixture::new(&ep, route);
        reset_einsum_execution_stats();
        fixture
            .execute(
                FirstInputIdentity::BaseWithOffset,
                ep.device_id(),
                ep.device_id(),
                false,
            )
            .unwrap();
        let warm_resources = fixture.resources();
        let warm = einsum_execution_stats();

        let input_error = fixture
            .execute(
                FirstInputIdentity::BaseWithOffset,
                DeviceId::cuda(ep.device_id().index + 1),
                ep.device_id(),
                false,
            )
            .expect_err("cross-device input must fail before CUDA address use");
        let input_message = input_error.to_string();
        assert!(input_message.contains("input #0"), "{input_message}");
        assert!(
            input_message.contains("active CUDA execution provider"),
            "{input_message}"
        );

        let output_error = fixture
            .execute(
                FirstInputIdentity::BaseWithOffset,
                ep.device_id(),
                DeviceId::cpu(),
                false,
            )
            .expect_err("host output must fail before CUDA address use");
        let output_message = output_error.to_string();
        assert!(output_message.contains("output is on"), "{output_message}");
        assert!(
            output_message.contains("active CUDA execution provider"),
            "{output_message}"
        );

        let alias_error = fixture
            .execute(
                FirstInputIdentity::BaseWithOffset,
                ep.device_id(),
                ep.device_id(),
                true,
            )
            .expect_err("changed alias assumption must fail before launch");
        assert!(
            alias_error.to_string().contains("overlaps input #0"),
            "{alias_error}"
        );
        let rejected = einsum_execution_stats();
        assert_eq!(rejected.plan_builds, warm.plan_builds, "{route:?}");
        assert_eq!(
            rejected.generic_native_launches + rejected.optimized_launches,
            warm.generic_native_launches + warm.optimized_launches,
            "{route:?}: rejected device/alias identities must not launch"
        );
        assert_eq!(
            fixture.resources(),
            warm_resources,
            "{route:?}: rejected identities must preserve the warmed snapshot"
        );
        fixture.deallocate(&ep);
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn semantic_capture_mismatch_is_pre_mutation_and_preserves_snapshot() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let runtime = ep.runtime();
    for route in [
        EinsumRouteOverride::GenericNative,
        EinsumRouteOverride::Optimized,
    ] {
        let mut fixture = SemanticIdentityFixture::new(&ep, route);
        reset_einsum_execution_stats();
        fixture
            .execute(
                FirstInputIdentity::BaseWithOffset,
                ep.device_id(),
                ep.device_id(),
                false,
            )
            .unwrap();
        let resources_before = fixture.resources();
        runtime
            .begin_graph_capture_with_resources(
                &[fixture.kernel.as_ref()],
                fixture.caller.resources(),
            )
            .unwrap();
        let allocations_before = runtime.allocation_counts();
        let transfers_before = runtime.transfer_counts();
        let synchronizations_before = runtime.forced_synchronization_count();
        let launches_before = einsum_execution_stats();

        let error = fixture
            .execute(
                FirstInputIdentity::ShiftedBase,
                ep.device_id(),
                ep.device_id(),
                false,
            )
            .expect_err("capture must reject a different raw base/offset identity");
        let message = error.to_string();
        assert!(
            message.contains("cannot reuse the warmed arithmetic snapshot"),
            "{message}"
        );
        assert!(message.contains("raw base pointer changed"), "{message}");
        assert_eq!(runtime.allocation_counts(), allocations_before, "{route:?}");
        assert_eq!(runtime.transfer_counts(), transfers_before, "{route:?}");
        assert_eq!(
            runtime.forced_synchronization_count(),
            synchronizations_before,
            "{route:?}"
        );
        let rejected = einsum_execution_stats();
        assert_eq!(
            rejected.plan_builds, launches_before.plan_builds,
            "{route:?}"
        );
        assert_eq!(
            rejected.generic_native_launches + rejected.optimized_launches,
            launches_before.generic_native_launches + launches_before.optimized_launches,
            "{route:?}: capture mismatch must not launch"
        );
        assert_eq!(fixture.resources(), resources_before, "{route:?}");

        fixture
            .execute(
                FirstInputIdentity::BaseWithOffset,
                ep.device_id(),
                ep.device_id(),
                false,
            )
            .unwrap();
        runtime.end_graph_capture().unwrap();
        runtime.replay_graph().unwrap();
        runtime.synchronize().unwrap();
        assert!(runtime.reset_graph().unwrap());
        assert_eq!(
            einsum_execution_stats().plan_builds,
            launches_before.plan_builds,
            "{route:?}: matching capture must retain the prior complete snapshot"
        );
        fixture.deallocate(&ep);
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn failed_semantic_rewarm_preserves_complete_snapshot_for_both_routes() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let runtime = ep.runtime();
    for route in [
        EinsumRouteOverride::GenericNative,
        EinsumRouteOverride::Optimized,
    ] {
        let mut fixture = SemanticIdentityFixture::new(&ep, route);
        reset_einsum_execution_stats();
        fixture
            .execute(
                FirstInputIdentity::BaseWithOffset,
                ep.device_id(),
                ep.device_id(),
                false,
            )
            .unwrap();
        let resources_before = fixture.resources();
        #[cfg(feature = "gpu-tests")]
        runtime.fail_warm_transaction_at_for_test(1);
        let error = fixture
            .execute(
                FirstInputIdentity::ShiftedBase,
                ep.device_id(),
                ep.device_id(),
                false,
            )
            .expect_err("injected semantic rewarm failure must be reported");
        assert!(
            error
                .to_string()
                .contains("injected staged warm-cache failure"),
            "{error}"
        );
        assert_eq!(einsum_execution_stats().plan_builds, 1, "{route:?}");
        assert_eq!(einsum_execution_stats().plan_rewarms, 0, "{route:?}");
        assert_eq!(fixture.resources(), resources_before, "{route:?}");

        fixture
            .execute(
                FirstInputIdentity::BaseWithOffset,
                ep.device_id(),
                ep.device_id(),
                false,
            )
            .unwrap();
        runtime
            .begin_graph_capture_with_resources(
                &[fixture.kernel.as_ref()],
                fixture.caller.resources(),
            )
            .unwrap();
        fixture
            .execute(
                FirstInputIdentity::BaseWithOffset,
                ep.device_id(),
                ep.device_id(),
                false,
            )
            .unwrap();
        runtime.end_graph_capture().unwrap();
        runtime.replay_graph().unwrap();
        runtime.synchronize().unwrap();
        assert!(runtime.reset_graph().unwrap());
        fixture.deallocate(&ep);
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn captured_generic_resources_outlive_dropped_kernel() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let shape = [2usize, 3];
    let output_shape = [2usize];
    let (kernel, inputs, buffers, mut output) =
        make_direct_kernel(&ep, "ij->i", &[shape.to_vec()], &output_shape);
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let input = TensorView::new(
        DevicePtr(buffers[0].as_ptr()),
        DataType::Float32,
        &shape,
        &strides,
        ep.device_id(),
    );
    let execute = |kernel: &dyn onnx_runtime_ep_api::Kernel,
                   output: &mut onnx_runtime_ep_api::DeviceBuffer| {
        caller
            .execute(
                kernel,
                std::slice::from_ref(&input),
                &mut [TensorMut::new(
                    DevicePtrMut(output.as_mut_ptr()),
                    DataType::Float32,
                    &output_shape,
                    &output_strides,
                    ep.device_id(),
                )],
                EinsumRouteOverride::GenericNative,
                None,
            )
            .unwrap();
    };
    execute(kernel.as_ref(), &mut output);
    assert_eq!(kernel.device_graph_resources().len(), 1);
    runtime
        .begin_graph_capture_with_resources(&[kernel.as_ref()], caller.resources())
        .unwrap();
    execute(kernel.as_ref(), &mut output);
    runtime.end_graph_capture().unwrap();
    ep.wait_for_deferred_releases().unwrap();
    let counts_before_drop = runtime.allocation_counts();
    drop(kernel);
    assert_eq!(runtime.allocation_counts(), counts_before_drop);
    runtime.replay_graph().unwrap();
    runtime.synchronize().unwrap();
    let mut bytes = vec![0u8; 8];
    unsafe { runtime.dtoh(&mut bytes, cuptr(output.as_ptr())).unwrap() };
    let source = decode_floats(&inputs[0].bytes, DataType::Float32);
    assert_eq!(
        decode_floats(&bytes, DataType::Float32),
        [
            source[..3].iter().sum::<f32>(),
            source[3..].iter().sum::<f32>(),
        ]
    );
    assert!(runtime.reset_graph().unwrap());
    ep.deallocate(buffers.into_iter().next().unwrap()).unwrap();
    ep.deallocate(output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn captured_optimized_plan_resources_outlive_dropped_kernel() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let shapes = [vec![2], vec![2, 2], vec![2]];
    let output_shape: [usize; 0] = [];
    let (kernel, inputs, buffers, mut output) =
        make_direct_kernel(&ep, "i,ij,j->", &shapes, &output_shape);
    let strides = inputs
        .iter()
        .map(|input| {
            compute_contiguous_strides(&input.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let views = inputs
        .iter()
        .zip(&buffers)
        .zip(&strides)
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
    let execute = |kernel: &dyn onnx_runtime_ep_api::Kernel,
                   output: &mut onnx_runtime_ep_api::DeviceBuffer| {
        caller
            .execute(
                kernel,
                &views,
                &mut [TensorMut::new(
                    DevicePtrMut(output.as_mut_ptr()),
                    DataType::Float32,
                    &output_shape,
                    &output_strides,
                    ep.device_id(),
                )],
                EinsumRouteOverride::Optimized,
                None,
            )
            .unwrap();
    };
    reset_einsum_execution_stats();
    execute(kernel.as_ref(), &mut output);
    let stats = einsum_execution_stats();
    assert_eq!(
        stats.last_route,
        Some(onnx_runtime_ep_cuda::CudaEinsumRoute::OptimizedDp)
    );
    assert!(stats.optimized_cublas_launches > 0);
    assert_eq!(
        kernel.device_graph_resources().len(),
        usize::from(stats.persistent_metadata_bytes != 0)
    );
    assert_eq!(
        caller.resources().len(),
        usize::from(stats.workspace_bytes != 0)
    );
    runtime
        .begin_graph_capture_with_resources(&[kernel.as_ref()], caller.resources())
        .unwrap();
    execute(kernel.as_ref(), &mut output);
    runtime.end_graph_capture().unwrap();

    ep.wait_for_deferred_releases().unwrap();

    let counts_before_drop = runtime.allocation_counts();
    drop(kernel);
    assert_eq!(runtime.allocation_counts(), counts_before_drop);
    runtime.replay_graph().unwrap();
    runtime.synchronize().unwrap();
    let mut bytes = vec![0u8; 4];
    unsafe { runtime.dtoh(&mut bytes, cuptr(output.as_ptr())).unwrap() };
    let values = inputs
        .iter()
        .map(|input| decode_floats(&input.bytes, DataType::Float32))
        .collect::<Vec<_>>();
    let expected = (0..2)
        .flat_map(|i| (0..2).map(move |j| (i, j)))
        .map(|(i, j)| values[0][i] * values[1][i * 2 + j] * values[2][j])
        .sum::<f32>();
    assert_close(
        &decode_floats(&bytes, DataType::Float32),
        &[expected as f64],
        DataType::Float32,
        "optimized replay after kernel drop",
    );
    assert!(runtime.reset_graph().unwrap());
    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn contraction_rejects_output_alias_before_launch() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let input_shapes = [vec![2, 2], vec![2, 2]];
    let output_shape = [2, 2];
    let (kernel, inputs, mut buffers, output) =
        make_direct_kernel(&ep, "ik,kj->ij", &input_shapes, &output_shape);
    ep.deallocate(output).unwrap();
    let strides = compute_contiguous_strides(&[2, 2])
        .expect("fixture shape has representable contiguous strides");
    let a = TensorView::new(
        DevicePtr(buffers[0].as_ptr()),
        DataType::Float32,
        &[2, 2],
        &strides,
        ep.device_id(),
    );
    let b = TensorView::new(
        DevicePtr(buffers[1].as_ptr()),
        DataType::Float32,
        &[2, 2],
        &strides,
        ep.device_id(),
    );
    let before = einsum_execution_stats().gemm_launches;
    let error = caller
        .execute_auto(
            kernel.as_ref(),
            &[a, b],
            &mut [TensorMut::new(
                DevicePtrMut(buffers[0].as_mut_ptr()),
                DataType::Float32,
                &[2, 2],
                &strides,
                ep.device_id(),
            )],
        )
        .unwrap_err();
    assert!(error.to_string().contains("overlaps input #0"));
    assert_eq!(einsum_execution_stats().gemm_launches, before);
    runtime.synchronize().unwrap();
    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }
    drop(inputs);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn materialized_view_rejects_partial_offset_overlap_before_mutation() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let input_shape = [2, 3];
    let output_shape = [3, 2];
    let (kernel, inputs, buffers, output) =
        make_direct_kernel(&ep, "ij->ji", &[input_shape.to_vec()], &output_shape);
    ep.deallocate(output).unwrap();
    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }

    let mut shared = ep.allocate(64, 256).unwrap();
    let input_offset = 8u64;
    unsafe {
        runtime
            .htod(
                &inputs[0].bytes,
                cuptr(shared.as_ptr()).checked_add(input_offset).unwrap(),
            )
            .unwrap()
    };
    let input_strides = compute_contiguous_strides(&input_shape)
        .expect("fixture shape has representable contiguous strides");
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let input = TensorView::new(
        DevicePtr(shared.as_ptr()),
        DataType::Float32,
        &input_shape,
        &input_strides,
        ep.device_id(),
    )
    .with_byte_offset(input_offset as usize);

    reset_einsum_execution_stats();
    let allocations_before = runtime.allocation_counts();
    let error = caller
        .execute_auto(
            kernel.as_ref(),
            std::slice::from_ref(&input),
            &mut [TensorMut::new(
                DevicePtrMut(shared.as_mut_ptr()),
                DataType::Float32,
                &output_shape,
                &output_strides,
                ep.device_id(),
            )
            .with_byte_offset(12)],
        )
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("materialized permutation/diagonal"));
    assert!(message.contains("overlaps input byte range"));
    assert_eq!(
        runtime.allocation_counts(),
        allocations_before,
        "overlap rejection must happen before persistent metadata allocation"
    );
    assert_eq!(einsum_execution_stats().view_materializations, 0);
    assert_eq!(einsum_execution_stats().materialization_bytes, 0);

    for (label, output_offset) in [("adjacent", 32usize), ("gapped", 40usize)] {
        caller
            .execute_auto(
                kernel.as_ref(),
                std::slice::from_ref(&input),
                &mut [TensorMut::new(
                    DevicePtrMut(shared.as_mut_ptr()),
                    DataType::Float32,
                    &output_shape,
                    &output_strides,
                    ep.device_id(),
                )
                .with_byte_offset(output_offset)],
            )
            .unwrap_or_else(|error| panic!("{label} output must be legal: {error}"));
        runtime.synchronize().unwrap();
        let mut bytes = vec![0u8; 24];
        unsafe {
            runtime
                .dtoh(
                    &mut bytes,
                    cuptr(shared.as_ptr())
                        .checked_add(output_offset as u64)
                        .unwrap(),
                )
                .unwrap()
        };
        assert_eq!(
            decode_floats(&bytes, DataType::Float32),
            vec![
                decode_floats(&inputs[0].bytes, DataType::Float32)[0],
                decode_floats(&inputs[0].bytes, DataType::Float32)[3],
                decode_floats(&inputs[0].bytes, DataType::Float32)[1],
                decode_floats(&inputs[0].bytes, DataType::Float32)[4],
                decode_floats(&inputs[0].bytes, DataType::Float32)[2],
                decode_floats(&inputs[0].bytes, DataType::Float32)[5],
            ],
            "{label}"
        );
    }

    ep.deallocate(shared).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn materialized_view_address_overflow_is_actionable_and_pre_mutation() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let caller = common::EinsumCallerLane::new(&ep);
    let runtime = ep.runtime();
    let input_shape = [2, 3];
    let output_shape = [3, 2];
    let (kernel, _inputs, buffers, mut output) =
        make_direct_kernel(&ep, "ij->ji", &[input_shape.to_vec()], &output_shape);
    let input_strides = compute_contiguous_strides(&input_shape)
        .expect("fixture shape has representable contiguous strides");
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    let invalid_offset = usize::MAX - (usize::MAX % DataType::Float32.byte_size());
    let input = TensorView::new(
        DevicePtr(buffers[0].as_ptr()),
        DataType::Float32,
        &input_shape,
        &input_strides,
        ep.device_id(),
    )
    .with_byte_offset(invalid_offset);

    reset_einsum_execution_stats();
    let allocations_before = runtime.allocation_counts();
    let error = caller
        .execute_auto(
            kernel.as_ref(),
            std::slice::from_ref(&input),
            &mut [TensorMut::new(
                DevicePtrMut(output.as_mut_ptr()),
                DataType::Float32,
                &output_shape,
                &output_strides,
                ep.device_id(),
            )],
        )
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("materialized permutation/diagonal input"));
    assert!(message.contains("address range overflows u64"));
    assert!(message.contains(&format!("byte_offset {invalid_offset}")));
    assert!(message.contains("use a view"));
    assert_eq!(
        runtime.allocation_counts(),
        allocations_before,
        "overflow rejection must happen before persistent metadata allocation"
    );
    assert_eq!(einsum_execution_stats().view_materializations, 0);

    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(output).unwrap();
}

enum BenchMode {
    Einsum(Box<dyn onnx_runtime_ep_api::Kernel>),
    Materialized {
        transpose: Box<dyn onnx_runtime_ep_api::Kernel>,
        einsum: Box<dyn onnx_runtime_ep_api::Kernel>,
    },
}

struct BenchFixture {
    workspace: common::EinsumCallerWorkspace,
    mode: BenchMode,
    a: Tensor,
    b: Tensor,
    a_buffer: onnx_runtime_ep_api::DeviceBuffer,
    b_buffer: onnx_runtime_ep_api::DeviceBuffer,
    temporary: Option<onnx_runtime_ep_api::DeviceBuffer>,
    output: onnx_runtime_ep_api::DeviceBuffer,
    output_shape: Vec<usize>,
    dtype: DataType,
}

const BENCH_M: usize = 256;
const BENCH_K: usize = 512;
const BENCH_N: usize = 384;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BenchArm {
    Descriptor,
    Materialized,
    Control,
}

impl BenchArm {
    fn label(self) -> &'static str {
        match self {
            Self::Descriptor => "descriptor-transpose",
            Self::Materialized => "explicit-materialization",
            Self::Control => "canonical-control",
        }
    }

    fn expected_route(self) -> &'static str {
        match self {
            Self::Descriptor => "descriptor-transpose",
            Self::Materialized => "explicit-materialization",
            Self::Control => "canonical",
        }
    }
}

impl BenchFixture {
    fn resources(&self) -> Vec<onnx_runtime_ep_api::DeviceGraphResource> {
        self.workspace.resources()
    }

    fn kernel_refs(&self) -> Vec<&dyn onnx_runtime_ep_api::Kernel> {
        match &self.mode {
            BenchMode::Einsum(kernel) => vec![kernel.as_ref()],
            BenchMode::Materialized { transpose, einsum } => {
                vec![transpose.as_ref(), einsum.as_ref()]
            }
        }
    }

    fn execute(&self, ep: &CudaExecutionProvider) {
        let a_strides = compute_contiguous_strides(&self.a.shape)
            .expect("fixture shape has representable contiguous strides");
        let b_strides = compute_contiguous_strides(&self.b.shape)
            .expect("fixture shape has representable contiguous strides");
        let output_strides = compute_contiguous_strides(&self.output_shape)
            .expect("fixture shape has representable contiguous strides");
        let a = TensorView::new(
            DevicePtr(self.a_buffer.as_ptr()),
            self.a.dtype,
            &self.a.shape,
            &a_strides,
            ep.device_id(),
        );
        let b = TensorView::new(
            DevicePtr(self.b_buffer.as_ptr()),
            self.b.dtype,
            &self.b.shape,
            &b_strides,
            ep.device_id(),
        );
        let output = || {
            TensorMut::new(
                DevicePtrMut(self.output.as_ptr() as *mut c_void),
                self.dtype,
                &self.output_shape,
                &output_strides,
                ep.device_id(),
            )
        };
        match &self.mode {
            BenchMode::Einsum(kernel) => self
                .workspace
                .execute(
                    ep,
                    kernel.as_ref(),
                    &[a, b],
                    &mut [output()],
                    EinsumRouteOverride::Auto,
                    None,
                )
                .unwrap(),
            BenchMode::Materialized { transpose, einsum } => {
                let temporary = self.temporary.as_ref().unwrap();
                let temporary_shape = [self.a.shape[1], self.a.shape[0]];
                let temporary_strides = compute_contiguous_strides(&temporary_shape)
                    .expect("fixture shape has representable contiguous strides");
                transpose
                    .execute(
                        std::slice::from_ref(&a),
                        &mut [TensorMut::new(
                            DevicePtrMut(temporary.as_ptr() as *mut c_void),
                            self.dtype,
                            &temporary_shape,
                            &temporary_strides,
                            ep.device_id(),
                        )],
                    )
                    .unwrap();
                let temporary_view = TensorView::new(
                    DevicePtr(temporary.as_ptr()),
                    self.dtype,
                    &temporary_shape,
                    &temporary_strides,
                    ep.device_id(),
                );
                self.workspace
                    .execute(
                        ep,
                        einsum.as_ref(),
                        &[temporary_view, b],
                        &mut [output()],
                        EinsumRouteOverride::Auto,
                        None,
                    )
                    .unwrap();
            }
        }
    }

    fn finish(self, ep: &CudaExecutionProvider) {
        self.workspace.retire(ep).unwrap();
        let Self {
            mode,
            a_buffer,
            b_buffer,
            temporary,
            output,
            ..
        } = self;
        drop(mode);
        ep.deallocate(a_buffer).unwrap();
        ep.deallocate(b_buffer).unwrap();
        if let Some(temporary) = temporary {
            ep.deallocate(temporary).unwrap();
        }
        ep.deallocate(output).unwrap();
    }

    fn output_bytes(&self, ep: &CudaExecutionProvider) -> Vec<u8> {
        ep.runtime().synchronize().unwrap();
        let mut bytes = vec![0; self.dtype.storage_bytes(self.output_shape.iter().product())];
        unsafe {
            ep.runtime()
                .dtoh(&mut bytes, cuptr(self.output.as_ptr()))
                .unwrap()
        };
        bytes
    }
}

fn bench_kernel(
    ep: &CudaExecutionProvider,
    op: &str,
    inputs: &[Tensor],
    output_shape: &[usize],
    attrs: &[(&str, Attribute)],
) -> Box<dyn onnx_runtime_ep_api::Kernel> {
    let (graph, node) = common::build_graph(
        op,
        "",
        if op == "Einsum" { 12 } else { 13 },
        inputs,
        &[(inputs[0].dtype, output_shape.to_vec())],
        attrs,
    );
    let model = Model::new(&graph);
    ep.get_kernel(
        model.graph.node(node),
        &inputs
            .iter()
            .map(|input| input.shape.clone())
            .collect::<Vec<_>>(),
        if op == "Einsum" { 12 } else { 13 },
    )
    .unwrap()
}

fn bench_fixture(
    ep: &CudaExecutionProvider,
    arm: BenchArm,
    dtype: DataType,
    logical_a: &[f32],
    b_values: &[f32],
) -> BenchFixture {
    let canonical = arm == BenchArm::Control;
    let a_shape = if canonical {
        vec![BENCH_M, BENCH_K]
    } else {
        vec![BENCH_K, BENCH_M]
    };
    let physical_a = if canonical {
        logical_a.to_vec()
    } else {
        let mut transposed = vec![0.0; logical_a.len()];
        for row in 0..BENCH_M {
            for reduction in 0..BENCH_K {
                transposed[reduction * BENCH_M + row] = logical_a[row * BENCH_K + reduction];
            }
        }
        transposed
    };
    let a = float_input(dtype, &a_shape, &physical_a);
    let b = float_input(dtype, &[BENCH_K, BENCH_N], b_values);
    let output_shape = vec![BENCH_M, BENCH_N];
    let a_buffer = ep.allocate(a.bytes.len(), 256).unwrap();
    let b_buffer = ep.allocate(b.bytes.len(), 256).unwrap();
    let output = ep
        .allocate(dtype.storage_bytes(BENCH_M * BENCH_N), 256)
        .unwrap();
    unsafe {
        ep.runtime()
            .htod(&a.bytes, cuptr(a_buffer.as_ptr()))
            .unwrap();
        ep.runtime()
            .htod(&b.bytes, cuptr(b_buffer.as_ptr()))
            .unwrap();
    }

    if arm == BenchArm::Materialized {
        let temporary = ep
            .allocate(dtype.storage_bytes(BENCH_M * BENCH_K), 256)
            .unwrap();
        let transpose = bench_kernel(
            ep,
            "Transpose",
            std::slice::from_ref(&a),
            &[BENCH_M, BENCH_K],
            &[("perm", Attribute::Ints(vec![1, 0]))],
        );
        let temporary_tensor =
            float_input(dtype, &[BENCH_M, BENCH_K], &vec![0.0; BENCH_M * BENCH_K]);
        let einsum = bench_kernel(
            ep,
            "Einsum",
            &[temporary_tensor, b.clone()],
            &output_shape,
            &[("equation", Attribute::String(b"ik,kj->ij".to_vec()))],
        );
        BenchFixture {
            workspace: Default::default(),
            mode: BenchMode::Materialized { transpose, einsum },
            a,
            b,
            a_buffer,
            b_buffer,
            temporary: Some(temporary),
            output,
            output_shape,
            dtype,
        }
    } else {
        let equation = if canonical {
            b"ik,kj->ij".as_slice()
        } else {
            b"ki,kj->ij".as_slice()
        };
        let einsum = bench_kernel(
            ep,
            "Einsum",
            &[a.clone(), b.clone()],
            &output_shape,
            &[("equation", Attribute::String(equation.to_vec()))],
        );
        BenchFixture {
            workspace: Default::default(),
            mode: BenchMode::Einsum(einsum),
            a,
            b,
            a_buffer,
            b_buffer,
            temporary: None,
            output,
            output_shape,
            dtype,
        }
    }
}

fn physical_gpu() -> String {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES")
        .expect("benchmark requires CUDA_VISIBLE_DEVICES=<one physical index or UUID>");
    assert!(
        !visible.is_empty() && !visible.contains(','),
        "benchmark requires exactly one CUDA_VISIBLE_DEVICES selector, got `{visible}`"
    );
    let physical =
        std::env::var("ONNX_GENAI_CUDA_PHYSICAL_DEVICE").unwrap_or_else(|_| visible.clone());
    assert_eq!(
        physical, visible,
        "ONNX_GENAI_CUDA_PHYSICAL_DEVICE must identify the one CUDA_VISIBLE_DEVICES device"
    );
    assert_eq!(
        std::env::var("ONNX_GENAI_CUDA_DEVICE").as_deref(),
        Ok("0"),
        "logical CUDA mapping must be pinned with ONNX_GENAI_CUDA_DEVICE=0"
    );
    physical
}

#[derive(Clone, Debug)]
struct GpuState {
    utilization: u32,
    clock_mhz: u32,
    max_clock_mhz: u32,
    power_w: f64,
    memory_mib: u64,
    foreign_processes: Vec<String>,
}

fn gpu_state(label: &str, phase: &str) -> GpuState {
    let physical = physical_gpu();
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "-i",
            &physical,
            "--query-gpu=utilization.gpu,clocks.sm,clocks.max.sm,power.draw,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .expect("nvidia-smi");
    assert!(output.status.success(), "nvidia-smi failed");
    let state = String::from_utf8(output.stdout).unwrap();
    let fields = state.trim().split(',').map(str::trim).collect::<Vec<_>>();
    assert_eq!(fields.len(), 5, "unexpected nvidia-smi state row: {state}");
    let processes = std::process::Command::new("nvidia-smi")
        .args([
            "-i",
            &physical,
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .expect("nvidia-smi compute process query");
    assert!(
        processes.status.success(),
        "nvidia-smi compute process query failed"
    );
    let own_pid = std::process::id();
    let foreign_processes = String::from_utf8(processes.stdout)
        .unwrap()
        .lines()
        .filter_map(|line| {
            let mut fields = line.split(',').map(str::trim);
            let pid = fields.next()?.parse::<u32>().ok()?;
            let memory = fields.next().unwrap_or("unknown");
            (pid != own_pid).then(|| format!("{pid}:{memory}MiB"))
        })
        .collect::<Vec<_>>();
    let state = GpuState {
        utilization: fields[0].parse().unwrap(),
        clock_mhz: fields[1].parse().unwrap(),
        max_clock_mhz: fields[2].parse().unwrap(),
        power_w: fields[3].parse().unwrap(),
        memory_mib: fields[4].parse().unwrap(),
        foreign_processes,
    };
    println!(
        "GPU_STATE,label={label},phase={phase},util_pct={},clock_mhz={},max_clock_mhz={},power_w={:.2},memory_mib={},foreign_processes={}",
        state.utilization,
        state.clock_mhz,
        state.max_clock_mhz,
        state.power_w,
        state.memory_mib,
        if state.foreign_processes.is_empty() {
            "none".to_string()
        } else {
            state.foreign_processes.join(";")
        }
    );
    state
}

fn hostlock_provenance(label: &str, expect_runnable: u32) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = std::process::Command::new(root.join("scripts/hostlock.sh"))
        .args([
            "provenance",
            "--oneline",
            "--expect-runnable",
            &expect_runnable.to_string(),
        ])
        .current_dir(&root)
        .output()
        .expect("hostlock provenance");
    assert!(
        output.status.success(),
        "hostlock provenance failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let row = String::from_utf8(output.stdout).unwrap();
    let field = |key: &str| {
        row.split_whitespace()
            .find_map(|entry| entry.strip_prefix(&format!("{key}=")))
    };
    assert_eq!(field("hostlock_state"), Some("HELD"), "{row}");
    assert_eq!(field("declared"), Some("yes"), "{row}");
    assert_eq!(field("held_owner_source"), Some("flag"), "{row}");
    assert_eq!(
        field("held_by"),
        std::env::var("HOSTLOCK_OWNER").ok().as_deref(),
        "{row}"
    );
    assert!(
        field("gate").is_some_and(|gate| gate.starts_with("satisfied:")),
        "{row}"
    );
    assert_eq!(field("contended"), Some("no"), "{row}");
    assert_eq!(field("lock_scope"), Some("box"), "{row}");
    println!("HOSTLOCK,label={label},{}", row.trim());
}

fn wait_for_idle_gpu(label: &str) {
    let deadline = Instant::now() + std::time::Duration::from_secs(60);
    let mut consecutive = 0;
    loop {
        let state = gpu_state(label, "idle-precheck");
        if state.utilization <= 2 && state.foreign_processes.is_empty() {
            consecutive += 1;
            if consecutive == 2 {
                return;
            }
        } else {
            consecutive = 0;
        }
        assert!(
            Instant::now() < deadline,
            "{label}: GPU did not become idle and foreign-process-free within 60 seconds"
        );
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
}

struct BenchResult {
    arm: BenchArm,
    batch: usize,
    slot: usize,
    route: &'static str,
    kernel_us: f32,
    fixture_setup_us: f64,
    warm_execute_us: f64,
    plan_setup_us: f64,
    capture_us: f64,
    ramp_ms: f64,
    captures: u64,
    ramp_replays: u64,
    timed_replays: u64,
    captured_kernel_launches: u64,
    workspace_bytes: u64,
    persistent_metadata_bytes: u64,
    materialization_bytes: u64,
    gemm_launches: u64,
    canonical_gemm_launches: u64,
    descriptor_gemm_launches: u64,
    transpose_launches: u64,
    fallback_count: u64,
    fallback_reason: String,
    allocations_before: onnx_runtime_ep_cuda::CudaAllocationCounts,
    allocations_after_warm: onnx_runtime_ep_cuda::CudaAllocationCounts,
    allocations_after_capture: onnx_runtime_ep_cuda::CudaAllocationCounts,
    allocations_after_timed: onnx_runtime_ep_cuda::CudaAllocationCounts,
    allocations_after_finish: onnx_runtime_ep_cuda::CudaAllocationCounts,
    clock_pre_mhz: u32,
    clock_post_mhz: u32,
    power_pre_w: f64,
    power_post_w: f64,
    oracle_max_abs: f64,
    oracle_max_rel: f64,
    output_digest: u64,
}

fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

fn oracle_metrics(got: &[f32], expected: &[f64], dtype: DataType) -> (f64, f64) {
    assert_close(got, expected, dtype, "256x512x384 captured benchmark");
    got.iter().zip(expected).fold(
        (0.0_f64, 0.0_f64),
        |(max_abs, max_rel), (&got, &expected)| {
            let error = (f64::from(got) - expected).abs();
            (
                max_abs.max(error),
                max_rel.max(error / expected.abs().max(1e-12)),
            )
        },
    )
}

fn delta_graph_counts(
    after: onnx_runtime_ep_cuda::CudaGraphExecutionCounts,
    before: onnx_runtime_ep_cuda::CudaGraphExecutionCounts,
) -> onnx_runtime_ep_cuda::CudaGraphExecutionCounts {
    onnx_runtime_ep_cuda::CudaGraphExecutionCounts {
        captures: after.captures - before.captures,
        replays: after.replays - before.replays,
    }
}

fn ramp_graph(
    runtime: &onnx_runtime_ep_cuda::runtime::CudaRuntime,
    label: &str,
    ramp_seconds: u64,
) -> (f64, u64) {
    let stop = Arc::new(AtomicBool::new(false));
    let witness_stop = Arc::clone(&stop);
    let witness_label = label.to_string();
    let witness = std::thread::spawn(move || {
        while !witness_stop.load(Ordering::Relaxed) {
            gpu_state(&witness_label, "warm-sample");
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    });
    let graph_before = runtime.graph_execution_counts();
    let start = Instant::now();
    while start.elapsed().as_secs() < ramp_seconds {
        for _ in 0..1024 {
            runtime.replay_graph().unwrap();
        }
        runtime.synchronize().unwrap();
    }
    let elapsed = start.elapsed();
    stop.store(true, Ordering::Relaxed);
    witness.join().unwrap();
    let graph_after = runtime.graph_execution_counts();
    assert!(
        elapsed >= std::time::Duration::from_secs(ramp_seconds),
        "{label}: warmup ended before its wall-clock floor"
    );
    (
        elapsed.as_secs_f64() * 1000.0,
        graph_after.replays - graph_before.replays,
    )
}

fn measure_bench_arm(
    ep: &CudaExecutionProvider,
    arm: BenchArm,
    dtype: DataType,
    batch_index: usize,
    slot: usize,
    logical_a: &[f32],
    b_values: &[f32],
    expected: &[f64],
    replay_batch: usize,
    ramp_seconds: u64,
    expect_runnable: u32,
) -> BenchResult {
    let label = format!("{}-{dtype:?}-b{batch_index}-s{slot}", arm.label());
    hostlock_provenance(&label, expect_runnable);
    wait_for_idle_gpu(&label);
    reset_einsum_execution_stats();
    onnx_runtime_ep_cuda::reset_movement_execution_stats();
    let runtime = ep.runtime();
    let allocations_before = runtime.allocation_counts();
    let fixture_setup = Instant::now();
    let fixture = bench_fixture(ep, arm, dtype, logical_a, b_values);
    let fixture_setup_us = fixture_setup.elapsed().as_secs_f64() * 1e6;

    let warm_execute = Instant::now();
    fixture.execute(ep);
    runtime.synchronize().unwrap();
    let warm_execute_us = warm_execute.elapsed().as_secs_f64() * 1e6;
    assert!(
        fixture
            .kernel_refs()
            .iter()
            .all(|kernel| kernel.capture_support().is_supported()),
        "{label}: every kernel must be warmed and capturable"
    );
    let allocations_after_warm = runtime.allocation_counts();
    let graph_before_capture = runtime.graph_execution_counts();
    let capture = Instant::now();
    runtime
        .begin_graph_capture_with_resources(&fixture.kernel_refs(), fixture.resources())
        .unwrap();
    fixture.execute(ep);
    runtime.end_graph_capture().unwrap();
    let capture_us = capture.elapsed().as_secs_f64() * 1e6;
    let graph_after_capture = runtime.graph_execution_counts();
    let capture_counts = delta_graph_counts(graph_after_capture, graph_before_capture);
    assert_eq!(capture_counts.captures, 1, "{label}: capture count");
    assert_eq!(capture_counts.replays, 0, "{label}: capture is not replay");
    let allocations_after_capture = runtime.allocation_counts();
    assert_eq!(
        allocations_after_capture, allocations_after_warm,
        "{label}: capture allocated after warmup"
    );

    let (ramp_ms, ramp_replays) = ramp_graph(runtime, &label, ramp_seconds);
    let clock_pre = gpu_state(&label, "timed-pre");
    assert!(
        clock_pre.foreign_processes.is_empty(),
        "{label}: foreign GPU process appeared before the timed region: {clock_pre:?}"
    );
    assert!(
        clock_pre.clock_mhz as f64 >= f64::from(clock_pre.max_clock_mhz) * 0.90,
        "{label}: timed region started below 90% of maximum SM clock: {clock_pre:?}"
    );

    let start = event::create(CUevent_flags::CU_EVENT_DEFAULT).unwrap();
    let end = event::create(CUevent_flags::CU_EVENT_DEFAULT).unwrap();
    let graph_before_timed = runtime.graph_execution_counts();
    unsafe { event::record(start, runtime.stream_ptr()) }.unwrap();
    for _ in 0..replay_batch {
        runtime.replay_graph().unwrap();
    }
    unsafe { event::record(end, runtime.stream_ptr()) }.unwrap();
    unsafe { event::synchronize(end) }.unwrap();
    let kernel_us = unsafe { event::elapsed(start, end) }.unwrap() * 1000.0 / replay_batch as f32;
    unsafe {
        event::destroy(start).unwrap();
        event::destroy(end).unwrap();
    }
    let graph_after_timed = runtime.graph_execution_counts();
    let timed_replays = graph_after_timed.replays - graph_before_timed.replays;
    assert_eq!(
        timed_replays, replay_batch as u64,
        "{label}: timed replay count"
    );
    let allocations_after_timed = runtime.allocation_counts();
    assert_eq!(
        allocations_after_timed, allocations_after_warm,
        "{label}: replay allocated after warmup"
    );
    let clock_post = gpu_state(&label, "timed-post");
    assert!(
        clock_post.foreign_processes.is_empty(),
        "{label}: foreign GPU process appeared during the timed region: {clock_post:?}"
    );
    hostlock_provenance(&format!("{label}-timed-post"), expect_runnable);
    assert!(
        clock_post.clock_mhz as f64 >= f64::from(clock_post.max_clock_mhz) * 0.90,
        "{label}: timed region ended below 90% of maximum SM clock: {clock_post:?}"
    );
    let clock_drift =
        (f64::from(clock_post.clock_mhz) / f64::from(clock_pre.clock_mhz) - 1.0).abs();
    assert!(
        clock_drift <= 0.05,
        "{label}: SM clock moved {:.2}% across timed region",
        clock_drift * 100.0
    );

    let output_bytes = fixture.output_bytes(ep);
    let output = decode_floats(&output_bytes, dtype);
    let (oracle_max_abs, oracle_max_rel) = oracle_metrics(&output, expected, dtype);
    let output_digest = digest(&output_bytes);
    let stats = einsum_execution_stats();
    let movement = onnx_runtime_ep_cuda::movement_execution_stats();
    let route = if movement.capture_recordings != 0 {
        "explicit-materialization"
    } else if stats.descriptor_transpose_gemm_launches != 0 {
        "descriptor-transpose"
    } else if stats.canonical_gemm_launches != 0 {
        "canonical"
    } else {
        "unknown"
    };
    assert_eq!(route, arm.expected_route(), "{label}: actual route");
    assert_eq!(
        stats.claim_fallbacks, 0,
        "{label}: benchmark arm fell back: {:?}",
        stats.last_fallback_reason
    );
    let captured_kernel_launches = stats.capture_recordings + movement.capture_recordings;
    assert_eq!(
        captured_kernel_launches,
        if arm == BenchArm::Materialized { 2 } else { 1 },
        "{label}: captured kernel launch count"
    );
    let persistent_metadata_bytes =
        stats.persistent_metadata_bytes + movement.persistent_metadata_bytes;
    let materialization_bytes = stats.materialization_bytes + movement.materialization_bytes;

    assert!(runtime.reset_graph().unwrap());
    fixture.finish(ep);
    let allocations_after_finish = runtime.allocation_counts();
    BenchResult {
        arm,
        batch: batch_index,
        slot,
        route,
        kernel_us,
        fixture_setup_us,
        warm_execute_us,
        plan_setup_us: stats.setup_ns as f64 / 1000.0,
        capture_us,
        ramp_ms,
        captures: capture_counts.captures,
        ramp_replays,
        timed_replays,
        captured_kernel_launches,
        workspace_bytes: stats.workspace_bytes,
        persistent_metadata_bytes,
        materialization_bytes,
        gemm_launches: stats.gemm_launches,
        canonical_gemm_launches: stats.canonical_gemm_launches,
        descriptor_gemm_launches: stats.descriptor_transpose_gemm_launches,
        transpose_launches: movement.transpose_launches,
        fallback_count: stats.claim_fallbacks,
        fallback_reason: stats
            .last_fallback_reason
            .unwrap_or_else(|| "none".to_string())
            .replace(',', ";")
            .replace('\n', " "),
        allocations_before,
        allocations_after_warm,
        allocations_after_capture,
        allocations_after_timed,
        allocations_after_finish,
        clock_pre_mhz: clock_pre.clock_mhz,
        clock_post_mhz: clock_post.clock_mhz,
        power_pre_w: clock_pre.power_w,
        power_post_w: clock_post.power_w,
        oracle_max_abs,
        oracle_max_rel,
        output_digest,
    }
}

fn print_bench_result(dtype: DataType, result: &BenchResult) {
    println!(
        "BENCH,{dtype:?},{},{},{},{},{:.6},{:.1},{:.1},{:.1},{:.1},{:.1},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2},{:.2},{:.8e},{:.8e},{:016x}",
        result.batch,
        result.slot,
        result.arm.label(),
        result.route,
        result.kernel_us,
        result.fixture_setup_us,
        result.warm_execute_us,
        result.plan_setup_us,
        result.capture_us,
        result.ramp_ms,
        result.captures,
        result.ramp_replays,
        result.timed_replays,
        result.captured_kernel_launches,
        result.gemm_launches,
        result.canonical_gemm_launches,
        result.descriptor_gemm_launches,
        result.transpose_launches,
        result.fallback_count,
        result.fallback_reason,
        result.workspace_bytes,
        result.persistent_metadata_bytes,
        result.materialization_bytes,
        result.allocations_before.allocations,
        result.allocations_before.frees,
        result.allocations_after_warm.allocations,
        result.allocations_after_warm.frees,
        result.allocations_after_capture.allocations,
        result.allocations_after_capture.frees,
        result.allocations_after_timed.allocations,
        result.allocations_after_timed.frees,
        result.allocations_after_finish.allocations,
        result.allocations_after_finish.frees,
        result.clock_pre_mhz,
        result.clock_post_mhz,
        result.power_pre_w,
        result.power_post_w,
        result.oracle_max_abs,
        result.oracle_max_rel,
        result.output_digest,
    );
}

fn median_range(values: &[f32]) -> (f32, f32, f32) {
    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| left.partial_cmp(right).unwrap());
    let median = if sorted.len().is_multiple_of(2) {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    } else {
        sorted[sorted.len() / 2]
    };
    (median, sorted[0], sorted[sorted.len() - 1])
}

fn gpu_identity(ep: &CudaExecutionProvider) {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "-i",
            &physical_gpu(),
            "--query-gpu=index,uuid,name,driver_version,pci.bus_id",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .expect("nvidia-smi identity");
    assert!(output.status.success(), "nvidia-smi identity query failed");
    assert_eq!(ep.runtime().ordinal(), 0);
    println!(
        "GPU_IDENTITY,logical_ordinal=0,cuda_visible_devices={},physical={}",
        visible,
        String::from_utf8(output.stdout).unwrap().trim()
    );
}

#[test]
#[ignore = "requires a pinned CUDA GPU; exact 256x512x384 f64 oracle is intentionally expensive"]
fn einsum_benchmark_arms_match_exact_f64_oracle() {
    let _lock = suite_lock();
    let ep = require_cuda();
    let logical_a = values(BENCH_M * BENCH_K, 13);
    let b_values = values(BENCH_K * BENCH_N, 17);
    for dtype in [DataType::Float16, DataType::Float32] {
        let expected = f64_gemm_reference(
            &quantize(&logical_a, dtype),
            &quantize(&b_values, dtype),
            1,
            BENCH_M,
            BENCH_K,
            BENCH_N,
            false,
            false,
            0,
            0,
        );
        for arm in [
            BenchArm::Descriptor,
            BenchArm::Materialized,
            BenchArm::Control,
        ] {
            reset_einsum_execution_stats();
            onnx_runtime_ep_cuda::reset_movement_execution_stats();
            let fixture = bench_fixture(&ep, arm, dtype, &logical_a, &b_values);
            fixture.execute(&ep);
            let allocations = ep.runtime().allocation_counts();
            ep.runtime()
                .begin_graph_capture_with_resources(&fixture.kernel_refs(), fixture.resources())
                .unwrap();
            fixture.execute(&ep);
            ep.runtime().end_graph_capture().unwrap();
            ep.runtime().replay_graph().unwrap();
            let bytes = fixture.output_bytes(&ep);
            let output = decode_floats(&bytes, dtype);
            oracle_metrics(&output, &expected, dtype);
            assert_eq!(ep.runtime().allocation_counts(), allocations);
            assert!(ep.runtime().reset_graph().unwrap());
            fixture.finish(&ep);
            let einsum = einsum_execution_stats();
            let movement = onnx_runtime_ep_cuda::movement_execution_stats();
            let route = if movement.capture_recordings != 0 {
                "explicit-materialization"
            } else if einsum.descriptor_transpose_gemm_launches != 0 {
                "descriptor-transpose"
            } else {
                "canonical"
            };
            assert_eq!(route, arm.expected_route());
            assert_eq!(einsum.claim_fallbacks, 0);
        }
    }
}

/// Host-locked, captured CUDA-event benchmark for the synthetic 256x512x384
/// transpose contraction. `scripts/bench_cuda_einsum.sh` is the only supported
/// entry point because it proves the lock, build, tree, and device mapping.
#[test]
#[ignore = "requires an idle pinned CUDA GPU and the host lock"]
fn einsum_captured_descriptor_benchmark() {
    let _lock = suite_lock();
    let replay_batch = std::env::var("EINSUM_BENCH_REPLAYS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(2048);
    let batches = std::env::var("EINSUM_BENCH_BATCHES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(3);
    let ramp_seconds = std::env::var("EINSUM_BENCH_RAMP_SECONDS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);
    let expect_runnable = std::env::var("EINSUM_BENCH_EXPECT_RUNNABLE")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4);
    let max_drift_percent = std::env::var("EINSUM_BENCH_MAX_DRIFT_PERCENT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(5.0);
    let max_control_spread_percent = std::env::var("EINSUM_BENCH_MAX_CONTROL_SPREAD_PERCENT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(5.0);
    assert!(batches >= 3, "benchmark evidence requires n >= 3 batches");
    assert!(
        ramp_seconds >= 8,
        "benchmark evidence requires at least 8 seconds of continuous warmup per arm"
    );
    hostlock_provenance("sweep-start", expect_runnable);
    let ep = require_cuda();
    gpu_identity(&ep);
    println!(
        "BENCH_SCOPE,synthetic_captured_contraction_only=true,model_or_end_to_end_claim=false,M={BENCH_M},K={BENCH_K},N={BENCH_N}"
    );
    println!(
        "BENCH_CONFIG,gpu={},dtypes=Float16|Float32,replay_batch={},batches={},abba=true,ramp_seconds={},expect_runnable={},max_drift_percent={:.3},max_control_spread_percent={:.3}",
        physical_gpu(),
        replay_batch,
        batches,
        ramp_seconds,
        expect_runnable,
        max_drift_percent,
        max_control_spread_percent,
    );
    println!(
        "BENCH_HEADER,dtype,batch,slot,arm,route,kernel_us,fixture_setup_us,warm_execute_us,plan_setup_us,capture_us,ramp_ms,captures,ramp_replays,timed_replays,captured_kernel_launches,gemm_launches,canonical_gemm_launches,descriptor_gemm_launches,transpose_launches,fallback_count,fallback_reason,workspace_bytes,persistent_metadata_bytes,materialization_bytes,alloc_before,free_before,alloc_after_warm,free_after_warm,alloc_after_capture,free_after_capture,alloc_after_timed,free_after_timed,alloc_after_finish,free_after_finish,clock_pre_mhz,clock_post_mhz,power_pre_w,power_post_w,oracle_max_abs,oracle_max_rel,output_digest"
    );

    let logical_a = values(BENCH_M * BENCH_K, 13);
    let b_values = values(BENCH_K * BENCH_N, 17);
    for dtype in [DataType::Float16, DataType::Float32] {
        let expected = f64_gemm_reference(
            &quantize(&logical_a, dtype),
            &quantize(&b_values, dtype),
            1,
            BENCH_M,
            BENCH_K,
            BENCH_N,
            false,
            false,
            0,
            0,
        );
        let logical_a_bytes = float_input(dtype, &[BENCH_M, BENCH_K], &logical_a).bytes;
        let b_bytes = float_input(dtype, &[BENCH_K, BENCH_N], &b_values).bytes;
        let math_digest = digest(&[logical_a_bytes, b_bytes].concat());
        println!(
            "ORACLE_CONFIG,dtype={dtype:?},kind=independent-f64-cpu,input_math_digest={math_digest:016x},output_elements={}",
            expected.len()
        );

        let mut results = Vec::new();
        for batch_index in 0..batches {
            let order = if batch_index % 2 == 0 {
                [
                    BenchArm::Descriptor,
                    BenchArm::Materialized,
                    BenchArm::Control,
                    BenchArm::Materialized,
                    BenchArm::Descriptor,
                ]
            } else {
                [
                    BenchArm::Materialized,
                    BenchArm::Descriptor,
                    BenchArm::Control,
                    BenchArm::Descriptor,
                    BenchArm::Materialized,
                ]
            };
            let block_start = results.len();
            for (slot, arm) in order.into_iter().enumerate() {
                let result = measure_bench_arm(
                    &ep,
                    arm,
                    dtype,
                    batch_index,
                    slot,
                    &logical_a,
                    &b_values,
                    &expected,
                    replay_batch,
                    ramp_seconds,
                    expect_runnable,
                );
                println!(
                    "ORACLE_PASS,dtype={dtype:?},batch={batch_index},slot={slot},arm={},math_digest={math_digest:016x},max_abs={:.8e},max_rel={:.8e},output_digest={:016x}",
                    arm.label(),
                    result.oracle_max_abs,
                    result.oracle_max_rel,
                    result.output_digest
                );
                print_bench_result(dtype, &result);
                results.push(result);
            }
            for (pair, (left, right)) in [(0, (0, 1)), (1, (3, 4))] {
                let pair_results = [&results[block_start + left], &results[block_start + right]];
                let descriptor = pair_results
                    .iter()
                    .find(|result| result.arm == BenchArm::Descriptor)
                    .unwrap();
                let materialized = pair_results
                    .iter()
                    .find(|result| result.arm == BenchArm::Materialized)
                    .unwrap();
                println!(
                    "PAIR_RATIO,dtype={dtype:?},batch={batch_index},pair={pair},descriptor_us={:.6},materialized_us={:.6},materialized_over_descriptor={:.6}",
                    descriptor.kernel_us,
                    materialized.kernel_us,
                    materialized.kernel_us / descriptor.kernel_us
                );
            }
        }

        let first_descriptor = results
            .iter()
            .find(|result| result.arm == BenchArm::Descriptor)
            .unwrap()
            .kernel_us;
        let drift = measure_bench_arm(
            &ep,
            BenchArm::Descriptor,
            dtype,
            batches,
            0,
            &logical_a,
            &b_values,
            &expected,
            replay_batch,
            ramp_seconds,
            expect_runnable,
        );
        print_bench_result(dtype, &drift);
        let drift_percent = (drift.kernel_us / first_descriptor - 1.0) * 100.0;
        println!(
            "BENCH_DRIFT,dtype={dtype:?},descriptor_first_us={first_descriptor:.6},descriptor_last_us={:.6},percent={drift_percent:.3}",
            drift.kernel_us
        );
        assert!(
            drift_percent.abs() <= max_drift_percent,
            "{dtype:?}: first/last descriptor drift {drift_percent:.3}% exceeds \
             {max_drift_percent:.3}%"
        );

        for arm in [
            BenchArm::Descriptor,
            BenchArm::Materialized,
            BenchArm::Control,
        ] {
            let values = results
                .iter()
                .filter(|result| result.arm == arm)
                .map(|result| result.kernel_us)
                .collect::<Vec<_>>();
            let (median, min, max) = median_range(&values);
            println!(
                "BENCH_SUMMARY,dtype={dtype:?},arm={},n={},median_us={median:.6},min_us={min:.6},max_us={max:.6}",
                arm.label(),
                values.len()
            );
        }
        let controls = results
            .iter()
            .filter(|result| result.arm == BenchArm::Control)
            .map(|result| result.kernel_us)
            .collect::<Vec<_>>();
        let (_, control_min, control_max) = median_range(&controls);
        let control_spread_percent = (control_max / control_min - 1.0) * 100.0;
        println!(
            "CONTROL_GATE,dtype={dtype:?},n={},min_us={control_min:.6},max_us={control_max:.6},spread_percent={control_spread_percent:.3}",
            controls.len()
        );
        assert!(
            control_spread_percent <= max_control_spread_percent,
            "{dtype:?}: unaffected control spread {control_spread_percent:.3}% exceeds \
             {max_control_spread_percent:.3}%"
        );

        let descriptor = results
            .iter()
            .filter(|result| result.arm == BenchArm::Descriptor)
            .map(|result| result.kernel_us)
            .collect::<Vec<_>>();
        let materialized = results
            .iter()
            .filter(|result| result.arm == BenchArm::Materialized)
            .map(|result| result.kernel_us)
            .collect::<Vec<_>>();
        let (descriptor_median, _, _) = median_range(&descriptor);
        let (materialized_median, _, _) = median_range(&materialized);
        println!(
            "BENCH_CONCLUSION,dtype={dtype:?},scope=captured-synthetic-256x512x384-only,descriptor_median_us={descriptor_median:.6},materialized_median_us={materialized_median:.6},materialized_over_descriptor={:.6}",
            materialized_median / descriptor_median
        );
    }
    hostlock_provenance("sweep-end", expect_runnable);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
#[test]
fn semantic_einsum_uses_caller_prefix_rebinds_transactionally_and_pins_capture() {
    #[cfg(feature = "gpu-tests")]
    semantic_einsum_caller_workspace_gpu();
}

#[cfg(feature = "gpu-tests")]
fn semantic_einsum_caller_workspace_gpu() {
    use onnx_runtime_ep_api::{WorkspaceExecutionPreparation, WorkspaceView};
    let _lock = suite_lock();
    let injected = Arc::new(common::ExternalEagerAllocator::new(
        common::require_context("semantic Einsum caller workspace"),
    ));
    let ep = CudaExecutionProvider::from_config(
        0,
        onnx_runtime_ep_cuda::CudaProviderConfig {
            memory: Some(injected.clone() as Arc<dyn onnx_runtime_memory_api::DeviceAllocator>),
            ..Default::default()
        },
    )
    .unwrap();
    let runtime = ep.runtime();
    let (m, k, n, p) = (8, 16, 12, 10);
    let shapes = [vec![m, k], vec![k, n], vec![n, p]];
    let output_shape = [m, p];
    let kernel = make_typed_einsum_kernel(
        &ep,
        "ab,bc,cd->ad",
        12,
        DataType::Float32,
        &shapes,
        &output_shape,
    );
    let buffers = shapes
        .iter()
        .map(|shape| {
            let bytes = common::raw(&vec![1f32; shape.iter().product()]);
            let buffer = ep.allocate(bytes.len(), 256).unwrap();
            // SAFETY: live real CUDA input backing covers this synchronous upload.
            unsafe {
                runtime.htod(&bytes, cuptr(buffer.as_ptr())).unwrap();
            }
            buffer
        })
        .collect::<Vec<_>>();
    let strides = shapes
        .iter()
        .map(|shape| {
            compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let views = buffers
        .iter()
        .zip(&shapes)
        .zip(&strides)
        .map(|((buffer, shape), strides)| {
            TensorView::new(
                DevicePtr(buffer.as_ptr()),
                DataType::Float32,
                shape,
                strides,
                ep.device_id(),
            )
        })
        .collect::<Vec<_>>();
    let output = ep.allocate(m * p * 4, 256).unwrap();
    let output_strides = compute_contiguous_strides(&output_shape)
        .expect("fixture shape has representable contiguous strides");
    macro_rules! output {
        () => {
            TensorMut::new(
                DevicePtrMut(output.as_ptr() as *mut c_void),
                DataType::Float32,
                &output_shape,
                &output_strides,
                ep.device_id(),
            )
        };
    }
    macro_rules! refine {
        (result) => {
            onnx_runtime_ep_cuda::einsum_workspace_requirement_for_route(
                kernel.as_ref(),
                &views,
                &[output!()],
                EinsumRouteOverride::Optimized,
                None,
            )
        };
        () => {
            refine!(result).unwrap()
        };
    }
    macro_rules! execute {
        ($view:expr) => {
            execute_einsum_with_route(
                kernel.as_ref(),
                &views,
                &mut [output!()],
                EinsumRouteOverride::Optimized,
                $view,
            )
        };
    }
    macro_rules! resolve {
        ($owner:expr) => {
            refine!()
                .resolve(kernel.as_ref(), |requirement| {
                    common::prepare_workspace(&ep, requirement, $owner)
                })
                .unwrap()
        };
    }
    reset_einsum_execution_stats();
    let raw_before = runtime.allocation_counts();
    let transfer_before = runtime.transfer_counts();
    let external_before = injected.cumemalloc_calls();
    runtime
        .stream()
        .begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .unwrap();
    let error = refine!(result).unwrap_err().to_string();
    assert!(
        error.contains("cannot reuse the warmed arithmetic snapshot"),
        "{error}"
    );
    assert_eq!(runtime.allocation_counts(), raw_before);
    assert_eq!(runtime.transfer_counts(), transfer_before);
    assert_eq!(injected.cumemalloc_calls(), external_before);
    runtime.test_end_unregistered_graph_capture().unwrap();
    assert!(!kernel.capture_support().is_supported());
    let preparation = refine!();
    let WorkspaceExecutionPreparation::Bind(prefix) = preparation else {
        panic!("a cold multilinear BLAS program needs a real arithmetic prefix")
    };
    assert!(prefix.capacity.minimum() > 0);
    assert_eq!(
        prefix.lifetime,
        onnx_runtime_ep_api::WorkspaceLifetime::SessionPersistent
    );
    assert_eq!(runtime.allocation_counts(), raw_before);
    assert_eq!(runtime.transfer_counts(), transfer_before);
    assert_eq!(injected.cumemalloc_calls(), external_before);
    // A staged Bind is still cold even though its recipe exists. The capture
    // refusal must precede taking it, so the same preparation can be retried.
    runtime
        .stream()
        .begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .unwrap();
    let error = kernel
        .workspace_requirement_for_bound_execution(None)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("cannot select a cold bound algorithm while recording"),
        "{error}"
    );
    assert_eq!(runtime.allocation_counts(), raw_before);
    assert_eq!(runtime.transfer_counts(), transfer_before);
    runtime.test_end_unregistered_graph_capture().unwrap();
    let mut owner = None;
    injected.fail_next_allocation();
    let failure = preparation
        .resolve(kernel.as_ref(), |requirement| {
            common::prepare_workspace(&ep, requirement, &mut owner)
        })
        .unwrap_err()
        .to_string();
    assert!(
        failure.contains("injected workspace allocation failure"),
        "{failure}"
    );
    assert!(kernel.device_graph_resources().is_empty());
    let (requirement, _) = preparation
        .resolve(kernel.as_ref(), |requirement| {
            common::prepare_workspace(&ep, requirement, &mut owner)
        })
        .unwrap();
    assert!(requirement.capacity.minimum() >= prefix.capacity.minimum());
    assert_eq!(
        runtime.allocation_counts(),
        raw_before,
        "both preparation phases contain host plans only"
    );
    assert_eq!(runtime.transfer_counts(), transfer_before);
    let missing = execute!(None).unwrap_err().to_string();
    assert!(missing.contains("workspace needs"), "{missing}");
    assert!(!kernel.capture_support().is_supported());
    assert_eq!(runtime.allocation_counts(), raw_before);
    let (short_requirement, prepared) = resolve!(&mut owner);
    let full = prepared.unwrap();
    let short = WorkspaceView::new(
        full.ptr(),
        short_requirement.capacity.minimum() as usize - 1,
    );
    let error = execute!(Some(short)).unwrap_err().to_string();
    assert!(error.contains("workspace needs"), "{error}");
    assert_eq!(runtime.allocation_counts(), raw_before);
    assert_eq!(runtime.transfer_counts(), transfer_before);
    let (requirement, prepared) = resolve!(&mut owner);
    let view = prepared.unwrap();
    execute!(Some(view)).unwrap();
    let warmed = einsum_execution_stats();
    assert!(warmed.workspace_bytes >= prefix.capacity.minimum());
    assert_eq!(
        kernel.device_graph_resources().len(),
        usize::from(warmed.persistent_metadata_bytes != 0)
    );
    assert_eq!(
        runtime.allocation_counts().allocations - raw_before.allocations,
        u64::from(warmed.persistent_metadata_bytes != 0),
        "only immutable metadata may allocate privately"
    );
    let raw_warm = runtime.allocation_counts();
    let transfers_warm = runtime.transfer_counts();
    let external_warm = injected.cumemalloc_calls();
    for _ in 0..8 {
        assert!(matches!(refine!(), WorkspaceExecutionPreparation::Ready(_)));
        let (_, prepared) = resolve!(&mut owner);
        execute!(prepared).unwrap();
    }
    assert_eq!(runtime.allocation_counts(), raw_warm);
    assert_eq!(runtime.transfer_counts(), transfers_warm);
    assert_eq!(injected.cumemalloc_calls(), external_warm);
    // Published plans do not imply another caller still has backing. During
    // untracked capture a cold caller is refused at the provider boundary,
    // while a fitting caller still needs its real span pinned before launch.
    runtime
        .stream()
        .begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .unwrap();
    assert!(matches!(refine!(), WorkspaceExecutionPreparation::Ready(_)));
    let mut cold_owner = None;
    let syncs_before = runtime.forced_synchronization_count();
    let error = refine!()
        .resolve(kernel.as_ref(), |requirement| {
            common::prepare_workspace(&ep, requirement, &mut cold_owner)
        })
        .unwrap_err()
        .to_string();
    assert!(error.contains("during CUDA graph capture"), "{error}");
    assert!(cold_owner.is_none());
    let error = execute!(Some(view)).unwrap_err().to_string();
    assert!(error.contains("real workspace owner"), "{error}");
    assert_eq!(runtime.allocation_counts(), raw_warm);
    assert_eq!(runtime.transfer_counts(), transfers_warm);
    assert_eq!(injected.cumemalloc_calls(), external_warm);
    assert_eq!(runtime.forced_synchronization_count(), syncs_before);
    runtime.test_end_unregistered_graph_capture().unwrap();
    assert!(!kernel.capture_support().is_supported());
    execute!(Some(view)).unwrap();
    runtime.begin_graph_capture(&[kernel.as_ref()]).unwrap();
    let missing_pin = execute!(Some(view)).unwrap_err().to_string();
    runtime.abort_graph_capture().unwrap();
    assert!(
        missing_pin.contains("real workspace owner"),
        "{missing_pin}"
    );
    execute!(Some(view)).unwrap();
    let pin = owner
        .as_ref()
        .unwrap()
        .device_graph_resource()
        .unwrap()
        .unwrap();
    runtime
        .begin_graph_capture_with_resources(&[kernel.as_ref()], vec![pin])
        .unwrap();
    execute!(Some(view)).unwrap();
    runtime.end_graph_capture().unwrap();
    for _ in 0..3 {
        // SAFETY: the original caller owner remains live, and the upload drains
        // preceding compute before dirtying disposable scratch between replays.
        unsafe {
            runtime
                .htod(&vec![0xff; view.bytes()], cuptr(view.ptr().0.cast_const()))
                .unwrap();
        }
        runtime.replay_graph().unwrap();
        let mut bytes = vec![0; m * p * 4];
        // SAFETY: live real output backing; synchronous D2H proves completion.
        unsafe {
            runtime.dtoh(&mut bytes, cuptr(output.as_ptr())).unwrap();
        }
        assert!(
            decode_floats(&bytes, DataType::Float32)
                .iter()
                .all(|&value| value == (k * n) as f32)
        );
    }
    // A different root caller may lend another fitting owner. Program identity
    // is unchanged; every address-bearing snapshot must use the new final base.
    let builds = einsum_execution_stats().plan_builds;
    let mut other_owner = None;
    let (_, other_view) = resolve!(&mut other_owner);
    let other_view = other_view.unwrap();
    assert_ne!(other_view.ptr().0, view.ptr().0);
    execute!(Some(other_view)).unwrap();
    assert_eq!(einsum_execution_stats().plan_builds, builds);
    assert_eq!(
        einsum_execution_stats().workspace_ptr,
        cuptr(other_view.ptr().0.cast_const())
    );
    let metadata = kernel
        .device_graph_resources()
        .iter()
        .map(|resource| resource.identity())
        .collect::<Vec<_>>();
    let raw_before_capture_miss = runtime.allocation_counts();
    let transfers_before_capture_miss = runtime.transfer_counts();
    let external_before_capture_miss = injected.cumemalloc_calls();
    let rewarms_before_capture_miss = einsum_execution_stats().plan_rewarms;
    runtime
        .stream()
        .begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .unwrap();
    let error = execute!(Some(view)).unwrap_err().to_string();
    assert!(error.contains("binding changed during capture"), "{error}");
    assert_eq!(runtime.allocation_counts(), raw_before_capture_miss);
    assert_eq!(runtime.transfer_counts(), transfers_before_capture_miss);
    assert_eq!(injected.cumemalloc_calls(), external_before_capture_miss);
    assert_eq!(
        kernel
            .device_graph_resources()
            .iter()
            .map(|resource| resource.identity())
            .collect::<Vec<_>>(),
        metadata
    );
    runtime.test_end_unregistered_graph_capture().unwrap();
    assert!(!kernel.capture_support().is_supported());
    execute!(Some(other_view)).unwrap();
    assert_eq!(
        einsum_execution_stats().plan_rewarms,
        rewarms_before_capture_miss,
        "refusing raw-capture rebinding must preserve the already committed final-address snapshot"
    );
    assert_eq!(runtime.allocation_counts(), raw_before_capture_miss);
    assert_eq!(runtime.transfer_counts(), transfers_before_capture_miss);
    runtime.fail_warm_transaction_at_for_test(1);
    let error = execute!(Some(view)).unwrap_err().to_string();
    assert!(
        error.contains("injected staged warm-cache failure"),
        "{error}"
    );
    assert_eq!(
        kernel
            .device_graph_resources()
            .iter()
            .map(|resource| resource.identity())
            .collect::<Vec<_>>(),
        metadata
    );
    let raw_after_failure = runtime.allocation_counts();
    let transfers_after_failure = runtime.transfer_counts();
    execute!(Some(other_view)).unwrap();
    assert_eq!(runtime.allocation_counts(), raw_after_failure);
    assert_eq!(runtime.transfer_counts(), transfers_after_failure);
    let pin = owner
        .as_ref()
        .unwrap()
        .device_graph_resource()
        .unwrap()
        .unwrap();
    runtime
        .begin_graph_capture_with_resources(&[kernel.as_ref()], vec![pin])
        .unwrap();
    let error = execute!(Some(view)).unwrap_err().to_string();
    runtime.abort_graph_capture().unwrap();
    assert!(error.contains("binding changed during capture"), "{error}");
    assert_eq!(runtime.allocation_counts(), raw_after_failure);
    assert_eq!(runtime.transfer_counts(), transfers_after_failure);
    drop(kernel);
    let frees = injected.frees();
    ep.deallocate_workspace(owner.take().unwrap()).unwrap();
    assert_eq!(
        injected.frees(),
        frees,
        "the installed graph keeps the original real caller owner"
    );
    runtime.replay_graph().unwrap();
    let mut bytes = vec![0; m * p * 4];
    // SAFETY: real output remains live through the graph and synchronous copy.
    unsafe {
        runtime.dtoh(&mut bytes, cuptr(output.as_ptr())).unwrap();
    }
    assert!(
        decode_floats(&bytes, DataType::Float32)
            .iter()
            .all(|&value| value == (k * n) as f32)
    );
    assert!(runtime.reset_graph().unwrap());
    ep.deallocate_workspace(other_owner.take().unwrap())
        .unwrap();
    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(output).unwrap();
    common::drain_releases(&ep, "semantic Einsum caller workspace teardown");
    assert_eq!(injected.frees(), injected.cumemalloc_calls());
    assert!(requirement.capacity.minimum() > 0);
}
