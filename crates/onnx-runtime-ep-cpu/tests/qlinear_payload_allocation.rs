//! Size-specific witness for portable QLinear parameter, snapshot and epilogue payloads.
//! Backend packing, rank metadata and process RSS are outside this claim.
#[path = "support/allocation_observer.rs"]
mod allocation_observer;
#[path = "../benches/common/mod.rs"]
mod common;
use allocation_observer::watched;
use common::{FloatDType, PreparedKernel, Tensor};
use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut, ExecutionProvider, TensorMut, TensorView};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{DataType, DeviceId, Node, NodeId};
use std::hint::black_box;
fn output(bytes: &mut [u8]) -> TensorMut<'_> {
    TensorMut::new(
        DevicePtrMut(bytes.as_mut_ptr().cast()),
        DataType::Uint8,
        &[3, 19],
        &[19, 1],
        DeviceId::cpu(),
    )
}
#[test]
fn strided_operands_and_typed_quantization_refill_admitted_payload_lanes() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            for dtype in [FloatDType::F32, FloatDType::F16, FloatDType::Bf16] {
                let data = [
                    Tensor::floats(dtype, &[], &[1.]),
                    Tensor::u8(&[], &[0]),
                    Tensor::floats(dtype, &[19], &[1.; 19]),
                    Tensor::u8(&[19], &[0; 19]),
                    Tensor::floats(dtype, &[], &[1.]),
                    Tensor::u8(&[], &[0]),
                ];
                let mut a = [0xa5u8; 3 * 13 * 2];
                let mut b = [0xa5u8; 13 * 19 * 2];
                a.iter_mut().step_by(2).for_each(|x| *x = 1);
                b.iter_mut().step_by(2).for_each(|x| *x = 1);
                let inputs = [
                    TensorView::new(
                        DevicePtr(a.as_ptr().cast()),
                        DataType::Uint8,
                        &[3, 13],
                        &[26, 2],
                        DeviceId::cpu(),
                    ),
                    data[0].view(),
                    data[1].view(),
                    TensorView::new(
                        DevicePtr(b.as_ptr().cast()),
                        DataType::Uint8,
                        &[13, 19],
                        &[38, 2],
                        DeviceId::cpu(),
                    ),
                    data[2].view(),
                    data[3].view(),
                    data[4].view(),
                    data[5].view(),
                ];
                let provider = CpuExecutionProvider::new().unwrap();
                let kernel = provider
                    .get_kernel(
                        &Node::new(NodeId(0), "QLinearMatMul", vec![], vec![]),
                        &[],
                        23,
                    )
                    .unwrap();
                let mut y = [0u8; 3 * 19];
                let mut prepared =
                    PreparedKernel::new(&provider, kernel, &inputs, &[output(&mut y)]);
                prepared.execute(&inputs, &mut [output(&mut y)]).unwrap();
                for sizes in [[3 * 13, 13 * 19], [19 * 4, 19 * 8], [19 * 2, 19]] {
                    let (_, control) = watched(sizes, || {
                        black_box(vec![0u8; black_box(sizes[0])]);
                        black_box(vec![0u8; black_box(sizes[1])]);
                    });
                    assert_eq!(control, [1, 1]);
                    for value in [2u8, 1, 2, 1] {
                        a.iter_mut().step_by(2).for_each(|x| *x = value);
                        black_box(&a);
                        y.fill(0xa5);
                        let (result, counts) =
                            watched(sizes, || prepared.execute(&inputs, &mut [output(&mut y)]));
                        result.unwrap();
                        assert_eq!(
                            counts,
                            [0, 0],
                            "portable payload sizes {sizes:?} for {}",
                            dtype.name()
                        );
                        assert_eq!(y, [13 * value; 3 * 19]);
                        assert!(a[1..].iter().step_by(2).all(|&x| x == 0xa5));
                        assert!(b[1..].iter().step_by(2).all(|&x| x == 0xa5));
                    }
                }
            }
        });
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn native_avx2_pairs_and_packed_panels_borrow_the_operation_loan() {
    use onnx_runtime_ep_api::TensorView;
    if !std::arch::is_x86_feature_detected!("avx2") {
        eprintln!("SKIPPED: packing allocation witness requires actual AVX2");
        return;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            const M: usize = 12;
            const K: usize = 513;
            const N: usize = 257;
            const PAIRS: usize = M * K.div_ceil(2) * 4;
            const PANEL: usize = 512 * 256 * 2;
            let (_, control) = watched([PAIRS, PANEL], || {
                black_box(vec![0u8; black_box(PAIRS)]);
                black_box(vec![0u8; black_box(PANEL)]);
            });
            assert_eq!(control, [1, 1]);
            let mut a = vec![1u8; M * K];
            let data = [
                Tensor::floats(FloatDType::F32, &[M], &[1.; M]),
                Tensor::u8(&[M], &[0; M]),
                Tensor::u8(&[K, N], &vec![1; K * N]),
                Tensor::floats(FloatDType::F32, &[], &[1.]),
                Tensor::u8(&[], &[0]),
                Tensor::floats(FloatDType::F32, &[], &[16.]),
                Tensor::u8(&[], &[0]),
            ];
            let inputs = [
                TensorView::new(
                    DevicePtr(a.as_ptr().cast()),
                    DataType::Uint8,
                    &[M, K],
                    &[K as i64, 1],
                    DeviceId::cpu(),
                ),
                data[0].view(),
                data[1].view(),
                data[2].view(),
                data[3].view(),
                data[4].view(),
                data[5].view(),
                data[6].view(),
            ];
            let provider = CpuExecutionProvider::new().unwrap();
            let kernel = provider
                .get_kernel(
                    &Node::new(NodeId(0), "QLinearMatMul", vec![], vec![]),
                    &[],
                    10,
                )
                .unwrap();
            let mut y = vec![0xa5u8; M * N];
            let output = |ptr| {
                TensorMut::new(
                    DevicePtrMut(ptr),
                    DataType::Uint8,
                    &[M, N],
                    &[N as i64, 1],
                    DeviceId::cpu(),
                )
            };
            let request = kernel
                .workspace_requirement_for_execution(
                    &inputs,
                    &[output(y.as_mut_ptr().cast())],
                    &[],
                    &[],
                    None,
                )
                .unwrap()
                .require_ready()
                .unwrap();
            assert_eq!(
                request.capacity.minimum() as usize,
                M * N * 4 + M * 8 + N * 8 + PAIRS + PANEL,
                "probe must exercise the packed AVX2 plan; unset ONNX_GENAI_CPU_QGEMM_FUSED_ROWS"
            );
            let mut prepared =
                PreparedKernel::new(&provider, kernel, &inputs, &[output(y.as_mut_ptr().cast())]);
            prepared
                .execute(&inputs, &mut [output(y.as_mut_ptr().cast())])
                .unwrap();
            for value in [2u8, 1, 2, 1] {
                a.fill(value);
                black_box(&a);
                y.fill(0xa5);
                let (result, counts) = watched([PAIRS, PANEL], || {
                    prepared.execute(&inputs, &mut [output(y.as_mut_ptr().cast())])
                });
                result.unwrap();
                assert_eq!(
                    counts,
                    [0, 0],
                    "AVX2 payloads must use their admitted regions"
                );
                assert!(y.iter().all(|&v| v == 32 * value));
            }
        });
}
