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
                let provider = CpuExecutionProvider::new();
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
