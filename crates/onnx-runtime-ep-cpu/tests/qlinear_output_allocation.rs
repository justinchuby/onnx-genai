//! Size-specific witness for the removed QLinearMatMul output payload Vec.
//! Quantization/shape metadata and backend packing are outside this claim.
#[path = "support/allocation_observer.rs"]
mod allocation_observer;
#[path = "../benches/common/mod.rs"]
mod common;

use allocation_observer::watched;
use common::{FloatDType, PreparedKernel, Tensor};
use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut, ExecutionProvider, TensorMut};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{DataType, DeviceId, Node, NodeId};
use std::hint::black_box;

const OUTPUT_BYTES: usize = 3 * 2 * 19;

fn output(bytes: &mut [u8]) -> TensorMut<'_> {
    TensorMut::new(
        DevicePtrMut(bytes.as_mut_ptr().cast()),
        DataType::Uint8,
        &[3, 2, 19],
        &[76, 38, 2],
        DeviceId::cpu(),
    )
}

#[test]
fn strided_qlinear_output_uses_the_existing_operation_workspace() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let (_, control) = watched([OUTPUT_BYTES, OUTPUT_BYTES + 1], || {
                black_box(vec![0u8; black_box(OUTPUT_BYTES)]);
                black_box(vec![0u8; black_box(OUTPUT_BYTES + 1)]);
            });
            assert_eq!(control, [1, 1]);
            let data = [
                Tensor::u8(&[3, 2, 3], &[1; 18]),
                Tensor::floats(FloatDType::F32, &[], &[1.]),
                Tensor::u8(&[], &[0]),
                Tensor::u8(&[3, 19], &[1; 57]),
                Tensor::floats(FloatDType::F32, &[], &[1.]),
                Tensor::u8(&[], &[0]),
                Tensor::floats(FloatDType::F32, &[], &[1.]),
                Tensor::u8(&[], &[0]),
            ];
            let inputs = data.each_ref().map(Tensor::view);
            let provider = CpuExecutionProvider::new().unwrap();
            let kernel = provider
                .get_kernel(
                    &Node::new(NodeId(0), "QLinearMatMul", vec![], vec![]),
                    &[],
                    10,
                )
                .unwrap();
            let mut bytes = [0xa5; OUTPUT_BYTES * 2 + 1];
            let mut prepared =
                PreparedKernel::new(&provider, kernel, &inputs, &[output(&mut bytes)]);
            prepared
                .execute(&inputs, &mut [output(&mut bytes)])
                .unwrap();
            for _ in 0..8 {
                let (result, counts) = watched([OUTPUT_BYTES, OUTPUT_BYTES + 1], || {
                    prepared.execute(&inputs, &mut [output(&mut bytes)])
                });
                result.unwrap();
                assert_eq!(
                    counts[0], 0,
                    "the complete output payload must borrow its admitted stage"
                );
                assert!(bytes[..OUTPUT_BYTES * 2].iter().step_by(2).all(|&b| b == 3));
                assert!(bytes[1..].iter().step_by(2).all(|&b| b == 0xa5));
                assert_eq!(bytes[OUTPUT_BYTES * 2], 0xa5);
            }
        });
}

#[test]
fn broadcast_b_alias_is_preserved_until_all_batches_complete() {
    let data = [
        Tensor::u8(&[2, 2, 3], &[1, 2, 3, 4, 5, 6, 2, 3, 4, 5, 6, 7]),
        Tensor::floats(FloatDType::F32, &[], &[1.]),
        Tensor::u8(&[], &[0]),
        Tensor::u8(&[3, 2], &[1, 0, 0, 1, 1, 1]),
        Tensor::floats(FloatDType::F32, &[], &[1.]),
        Tensor::u8(&[], &[0]),
        Tensor::floats(FloatDType::F32, &[], &[1.]),
        Tensor::u8(&[], &[0]),
    ];
    let provider = CpuExecutionProvider::new().unwrap();
    let kernel = provider
        .get_kernel(
            &Node::new(NodeId(0), "QLinearMatMul", vec![], vec![]),
            &[],
            10,
        )
        .unwrap();
    let mut backing = [0xa5u8; 16];
    backing[..6].copy_from_slice(&[1, 0, 0, 1, 1, 1]);
    let mut inputs = data.each_ref().map(Tensor::view);
    inputs[3].data = DevicePtr(backing.as_ptr().cast());
    let view = |pointer| {
        TensorMut::new(
            DevicePtrMut(pointer),
            DataType::Uint8,
            &[2, 2, 2],
            &[4, 2, 1],
            DeviceId::cpu(),
        )
    };
    let mut prepared = PreparedKernel::new(
        &provider,
        kernel,
        &inputs,
        &[view(backing.as_mut_ptr().cast())],
    );
    prepared
        .execute(&inputs, &mut [view(backing.as_mut_ptr().cast())])
        .unwrap();
    assert_eq!(
        &backing[..8],
        &[4, 5, 10, 11, 6, 7, 12, 13],
        "the first output batch must not overwrite broadcast B before the next batch reads it"
    );
    assert_eq!(&backing[8..], &[0xa5; 8]);
}
