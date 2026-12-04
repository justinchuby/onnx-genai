//! The native dispatch recorder observes real provider execution in an isolated
//! test process, without racing another unit test's global recorder state.
#[path = "../benches/common/mod.rs"]
mod common;
use common::PreparedKernel;
use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut, ExecutionProvider, TensorMut, TensorView};
use onnx_runtime_ep_cpu::{CpuExecutionProvider, dispatch_ledger};
use onnx_runtime_ir::{DataType, DeviceId, Node, NodeId};

#[test]
fn native_observations_match_executed_families_and_shapes_without_loss() {
    let provider = CpuExecutionProvider::new().unwrap();
    let a = [0.25f32; 8 * 16];
    let b = [0.5f32; 16 * 32];
    let input = [1f32; 4 * 32];
    let inputs = [
        TensorView::new(
            DevicePtr(a.as_ptr().cast()),
            DataType::Float32,
            &[8, 16],
            &[16, 1],
            DeviceId::cpu(),
        ),
        TensorView::new(
            DevicePtr(b.as_ptr().cast()),
            DataType::Float32,
            &[16, 32],
            &[32, 1],
            DeviceId::cpu(),
        ),
    ];
    let softmax_inputs = [TensorView::new(
        DevicePtr(input.as_ptr().cast()),
        DataType::Float32,
        &[4, 32],
        &[32, 1],
        DeviceId::cpu(),
    )];
    let mut product = [f32::NAN; 8 * 32];
    let mut probabilities = [f32::NAN; 4 * 32];
    let product_ptr = product.as_mut_ptr();
    let probability_ptr = probabilities.as_mut_ptr();
    let product_view = || {
        TensorMut::new(
            DevicePtrMut(product_ptr.cast()),
            DataType::Float32,
            &[8, 32],
            &[32, 1],
            DeviceId::cpu(),
        )
    };
    let probability_view = || {
        TensorMut::new(
            DevicePtrMut(probability_ptr.cast()),
            DataType::Float32,
            &[4, 32],
            &[32, 1],
            DeviceId::cpu(),
        )
    };
    let matmul = provider
        .get_kernel(&Node::new(NodeId(0), "MatMul", vec![], vec![]), &[], 13)
        .unwrap();
    let softmax = provider
        .get_kernel(&Node::new(NodeId(1), "Softmax", vec![], vec![]), &[], 13)
        .unwrap();
    let mut matmul = PreparedKernel::new(&provider, matmul, &inputs, &[product_view()]);
    let mut softmax =
        PreparedKernel::new(&provider, softmax, &softmax_inputs, &[probability_view()]);
    struct Recording;
    impl Drop for Recording {
        fn drop(&mut self) {
            dispatch_ledger::disable();
        }
    }
    dispatch_ledger::reset();
    dispatch_ledger::enable();
    let recording = Recording;
    matmul.execute(&inputs, &mut [product_view()]).unwrap();
    softmax
        .execute(&softmax_inputs, &mut [probability_view()])
        .unwrap();
    drop(recording);
    assert!(product.iter().all(|&v| v == 2.));
    assert!(probabilities.iter().all(|&v| v == 1. / 32.));
    let seen = dispatch_ledger::snapshot();
    assert!(seen.iter().any(|o| o.family == dispatch_ledger::KernelFamily::MatMulF32 && o.shape == (8, 32, 16)), "missing the executed native MatMul shape: {seen:?}");
    assert!(
        seen.iter()
            .any(|o| o.family == dispatch_ledger::KernelFamily::Softmax),
        "missing the executed Softmax: {seen:?}"
    );
    assert!(
        seen.iter().all(|o| o.threads >= 1),
        "invalid thread evidence: {seen:?}"
    );
    assert_eq!(
        dispatch_ledger::dropped(),
        0,
        "the observations must cover the complete execution"
    );
}
