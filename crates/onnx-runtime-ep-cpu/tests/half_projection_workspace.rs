//! Actual CPU factory/registration and loan-binding checks. No latency or
//! whole-operation allocation-free claim is made by these functional cases.
#[path = "../benches/common/mod.rs"]
mod common;
use common::{FloatDType, Tensor};
use onnx_runtime_ep_api::{
    DevicePtrMut, ExecutionProvider, KernelMatch, TensorMetadata, WorkspacePlanning,
    WorkspacePreparation, WorkspaceView,
};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{Attribute, Node, NodeId, static_shape};
use std::mem::MaybeUninit;

#[test]
fn half_projection_factories_declare_and_require_their_complete_operation_lane() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let provider = CpuExecutionProvider::new();
            for name in ["MatMul", "FusedMatMulBias", "FusedGemm", "FusedAttention"] {
                let a = Tensor::floats(FloatDType::F16, &[2, 3], &[1.; 6]);
                let b = Tensor::floats(
                    FloatDType::F16,
                    &[3, 2],
                    if name == "FusedAttention" {
                        &[1.; 6]
                    } else {
                        &[1., 2., 1., 2., 1., 2.]
                    },
                );
                let bias = Tensor::floats(FloatDType::F16, &[2], &[-5., -1.]);
                let v = Tensor::floats(FloatDType::F16, &[2, 2], &[2., 4., 6., 8.]);
                let mut inputs = vec![a.view(), b.view()];
                let mut node = Node::new(NodeId(0), name, vec![], vec![]);
                let opset = if name == "MatMul" {
                    13
                } else {
                    node.domain = "com.microsoft".into();
                    if name == "FusedAttention" {
                        node.attributes
                            .insert("k_transposed".into(), Attribute::Int(1));
                        node.attributes
                            .insert("scale".into(), Attribute::Float(1.0));
                        inputs.push(v.view());
                    } else {
                        inputs.push(bias.view());
                    }
                    1
                };
                let shapes: Vec<_> = inputs
                    .iter()
                    .map(|view| static_shape(view.shape.iter().copied()))
                    .collect();
                let dtypes: Vec<_> = inputs.iter().map(|view| view.dtype).collect();
                match provider.supports_op(&node, opset, &shapes, &dtypes, &[]) {
                    KernelMatch::Supported {
                        workspace_planning, ..
                    } => assert_eq!(
                        workspace_planning,
                        WorkspacePlanning::Metadata,
                        "{name}: executor must query this factory's preparation contract"
                    ),
                    other => panic!("{name}: expected CPU match, got {other:?}"),
                }
                let kernel = provider
                    .get_kernel(
                        &node,
                        &inputs.iter().map(|v| v.shape.to_vec()).collect::<Vec<_>>(),
                        opset,
                    )
                    .unwrap();
                let facts: Vec<_> = inputs
                    .iter()
                    .map(|view| TensorMetadata::new(view.dtype, view.shape, true))
                    .collect();
                let cached = kernel.workspace_requirement(&facts, &[]).unwrap();
                assert!(
                    matches!(cached, WorkspacePreparation::Deferred),
                    "{name}: half metadata must defer to actual layout and worker context"
                );
                let mut out = Tensor::floats(FloatDType::F16, &[2, 2], &[73.; 4]);
                let req = kernel
                    .workspace_requirement_for_execution(
                        &inputs,
                        &[out.view_mut()],
                        &facts,
                        &[],
                        Some(cached),
                    )
                    .unwrap()
                    .require_ready()
                    .unwrap();
                assert_eq!(
                    (req.capacity.minimum(), req.alignment),
                    (48, 4),
                    "{name}: one 2x3 / 3x2 blocked-half fallback lane"
                );
                let mut backing = [MaybeUninit::<u128>::uninit(); 4];
                backing[3].write(0xfeed);
                let short = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), 47);
                for loan in [None, Some(short)] {
                    let error = kernel
                        .execute_in_context(
                            &inputs,
                            &mut [out.view_mut()],
                            onnx_runtime_ep_api::resources::KernelExecutionContext::new(loan, None),
                        )
                        .unwrap_err()
                        .to_string();
                    assert!(
                        error.contains("workspace needs 48 bytes"),
                        "{name}: {error}"
                    );
                    assert_eq!(
                        out.to_f32(),
                        [73.; 4],
                        "{name}: refused loan must not publish Y"
                    );
                    assert_eq!(unsafe { backing[3].assume_init() }, 0xfeed);
                }
                let lane = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), 48);
                let expected = match name {
                    "MatMul" => [3., 6., 3., 6.],
                    "FusedMatMulBias" => [-2., 5., -2., 5.],
                    "FusedGemm" => [0., 5., 0., 5.],
                    "FusedAttention" => [4., 6., 4., 6.],
                    _ => unreachable!(),
                };
                for _ in 0..2 {
                    out = Tensor::floats(FloatDType::F16, &[2, 2], &[f32::NAN; 4]);
                    kernel
                        .execute_in_context(
                            &inputs,
                            &mut [out.view_mut()],
                            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                Some(lane),
                                None,
                            ),
                        )
                        .unwrap();
                    assert_eq!(
                        out.to_f32(),
                        expected,
                        "{name}: complete/dirty operation lane"
                    );
                    assert_eq!(unsafe { backing[3].assume_init() }, 0xfeed);
                }
            }
        });
}

#[test]
fn half_inputs_with_direct_f32_bias_output_need_no_half_lane() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let provider = CpuExecutionProvider::new();
            let mut node = Node::new(NodeId(0), "FusedMatMulBias", vec![], vec![]);
            node.domain = "com.microsoft".into();
            let kernel = provider.get_kernel(&node, &[], 1).unwrap();
            let a = Tensor::floats(FloatDType::F16, &[2, 3], &[1.; 6]);
            let b = Tensor::floats(FloatDType::F16, &[3, 2], &[1., 2., 1., 2., 1., 2.]);
            let bias = Tensor::floats(FloatDType::F16, &[2], &[-5., -1.]);
            let inputs = [a.view(), b.view(), bias.view()];
            let facts = inputs
                .iter()
                .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                .collect::<Vec<_>>();
            let mut out = Tensor::floats(FloatDType::F32, &[2, 2], &[f32::NAN; 4]);
            let req = kernel
                .workspace_requirement_for_execution(&inputs, &[out.view_mut()], &facts, &[], None)
                .unwrap()
                .require_ready()
                .unwrap();
            assert_eq!(
                req.capacity.minimum(),
                0,
                "proven widened/direct path never consumes blocked-half panels"
            );
            kernel
                .execute_in_context(
                    &inputs,
                    &mut [out.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
                )
                .unwrap();
            assert_eq!(out.to_f32(), [-2., 5., -2., 5.]);
        });
}

#[test]
fn bias_aliasing_f32_output_uses_staging_and_keeps_original_bias_readable() {
    use onnx_runtime_ep_api::{DevicePtr, TensorMut, TensorView};
    use onnx_runtime_ir::{DataType, DeviceId};
    fn output(ptr: *mut f32) -> TensorMut<'static> {
        TensorMut::new(
            DevicePtrMut(ptr.cast()),
            DataType::Float32,
            &[2, 2],
            &[2, 1],
            DeviceId::cpu(),
        )
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let provider = CpuExecutionProvider::new();
            let mut node = Node::new(NodeId(0), "FusedMatMulBias", vec![], vec![]);
            node.domain = "com.microsoft".into();
            let kernel = provider.get_kernel(&node, &[], 1).unwrap();
            let a = Tensor::floats(FloatDType::F16, &[2, 3], &[1.; 6]);
            let b = Tensor::floats(FloatDType::F16, &[3, 2], &[1., 2., 1., 2., 1., 2.]);
            let mut y = [-5.0f32, -1.0, 73.0, 73.0];
            let bias = TensorView::new(
                DevicePtr(y.as_ptr().cast()),
                DataType::Float32,
                &[2],
                &[1],
                DeviceId::cpu(),
            );
            let inputs = [a.view(), b.view(), bias];
            let facts = inputs
                .iter()
                .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                .collect::<Vec<_>>();
            let req = kernel
                .workspace_requirement_for_execution(
                    &inputs,
                    &[output(y.as_mut_ptr())],
                    &facts,
                    &[],
                    None,
                )
                .unwrap()
                .require_ready()
                .unwrap();
            assert_eq!(
                req.capacity.minimum(),
                48,
                "bias/output alias must exclude the zero-half-lane direct branch"
            );
            let error = kernel
                .execute_in_context(
                    &inputs,
                    &mut [output(y.as_mut_ptr())],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
                )
                .unwrap_err()
                .to_string();
            assert!(error.contains("workspace needs 48 bytes"), "{error}");
            assert_eq!(y, [-5., -1., 73., 73.]);
            let mut storage = [MaybeUninit::<u128>::uninit(); 3];
            let lane = WorkspaceView::new(DevicePtrMut(storage.as_mut_ptr().cast()), 48);
            kernel
                .execute_in_context(
                    &inputs,
                    &mut [output(y.as_mut_ptr())],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(lane), None),
                )
                .unwrap();
            assert_eq!(y, [-2., 5., -2., 5.]);
        });
}

#[test]
fn direct_f32_output_rejects_oversized_buffer_before_writing() {
    let provider = CpuExecutionProvider::new();
    let mut node = Node::new(NodeId(0), "FusedMatMulBias", vec![], vec![]);
    node.domain = "com.microsoft".into();
    let kernel = provider.get_kernel(&node, &[], 1).unwrap();
    let a = Tensor::floats(FloatDType::F16, &[2, 3], &[1.; 6]);
    let b = Tensor::floats(FloatDType::F16, &[3, 2], &[1.; 6]);
    let bias = Tensor::floats(FloatDType::F16, &[2], &[1.; 2]);
    let mut y = Tensor::floats(FloatDType::F32, &[3, 2], &[73.; 6]);
    let error = kernel
        .execute_in_context(
            &[a.view(), b.view(), bias.view()],
            &mut [y.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap_err()
        .to_string();
    assert!(error.contains("6 elements, expected 4"), "{error}");
    assert_eq!(y.to_f32(), [73.; 6]);
}

#[test]
fn empty_direct_f32_output_accepts_zero_width_bias_without_workspace() {
    let provider = CpuExecutionProvider::new();
    let mut node = Node::new(NodeId(0), "FusedMatMulBias", vec![], vec![]);
    node.domain = "com.microsoft".into();
    let kernel = provider.get_kernel(&node, &[], 1).unwrap();
    let a = Tensor::floats(FloatDType::F16, &[2, 3], &[1.; 6]);
    let b = Tensor::floats(FloatDType::F16, &[3, 0], &[]);
    let bias = Tensor::floats(FloatDType::F16, &[0], &[]);
    let mut y = Tensor::floats(FloatDType::F32, &[2, 0], &[]);
    kernel
        .execute_in_context(
            &[a.view(), b.view(), bias.view()],
            &mut [y.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
    assert!(y.to_f32().is_empty());
}
