//! `com.microsoft::FusedGemm`: the optimizer's fusion of `MatMul(A, B)`
//! followed by a broadcasting `Add(_, bias)` and an elementwise `Relu` into a
//! single node (`docs/architecture/ORT2.md` §18.2).
//!
//! `Y = Relu(MatMul(A, B) + bias)`, where the matmul follows full numpy
//! semantics (batched, broadcast leading dims, 1-D operand promotion), `bias`
//! is numpy-broadcast onto the matmul result, and `Relu` is elementwise
//! `max(0, x)` which does not change the shape. Like [`FusedMatMulBias`], this
//! is a pure convenience fusion that produces exactly the same values as the
//! three ops it replaces, reusing the shared
//! [`matmul_dense_into`](super::matmul::matmul_dense_into) GEMM, the shared
//! [`broadcast_apply`](super::add::broadcast_apply) bias add, and the shared
//! [`relu_in_place`](super::relu::relu_in_place) activation so there is a single
//! source of truth for every stage of the computation.
//!
//! [`FusedMatMulBias`]: super::fused_matmul_bias::FusedMatMulBiasKernel

use onnx_runtime_ep_api::{Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::Node;

use super::add::broadcast_apply;
use super::check_arity;
use super::matmul::operation::{DecodeRoutes, OperationPlan, ResultPlan, ResultStorage};
use super::matmul::{MatMulPrepack, matmul_projection_into};
use super::relu::relu_in_place;
use crate::dtype::{round_projection_boundary, to_dense_f32_widen};

/// f32 `Relu(MatMul(A, B) + bias)` kernel with initializer-only prepacking.
#[derive(Default)]
pub struct FusedGemmKernel {
    backend: crate::backend::CpuBackend,
    prepack: MatMulPrepack,
}

impl FusedGemmKernel {
    pub fn new(resources: crate::CpuMemoryResources, backend: crate::backend::CpuBackend) -> Self {
        Self {
            prepack: MatMulPrepack::new(resources),
            backend,
        }
    }
}

/// Factory for [`FusedGemmKernel`] (no attributes).
#[derive(Default)]
pub struct FusedGemmFactory {
    backend: crate::backend::CpuBackend,
    resources: crate::CpuMemoryResources,
}
impl FusedGemmFactory {
    pub fn new(resources: crate::CpuMemoryResources, backend: crate::backend::CpuBackend) -> Self {
        Self { backend, resources }
    }
}

impl KernelFactory for FusedGemmFactory {
    fn create(&self, _node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(FusedGemmKernel {
            backend: self.backend,
            prepack: MatMulPrepack::new(self.resources.clone()),
        }))
    }
}

impl Kernel for FusedGemmKernel {
    fn workspace_requirement(
        &self,
        _inputs: &[onnx_runtime_ep_api::TensorMetadata<'_>],
        _outputs: &[onnx_runtime_ep_api::OutputMetadata<'_>],
    ) -> Result<onnx_runtime_ep_api::WorkspacePreparation> {
        Ok(onnx_runtime_ep_api::WorkspacePreparation::Deferred)
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _metadata: &[onnx_runtime_ep_api::TensorMetadata<'_>],
        _output_metadata: &[onnx_runtime_ep_api::OutputMetadata<'_>],
        _cached: Option<onnx_runtime_ep_api::WorkspacePreparation>,
    ) -> Result<onnx_runtime_ep_api::WorkspaceExecutionPreparation> {
        check_arity("FusedGemm", inputs, outputs, 3, 3, 1)?;
        let requirement = if super::matmul::wide::required(inputs, outputs) {
            super::matmul::wide::workspace(inputs, outputs, true)?
        } else {
            self.operation_plan(inputs)?.requirement()
        };
        Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
            requirement,
        ))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }

    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        self.prepack.set_constant_inputs(constant_inputs);
    }

    fn shareable_constant_state(&self) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        self.prepack.shareable_constant_state()
    }
    fn adopt_shareable_constant_state(
        &mut self,
        state: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        self.prepack.adopt_shareable_constant_state(state)
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

impl FusedGemmKernel {
    fn operation_plan(&self, inputs: &[TensorView]) -> Result<ResultPlan> {
        let geom = super::matmul::matmul_geometry(&inputs[0], &inputs[1])?;
        let phase = OperationPlan::projection(
            &inputs[0],
            &inputs[1],
            &geom,
            self.backend,
            DecodeRoutes::None,
            false,
            false,
        )?;
        ResultPlan::new(phase, ResultStorage::Workspace(geom.result_len()))
    }
    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<onnx_runtime_ep_api::WorkspaceView>,
    ) -> Result<()> {
        check_arity("FusedGemm", inputs, outputs, 3, 3, 1)?;
        if super::matmul::wide::required(inputs, outputs) {
            return super::matmul::wide::matmul("FusedGemm", inputs, outputs, true, workspace);
        }

        let operation_plan = self.operation_plan(inputs)?;
        // SAFETY: complete exclusive Host loan stays live through every worker.
        let mut result = unsafe { operation_plan.bind(workspace) }?;
        let dtype = outputs[0].dtype;
        let out_shape = outputs[0].shape.to_vec();
        // SAFETY: this operation always stages before publishing actual Y.
        unsafe {
            result.with_output("FusedGemm", &mut outputs[0], |out, execution| {
                matmul_projection_into(
                    &inputs[0],
                    &inputs[1],
                    &self.prepack,
                    out,
                    execution,
                    self.backend,
                )?;
                let out = out.initialized();
                round_projection_boundary(out, inputs, dtype);
                let bias = to_dense_f32_widen("FusedGemm", &inputs[2])?;
                broadcast_apply(&bias, inputs[2].shape, &out_shape, |i, v| out[i] += v)?;
                round_projection_boundary(out, inputs, dtype);
                relu_in_place(out);
                Ok(())
            })
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use crate::kernels::testutil::PreparedTestKernel;

    #[test]
    fn fused_gemm_bf16_matches_widened_f32_reference() {
        let a_vals = [1.0f32, 2., 3., 4., 5., 6.];
        let b_vals = [7.0f32, 8., 9., 10., 11., 12.];
        let bias_vals = [-60.0f32, 20.];
        let a = Owned::f32(&[2, 3], &a_vals);
        let b = Owned::f32(&[3, 2], &b_vals);
        let bias = Owned::f32(&[2], &bias_vals);
        let mut ref_out = Owned::zeros_f32(&[2, 2]);
        FusedGemmKernel::default()
            .execute_prepared(
                &[a.view(), b.view(), bias.view()],
                &mut [ref_out.view_mut()],
            )
            .unwrap();

        let a = Owned::bf16(&[2, 3], &a_vals);
        let b = Owned::bf16(&[3, 2], &b_vals);
        let bias = Owned::bf16(&[2], &bias_vals);
        let mut bf16_out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[2, 2]);
        FusedGemmKernel::default()
            .execute_prepared(
                &[a.view(), b.view(), bias.view()],
                &mut [bf16_out.view_mut()],
            )
            .unwrap();

        for (&r, &g) in ref_out
            .to_f32()
            .iter()
            .zip(bf16_out.to_bf16_as_f32().iter())
        {
            assert!(
                (r - g).abs() <= 0.03 * r.abs().max(1.0),
                "fused_gemm bf16 {g} vs f32 {r}"
            );
        }
    }

    #[test]
    fn relu_clamps_negative_prebias_sums() {
        // A[2,3] @ B[3,2] = [[58,64],[139,154]]; + bias[2] = [-60, 20]
        // -> [[-2, 84],[79, 174]]; Relu -> [[0, 84],[79, 174]].
        let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let b = Owned::f32(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
        let bias = Owned::f32(&[2], &[-60., 20.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        FusedGemmKernel::default()
            .execute_prepared(&[a.view(), b.view(), bias.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![0., 84., 79., 174.]);
    }

    #[test]
    fn matches_matmul_then_add_then_relu() {
        // Cross-check against running MatMul, then Add, then Relu separately.
        use crate::kernels::matmul::MatMulKernel;
        use crate::kernels::relu::ReluKernel;
        let a = Owned::f32(&[2, 4], &[1., -2., 3., -4., 5., -6., 7., -8.]);
        let b = Owned::f32(
            &[4, 3],
            &[1., -2., 3., -4., 5., -6., 7., -8., 9., -10., 11., -12.],
        );
        let bias = Owned::f32(&[3], &[0.5, -100.0, 2.0]);

        // Reference: MatMul -> Add -> Relu.
        let mut mm = Owned::zeros_f32(&[2, 3]);
        MatMulKernel::default()
            .execute_prepared(&[a.view(), b.view()], &mut [mm.view_mut()])
            .unwrap();
        let mut biased = mm.to_f32();
        for row in 0..2 {
            for col in 0..3 {
                biased[row * 3 + col] += [0.5, -100.0, 2.0][col];
            }
        }
        let biased_owned = Owned::f32(&[2, 3], &biased);
        let mut expect = Owned::zeros_f32(&[2, 3]);
        ReluKernel::default()
            .execute_prepared(&[biased_owned.view()], &mut [expect.view_mut()])
            .unwrap();

        let mut out = Owned::zeros_f32(&[2, 3]);
        FusedGemmKernel::default()
            .execute_prepared(&[a.view(), b.view(), bias.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), expect.to_f32());
        // Sanity: the reference actually clamped at least one negative to 0.
        assert!(expect.to_f32().contains(&0.0));
    }

    #[test]
    fn batched_matmul_with_bias_and_relu() {
        // A[2,2,2] @ B[2,2] (identity, broadcast) + bias[2] = [-5, 3]; Relu.
        let a = Owned::f32(&[2, 2, 2], &[1., -2., -3., 4., 5., -6., -7., 8.]);
        let b = Owned::f32(&[2, 2], &[1., 0., 0., 1.]); // identity
        let bias = Owned::f32(&[2], &[-5., 3.]);
        let mut out = Owned::zeros_f32(&[2, 2, 2]);
        FusedGemmKernel::default()
            .execute_prepared(&[a.view(), b.view(), bias.view()], &mut [out.view_mut()])
            .unwrap();
        // A + [-5, 3] across last axis, then Relu:
        // [1-5, -2+3, -3-5, 4+3, 5-5, -6+3, -7-5, 8+3]
        //   = [-4, 1, -8, 7, 0, -3, -12, 11] -> Relu
        //   = [0, 1, 0, 7, 0, 0, 0, 11].
        assert_eq!(out.to_f32(), vec![0., 1., 0., 7., 0., 0., 0., 11.]);
    }
}

#[cfg(test)]
mod mixed_projection_boundary_tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use crate::kernels::testutil::PreparedTestKernel;
    #[test]
    fn standalone_mixed_projection_relu_retains_its_wide_expression() {
        let x = half::f16::from_bits(0x3555).to_f32();
        let b = half::f16::from_bits(0x0201).to_f32();
        let a = Owned::f32(&[1, 1], &[x]);
        let weight = Owned::f16(&[1, 1], &[x]);
        let bias = Owned::f16(&[1], &[b]);
        let mut output = Owned::zeros(onnx_runtime_ir::DataType::Float16, &[1, 1]);
        let mut kernel = FusedGemmKernel::default();
        kernel.set_constant_inputs(&[false, true, true]);
        kernel
            .execute_prepared(
                &[a.view(), weight.view(), bias.view()],
                &mut [output.view_mut()],
            )
            .unwrap();
        assert_eq!(
            output.bytes,
            0x2f1c_u16.to_le_bytes(),
            "standalone mixed floating contract must not acquire a source boundary that was never declared"
        );
    }
}
