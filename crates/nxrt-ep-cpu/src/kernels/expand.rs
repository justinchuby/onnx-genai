//! `Expand`: broadcast the input to a target shape (`docs/architecture/ORT2.md` §4.4).
//!
//! ONNX `Expand` uses **bidirectional** (numpy) broadcasting between the input
//! shape and the `shape` input; the resulting shape is the broadcast of the
//! two. The session materializes that broadcast shape as the pre-allocated
//! output view, so this kernel only has to replicate the input's elements into
//! it. It moves raw element bytes and is therefore dtype-agnostic.

use nxrt_ep_api::tensor::host_broadcast::copy_expanded;
use nxrt_ep_api::{Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::Node;

use super::check_arity;

/// Stateless Expand kernel.
pub struct ExpandKernel;

/// Factory for [`ExpandKernel`] (no attributes).
pub struct ExpandFactory;

impl KernelFactory for ExpandFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ExpandKernel))
    }
}

impl Kernel for ExpandKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        // data + shape tensor; the shape tensor is consumed to build the output
        // view upstream, so only the data input is read here.
        check_arity("Expand", inputs, outputs, 2, 2, 1)?;
        // SAFETY: The kernel caller supplies live views with in-bounds
        // initialized inputs and writable outputs for the execution.
        unsafe { copy_expanded(&inputs[0], &mut outputs[0]) }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    #[test]
    fn expand_bf16_preserves_element_bits() {
        // [1,3] -> [2,3]; pure byte movement must preserve bf16 patterns exactly.
        let x = Owned::bf16(&[1, 3], &[1.5, -2.25, 3.75]);
        let shape = Owned::i64(&[2], &[2, 3]);
        let mut out = Owned::zeros(nxrt_ir::DataType::BFloat16, &[2, 3]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            out.to_bf16_as_f32(),
            vec![1.5, -2.25, 3.75, 1.5, -2.25, 3.75]
        );
    }

    #[test]
    fn expand_row_vector_to_matrix() {
        // [1,3] -> [2,3]
        let x = Owned::f32(&[1, 3], &[1., 2., 3.]);
        let shape = Owned::i64(&[2], &[2, 3]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2., 3., 1., 2., 3.]);
    }

    #[test]
    fn expand_column_vector_to_matrix() {
        // [3,1] -> [3,4]
        let x = Owned::f32(&[3, 1], &[1., 2., 3.]);
        let shape = Owned::i64(&[2], &[3, 4]);
        let mut out = Owned::zeros_f32(&[3, 4]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            out.to_f32(),
            vec![1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3.]
        );
    }

    #[test]
    fn expand_bidirectional_new_leading_axis_int64() {
        // input [3] with target [2,1] broadcasts bidirectionally to [2,3].
        let x = Owned::i64(&[3], &[7, 8, 9]);
        let shape = Owned::i64(&[2], &[2, 1]);
        let mut out = Owned::zeros(nxrt_ir::DataType::Int64, &[2, 3]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![7, 8, 9, 7, 8, 9]);
    }

    #[test]
    fn expand_4d_contiguous_suffix_and_non_host_device_rejection() {
        // [1, 1, 2, 3] -> [2, 2, 2, 3]: trailing [2, 3] is one contiguous 6-element run.
        let x = Owned::f32(&[1, 1, 2, 3], &[1., 2., 3., 4., 5., 6.]);
        let shape = Owned::i64(&[4], &[2, 2, 2, 3]);
        let mut out = Owned::zeros_f32(&[2, 2, 2, 3]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        let expected: Vec<f32> = (0..4).flat_map(|_| [1., 2., 3., 4., 5., 6.]).collect();
        assert_eq!(out.to_f32(), expected);

        // Non-host-accessible device view must fail closed before reading.
        let dev_in = TensorView::new(
            nxrt_ep_api::DevicePtr(std::ptr::dangling::<f32>().cast()),
            nxrt_ir::DataType::Float32,
            &[1, 3],
            &[3, 1],
            nxrt_ir::DeviceId::cuda(0),
        );
        let mut dst = Owned::zeros_f32(&[2, 3]);
        assert!(
            ExpandKernel
                .execute(&[dev_in, shape.view()], &mut [dst.view_mut()])
                .is_err()
        );

        // Higher-rank input than output (e.g. `[0, 2] -> [2]`) must be rejected
        // rather than discarding the leading zero axis and reading OOB.
        let empty_2d = TensorView::new(
            nxrt_ep_api::DevicePtr(std::ptr::dangling::<f32>().cast()),
            nxrt_ir::DataType::Float32,
            &[0, 2],
            &[2, 1],
            nxrt_ir::DeviceId::cpu(),
        );
        let mut dst_1d = Owned::zeros_f32(&[2]);
        assert!(
            ExpandKernel
                .execute(&[empty_2d, shape.view()], &mut [dst_1d.view_mut()])
                .is_err()
        );
    }
}
