//! `Reshape`: a metadata-only op for contiguous inputs, with a logical-order
//! copy fallback for strided inputs.

use nxrt_ep_api::{Kernel, KernelFactory, Result, TensorMut, TensorView, ViewOutput};
use nxrt_ir::{Node, compute_contiguous_strides, is_contiguous, shape_transform};

use super::{check_arity, movement_ops::copy_shape_only, to_dense_i64};

pub struct ReshapeKernel {
    allowzero: bool,
}

pub struct ReshapeFactory;

impl KernelFactory for ReshapeFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let allowzero = node
            .attr("allowzero")
            .and_then(|value| value.as_int())
            .unwrap_or(0)
            != 0;
        Ok(Box::new(ReshapeKernel { allowzero }))
    }
}

impl Kernel for ReshapeKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn may_produce_views(&self, _input_dtypes: &[nxrt_ir::DataType]) -> bool {
        true
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Reshape", inputs, outputs, 1, 2, 1)?;
        copy_shape_only("Reshape", &inputs[0], &mut outputs[0])
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn view_outputs(
        &self,
        inputs: &[TensorView],
        _output_shapes: &[Vec<usize>],
        num_outputs: usize,
    ) -> Option<Vec<ViewOutput>> {
        if num_outputs != 1 || inputs.len() != 2 {
            return None;
        }
        let data = &inputs[0];
        if data.dtype.byte_size() == 0 || !is_contiguous(data.shape, data.strides) {
            return None;
        }
        // Fast stack path for contiguous aligned Int64 shape tensors (rank <= 8)
        // avoids a heap allocation on every Reshape node during decode.
        let shape_in = &inputs[1];
        let shape = if shape_in.dtype == nxrt_ir::DataType::Int64
            && shape_in.is_contiguous()
            && shape_in.data_ptr::<i64>().is_aligned()
            && shape_in.numel() <= 8
            && crate::strided::validate_host_storage::<i64>("Reshape", "shape", shape_in).is_ok()
        {
            let n = shape_in.numel();
            // SAFETY: validated host-accessible contiguous aligned Int64 slice.
            let requested = if n == 0 {
                &[][..]
            } else {
                unsafe { std::slice::from_raw_parts(shape_in.data_ptr::<i64>(), n) }
            };
            shape_transform::reshape(data.shape, requested, self.allowzero).ok()?
        } else {
            let requested = to_dense_i64(shape_in).ok()?;
            shape_transform::reshape(data.shape, &requested, self.allowzero).ok()?
        };
        Some(vec![ViewOutput {
            input_index: 0,
            // Decline only this alias optimization; normal output construction
            // remains responsible for returning any layout error to the caller.
            strides: compute_contiguous_strides(&shape).ok()?,
            shape,
            byte_offset: data.byte_offset,
        }])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    #[test]
    fn reshape_preserves_row_major_order() {
        let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let mut out = Owned::zeros_f32(&[3, 2]);
        ReshapeKernel { allowzero: false }
            .execute(&[a.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2., 3., 4., 5., 6.]);
    }

    #[test]
    fn reshape_preserves_float16_bits() {
        let bits = [0x0001, 0x3c00, 0x7c00, 0x7e01, 0x8000, 0xfc00];
        let a = Owned::f16_bits(&[2, 3], &bits);
        let mut out = Owned::zeros(nxrt_ir::DataType::Float16, &[3, 2]);
        ReshapeKernel { allowzero: false }
            .execute(&[a.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_u16_bits(), bits);
    }

    #[test]
    fn reshape_bf16_preserves_element_bits() {
        let x = Owned::bf16(&[2, 2], &[1., -2., 3., 4.]);
        let mut out = Owned::zeros(nxrt_ir::DataType::BFloat16, &[4]);
        ReshapeKernel { allowzero: false }
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_u16_bits(), x.to_u16_bits());
    }

    #[test]
    fn reshape_contiguous_input_is_a_zero_copy_view() {
        let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let shape = Owned::i64(&[2], &[3, 2]);
        let view = ReshapeKernel { allowzero: false }
            .view_outputs(&[a.view(), shape.view()], &[vec![3, 2]], 1)
            .expect("contiguous reshape should be a view")
            .pop()
            .unwrap();
        assert_eq!(view.input_index, 0);
        assert_eq!(view.shape, [3, 2]);
        assert_eq!(view.strides, [2, 1]);
        assert_eq!(view.byte_offset, 0);
    }

    #[test]
    fn reshape_shape_resolution_matches_onnx_rules() {
        let data = Owned::zeros_f32(&[2, 3, 4]);
        let kernel = ReshapeKernel { allowzero: false };
        let shape = Owned::i64(&[2], &[0, -1]);
        assert_eq!(
            kernel
                .view_outputs(&[data.view(), shape.view()], &[vec![2, 12]], 1)
                .unwrap()[0]
                .shape,
            [2, 12]
        );
        for target in [[-1, -1], [4, 2]] {
            let shape = Owned::i64(&[2], &target);
            assert!(
                kernel
                    .view_outputs(&[data.view(), shape.view()], &[], 1)
                    .is_none()
            );
        }

        let empty = Owned::zeros_f32(&[0, 3]);
        let target = Owned::i64(&[2], &[0, 3]);
        assert_eq!(
            ReshapeKernel { allowzero: true }
                .view_outputs(&[empty.view(), target.view()], &[vec![0, 3]], 1)
                .unwrap()[0]
                .shape,
            [0, 3]
        );
    }
}
