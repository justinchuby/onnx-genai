//! `Shape`: return the input tensor's dimensions as a 1-D `int64` tensor
//! (`docs/architecture/ORT2.md` §4.4).
//!
//! Opset-15 added the optional `start`/`end` attributes, which select a
//! (possibly negative-indexed) slice of the dim list; when omitted the full
//! shape vector is returned. It reads no element data — only the input view's
//! shape metadata — and is therefore dtype-agnostic. The start/end clamping
//! mirrors the shape-inference handler (`data_ops::shape`) so the kernel's
//! output length always matches the executor's pre-sized buffer.

use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::check_arity;
use crate::dtype::{output_direct_write_eligible_typed, validate_host_output, write_dense};

/// Stateless Shape kernel carrying the resolved `start`/`end` attributes.
pub struct ShapeKernel {
    /// Raw `start` attribute (default `0`); negative indexes from the end.
    start: i64,
    /// Raw `end` attribute (`None` → up to and including the last dim).
    end: Option<i64>,
}

/// Factory for [`ShapeKernel`], reading the opset-15 `start`/`end` attributes.
pub struct ShapeFactory;

impl KernelFactory for ShapeFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let start = match node.attr("start") {
            None => 0,
            Some(Attribute::Int(v)) => *v,
            Some(_) => {
                return Err(EpError::KernelFailed(
                    "Shape: `start` attribute must be an integer".into(),
                ));
            }
        };
        let end = match node.attr("end") {
            None => None,
            Some(Attribute::Int(v)) => Some(*v),
            Some(_) => {
                return Err(EpError::KernelFailed(
                    "Shape: `end` attribute must be an integer".into(),
                ));
            }
        };
        Ok(Box::new(ShapeKernel { start, end }))
    }
}

impl Kernel for ShapeKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Shape", inputs, outputs, 1, 1, 1)?;
        // `Shape` reads only `inputs[0].shape` metadata, so `inputs[0]` may live on
        // any device while `outputs[0]` must be valid host-accessible Int64 storage.
        inputs[0].validate()?;
        validate_host_output("Shape", &outputs[0])?;
        if outputs[0].dtype != DataType::Int64 {
            return Err(EpError::KernelFailed(format!(
                "Shape: output must be Int64, got {:?}",
                outputs[0].dtype
            )));
        }
        let shape = inputs[0].shape;
        let rank = i64::try_from(shape.len()).map_err(|_| {
            EpError::KernelFailed(format!("Shape: input rank {} overflows i64", shape.len()))
        })?;
        // Clamp a (possibly negative) index into `[0, rank]`, matching the
        // shape-inference handler.
        let clamp = |v: i64| -> usize {
            let v = if v < 0 { v.saturating_add(rank) } else { v };
            v.clamp(0, rank) as usize
        };
        let start = clamp(self.start);
        let end = clamp(self.end.unwrap_or(rank));
        let dims = shape.get(start..end.max(start)).unwrap_or(&[]);
        if outputs[0].shape != [dims.len()] {
            return Err(EpError::KernelFailed(format!(
                "Shape: output shape {:?} must be [{}]",
                outputs[0].shape,
                dims.len()
            )));
        }
        if dims.is_empty() {
            return Ok(());
        }
        // Validate all dimensions fit in `i64` before writing any output bytes.
        for &d in dims {
            if i64::try_from(d).is_err() {
                return Err(EpError::KernelFailed(format!(
                    "Shape: dimension {d} exceeds i64::MAX"
                )));
            }
        }
        if output_direct_write_eligible_typed::<i64>(&outputs[0], dims.len(), &[]) {
            // SAFETY: `output_direct_write_eligible_typed` proved aligned, contiguous
            // host Int64 storage of `dims.len()` slots; `Shape` reads no input buffer.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    outputs[0].data_ptr_mut::<MaybeUninit<i64>>(),
                    dims.len(),
                )
            };
            for (&d, slot) in dims.iter().zip(dst.iter_mut()) {
                slot.write((d as i64).to_le());
            }
            return Ok(());
        }
        let values: Vec<i64> = dims.iter().map(|&d| (d as i64).to_le()).collect();
        write_dense::<i64>(&mut outputs[0], &values)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    fn shape_kernel(start: i64, end: Option<i64>) -> ShapeKernel {
        ShapeKernel { start, end }
    }

    #[test]
    fn shape_of_3d_tensor() {
        let x = Owned::f32(&[2, 3, 4], &[0.0; 24]);
        let mut out = Owned::zeros(DataType::Int64, &[3]);
        shape_kernel(0, None)
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![2, 3, 4]);
    }

    #[test]
    fn shape_of_scalar_is_empty() {
        let x = Owned::f32(&[], &[7.0]);
        let mut out = Owned::zeros(DataType::Int64, &[0]);
        shape_kernel(0, None)
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), Vec::<i64>::new());
    }

    #[test]
    fn shape_start_end_slices_dims() {
        // start=0,end=1 → [batch]; the expanded-Attention decomposition relies
        // on this to extract single dims (BatchSize, QSeqLen, …).
        let x = Owned::f32(&[2, 3, 4, 8], &[0.0; 192]);
        let mut out = Owned::zeros(DataType::Int64, &[1]);
        shape_kernel(0, Some(1))
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![2]);
    }

    #[test]
    fn shape_negative_start_end() {
        // start=-2,end=-1 → the second-to-last dim only (QSeqLen/KVSeqLen).
        let x = Owned::f32(&[2, 3, 4, 8], &[0.0; 192]);
        let mut out = Owned::zeros(DataType::Int64, &[1]);
        shape_kernel(-2, Some(-1))
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![4]);
    }

    #[test]
    fn shape_start_only_to_end() {
        // start=1 with no end → all dims from index 1 onward.
        let x = Owned::f32(&[2, 3, 4], &[0.0; 24]);
        let mut out = Owned::zeros(DataType::Int64, &[2]);
        shape_kernel(1, None)
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![3, 4]);
    }

    #[test]
    fn shape_direct_uninit_host_and_shape_validation_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

        // Direct write into MaybeUninit<i64> even when input lives on a non-host device.
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2, 5, 7],
            &[35, 7, 1],
            DeviceId::cuda(0),
        );
        let mut uninit = [MaybeUninit::<i64>::uninit(); 3];
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Int64,
            &[3],
            &[1],
            DeviceId::cpu(),
        );
        shape_kernel(0, None)
            .execute(&[gpu_in], std::slice::from_mut(&mut ov))
            .unwrap();
        let raw_bytes = unsafe {
            std::slice::from_raw_parts(uninit.as_ptr().cast::<u8>(), 3 * std::mem::size_of::<i64>())
        };
        let decoded: Vec<i64> = raw_bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(decoded, [2, 5, 7]);

        // Wrong output rank ([1, 3] vs [3]) and non-host output rejected cleanly.
        let x = Owned::f32(&[2, 5, 7], &[0.0; 70]);
        let mut wrong_rank = Owned::zeros(DataType::Int64, &[1, 3]);
        assert!(
            shape_kernel(0, None)
                .execute(&[x.view()], &mut [wrong_rank.view_mut()])
                .is_err()
        );
        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<i64>::dangling().as_ptr().cast()),
            DataType::Int64,
            &[3],
            &[1],
            DeviceId::cuda(0),
        );
        assert!(
            shape_kernel(0, None)
                .execute(&[x.view()], std::slice::from_mut(&mut gpu_out))
                .is_err()
        );
    }
}
