//! `Compress` selection along an optional axis.

use std::borrow::Cow;
use std::ops::Range;

use onnx_runtime_ep_api::{
    EpError, HostKernelData, HostKernelInput, HostKernelOutput, Kernel, KernelFactory, Result,
    TensorMut, TensorView,
};
use onnx_runtime_ir::{Attribute, DataType, Node, checked_numel};

use super::{check_arity, elem_size, to_dense_bytes, view_may_overlap_output, write_dense_bytes};

fn error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("Compress: {detail}"))
}

pub struct CompressKernel {
    axis: Option<i64>,
}

pub struct CompressFactory;

impl KernelFactory for CompressFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(CompressKernel {
            axis: node.attr("axis").and_then(Attribute::as_int),
        }))
    }
}

struct Selection {
    shape: Vec<usize>,
    axis_len: usize,
    selected: Vec<usize>,
    outer: usize,
    inner: usize,
    count: usize,
}

impl Selection {
    fn ranges(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        // Avoid walking logical blocks when a zero dimension leaves no data to move.
        let outer = if self.count == 0 { 0 } else { self.outer };
        (0..outer).flat_map(move |outer| {
            self.selected.iter().map(move |&index| {
                let start = (outer * self.axis_len + index) * self.inner;
                start..start + self.inner
            })
        })
    }
}

impl CompressKernel {
    fn selection(&self, shape: &[usize], condition: &[u8]) -> Result<Selection> {
        let numel = |dims: &[usize]| {
            checked_numel(dims).ok_or_else(|| {
                error(format!(
                    "shape {shape:?} overflows addressable element count"
                ))
            })
        };
        let (mut output, axis) = match self.axis {
            Some(requested) => {
                let rank = shape.len();
                let Some(axis) = super::try_resolve_axis(requested, rank) else {
                    return Err(error(format!(
                        "axis {requested} is outside [-{rank}, {rank}); supply an axis within the input rank"
                    )));
                };
                (shape.to_vec(), axis)
            }
            None => (vec![numel(shape)?], 0),
        };
        let axis_len = output[axis];
        let selected: Vec<_> = condition
            .iter()
            .take(axis_len)
            .enumerate()
            .filter_map(|(index, &keep)| (keep != 0).then_some(index))
            .collect();
        output[axis] = selected.len();
        let count = numel(&output)?;
        let (outer, inner) = if count == 0 {
            (0, 0)
        } else {
            numel(shape)?;
            (numel(&output[..axis])?, numel(&output[axis + 1..])?)
        };
        Ok(Selection {
            shape: output,
            axis_len,
            selected,
            outer,
            inner,
            count,
        })
    }
}

impl Kernel for CompressKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Compress", inputs, outputs, 2, 2, 1)?;
        let input = &inputs[0];
        let condition = &inputs[1];
        let output = &mut outputs[0];
        input.validate()?;
        condition.validate()?;
        output.validate()?;
        if !input.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Compress: input 0 is on non-host device {:?}; transfer it to CPU first",
                    input.device
                ),
            });
        }
        if !condition.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Compress: condition input 1 is on non-host device {:?}; transfer it to CPU first",
                    condition.device
                ),
            });
        }
        if !output.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Compress: output 0 is on non-host device {:?}; allocate the output on CPU",
                    output.device
                ),
            });
        }
        if condition.dtype != DataType::Bool || condition.shape.len() != 1 {
            return Err(error("condition must be a one-dimensional Bool tensor"));
        }
        if output.dtype != input.dtype {
            return Err(error("output dtype must match input dtype"));
        }

        let selection = self.selection(input.shape, &to_dense_bytes(condition)?)?;
        if output.shape != selection.shape {
            return Err(error(
                "output shape does not match the selected condition elements",
            ));
        }

        let element_size = elem_size(input.dtype)?;
        if selection.count == 0 {
            return Ok(());
        }
        let byte_count = selection
            .count
            .checked_mul(element_size)
            .ok_or_else(|| error("output shape overflows addressable bytes"))?;
        let in_elems = checked_numel(input.shape)
            .ok_or_else(|| error("input shape overflows addressable element count"))?;
        let in_bytes = in_elems
            .checked_mul(element_size)
            .ok_or_else(|| error("input shape overflows addressable bytes"))?;

        let mut staged: Vec<u8> = Vec::new();
        let direct_out;
        {
            let disjoint = !view_may_overlap_output(input, output);
            let src_cow: Cow<'_, [u8]> = if input.is_contiguous()
                && in_bytes <= isize::MAX as usize
                && (input.data.0 as usize)
                    .checked_add(input.byte_offset)
                    .and_then(|s| s.checked_add(in_bytes))
                    .is_some()
                && disjoint
            {
                // SAFETY: validated contiguous host buffer disjoint from `output`.
                Cow::Borrowed(unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), in_bytes)
                })
            } else {
                Cow::Owned(to_dense_bytes(input)?)
            };

            direct_out = output.is_contiguous()
                && byte_count <= isize::MAX as usize
                && (output.data.0 as usize)
                    .checked_add(output.byte_offset)
                    .and_then(|s| s.checked_add(byte_count))
                    .is_some()
                && (disjoint || matches!(src_cow, Cow::Owned(_)));

            let dst_ptr = if direct_out {
                output.data_ptr_mut::<u8>()
            } else {
                staged.try_reserve_exact(byte_count).map_err(|_| {
                    error(format!(
                        "failed to allocate {byte_count} output bytes; reduce input size"
                    ))
                })?;
                staged.as_mut_ptr()
            };

            let src_ptr = src_cow.as_ptr();
            let mut write_off = 0usize;
            for range in selection.ranges() {
                let run_bytes = (range.end - range.start) * element_size;
                // SAFETY: disjoint validated source and destination regions.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_ptr.add(range.start * element_size),
                        dst_ptr.add(write_off),
                        run_bytes,
                    );
                }
                write_off += run_bytes;
            }
            if !direct_out {
                // SAFETY: loop wrote `write_off == byte_count` bytes.
                unsafe { staged.set_len(byte_count) };
            }
        }
        if direct_out {
            return Ok(());
        }
        write_dense_bytes(output, &staged)
    }

    fn execute_managed_host(
        &self,
        inputs: &[HostKernelInput<'_>],
    ) -> Result<Vec<HostKernelOutput>> {
        let [HostKernelInput::Strings(input), condition] = inputs else {
            return Err(error(
                "expected managed tensor(string) data and a one-dimensional Bool condition",
            ));
        };
        let HostKernelInput::Bool {
            shape: [len],
            bytes,
        } = condition
        else {
            return Err(error("condition must be a one-dimensional Bool tensor"));
        };
        if *len != bytes.len() {
            return Err(error(format!(
                "condition shape [{len}] requires {len} Bool bytes, got {}",
                bytes.len()
            )));
        }
        if checked_numel(input.shape) != Some(input.values.len()) {
            return Err(error(format!(
                "input shape {:?} does not match the supplied {} strings; provide one string per element",
                input.shape,
                input.values.len()
            )));
        }
        let selection = self.selection(input.shape, bytes)?;
        let mut strings = Vec::with_capacity(selection.count);
        for range in selection.ranges() {
            strings.extend_from_slice(&input.values[range]);
        }
        Ok(vec![HostKernelOutput {
            shape: selection.shape,
            data: HostKernelData::Strings(strings),
        }])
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
    fn selects_axis_zero() {
        let input = Owned::i32(&[3, 2], &[1, 2, 3, 4, 5, 6]);
        let condition = Owned::bool_(&[3], &[true, false, true]);
        let mut out = Owned::zeros(DataType::Int32, &[2, 2]);
        CompressKernel { axis: Some(0) }
            .execute(&[input.view(), condition.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i32(), vec![1, 2, 5, 6]);
    }

    #[test]
    fn selects_negative_axis_with_short_condition() {
        let input = Owned::i32(&[2, 3], &[1, 2, 3, 4, 5, 6]);
        let condition = Owned::bool_(&[2], &[false, true]);
        let mut out = Owned::zeros(DataType::Int32, &[2, 1]);
        CompressKernel { axis: Some(-1) }
            .execute(&[input.view(), condition.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i32(), vec![2, 5]);
    }

    #[test]
    fn omitting_axis_flattens_before_selection() {
        let input = Owned::i32(&[2, 2], &[1, 2, 3, 4]);
        let condition = Owned::bool_(&[4], &[false, true, false, true]);
        let mut out = Owned::zeros(DataType::Int32, &[2]);
        CompressKernel { axis: None }
            .execute(&[input.view(), condition.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i32(), vec![2, 4]);
    }
    #[test]
    fn compress_bf16_preserves_element_bits() {
        let x = Owned::bf16(&[3], &[1., -2., 3.]);
        let c = Owned::bool_(&[3], &[true, false, true]);
        let mut out = Owned::zeros(DataType::BFloat16, &[2]);
        CompressKernel { axis: Some(0) }
            .execute(&[x.view(), c.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            out.to_u16_bits(),
            vec![x.to_u16_bits()[0], x.to_u16_bits()[2]]
        );
    }

    #[test]
    fn compress_host_validation_uninit_and_aliased_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use std::mem::MaybeUninit;

        let gpu_x = TensorView::new(
            DevicePtr(std::ptr::NonNull::<i32>::dangling().as_ptr().cast()),
            DataType::Int32,
            &[3, 2],
            &[2, 1],
            DeviceId::cuda(0),
        );
        let cond = Owned::bool_(&[3], &[true, false, true]);
        let mut out = Owned::zeros(DataType::Int32, &[2, 2]);
        assert!(
            CompressKernel { axis: Some(0) }
                .execute(&[gpu_x, cond.view()], &mut [out.view_mut()])
                .unwrap_err()
                .to_string()
                .contains("non-host")
        );

        // Truly uninitialized direct output write.
        let x = Owned::i32(&[3, 2], &[10, 20, 30, 40, 50, 60]);
        let mut uninit: [MaybeUninit<i32>; 4] = [MaybeUninit::uninit(); 4];
        let mut out_u = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Int32,
            &[2, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        CompressKernel { axis: Some(0) }
            .execute(&[x.view(), cond.view()], std::slice::from_mut(&mut out_u))
            .unwrap();
        let got: Vec<i32> = uninit.iter().map(|s| unsafe { s.assume_init() }).collect();
        assert_eq!(got, vec![10, 20, 50, 60]);

        // Same-buffer input/output alias stages cleanly under Miri Stacked Borrows.
        let mut alias = [10i32, 20, 30, 40, 50, 60];
        let base = alias.as_mut_ptr();
        let iv = TensorView::new(
            DevicePtr(base.cast_const().cast()),
            DataType::Int32,
            &[3, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Int32,
            &[2, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        CompressKernel { axis: Some(0) }
            .execute(&[iv, cond.view()], std::slice::from_mut(&mut ov))
            .unwrap();
        assert_eq!(&alias[..4], &[10, 20, 50, 60]);
    }
}
