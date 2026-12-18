//! Host byte movement for fixed-width Concat.

use nxrt_ir::{ViewElementRange, checked_numel, try_resolve_axis};

use crate::{EpError, Result, TensorMut, TensorView};

use super::host::{checked_dense_byte_len, elem_size, to_dense_bytes};

/// Join fixed-width Host tensors into a contiguous output, using slab copies
/// when possible. An overlapping input is snapshotted before any writes.
///
/// # Safety
/// If bytes are used, every effective pointer must have provenance for its
/// addressed byte range within live Host storage. Inputs are initialized and
/// the output is writable, not necessarily initialized. The views may
/// overlap, but no other accesses may conflict with the copy.
pub unsafe fn copy_concat(
    raw_axis: i64,
    inputs: &[TensorView<'_>],
    outputs: &mut [TensorMut<'_>],
) -> Result<()> {
    let ([first, ..], [output]) = (inputs, outputs) else {
        return Err(EpError::KernelFailed(
            "Concat: connect one or more Host inputs and allocate exactly one result".into(),
        ));
    };
    for (slot, input) in inputs.iter().enumerate() {
        if input.is_absent() || !input.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Concat: input {slot} is absent or on non-host device {:?}; bind the tensor in Host storage",
                    input.device
                ),
            });
        }
    }
    let rank = first.shape.len();
    if rank == 0 {
        return Err(EpError::KernelFailed(
            "Concat: input 0 is scalar (shape []); reshape it to rank 1 or higher before concatenating"
                .into(),
        ));
    }
    let axis = try_resolve_axis(raw_axis, rank).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "Concat: WHAT: axis {raw_axis} is out of range for input 0 shape {:?} (rank {rank}). WHY: concatenation requires an existing axis. HOW: supply a ranked tensor and an axis in [-{rank}, {rank}).",
            first.shape
        ))
    })?;
    if output.is_absent() || !output.device.is_host_accessible() {
        return Err(EpError::KernelFailed(format!(
            "Concat: output {:?} with shape {:?} is absent or on a non-host device; allocate a dense Host result",
            output.device, output.shape
        )));
    }
    output.validate().map_err(|error| {
        EpError::KernelFailed(format!(
            "Concat: invalid output view for shape {:?}: {error}; bind a valid contiguous Host result",
            output.shape
        ))
    })?;
    if !output.is_contiguous() {
        return Err(EpError::KernelFailed(format!(
            "Concat: output shape {:?} has noncontiguous strides {:?}; allocate the result in row-major order",
            output.shape, output.strides
        )));
    }
    let width = elem_size(output.dtype).map_err(|error| {
        EpError::KernelFailed(format!(
            "Concat: output {:?} has no fixed-width byte layout: {error}; bind a fixed-width result",
            output.dtype
        ))
    })?;
    let mut shape = first.shape.to_vec();
    shape[axis] = 0;
    for (slot, input) in inputs.iter().enumerate() {
        input.validate().map_err(|error| {
            EpError::InvalidTensorView {
                reason: format!(
                    "Concat: invalid input {slot} view for shape {:?}: {error}; bind valid Host storage with matching shape and strides",
                    input.shape
                )
            }
        })?;
        if input.dtype != output.dtype {
            return Err(EpError::KernelFailed(format!(
                "Concat: input {slot} dtype {:?} differs from output {:?}; bind tensors of a single dtype",
                input.dtype, output.dtype
            )));
        }
        if input.shape.len() != rank
            || input
                .shape
                .iter()
                .zip(first.shape)
                .enumerate()
                .any(|(dim, (given, expected))| dim != axis && given != expected)
        {
            return Err(EpError::KernelFailed(format!(
                "Concat: WHAT: input {slot} shape {:?} is incompatible with input 0 shape {:?} on axis {axis}. WHY: ranks and non-concat dimensions must match. HOW: reshape input {slot} before concatenating.",
                input.shape, first.shape
            )));
        }
        shape[axis] = shape[axis].checked_add(input.shape[axis]).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Concat: axis {axis} overflows after input {slot} shape {:?}; reduce the input extents",
                input.shape
            ))
        })?;
    }
    if output.shape != shape {
        return Err(EpError::KernelFailed(format!(
            "Concat: output shape {:?} must be {shape:?} on axis {axis}; allocate the exact result shape",
            output.shape
        )));
    }
    let (_, bytes) = checked_dense_byte_len(&shape, width)?;
    if bytes == 0 {
        return Ok(());
    }
    let dst = output.data_ptr_mut::<u8>();
    let dst_end = dst.addr().checked_add(bytes).filter(|_| bytes <= isize::MAX as usize).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "Concat: output shape {shape:?} exceeds the addressable Host byte range; reduce the dimensions"
        ))
    })?;
    let outer = checked_numel(&shape[..axis]).expect("prefix of nonempty checked shape");
    let inner = checked_numel(&shape[axis + 1..]).expect("suffix of nonempty checked shape");
    let inner_bytes = inner * width;

    let mut snapshots = Vec::with_capacity(inputs.len());
    for input in inputs {
        let Some(range) = ViewElementRange::new(input.shape, input.strides).map_err(|error| {
            EpError::InvalidTensorView {
                reason: format!(
                    "Concat: invalid strides for {:?}: {error}; bind an addressable input",
                    input.shape
                ),
            }
        })?
        else {
            snapshots.push(None);
            continue;
        };
        let bounded = |offset: i128| {
            offset
                .checked_mul(width as i128)
                .and_then(|offset| isize::try_from(offset).ok())
        };
        let (Some(lo), Some(hi)) = (bounded(range.minimum()), bounded(range.maximum())) else {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Concat: strided shape {:?} exceeds the Host byte range; bind an addressable input",
                    input.shape
                ),
            });
        };
        let start = input.data_ptr::<u8>().addr();
        let (lo, hi) = start.checked_add_signed(lo)
            .zip(start.checked_add_signed(hi).and_then(|end| end.checked_add(width)))
            .ok_or_else(|| EpError::InvalidTensorView {
                reason: format!("Concat: tensor {:?} overflows the Host address range; bind an addressable input", input.shape),
            })?;
        let disjoint = hi <= dst.addr() || dst_end <= lo;
        snapshots.push(if disjoint {
            None
        } else {
            Some(to_dense_bytes(input)?)
        });
    }

    let mut prefix = 0;
    for (input, snapshot) in inputs.iter().zip(&snapshots) {
        let extent = input.shape[axis];
        if extent == 0 {
            continue;
        }
        let slab_bytes = extent * inner_bytes;
        if snapshot.is_some() || input.is_contiguous() {
            let src = snapshot
                .as_ref()
                .map_or_else(|| input.data_ptr::<u8>(), |data| data.as_ptr());
            for row in 0..outer {
                let offset = (row * shape[axis] + prefix) * inner_bytes;
                // SAFETY: this source is disjoint from the destination and
                // its full, contiguous slab fits; output slabs are disjoint.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.add(row * slab_bytes),
                        dst.add(offset),
                        slab_bytes,
                    )
                };
            }
        } else {
            let src = input.data_ptr::<u8>();
            for row in 0..outer {
                let start = element_offset(row, &input.shape[..axis], &input.strides[..axis]);
                for index in 0..extent {
                    for column in 0..inner {
                        let offset = start
                            + index as i64 * input.strides[axis]
                            + element_offset(
                                column,
                                &input.shape[axis + 1..],
                                &input.strides[axis + 1..],
                            );
                        let from = (offset * width as i64) as isize;
                        let to = ((row * shape[axis] + prefix + index) * inner + column) * width;
                        // SAFETY: the strided source span is within the live
                        // allocation and disjoint from the output. Each
                        // logical input lane maps to exactly one output lane.
                        unsafe {
                            std::ptr::copy_nonoverlapping(src.offset(from), dst.add(to), width)
                        };
                    }
                }
            }
        }
        prefix += extent;
    }
    Ok(())
}

fn element_offset(mut flat: usize, shape: &[usize], strides: &[i64]) -> i64 {
    let mut offset = 0;
    for (&extent, &stride) in shape.iter().zip(strides).rev() {
        offset += (flat % extent) as i64 * stride;
        flat /= extent;
    }
    offset
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeviceId, DevicePtr, DevicePtrMut};
    use nxrt_ir::DataType;

    #[test]
    fn concat_snapshots_later_overlapping_inputs_before_the_first_slab() {
        let cpu = DeviceId::cpu();
        let prefix = [7_i32, 8];
        let mut storage = [1_i32, 2, -99, -99, -99];
        let ptr = storage.as_mut_ptr();
        let inputs = [
            TensorView::new(
                DevicePtr(prefix.as_ptr().cast()),
                DataType::Int32,
                &[2],
                &[1],
                cpu,
            ),
            TensorView::new(DevicePtr(ptr.cast()), DataType::Int32, &[2], &[-1], cpu)
                .with_byte_offset(size_of::<i32>()),
        ];
        let output = |ptr: *mut i32| {
            TensorMut::new(DevicePtrMut(ptr.cast()), DataType::Int32, &[4], &[1], cpu)
        };
        let mut separate = [-99_i32; 4];
        // SAFETY: all input and output extents lie in live, disjoint arrays.
        unsafe { copy_concat(0, &inputs, &mut [output(separate.as_mut_ptr())]) }.unwrap();
        assert_eq!(separate, [7, 8, 2, 1]);
        // SAFETY: the same inputs are still live, and the shifted input
        // and output lie within storage; the copy permits overlap.
        unsafe { copy_concat(0, &inputs, &mut [output(ptr)]) }.unwrap();
        assert_eq!(storage, [7, 8, 2, 1, -99]);
    }

    #[test]
    fn concat_rejects_bad_views_and_scalar_inputs_before_writing() {
        let cpu = DeviceId::cpu();
        let input = [7_i32, 8];
        let mut storage = [-99_i32; 4];
        let mut output = || {
            TensorMut::new(
                DevicePtrMut(storage.as_mut_ptr().cast()),
                DataType::Int32,
                &[4],
                &[1],
                cpu,
            )
        };
        let valid = TensorView::new(
            DevicePtr(input.as_ptr().cast()),
            DataType::Int32,
            &[2],
            &[1],
            cpu,
        );
        let wrong_strides = TensorView::new(
            DevicePtr(input.as_ptr().cast()),
            DataType::Int32,
            &[2],
            &[],
            cpu,
        );
        let scalar = TensorView::new(
            DevicePtr(input.as_ptr().cast()),
            DataType::Int32,
            &[],
            &[],
            cpu,
        );
        for (inputs, expected) in [
            ([valid, wrong_strides], "invalid input 1 view"),
            (
                [TensorView::absent(DataType::Int32), valid],
                "input 0 is absent",
            ),
            (
                [valid, TensorView::absent(DataType::Int32)],
                "input 1 is absent",
            ),
            ([scalar, valid], "reshape it to rank 1 or higher"),
        ] {
            // SAFETY: all views that pass layout/admission checks have
            // live Host storage. The rejected views are never accessed.
            let error = unsafe { copy_concat(0, &inputs, &mut [output()]) }.unwrap_err();
            let message = error.to_string();
            assert!(message.contains(expected), "{message}");
        }
        assert_eq!(storage, [-99; 4]);
    }
}
