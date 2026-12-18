//! Host byte copies for operations that change the shape but not element order.

use nxrt_ir::{ViewElementRange, checked_numel};

use crate::{EpError, Result, TensorMut, TensorView};

use super::host::{checked_dense_byte_len, elem_size, to_dense_bytes, write_dense_bytes};

/// Copy elements in logical order, preserving their storage bits.
///
/// The output carries the resolved shape. Contiguous aliases need no copy
/// when they have the same origin; strided overlap is staged before writes.
/// Packed types need contiguous views.
///
/// # Safety
/// If bytes are accessed, the effective pointers must have provenance for
/// their addressed bytes within live Host allocations. Input bytes must be
/// initialized; output bytes must be writable but need not be initialized.
/// The views may overlap, but no other access may conflict with the copy.
pub unsafe fn copy_shape_only(
    op: &str,
    input: &TensorView<'_>,
    output: &mut TensorMut<'_>,
) -> Result<()> {
    if input.dtype != output.dtype {
        return Err(EpError::KernelFailed(format!(
            "{op}: output dtype {:?} must match input dtype {:?}",
            output.dtype, input.dtype
        )));
    }
    input.validate()?;
    output.validate()?;
    if !input.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "{op}: input tensor is on non-host device {:?}; transfer it to CPU first",
                input.device
            ),
        });
    }
    if !output.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "{op}: output tensor is on non-host device {:?}; allocate the output on CPU",
                output.device
            ),
        });
    }
    let elements = |shape: &[usize]| {
        checked_numel(shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{op}: element count overflows for shape {shape:?}; reduce the dimensions"
            ))
        })
    };
    let len = elements(input.shape)?;
    if len != elements(output.shape)? {
        return Err(EpError::KernelFailed(format!(
            "{op}: input shape {:?} and output shape {:?} must have the same element count",
            input.shape, output.shape
        )));
    }
    if input.dtype.is_sub_byte() {
        if len == 0 {
            return Ok(());
        }
        if !input.is_contiguous() || !output.is_contiguous() {
            return Err(EpError::KernelFailed(format!(
                "{op}: packed {:?} storage requires contiguous input and output",
                input.dtype
            )));
        }
        let bytes = input.dtype.checked_storage_bytes(len).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{op}: packed {:?} storage size overflows for {len} elements; reduce the dimensions",
                input.dtype
            ))
        })?;
        check_copy_extent(op, input.shape, bytes)?;
        let src = input.data_ptr::<u8>();
        let dst = output.data_ptr_mut::<u8>();
        if !std::ptr::eq(src, dst) {
            // SAFETY: the caller provides contiguous byte backing. The two
            // ranges may overlap, which ptr::copy supports.
            unsafe { std::ptr::copy(src, dst, bytes) };
        }
        return Ok(());
    }

    let width = elem_size(input.dtype)?;
    let (_, bytes) = checked_dense_byte_len(input.shape, width)?;
    check_copy_extent(op, input.shape, bytes)?;
    if bytes == 0 {
        return Ok(());
    }
    let src = input.data_ptr::<u8>();
    let dst = output.data_ptr_mut::<u8>();
    if input.is_contiguous() && output.is_contiguous() {
        if std::ptr::eq(src, dst) {
            return Ok(());
        }
        if ranges_disjoint(src.addr(), src.addr().checked_add(bytes), dst.addr(), bytes) {
            // SAFETY: supplied contiguous Host backing is proven disjoint.
            unsafe { std::ptr::copy_nonoverlapping(src, dst, bytes) };
        } else {
            // SAFETY: supplied contiguous Host backing can overlap.
            unsafe { std::ptr::copy(src, dst, bytes) };
        }
        return Ok(());
    }

    let rank = input.shape.len();
    if output.is_contiguous()
        && rank <= 16
        && let Some(&cols) = input.shape.last()
        && input.strides.last() == Some(&1)
        && input.strides.iter().all(|&step| step >= 0)
        && ranges_disjoint(
            src.addr(),
            positive_strided_span(input, width, src.addr()),
            dst.addr(),
            bytes,
        )
    {
        let row_bytes = cols * width;
        let mut coords = [0; 16];
        for row in 0..(len / cols) {
            let offset = coords[..rank - 1]
                .iter()
                .zip(input.strides)
                .map(|(&index, &step)| index * step as usize)
                .sum::<usize>();
            // SAFETY: the row span is within the input, and the checked whole
            // source/destination spans are disjoint.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.add(offset * width),
                    dst.add(row * row_bytes),
                    row_bytes,
                );
            }
            super::host::next_index(&input.shape[..rank - 1], &mut coords[..rank - 1]);
        }
        return Ok(());
    }
    write_dense_bytes(output, &to_dense_bytes(input)?)
}

fn positive_strided_span(input: &TensorView<'_>, width: usize, origin: usize) -> Option<usize> {
    let elements = ViewElementRange::new(input.shape, input.strides)
        .ok()??
        .maximum();
    let last = usize::try_from(elements).ok()?.checked_add(1)?;
    let bytes = last.checked_mul(width)?;
    isize::try_from(bytes).ok()?;
    origin.checked_add(bytes)
}

fn check_copy_extent(op: &str, shape: &[usize], bytes: usize) -> Result<()> {
    if bytes > isize::MAX as usize {
        return Err(EpError::KernelFailed(format!(
            "{op}: shape {shape:?} needs {bytes} Host bytes, exceeding the addressable limit; reduce dimensions"
        )));
    }
    Ok(())
}

fn ranges_disjoint(src: usize, src_end: Option<usize>, dst: usize, bytes: usize) -> bool {
    src_end
        .zip(dst.checked_add(bytes))
        .is_some_and(|(src_end, dst_end)| src_end <= dst || dst_end <= src)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeviceId, DevicePtr, DevicePtrMut};
    use nxrt_ir::DataType;

    #[test]
    fn shape_only_copy_handles_strided_rows_and_shifted_overlap() {
        let cpu = DeviceId::cpu();
        let mut source = [1_i32, 2, -99, -99, 3, 4, -99];
        let mut destination = [-99_i32; 4];
        let ptr = source.as_mut_ptr();
        let input = TensorView::new(
            DevicePtr(ptr.cast()),
            DataType::Int32,
            &[2, 2],
            &[4, 1],
            cpu,
        );
        let output = |ptr: *mut i32| {
            TensorMut::new(DevicePtrMut(ptr.cast()), DataType::Int32, &[4], &[1], cpu)
        };
        // SAFETY: disjoint live Host arrays cover the views.
        unsafe { copy_shape_only("Reshape", &input, &mut output(destination.as_mut_ptr())) }
            .unwrap();
        assert_eq!(destination, [1, 2, 3, 4]);

        let mut shifted = output(ptr).with_byte_offset(3 * size_of::<i32>());
        // SAFETY: both strided input and shifted output fit in source.
        unsafe { copy_shape_only("Reshape", &input, &mut shifted) }.unwrap();
        assert_eq!(source, [1, 2, -99, 1, 2, 3, 4]);

        let mut dense = [-99_i32, 1, 2, 3, 4, -99, -99];
        let ptr = dense.as_mut_ptr();
        let input = TensorView::new(
            DevicePtr(ptr.cast()),
            DataType::Int32,
            &[2, 2],
            &[2, 1],
            cpu,
        )
        .with_byte_offset(size_of::<i32>());
        let mut shifted = output(ptr).with_byte_offset(2 * size_of::<i32>());
        // SAFETY: both contiguous views fit in the same live array.
        unsafe { copy_shape_only("Reshape", &input, &mut shifted) }.unwrap();
        assert_eq!(dense, [-99, 1, 1, 2, 3, 4, -99]);
    }
}
