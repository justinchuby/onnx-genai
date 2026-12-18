//! Host byte movement for a tensor expanded to an already resolved shape.

use nxrt_ir::compute_contiguous_strides;

use crate::{EpError, Result, TensorMut, TensorView};

use super::host::{
    checked_dense_byte_len, elem_offset, elem_size, next_index, to_dense_bytes,
    validate_host_output, write_dense_bytes,
};

/// Broadcast one fixed-width Host view into a caller-provided output.
///
/// The output carries the resolved broadcast shape. Overlapping or strided
/// input is snapshotted before writes. Dense disjoint buffers copy in runs
/// along the longest preserved contiguous suffix.
///
/// # Safety
/// If validation succeeds and data are accessed, each view must have live
/// Host backing covering all of its strided element addresses. The input
/// elements must be initialized and readable, the output elements writable,
/// and no concurrent access may conflict with the copy. The views themselves
/// may overlap. Rejected and empty views are never dereferenced.
pub unsafe fn copy_expanded(input: &TensorView<'_>, output: &mut TensorMut<'_>) -> Result<()> {
    if !input.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Expand: input is on non-host-accessible device {:?}; transfer it to Host before expanding",
                input.device
            ),
        });
    }

    input.validate()?;
    validate_host_output("Expand", output)?;
    if input.dtype != output.dtype {
        return Err(EpError::KernelFailed(format!(
            "Expand: output dtype {:?} must match input dtype {:?}",
            output.dtype, input.dtype
        )));
    }
    let width = elem_size(input.dtype)?;
    let out_shape = output.shape;
    let incompatible = || {
        EpError::KernelFailed(format!(
            "Expand: input shape {:?} not broadcastable to {out_shape:?}",
            input.shape
        ))
    };
    let lead = out_shape
        .len()
        .checked_sub(input.shape.len())
        .ok_or_else(incompatible)?;
    let input_steps = compute_contiguous_strides(input.shape)?;
    let mut steps = vec![0; out_shape.len()];
    for ((&src, &dst), (&step, out_step)) in input
        .shape
        .iter()
        .zip(&out_shape[lead..])
        .zip(input_steps.iter().zip(&mut steps[lead..]))
    {
        if src == dst {
            *out_step = step;
        } else if src != 1 {
            return Err(incompatible());
        }
    }
    if out_shape.contains(&0) {
        return Ok(());
    }

    let (_, in_bytes) = checked_dense_byte_len(input.shape, width)?;
    let (_, out_bytes) = checked_dense_byte_len(out_shape, width)?;
    let contiguous = output.is_contiguous();
    let src = input.data_ptr::<u8>();
    let dst = output.data_ptr_mut::<u8>();
    let borrowed = input.is_contiguous()
        && contiguous
        && src
            .addr()
            .checked_add(in_bytes)
            .zip(dst.addr().checked_add(out_bytes))
            .is_some_and(|(src_end, dst_end)| src_end <= dst.addr() || dst_end <= src.addr());
    let owned;
    let source = if borrowed {
        // SAFETY: the validated Host input spans in_bytes; the checked address
        // ranges are disjoint, so writes cannot alias this slice.
        unsafe { std::slice::from_raw_parts(src, in_bytes) }
    } else {
        owned = to_dense_bytes(input)?;
        &owned
    };

    let mut outer = out_shape.len();
    let mut run = 1usize;
    while outer != 0 && steps[outer - 1] == run as i64 {
        outer -= 1;
        run *= out_shape[outer];
    }
    let run_bytes = run * width;
    let fill = |dst: *mut u8| {
        let mut index = vec![0; outer];
        let mut written = 0;
        loop {
            let offset = elem_offset(&steps[..outer], &index) as usize * width;
            // SAFETY: offsets visit valid broadcast coordinates and whole
            // contiguous runs. Source and destination are disjoint, and the
            // caller supplies the proven dense destination or owned scratch.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source.as_ptr().add(offset),
                    dst.add(written),
                    run_bytes,
                );
            }
            written += run_bytes;
            if outer == 0 || !next_index(&out_shape[..outer], &mut index) {
                break;
            }
        }
    };
    if contiguous {
        fill(dst);
        Ok(())
    } else {
        let mut scratch = Vec::new();
        scratch.try_reserve_exact(out_bytes).map_err(|error| {
            EpError::KernelFailed(format!(
                "Expand: cannot stage {out_bytes} Host bytes for strided output {out_shape:?}: {error}; reduce the output shape"
            ))
        })?;
        scratch.resize(out_bytes, 0);
        fill(scratch.as_mut_ptr());
        write_dense_bytes(output, &scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeviceId, DevicePtr, DevicePtrMut};
    use nxrt_ir::DataType;

    #[test]
    fn expand_overlap_snapshots_source_before_writing() {
        let mut dense = [11_i32, 22, -1, -1, -1];
        let raw = dense.as_mut_ptr();
        let input = TensorView::new(
            DevicePtr(raw.cast()),
            DataType::Int32,
            &[1, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        let mut output = TensorMut::new(
            DevicePtrMut(raw.wrapping_add(1).cast()),
            DataType::Int32,
            &[2, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        // SAFETY: Both ranges lie in the live array and only this call accesses
        // it. Writing the first output overlaps a source lane needed later.
        unsafe { copy_expanded(&input, &mut output) }.unwrap();
        assert_eq!(dense, [11, 11, 22, 11, 22]);

        let mut backing = [11_i32, -1, 22, -1, -1, -1, -1];
        let raw = backing.as_mut_ptr();
        let input = TensorView::new(
            DevicePtr(raw.cast()),
            DataType::Int32,
            &[1, 2],
            &[4, 2],
            DeviceId::cpu(),
        );
        let mut output = TensorMut::new(
            DevicePtrMut(raw.wrapping_add(1).cast()),
            DataType::Int32,
            &[2, 2],
            &[4, 1],
            DeviceId::cpu(),
        );
        // SAFETY: All strided element addresses are within the live stack
        // array. The source is initialized, and only this call accesses it.
        unsafe { copy_expanded(&input, &mut output) }.unwrap();
        assert_eq!(backing, [11, 11, 22, -1, -1, 11, 22]);
    }
}
