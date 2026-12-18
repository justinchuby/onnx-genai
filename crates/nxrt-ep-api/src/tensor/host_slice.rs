//! Host byte movement for opset-10+ Slice.

use nxrt_ir::{checked_numel, compute_contiguous_strides};

use crate::kernel::check_arity;
use crate::slice::{slice_axes_steps, slice_plan};
use crate::{EpError, Result, TensorMut, TensorView};

use super::host::{
    checked_dense_byte_len, elem_size, next_index, to_dense_bytes, to_dense_i64, write_dense_bytes,
};

/// Execute a fixed-width slice with positional, optional `axes` and `steps`.
/// Dense disjoint inputs are borrowed; overlapping or strided inputs are
/// staged in logical order. The output must match the resolved slice shape.
///
/// # Safety
/// If bytes are accessed, input and output effective pointers must have
/// provenance for all addressed bytes within live Host storage. Inputs need
/// initialized bytes; the output only needs writable backing. Views may
/// overlap, but no other access may conflict with execution.
pub unsafe fn copy_slice(inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
    check_arity("Slice", inputs, outputs, 3, 5, 1)?;
    for (slot, input) in inputs.iter().enumerate() {
        if !input.is_absent() && !input.device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "Slice: input {slot} is on non-host-accessible device {:?}; transfer it to Host before slicing",
                input.device
            )));
        }
    }
    let output = &mut outputs[0];
    if !output.device.is_host_accessible() {
        return Err(EpError::KernelFailed(format!(
            "Slice: output 0 is on non-host-accessible device {:?}; allocate the result on Host",
            output.device
        )));
    }
    let input = &inputs[0];
    let width = elem_size(input.dtype)?;
    let shape = input.shape;
    let rank = shape.len();

    let starts = to_dense_i64(&inputs[1])?;
    let ends = to_dense_i64(&inputs[2])?;
    let optional = |slot: usize| {
        inputs
            .get(slot)
            .filter(|input| !input.is_absent())
            .map(to_dense_i64)
            .transpose()
    };
    let axes = optional(3)?;
    let steps = optional(4)?;
    let (axes, steps) = slice_axes_steps(starts.len(), axes.as_deref(), steps.as_deref());
    let plan = slice_plan(shape, &starts, &ends, &axes, &steps)?;
    let out_shape = plan.iter().map(|axis| axis.count).collect::<Vec<_>>();
    input.validate()?;
    output.validate()?;
    if output.dtype != input.dtype || output.shape != out_shape {
        return Err(EpError::KernelFailed(format!(
            "Slice: output {:?} {:?} must be {:?} {out_shape:?}; allocate the exact planned slice",
            output.dtype, output.shape, input.dtype,
        )));
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::{DeviceId, DevicePtr, DevicePtrMut};
        use nxrt_ir::DataType;

        #[test]
        fn reverse_slice_stages_overlapping_inputs_and_leaves_output_gaps_untouched() {
            let cpu = DeviceId::cpu();
            let mut storage = [1_i32, 2, 3, 4, 5, -99];
            let base = storage.as_mut_ptr();
            let starts = [4_i64];
            let ends = [i64::MIN];
            let steps = [-2_i64];
            let parameter = |values: &[i64; 1]| {
                TensorView::new(
                    DevicePtr(values.as_ptr().cast()),
                    DataType::Int64,
                    &[1],
                    &[1],
                    cpu,
                )
            };
            let inputs = [
                TensorView::new(DevicePtr(base.cast()), DataType::Int32, &[5], &[1], cpu),
                parameter(&starts),
                parameter(&ends),
                TensorView::absent(DataType::Int64),
                parameter(&steps),
            ];
            let output =
                TensorMut::new(DevicePtrMut(base.cast()), DataType::Int32, &[3], &[2], cpu);
            // SAFETY: all nonempty views have initialized input or writable
            // output backing for every element; only this call uses the storage.
            unsafe { copy_slice(&inputs, &mut [output]) }.unwrap();
            assert_eq!(storage, [5, 2, 3, 4, 1, -99]);
        }
    }
    let (_, out_bytes) = checked_dense_byte_len(&out_shape, width)?;
    if out_bytes == 0 {
        return Ok(());
    }
    let (_, in_bytes) = checked_dense_byte_len(shape, width)?;
    if in_bytes > isize::MAX as usize || out_bytes > isize::MAX as usize {
        return Err(EpError::KernelFailed(format!(
            "Slice: input {shape:?} ({in_bytes} bytes) or output {out_shape:?} ({out_bytes} bytes) exceeds the addressable Host extent; reduce dimensions"
        )));
    }
    let src = input.data_ptr::<u8>();
    let dst = output.data_ptr_mut::<u8>();
    let contiguous = output.is_contiguous();
    let borrowed = input.is_contiguous()
        && contiguous
        && src
            .addr()
            .checked_add(in_bytes)
            .zip(dst.addr().checked_add(out_bytes))
            .is_some_and(|(src_end, dst_end)| src_end <= dst.addr() || dst_end <= src.addr());
    let owned;
    let source = if borrowed {
        // SAFETY: the live dense input is validated and disjoint from the
        // destination. The caller supplies initialized backing.
        unsafe { std::slice::from_raw_parts(src, in_bytes) }
    } else {
        owned = to_dense_bytes(input)?;
        &owned
    };

    // A fully selected suffix, plus a unit-step slice on its preceding axis,
    // can be copied as one contiguous byte run.
    let mut suffix = rank;
    while suffix > 0 {
        let axis = plan[suffix - 1];
        if axis.start != 0 || axis.step != 1 || axis.count != shape[suffix - 1] {
            break;
        }
        suffix -= 1;
    }
    let strides = compute_contiguous_strides(shape)?;
    let suffix_elems = checked_numel(&shape[suffix..]).expect("nonempty suffix of checked input");
    let (outer, run, start) = if suffix > 0 && plan[suffix - 1].step == 1 {
        let axis = suffix - 1;
        (
            axis,
            plan[axis].count * suffix_elems,
            strides[axis] * plan[axis].start,
        )
    } else {
        (suffix, suffix_elems, 0)
    };
    let run_bytes = run * width;
    let fill = |destination: *mut u8| {
        let mut index = vec![0; outer];
        let mut written = 0;
        loop {
            let mut offset = start;
            for axis in 0..outer {
                offset += strides[axis] * (plan[axis].start + plan[axis].step * index[axis] as i64);
            }
            // SAFETY: plan bounds each run within source and visits exactly
            // out_bytes. The destination is either proven disjoint or scratch.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source.as_ptr().add(offset as usize * width),
                    destination.add(written),
                    run_bytes,
                );
            }
            written += run_bytes;
            if !next_index(&out_shape[..outer], &mut index) {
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
                "Slice: cannot stage {out_bytes} Host bytes for {out_shape:?}: {error}; reduce dimensions"
            ))
        })?;
        scratch.resize(out_bytes, 0);
        fill(scratch.as_mut_ptr());
        write_dense_bytes(output, &scratch)
    }
}
