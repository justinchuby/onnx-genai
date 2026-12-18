//! Host byte movement for tiling an already resolved tensor layout.

use crate::{EpError, Result, TensorMut, TensorView};

use super::host::{
    checked_dense_byte_len, elem_size, to_dense_bytes, validate_host_output, write_dense_bytes,
};

/// Tile fixed-width elements into the resolved output, preserving their bytes.
///
/// # Safety
/// If validation succeeds and data are accessed, the strided element
/// addresses must have live Host backing. Input elements must be initialized
/// and readable, output elements writable, and concurrent access must not
/// conflict. Input and output may overlap.
pub unsafe fn copy_tiled(
    input: &TensorView<'_>,
    repeats: &[usize],
    output: &mut TensorMut<'_>,
) -> Result<()> {
    if !input.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Tile: input tensor is on non-host device {:?}; transfer it to Host first",
                input.device
            ),
        });
    }
    input.validate()?;
    validate_host_output("Tile", output)?;
    if output.dtype != input.dtype {
        return Err(EpError::KernelFailed(format!(
            "Tile: output dtype {:?} must match input dtype {:?}",
            output.dtype, input.dtype
        )));
    }
    let width = elem_size(input.dtype)?;
    let out_shape = output.shape;
    let rank = input.shape.len();
    if out_shape.len() != rank || repeats.len() != rank {
        return Err(EpError::KernelFailed(format!(
            "Tile: input, repeats, and output must have the same rank; got {rank}, {} and {}",
            repeats.len(),
            out_shape.len()
        )));
    }
    for (axis, ((&out, &extent), &repeat)) in
        out_shape.iter().zip(input.shape).zip(repeats).enumerate()
    {
        let expected = extent.checked_mul(repeat).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Tile: output dimension overflow on axis {axis} ({extent} * {repeat}); reduce repeats or input shape"
            ))
        })?;
        if out != expected {
            return Err(EpError::KernelFailed(format!(
                "Tile: output shape {out_shape:?} does not match expected extent {expected} on axis {axis} (input {extent} * repeat {repeat})"
            )));
        }
    }
    if out_shape.contains(&0) {
        return Ok(());
    }
    let (_, in_bytes) = checked_dense_byte_len(input.shape, width)?;
    let (_, out_bytes) = checked_dense_byte_len(out_shape, width)?;

    // Coalesce the trailing unreplicated axes into one contiguous run.
    let mut extents = Vec::with_capacity(rank);
    let mut factors = Vec::with_capacity(rank);
    let mut output_extents = Vec::with_capacity(rank);
    for ((&extent, &repeat), &out) in input.shape.iter().zip(repeats).zip(out_shape) {
        if extent != 1 || repeat != 1 {
            extents.push(extent);
            factors.push(repeat);
            output_extents.push(out);
        }
    }
    let active = factors
        .iter()
        .rposition(|&r| r != 1)
        .map_or(0, |axis| axis + 1);
    let unit_bytes = extents[active..].iter().product::<usize>() * width;
    let mut input_steps = vec![unit_bytes; active];
    let mut output_steps = vec![unit_bytes; active];
    for axis in (1..active).rev() {
        input_steps[axis - 1] = input_steps[axis] * extents[axis];
        output_steps[axis - 1] = output_steps[axis] * output_extents[axis];
    }

    let contiguous = output.is_contiguous();
    let input_ptr = input.data_ptr::<u8>();
    let output_ptr = output.data_ptr_mut::<u8>();
    let disjoint = input_ptr
        .addr()
        .checked_add(in_bytes)
        .zip(output_ptr.addr().checked_add(out_bytes))
        .is_some_and(|(input_end, output_end)| {
            input_end <= output_ptr.addr() || output_end <= input_ptr.addr()
        });
    let snapshot;
    let src = if input.is_contiguous() && (!contiguous || disjoint) {
        input_ptr
    } else {
        snapshot = to_dense_bytes(input)?;
        snapshot.as_ptr()
    };
    let fill = |dst| {
        // SAFETY: src is dense and disjoint from dst. The caller selects either
        // the validated contiguous destination or an owned scratch allocation.
        unsafe {
            tile_dense(
                src,
                dst,
                &extents[..active],
                &factors[..active],
                &input_steps,
                &output_steps,
                unit_bytes,
            );
        }
    };
    if contiguous {
        fill(output_ptr);
        Ok(())
    } else {
        let mut scratch = Vec::new();
        scratch.try_reserve_exact(out_bytes).map_err(|error| {
            EpError::KernelFailed(format!(
                "Tile: cannot stage {out_bytes} Host bytes for strided output: {error}; reduce repeats"
            ))
        })?;
        scratch.resize(out_bytes, 0);
        fill(scratch.as_mut_ptr());
        write_dense_bytes(output, &scratch)
    }
}

/// # Safety
/// The first run is initialized and all `repeat` adjacent runs are writable.
unsafe fn replicate(dst: *mut u8, run_bytes: usize, repeat: usize) {
    let end = run_bytes * repeat;
    let mut written = run_bytes;
    while written < end {
        let chunk = written.min(end - written);
        // SAFETY: The existing prefix is initialized and disjoint from this
        // write, which extends the prefix by at most its previous length.
        unsafe { std::ptr::copy_nonoverlapping(dst, dst.add(written), chunk) };
        written += chunk;
    }
}

/// # Safety
/// The dense buffers must be disjoint and cover these exact active shapes.
unsafe fn tile_dense(
    src: *const u8,
    dst: *mut u8,
    extents: &[usize],
    repeats: &[usize],
    input_steps: &[usize],
    output_steps: &[usize],
    unit_bytes: usize,
) {
    let rank = extents.len();
    if rank == 0 {
        // SAFETY: No active axis remains; the backing spans this single run.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, unit_bytes) };
        return;
    }
    let mut coords = vec![0; rank];
    let mut sources = vec![src; rank];
    let mut destinations = vec![dst; rank];
    let mut axis = 0;
    loop {
        if axis + 1 < rank {
            coords[axis] = 0;
            sources[axis + 1] = sources[axis];
            destinations[axis + 1] = destinations[axis];
            axis += 1;
            continue;
        }
        let run_bytes = extents[axis] * output_steps[axis];
        // SAFETY: The deepest input axis is one dense run of valid elements.
        unsafe {
            std::ptr::copy_nonoverlapping(sources[axis], destinations[axis], run_bytes);
            replicate(destinations[axis], run_bytes, repeats[axis]);
        }
        loop {
            if axis == 0 {
                return;
            }
            axis -= 1;
            coords[axis] += 1;
            if coords[axis] < extents[axis] {
                // SAFETY: The coordinate selects one in-bounds sub-run of this axis.
                unsafe {
                    sources[axis + 1] = sources[axis].add(coords[axis] * input_steps[axis]);
                    destinations[axis + 1] =
                        destinations[axis].add(coords[axis] * output_steps[axis]);
                }
                axis += 1;
                break;
            }
            // SAFETY: All sub-runs in the first repetition have been initialized.
            unsafe {
                replicate(
                    destinations[axis],
                    extents[axis] * output_steps[axis],
                    repeats[axis],
                );
            }
        }
    }
}
