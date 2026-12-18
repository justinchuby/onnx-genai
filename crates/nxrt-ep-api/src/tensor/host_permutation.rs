//! Portable byte permutation, with scheduling supplied by the provider.

use std::{borrow::Cow, mem::MaybeUninit};

use nxrt_ir::compute_contiguous_strides;

use crate::{EpError, Result, TensorMut, TensorView};

use super::host::{
    checked_dense_byte_len, elem_size, next_index, to_dense_bytes, write_dense_bytes,
};

/// Provider scheduling for disjoint output bands.
///
/// # Safety
/// `for_chunks` must partition the destination into disjoint runs of whole
/// chunks (except the final short chunk). Each callback receives its mutable
/// run and the index of its first chunk. Cover all bytes exactly once, write
/// only through the callback, and complete every call before returning or
/// unwinding.
/// If `units_per_chunk` returns a chunk size, it must be in `1..=units`.
pub unsafe trait PermutationSchedule {
    fn units_per_chunk(&self, units: usize, unit_bytes: usize) -> Option<usize>;

    fn for_chunks<F>(&self, dst: &mut [MaybeUninit<u8>], chunk_bytes: usize, copy: F)
    where
        F: Fn(usize, &mut [MaybeUninit<u8>]) + Sync;
}

/// Use the caller's thread without dispatching work to a worker pool.
pub struct Serial;

// SAFETY: Iteration is synchronous and covers the exact ordered disjoint chunks.
unsafe impl PermutationSchedule for Serial {
    fn units_per_chunk(&self, _: usize, _: usize) -> Option<usize> {
        None
    }

    fn for_chunks<F>(&self, dst: &mut [MaybeUninit<u8>], chunk_bytes: usize, copy: F)
    where
        F: Fn(usize, &mut [MaybeUninit<u8>]) + Sync,
    {
        for (index, chunk) in dst.chunks_mut(chunk_bytes).enumerate() {
            copy(index, chunk);
        }
    }
}

/// Materialize a permutation into a fixed-width Host output.
///
/// # Safety
/// If data are accessed, the strided views must cover live backing, with
/// initialized readable input and writable output. There may be overlap
/// between views, but not conflicting external access during the copy.
pub unsafe fn copy_permuted(
    input: &TensorView<'_>,
    output: &mut TensorMut<'_>,
    perm: &[usize],
    schedule: &impl PermutationSchedule,
) -> Result<()> {
    let rank = input.shape.len();
    if rank != perm.len() {
        return Err(EpError::KernelFailed(format!(
            "Transpose: perm rank {} != input rank {rank}",
            perm.len()
        )));
    }
    if input.dtype != output.dtype {
        return Err(EpError::KernelFailed(format!(
            "Transpose: output dtype {:?} must match input dtype {:?}",
            output.dtype, input.dtype
        )));
    }
    let mut seen = vec![false; rank];
    for &axis in perm {
        if axis >= rank || std::mem::replace(&mut seen[axis], true) {
            return Err(EpError::KernelFailed(format!(
                "Transpose: perm {perm:?} is not a permutation of 0..{rank}"
            )));
        }
    }
    let expected = || perm.iter().map(|&axis| input.shape[axis]);
    if !expected().eq(output.shape.iter().copied()) {
        return Err(EpError::KernelFailed(format!(
            "Transpose: output shape {:?}, expected {:?} for perm {perm:?}",
            output.shape,
            expected().collect::<Vec<_>>()
        )));
    }
    if !input.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Transpose: input tensor is on non-host device {:?}; transfer it to Host first",
                input.device
            ),
        });
    }
    input.validate()?;
    if !output.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Transpose: output tensor is on non-host device {:?}; allocate the output on Host",
                output.device
            ),
        });
    }
    output.validate()?;
    let width = elem_size(input.dtype)?;
    let (_, bytes) = checked_dense_byte_len(output.shape, width)?;
    if bytes == 0 {
        return Ok(());
    }
    if bytes > isize::MAX as usize {
        return Err(EpError::KernelFailed(format!(
            "Transpose: output shape {:?} needs {bytes} bytes, exceeding the addressable limit; reduce dimensions",
            output.shape
        )));
    }
    let contiguous = output.is_contiguous();
    let src = input.data_ptr::<u8>();
    let dst = output.data_ptr_mut::<MaybeUninit<u8>>();
    let disjoint = src
        .addr()
        .checked_add(bytes)
        .zip(dst.addr().checked_add(bytes))
        .is_some_and(|(src_end, dst_end)| src_end <= dst.addr() || dst_end <= src.addr());
    let source = if input.is_contiguous() && contiguous && disjoint {
        // SAFETY: Input is validated and its borrowed range is disjoint from dst.
        Cow::Borrowed(unsafe { std::slice::from_raw_parts(src, bytes) })
    } else {
        Cow::Owned(to_dense_bytes(input)?)
    };
    if contiguous {
        // SAFETY: The caller supplies this writable range; the source is
        // disjoint or staged, and the kernel initializes every destination byte.
        let dst = unsafe { std::slice::from_raw_parts_mut(dst, bytes) };
        return permute_bytes(&source, dst, input.shape, perm, width, schedule);
    }
    let mut scratch = Vec::new();
    scratch.try_reserve_exact(bytes).map_err(|error| {
        EpError::KernelFailed(format!(
            "Transpose: cannot stage {bytes} bytes for strided output {:?}: {error}",
            output.shape
        ))
    })?;
    scratch.resize_with(bytes, MaybeUninit::uninit);
    permute_bytes(&source, &mut scratch, input.shape, perm, width, schedule)?;
    // SAFETY: A successful permutation initializes every byte.
    let dense = unsafe { std::slice::from_raw_parts(scratch.as_ptr().cast::<u8>(), bytes) };
    write_dense_bytes(output, dense)
}

fn collapse(shape: &[usize], perm: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let axes: Vec<_> = perm
        .iter()
        .copied()
        .filter(|&axis| shape[axis] != 1)
        .collect();
    let mut input_order = axes.clone();
    input_order.sort_unstable();
    let mut groups: Vec<(usize, usize)> = Vec::new();
    for axis in axes {
        let index = input_order
            .binary_search(&axis)
            .expect("axis in permutation");
        if let Some((last, extent)) = groups.last_mut()
            && *last + 1 == index
        {
            *last = index;
            *extent *= shape[axis];
        } else {
            groups.push((index, shape[axis]));
        }
    }
    let mut ordered: Vec<_> = groups.iter().map(|&(last, _)| last).collect();
    ordered.sort_unstable();
    let mut out_shape = vec![0; ordered.len()];
    let perm = groups
        .into_iter()
        .map(|(last, extent)| {
            let index = ordered.binary_search(&last).expect("group in input order");
            out_shape[index] = extent;
            index
        })
        .collect();
    (out_shape, perm)
}

fn copy_bytes(dst: &mut [MaybeUninit<u8>], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    // SAFETY: Disjoint Rust slices span the same byte count.
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast(), src.len()) };
}

fn permute_bytes(
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
    shape: &[usize],
    perm: &[usize],
    width: usize,
    schedule: &impl PermutationSchedule,
) -> Result<()> {
    let (shape, perm) = collapse(shape, perm);
    let rank = shape.len();
    if perm.iter().copied().eq(0..rank) {
        copy_bytes(dst, src);
        return Ok(());
    }

    let split = perm
        .iter()
        .enumerate()
        .rposition(|(i, &axis)| i != axis)
        .expect("nonidentity permutation")
        + 1;
    if split < rank {
        let block = width * shape[split..].iter().product::<usize>();
        return scatter_blocks(
            src,
            dst,
            &shape[..split],
            &perm[..split],
            block,
            schedule,
            true,
        );
    }
    if rank == 2 {
        blocked_2d(src, dst, shape[0], shape[1], width, schedule);
        return Ok(());
    }
    if perm[..rank - 2].iter().copied().eq(0..rank - 2)
        && perm[rank - 2] == rank - 1
        && perm[rank - 1] == rank - 2
    {
        let (rows, cols) = (shape[rank - 2], shape[rank - 1]);
        let bytes = rows * cols * width;
        if let Some(chunk) = schedule.units_per_chunk(dst.len() / bytes, bytes) {
            schedule.for_chunks(dst, chunk * bytes, |index, band| {
                for (plane, output) in band.chunks_mut(bytes).enumerate() {
                    let offset = (index * chunk + plane) * bytes;
                    blocked_2d_band(&src[offset..offset + bytes], output, rows, cols, width, 0);
                }
            });
        } else {
            for (input, output) in src.chunks(bytes).zip(dst.chunks_mut(bytes)) {
                blocked_2d(input, output, rows, cols, width, schedule);
            }
        }
        return Ok(());
    }
    scatter_blocks(src, dst, &shape, &perm, width, schedule, false)
}

fn scatter_blocks(
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
    shape: &[usize],
    perm: &[usize],
    block: usize,
    schedule: &impl PermutationSchedule,
    parallel: bool,
) -> Result<()> {
    let output: Vec<_> = perm.iter().map(|&axis| shape[axis]).collect();
    let steps = compute_contiguous_strides(shape)?;
    let steps: Vec<_> = perm.iter().map(|&axis| steps[axis] as usize).collect();
    let copy = |mut first: usize, dst: &mut [MaybeUninit<u8>]| {
        let mut coords = vec![0; output.len()];
        for (&extent, coord) in output.iter().zip(coords.iter_mut()).rev() {
            *coord = first % extent;
            first /= extent;
        }
        for chunk in dst.chunks_mut(block) {
            let offset = block
                * coords
                    .iter()
                    .zip(&steps)
                    .map(|(&i, &step)| i * step)
                    .sum::<usize>();
            copy_bytes(chunk, &src[offset..offset + block]);
            next_index(&output, &mut coords);
        }
    };
    if parallel && let Some(chunk) = schedule.units_per_chunk(dst.len() / block, block) {
        schedule.for_chunks(dst, chunk * block, |index, band| copy(index * chunk, band));
    } else {
        copy(0, dst);
    }
    Ok(())
}

fn blocked_2d(
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
    rows: usize,
    cols: usize,
    width: usize,
    schedule: &impl PermutationSchedule,
) {
    let row_bytes = rows * width;
    if let Some(chunk) = schedule.units_per_chunk(cols, row_bytes) {
        schedule.for_chunks(dst, chunk * row_bytes, |index, band| {
            blocked_2d_band(src, band, rows, cols, width, index * chunk);
        });
    } else {
        blocked_2d_band(src, dst, rows, cols, width, 0);
    }
}

fn blocked_2d_band(
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
    rows: usize,
    cols: usize,
    width: usize,
    first_col: usize,
) {
    const TILE: usize = 64;
    let row_bytes = rows * width;
    let end_col = first_col + dst.len() / row_bytes;
    let mut c0 = first_col;
    while c0 < end_col {
        let cn = TILE.min(end_col - c0);
        let mut r0 = 0;
        while r0 < rows {
            let rn = TILE.min(rows - r0);
            for c in c0..c0 + cn {
                let base = (c - first_col) * row_bytes + r0 * width;
                let run = &mut dst[base..base + rn * width];
                for r in 0..rn {
                    let from = ((r0 + r) * cols + c) * width;
                    copy_bytes(
                        &mut run[r * width..(r + 1) * width],
                        &src[from..from + width],
                    );
                }
            }
            r0 += TILE;
        }
        c0 += cn;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapsing_only_merges_axes_that_stay_contiguous() {
        assert_eq!(collapse(&[2, 3, 4], &[0, 1, 2]), (vec![24], vec![0]));
        assert_eq!(collapse(&[1, 6, 1], &[2, 1, 0]), (vec![6], vec![0]));
        assert_eq!(collapse(&[4, 1, 5], &[1, 0, 2]), (vec![20], vec![0]));
        assert_eq!(
            collapse(&[2, 3, 4], &[1, 0, 2]),
            (vec![2, 3, 4], vec![1, 0, 2]),
        );
        assert_eq!(
            collapse(&[2, 8, 4, 64], &[0, 2, 1, 3]),
            (vec![2, 8, 4, 64], vec![0, 2, 1, 3]),
        );
    }

    #[test]
    fn collapse_preserves_every_source_index() {
        fn offsets(shape: &[usize], perm: &[usize]) -> Vec<usize> {
            let strides = compute_contiguous_strides(shape).unwrap();
            (0..shape.iter().product::<usize>())
                .map(|mut flat| {
                    perm.iter()
                        .rev()
                        .map(|&axis| {
                            let extent = shape[axis];
                            let index = flat % extent;
                            flat /= extent;
                            index * strides[axis] as usize
                        })
                        .sum()
                })
                .collect()
        }

        fn check_permutations(shape: &[usize], perm: &mut [usize], start: usize) {
            if start == perm.len() {
                let (collapsed, axes) = collapse(shape, perm);
                assert_eq!(
                    offsets(&collapsed, &axes),
                    offsets(shape, perm),
                    "{shape:?} {perm:?}"
                );
                return;
            }
            for index in start..perm.len() {
                perm.swap(start, index);
                check_permutations(shape, perm, start + 1);
                perm.swap(start, index);
            }
        }

        for shape in [&[4][..], &[3, 5], &[1, 4, 1], &[2, 3, 4], &[2, 1, 3, 4]] {
            let mut perm = (0..shape.len()).collect::<Vec<_>>();
            check_permutations(shape, &mut perm, 0);
        }
    }
}
