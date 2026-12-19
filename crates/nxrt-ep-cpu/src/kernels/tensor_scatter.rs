//! `TensorScatter` (ai.onnx opset 24): the standardized KV-cache update.
//!
//! Models an in-place write into a fixed-capacity cache buffer as a functional
//! op. `past_cache` and `present_cache` share the shape
//! `(batch, D1, ..., max_sequence_length, ..., Dn)`; `update` differs only in
//! the sequence dimension named by `axis`. Each batch row writes its slice at
//! `write_indices[batch]`, so prefill (index 0) and decode (index = current
//! valid length) are the same operation.
//!
//! Spec note: the specification prose states "the write index is modulo
//! max_sequence_length" (and the `mode` attribute doc repeats it), while its
//! illustrative pseudocode applies `np.mod` to the whole index tuple. Those
//! disagree whenever a prefix coordinate (batch, head, ...) is at least
//! `max_sequence_length`.
//!
//! Measured, the ONNX reference implementation follows the *pseudocode*: with
//! `batch = 5` and `max_sequence_length = 4`, batch 4 wraps onto batch 0, so
//! one sample's write silently overwrites another sample's cache and the last
//! sample keeps stale contents. We implement the prose instead — only the
//! sequence coordinate wraps — because cross-sample cache corruption is not a
//! behavior any caller can want, and both prose statements agree with us.
//! Reported upstream as onnx/onnx#8353; once that lands the two agree again.

use std::borrow::Cow;

use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::{Attribute, DataType, Node};

use super::{check_arity, to_dense_i64, try_resolve_axis};
use crate::dispatch_arith;
use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense, to_dense_borrowed,
    validate_host_output, write_dense,
};

/// How an out-of-capacity write index is resolved.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum WriteMode {
    /// Writes must land inside the buffer; anything past the end is an error.
    Linear,
    /// The sequence coordinate wraps modulo `max_sequence_length`.
    Circular,
}

pub struct TensorScatterKernel {
    axis: i64,
    mode: WriteMode,
}

pub struct TensorScatterFactory;

impl KernelFactory for TensorScatterFactory {
    fn unsupported_reason(
        &self,
        _node: &Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        tensor_scatter_unsupported_reason(input_dtypes)
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let mode = match node.attr("mode").and_then(Attribute::as_str) {
            None | Some("linear") => WriteMode::Linear,
            Some("circular") => WriteMode::Circular,
            Some(value) => {
                return Err(EpError::KernelFailed(format!(
                    "TensorScatter: unsupported mode {value:?} (expected \"linear\" or \"circular\")"
                )));
            }
        };
        Ok(Box::new(TensorScatterKernel {
            axis: node.attr("axis").and_then(Attribute::as_int).unwrap_or(-2),
            mode,
        }))
    }
}

/// Claim-time rejection reasons, so an unsupported shape declines rather than
/// failing mid-execution.
fn tensor_scatter_unsupported_reason(input_dtypes: &[DataType]) -> Option<String> {
    if input_dtypes.is_empty() {
        return None;
    }
    if input_dtypes.len() < 2 || input_dtypes.len() > 3 {
        return Some(format!(
            "TensorScatter requires 2 or 3 inputs, got {}",
            input_dtypes.len()
        ));
    }
    // The ONNX type constraint `T` is wider than `dispatch_arith!` (it also
    // admits bool and the float8 variants). Declining here keeps the claim
    // honest: a dtype this kernel cannot dispatch must not be accepted and then
    // fail at execute, which is a hard session failure rather than a fallback.
    if !ARITH_DISPATCHABLE.contains(&input_dtypes[0]) {
        return Some(format!(
            "TensorScatter: cache dtype {:?} is not implemented by the CPU kernel",
            input_dtypes[0]
        ));
    }
    if input_dtypes[1] != input_dtypes[0] {
        return Some(format!(
            "TensorScatter: update dtype {:?} must match past_cache dtype {:?}",
            input_dtypes[1], input_dtypes[0]
        ));
    }
    if input_dtypes.len() == 3
        && input_dtypes[2] != DataType::Int64
        && input_dtypes[2] != DataType::Undefined
    {
        return Some(format!(
            "TensorScatter: write_indices must have Int64 dtype, got {:?}",
            input_dtypes[2]
        ));
    }
    None
}

/// The dtypes `dispatch_arith!` can actually route, mirrored here so the claim
/// gate and the execute path cannot drift apart.
const ARITH_DISPATCHABLE: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float64,
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::Uint8,
    DataType::Uint16,
    DataType::Uint32,
    DataType::Uint64,
];

impl Kernel for TensorScatterKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("TensorScatter", inputs, outputs, 2, 3, 1)?;
        for (slot, input) in inputs.iter().enumerate() {
            if slot == 2 && input.is_absent() {
                continue;
            }
            input.validate()?;
            if !input.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "TensorScatter: input {slot} is on non-host device {:?}; transfer it to CPU first",
                        input.device
                    ),
                });
            }
        }
        validate_host_output("TensorScatter", &outputs[0])?;
        dispatch_arith!(inputs[0].dtype, "TensorScatter", T => {
            tensor_scatter_typed::<T>(self, inputs, outputs)
        })
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }

    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }
}

fn tensor_scatter_typed<T: NumericElem>(
    kernel: &TensorScatterKernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    let past = &inputs[0];
    let update = &inputs[1];

    if update.dtype != T::DTYPE || outputs[0].dtype != T::DTYPE {
        return Err(EpError::KernelFailed(
            "TensorScatter: past_cache, update, and present_cache must share a dtype".into(),
        ));
    }
    if outputs[0].shape != past.shape {
        return Err(EpError::KernelFailed(
            "TensorScatter: present_cache shape must match past_cache".into(),
        ));
    }
    let rank = past.shape.len();
    if update.shape.len() != rank {
        return Err(EpError::KernelFailed(format!(
            "TensorScatter: update rank {} must match past_cache rank {rank}",
            update.shape.len()
        )));
    }

    let axis = normalize_sequence_axis(kernel.axis, rank)?;
    // `batch_idx` is the first prefix coordinate, so the sequence axis has to
    // sit strictly after the batch axis for the per-sample write index to mean
    // anything.
    if axis == 0 {
        return Err(EpError::KernelFailed(
            "TensorScatter: axis must not select the batch dimension".into(),
        ));
    }
    for dimension in 0..rank {
        if dimension != axis && update.shape[dimension] != past.shape[dimension] {
            return Err(EpError::KernelFailed(format!(
                "TensorScatter: update dimension {} at index {dimension} must match past_cache \
                 dimension {} (only the sequence axis {axis} may differ)",
                update.shape[dimension], past.shape[dimension]
            )));
        }
    }

    let max_sequence_length = past.shape[axis];
    let sequence_length = update.shape[axis];
    if sequence_length > max_sequence_length {
        return Err(EpError::KernelFailed(format!(
            "TensorScatter: update sequence length {sequence_length} exceeds cache capacity \
             {max_sequence_length}"
        )));
    }

    let batch = past.shape[0];
    let rows = sequence_length;
    let capacity = max_sequence_length;
    let explicit_write_indices = match inputs.get(2).filter(|view| !view.is_absent()) {
        None => None,
        Some(view) => {
            if view.dtype != DataType::Int64 {
                return Err(EpError::KernelFailed(
                    "TensorScatter: write_indices must be Int64".into(),
                ));
            }
            if view.shape != [batch] {
                return Err(EpError::KernelFailed(format!(
                    "TensorScatter: write_indices must have shape [{batch}], got {:?}",
                    view.shape
                )));
            }
            Some(to_dense_i64(view)?)
        }
    };

    // Validate every batch write index up front before mutating any cache bytes,
    // without allocating `O(batch)` storage when `write_indices` is omitted or the
    // cache/update is empty.
    validate_write_indices(
        explicit_write_indices.as_deref(),
        rows,
        capacity,
        kernel.mode,
    )?;

    let cache_elements = nxrt_ir::checked_numel(past.shape).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "TensorScatter: cache shape {:?} overflows element count",
            past.shape
        ))
    })?;
    if cache_elements == 0 {
        return Ok(());
    }

    let starts: Option<Vec<usize>> = if rows > 0 {
        match explicit_write_indices.as_deref() {
            Some(indices) => Some(resolve_batch_starts(indices, rows, capacity, kernel.mode)?),
            None => None,
        }
    } else {
        None
    };

    let present = &mut outputs[0];
    let exact_alias = past.device == present.device
        && past.is_contiguous()
        && present.is_contiguous()
        && past.data_ptr::<u8>() == present.data_ptr_mut::<u8>().cast_const();
    let inner: usize = past.shape[axis + 1..].iter().product();
    let layout = ScatterLayout {
        slabs: cache_elements / (capacity * inner),
        starts: starts.as_deref(),
        slabs_per_batch: cache_elements / (batch * capacity * inner),
        cache_slab: capacity * inner,
        update_slab: rows * inner,
        inner,
    };
    // SAFETY: all views, shapes and indices were validated above. The layout
    // describes these exact tensors, with exact_alias derived from both caches.
    if !update.is_contiguous()
        && unsafe { layout.try_write_strided_rows::<T>(past, update, present, axis, exact_alias)? }
    {
        return Ok(());
    }
    if exact_alias {
        return write_aliased_rows::<T>(update, present, &layout);
    }

    let staged;
    {
        let past_cow = to_dense_borrowed::<T>("TensorScatter", past)?;
        let update_cow = to_dense_borrowed::<T>("TensorScatter", update)?;
        let read_ranges = [slice_byte_range(&past_cow), slice_byte_range(&update_cow)];
        if output_direct_write_eligible_typed::<T>(present, cache_elements, &read_ranges) {
            // SAFETY: the contiguous output covers the entire cache and is
            // disjoint from both dense sources. No initialized output is required.
            unsafe {
                layout.write_raw(present.data_ptr_mut::<u8>(), Some(&past_cow), &update_cow);
            }
            return Ok(());
        }
        // Stage overlapping or strided outputs before publishing any bytes.
        let mut buffer = past_cow.into_owned();
        layout.visit(None, &update_cow, |offset, src| {
            buffer[offset..offset + src.len()].copy_from_slice(src);
        });
        staged = buffer;
    }
    write_dense::<T>(present, &staged)
}

/// Contiguous slab lengths and offsets are in elements. Each validated
/// update spans at most one revolution of its slab.
struct ScatterLayout<'a> {
    slabs: usize,
    starts: Option<&'a [usize]>,
    slabs_per_batch: usize,
    cache_slab: usize,
    update_slab: usize,
    inner: usize,
}

enum Source<P> {
    Past(P),
    Update(usize),
}

impl ScatterLayout<'_> {
    /// An independent destination needs only retained portions of the past.
    /// In-place or staged destinations already contain those portions.
    fn segments<P: Copy>(&self, past: Option<P>, mut write: impl FnMut(usize, Source<P>, usize)) {
        if self.update_slab == 0 {
            if let Some(past) = past {
                write(0, Source::Past(past), self.slabs * self.cache_slab);
            }
            return;
        }
        for slab in 0..self.slabs {
            let start = self.starts.map_or(0, |s| s[slab / self.slabs_per_batch]) * self.inner;
            let base = slab * self.cache_slab;
            let src = slab * self.update_slab;
            let first = (self.cache_slab - start).min(self.update_slab);
            let wrapped = self.update_slab - first;
            if wrapped != 0 {
                write(base, Source::Update(src + first), wrapped);
            }
            if let Some(past) = past
                && wrapped < start
            {
                write(base + wrapped, Source::Past(past), start - wrapped);
            }
            write(base + start, Source::Update(src), first);
            let end = start + first;
            if let Some(past) = past
                && end < self.cache_slab
            {
                write(base + end, Source::Past(past), self.cache_slab - end);
            }
        }
    }

    fn visit<T>(&self, past: Option<&[T]>, update: &[T], mut write: impl FnMut(usize, &[T])) {
        self.segments(past, |offset, source, len| {
            let values = match source {
                Source::Past(past) => &past[offset..offset + len],
                Source::Update(src) => &update[src..src + len],
            };
            write(offset, values);
        });
    }

    /// The prefix may permute, reverse or broadcast slabs. Only the dimensions
    /// inside a row need to be contiguous. No temporary dense update is needed.
    ///
    /// SAFETY: the caller must validate the views, dtype, sequence axis, slab
    /// geometry and indices, and establish exact cache aliasing when requested.
    unsafe fn try_write_strided_rows<T: NumericElem>(
        &self,
        past: &TensorView,
        update: &TensorView,
        present: &mut TensorMut,
        axis: usize,
        exact_alias: bool,
    ) -> Result<bool> {
        use crate::strided::validate_host_storage;
        if self.update_slab == 0
            || !nxrt_ir::is_contiguous(&update.shape[axis + 1..], &update.strides[axis + 1..])
            || !present.is_contiguous()
            || !past.is_contiguous()
            || (!exact_alias && super::view_may_overlap_output(past, present))
            || super::view_may_overlap_output(update, present)
        {
            return Ok(false);
        }
        validate_host_storage::<T>("TensorScatter", "update", update)?;
        validate_host_storage::<T>("TensorScatter", "past_cache", past)?;
        let past = (!exact_alias).then_some(past);
        let bytes = std::mem::size_of::<T>();
        let dst = present.data_ptr_mut::<u8>();
        let origin = update.data_ptr::<T>();
        self.segments(past, |offset, source, len| {
            // SAFETY: output is validated, contiguous and disjoint from each
            // source. The shared segment traversal stays within the cache.
            // Byte copies support unaligned origins of either tensor.
            let target = unsafe { dst.add(offset * bytes) };
            match source {
                Source::Past(past) => {
                    let src = past.data_ptr::<u8>();
                    // SAFETY: retained ranges have the same contiguous layout.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.add(offset * bytes), target, len * bytes)
                    };
                }
                Source::Update(src) => {
                    let mut slab = src / self.update_slab;
                    let mut base = 0isize;
                    for dim in (0..axis).rev() {
                        let coord = slab % update.shape[dim];
                        slab /= update.shape[dim];
                        base += coord as isize * update.strides[dim] as isize;
                    }
                    let start = (src % self.update_slab) / self.inner;
                    let row_bytes = self.inner * bytes;
                    for row in 0..len / self.inner {
                        let pos = base + (start + row) as isize * update.strides[axis] as isize;
                        // SAFETY: storage validation bounds signed offsets and the
                        // caller proved every logical row is contiguous.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                origin.offset(pos).cast::<u8>(),
                                target.add(row * row_bytes),
                                row_bytes,
                            );
                        }
                    }
                }
            }
        });
        Ok(true)
    }

    /// SAFETY: destination must cover the validated cache, disjoint from
    /// both sources. When past is absent it must already hold the old cache.
    unsafe fn write_raw<T: Copy>(&self, destination: *mut u8, past: Option<&[T]>, update: &[T]) {
        self.visit(past, update, |offset, src| {
            // SAFETY: validated starts and slab lengths bound each segment.
            // Byte copies also support unaligned in-place caches.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().cast::<u8>(),
                    destination.add(offset * std::mem::size_of::<T>()),
                    std::mem::size_of_val(src),
                );
            }
        });
    }
}

/// Validate all batch write indices up front without allocating.
fn validate_write_indices(
    write_indices: Option<&[i64]>,
    rows: usize,
    capacity: usize,
    mode: WriteMode,
) -> Result<()> {
    let Some(indices) = write_indices else {
        return Ok(());
    };
    for &index in indices {
        if index < 0 {
            return Err(EpError::KernelFailed(format!(
                "TensorScatter: write index {index} must not be negative"
            )));
        }
        match mode {
            WriteMode::Linear => {
                let end = (index as u128) + (rows as u128);
                if end > capacity as u128 {
                    return Err(EpError::KernelFailed(format!(
                        "TensorScatter: linear write range [{index}, {end}) exceeds cache capacity \
                         {capacity}; use mode=\"circular\" for a ring buffer"
                    )));
                }
            }
            WriteMode::Circular => {
                if rows > 0 {
                    let _ = resolve_write_position(index, 0, capacity, WriteMode::Circular)?;
                }
            }
        }
    }
    Ok(())
}

/// Resolve all validated batch write indices into starting slots (requires `rows > 0`).
fn resolve_batch_starts(
    write_indices: &[i64],
    rows: usize,
    capacity: usize,
    mode: WriteMode,
) -> Result<Vec<usize>> {
    write_indices
        .iter()
        .map(|&index| match mode {
            WriteMode::Linear => {
                resolve_write_position(index, rows - 1, capacity, WriteMode::Linear)
                    .map(|end| end + 1 - rows)
            }
            WriteMode::Circular => resolve_write_position(index, 0, capacity, WriteMode::Circular),
        })
        .collect()
}

/// The caller has established exact, contiguous past/present aliasing. Borrow
/// `update` directly when it is disjoint from `present`, or stage `update` into
/// an owned buffer when it overlaps the live cache.
fn write_aliased_rows<T: NumericElem>(
    update: &TensorView,
    present: &mut TensorMut,
    layout: &ScatterLayout<'_>,
) -> Result<()> {
    let elements = present.validate()?;
    if layout.update_slab == 0 {
        return Ok(());
    }
    let bytes_per_element = std::mem::size_of::<T>();
    let present_bytes = elements.checked_mul(bytes_per_element).ok_or_else(|| {
        EpError::KernelFailed("TensorScatter: cache byte size overflows usize".into())
    })?;
    let dst_start = present.data_ptr_mut::<u8>() as usize;
    let dst_end = dst_start.checked_add(present_bytes).ok_or_else(|| {
        EpError::KernelFailed("TensorScatter: output pointer range wraps usize".into())
    })?;

    // Check whether `update` can be borrowed directly without overlapping `present`.
    let update_borrowed = to_dense_borrowed::<T>("TensorScatter", update)?;
    let update_values: Cow<'_, [T]> = match update_borrowed {
        Cow::Borrowed(slice) => {
            let r = slice_byte_range(slice);
            if r.end <= dst_start || dst_end <= r.start {
                Cow::Borrowed(slice)
            } else {
                Cow::Owned(to_dense::<T>(update)?)
            }
        }
        Cow::Owned(owned) => Cow::Owned(owned),
    };

    // SAFETY: the validated in-place cache already contains past and
    // update_values is either a disjoint borrow or an owned copy.
    unsafe { layout.write_raw(present.data_ptr_mut::<u8>(), None, &update_values) };
    Ok(())
}

/// Resolve `write_indices[batch] + sequence_idx` into a cache coordinate.
fn resolve_write_position(
    write_index: i64,
    sequence_index: usize,
    max_sequence_length: usize,
    mode: WriteMode,
) -> Result<usize> {
    if write_index < 0 {
        return Err(EpError::KernelFailed(format!(
            "TensorScatter: write index {write_index} must not be negative"
        )));
    }
    let position = (write_index as u128) + (sequence_index as u128);
    match mode {
        WriteMode::Circular => Ok((position % max_sequence_length as u128) as usize),
        WriteMode::Linear => {
            if position >= max_sequence_length as u128 {
                return Err(EpError::KernelFailed(format!(
                    "TensorScatter: linear write position {position} exceeds cache capacity \
                     {max_sequence_length}; use mode=\"circular\" for a ring buffer"
                )));
            }
            Ok(position as usize)
        }
    }
}

/// Normalize a possibly-negative `axis` against `rank`. The attribute defaults
/// to -2, so negative values are the common case rather than an edge case.
fn normalize_sequence_axis(axis: i64, rank: usize) -> Result<usize> {
    try_resolve_axis(axis, rank).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "TensorScatter: axis {axis} is out of range for rank {rank}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scatter_copies_whole_rows_only_when_inner_elements_are_contiguous() {
        use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        let cpu = DeviceId::cpu();
        let kernel = TensorScatterKernel {
            axis: 1,
            mode: WriteMode::Linear,
        };
        let past = [0f32, 1., 2., 3., 4., 5.];
        let source = [10f32, 11., -1., 20., 21.];
        let cache = TensorView::new(
            DevicePtr(past.as_ptr().cast()),
            DataType::Float32,
            &[1, 3, 2],
            &[6, 2, 1],
            cpu,
        );
        for (stride, offset, expected) in [
            (1, 0, [10., 11., 20., 21., 4., 5.]),
            (-1, 4, [11., 10., 21., 20., 4., 5.]),
        ] {
            let strides = [6, 3, stride];
            let update = TensorView::new(
                DevicePtr(source.as_ptr().cast()),
                DataType::Float32,
                &[1, 2, 2],
                &strides,
                cpu,
            )
            .with_byte_offset(offset);
            let mut output = [f32::NAN; 6];
            kernel
                .execute(
                    &[cache, update],
                    &mut [TensorMut::new(
                        DevicePtrMut(output.as_mut_ptr().cast()),
                        DataType::Float32,
                        &[1, 3, 2],
                        &[6, 2, 1],
                        cpu,
                    )],
                )
                .unwrap();
            assert_eq!(output, expected);
        }
    }

    #[test]
    fn strided_rows_support_reversed_sequence_broadcast_batch_and_ring_wrap() {
        use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        let cpu = DeviceId::cpu();
        let shape = [2, 2, 5, 2];
        let strides = [20, 10, 2, 1];
        let indices = [4i64, 1];
        let update = [99u8, 10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33, 99];
        let view = TensorView::new(
            DevicePtr(update.as_ptr().cast()),
            DataType::Uint8,
            &[2, 2, 3, 2],
            &[0, 2, -4, 1],
            cpu,
        )
        .with_byte_offset(9);
        let expected = [
            20, 21, 10, 11, 4, 5, 6, 7, 30, 31, 22, 23, 12, 13, 14, 15, 16, 17, 32, 33, 20, 21, 30,
            31, 20, 21, 10, 11, 28, 29, 30, 31, 32, 33, 22, 23, 12, 13, 38, 39,
        ];
        for in_place in [false, true] {
            let mut cache = std::array::from_fn::<u8, 40, _>(|i| i as u8);
            let mut output = [99u8; 40];
            let ptr = cache.as_mut_ptr();
            let dst = if in_place { ptr } else { output.as_mut_ptr() };
            let past = TensorView::new(
                DevicePtr(ptr.cast()),
                DataType::Uint8,
                &shape,
                &strides,
                cpu,
            );
            let mut present = TensorMut::new(
                DevicePtrMut(dst.cast()),
                DataType::Uint8,
                &shape,
                &strides,
                cpu,
            );
            let layout = ScatterLayout {
                slabs: 4,
                starts: Some(&[4, 1]),
                slabs_per_batch: 2,
                cache_slab: 10,
                update_slab: 6,
                inner: 2,
            };
            // SAFETY: both buffers have four complete slabs. The negative stride
            // reads bytes 1..13 and all starts are within the five-row ring.
            let direct = unsafe {
                layout.try_write_strided_rows::<u8>(&past, &view, &mut present, 2, in_place)
            }
            .unwrap();
            assert!(direct);
            assert_eq!(if in_place { cache } else { output }, expected);
        }

        // Alias the strided update with the destination. Staging must read
        // both batches before any retained prefix or new row can clobber it.
        let mut output = [99u8; 40];
        output[..update.len()].copy_from_slice(&update);
        let ptr = output.as_mut_ptr();
        let mut overlapping = view;
        overlapping.data = DevicePtr(ptr.cast());
        let cache = std::array::from_fn::<u8, 40, _>(|i| i as u8);
        let kernel = TensorScatterKernel {
            axis: 2,
            mode: WriteMode::Circular,
        };
        kernel
            .execute(
                &[
                    TensorView::new(
                        DevicePtr(cache.as_ptr().cast()),
                        DataType::Uint8,
                        &shape,
                        &strides,
                        cpu,
                    ),
                    overlapping,
                    TensorView::new(
                        DevicePtr(indices.as_ptr().cast()),
                        DataType::Int64,
                        &[2],
                        &[1],
                        cpu,
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(ptr.cast()),
                    DataType::Uint8,
                    &shape,
                    &strides,
                    cpu,
                )],
            )
            .unwrap();
        assert_eq!(output, expected);
    }

    #[test]
    fn scatter_segments_write_each_required_element_once() {
        let past: Vec<_> = (0..40).collect();
        for rows in 0..=5 {
            let update: Vec<_> = (100..100 + rows * 8).collect();
            for start in 0..5 {
                let starts = [start, (start + 2) % 5];
                let layout = ScatterLayout {
                    slabs: 4,
                    starts: Some(&starts),
                    slabs_per_batch: 2,
                    cache_slab: 10,
                    update_slab: rows * 2,
                    inner: 2,
                };
                let mut expected = past.clone();
                for (i, &value) in update.iter().enumerate() {
                    let slab = i / (rows * 2);
                    let row = (starts[slab / 2] + i / 2 % rows) % 5;
                    expected[slab * 10 + row * 2 + i % 2] = value;
                }
                for source in [Some(past.as_slice()), None] {
                    let mut result = if source.is_some() {
                        vec![usize::MAX; 40]
                    } else {
                        past.clone()
                    };
                    let mut written = [false; 40];
                    layout.visit(source, &update, |offset, values| {
                        for (i, &value) in values.iter().enumerate() {
                            assert!(!written[offset + i], "duplicate write at {}", offset + i);
                            written[offset + i] = true;
                            result[offset + i] = value;
                        }
                    });
                    assert_eq!(result, expected, "rows={rows}, starts={starts:?}");
                    assert_eq!(
                        written.iter().filter(|&&w| w).count(),
                        if source.is_some() {
                            past.len()
                        } else {
                            update.len()
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn circular_scatter_preserves_neighbors_for_disjoint_and_shifted_outputs() {
        use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

        let kernel = TensorScatterKernel {
            axis: 1,
            mode: WriteMode::Circular,
        };
        let cpu = DeviceId::cpu();
        let update = [20u8, 21, 22, 30, 31, 32];
        let indices = [9i64, 1];
        for overlap in [false, true] {
            let mut past = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 99, 99];
            let mut separate = [99u8; 12];
            let src = past.as_mut_ptr();
            let dst = if overlap { src } else { separate.as_mut_ptr() };
            kernel
                .execute(
                    &[
                        TensorView::new(
                            DevicePtr(src.cast()),
                            DataType::Uint8,
                            &[2, 5],
                            &[5, 1],
                            cpu,
                        ),
                        TensorView::new(
                            DevicePtr(update.as_ptr().cast()),
                            DataType::Uint8,
                            &[2, 3],
                            &[3, 1],
                            cpu,
                        ),
                        TensorView::new(
                            DevicePtr(indices.as_ptr().cast()),
                            DataType::Int64,
                            &[2],
                            &[1],
                            cpu,
                        ),
                    ],
                    &mut [TensorMut::new(
                        DevicePtrMut(dst.cast()),
                        DataType::Uint8,
                        &[2, 5],
                        &[5, 1],
                        cpu,
                    )
                    .with_byte_offset(1)],
                )
                .unwrap();
            let result = if overlap { past } else { separate };
            assert_eq!(result[0], if overlap { 0 } else { 99 });
            assert_eq!(result[11], 99);
            assert_eq!(&result[1..11], &[21, 22, 2, 3, 20, 5, 30, 31, 32, 9]);
        }
    }

    #[test]
    fn a_negative_axis_resolves_from_the_back() {
        assert_eq!(normalize_sequence_axis(-2, 4).expect("in range"), 2);
        assert_eq!(normalize_sequence_axis(2, 4).expect("in range"), 2);
        assert!(normalize_sequence_axis(4, 4).is_err());
        assert!(normalize_sequence_axis(-5, 4).is_err());
    }

    #[test]
    fn linear_mode_refuses_to_write_past_the_end_instead_of_wrapping() {
        // The distinction matters: silently wrapping in linear mode would
        // overwrite the oldest tokens of the same sample.
        assert_eq!(
            resolve_write_position(2, 1, 8, WriteMode::Linear).expect("inside capacity"),
            3
        );
        assert!(resolve_write_position(7, 1, 8, WriteMode::Linear).is_err());
    }

    #[test]
    fn circular_mode_wraps_the_sequence_coordinate() {
        assert_eq!(
            resolve_write_position(7, 1, 8, WriteMode::Circular).expect("wraps"),
            0
        );
        assert_eq!(
            resolve_write_position(6, 3, 8, WriteMode::Circular).expect("wraps"),
            1
        );
    }

    #[test]
    fn a_large_write_index_cannot_overflow_the_position_sum() {
        // usize addition of two near-max values would wrap and silently select
        // a valid-looking slot; the u128 widening keeps it detectable.
        assert!(resolve_write_position(i64::MAX, 1, 8, WriteMode::Linear).is_err());
        assert_eq!(
            resolve_write_position(i64::MAX, 1, 8, WriteMode::Circular).expect("wraps"),
            ((i64::MAX as u128 + 1) % 8) as usize
        );
    }

    #[test]
    fn a_negative_write_index_is_rejected() {
        assert!(resolve_write_position(-1, 0, 8, WriteMode::Linear).is_err());
        assert!(resolve_write_position(-1, 0, 8, WriteMode::Circular).is_err());
    }

    #[test]
    fn a_cache_dtype_the_kernel_cannot_dispatch_declines_at_claim_time() {
        // ONNX's `T` constraint is wider than `dispatch_arith!` (it also admits
        // bool and the float8 variants). Claiming one of those and then failing
        // inside `execute` is a hard session failure rather than a fallback, so
        // the claim gate has to reject it.
        let reason =
            tensor_scatter_unsupported_reason(&[DataType::Bool, DataType::Bool, DataType::Int64])
                .expect("a non-dispatchable cache dtype must decline");
        assert!(reason.contains("not implemented"), "{reason}");
    }

    #[test]
    fn an_ordinary_kv_cache_node_is_claimed() {
        // f16 cache with Int64 write_indices is the realistic decode-phase node
        // and must not decline.
        assert!(
            tensor_scatter_unsupported_reason(&[
                DataType::Float16,
                DataType::Float16,
                DataType::Int64,
            ])
            .is_none()
        );
        // Prefill omits write_indices entirely.
        assert!(
            tensor_scatter_unsupported_reason(&[DataType::Float16, DataType::Float16]).is_none()
        );
    }

    #[test]
    fn aliased_circular_and_linear_writes_update_in_place_and_guard_oob() {
        use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

        let cpu = DeviceId::cpu();
        let shape = [2usize, 1, 8, 2];
        let strides = [16i64, 16, 2, 1];
        let upd_shape = [2usize, 1, 4, 2];
        let upd_strides = [8i64, 8, 2, 1];
        let updates: Vec<f32> = (0..16).map(|i| 100.0 + i as f32).collect();

        // Circular wrap-around: batch 0 starts at 6 (writes 6,7,0,1); batch 1 starts at 2 (writes 2,3,4,5).
        let mut cache: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let idx = [6i64, 2];
        let k_circ = TensorScatterKernel {
            axis: -2,
            mode: WriteMode::Circular,
        };
        let ptr = cache.as_mut_ptr();
        k_circ
            .execute(
                &[
                    TensorView::new(
                        DevicePtr(ptr.cast()),
                        DataType::Float32,
                        &shape,
                        &strides,
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(updates.as_ptr().cast()),
                        DataType::Float32,
                        &upd_shape,
                        &upd_strides,
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(idx.as_ptr().cast()),
                        DataType::Int64,
                        &[2],
                        &[1],
                        cpu,
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(ptr.cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    cpu,
                )],
            )
            .expect("aliased circular write");
        assert_eq!(&cache[0..4], &[104.0, 105.0, 106.0, 107.0]); // wrapped slots 0,1
        assert_eq!(&cache[4..12], &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]); // untouched slots 2..5
        assert_eq!(&cache[12..16], &[100.0, 101.0, 102.0, 103.0]); // slots 6,7
        assert_eq!(&cache[20..28], &updates[8..16]); // batch 1 slots 2..5

        // OOB linear write must reject without modifying cache bytes.
        let snapshot = cache.clone();
        let bad_idx = [2i64, 5]; // batch 1: 5 + 4 > 8
        let k_lin = TensorScatterKernel {
            axis: 2,
            mode: WriteMode::Linear,
        };
        let ptr = cache.as_mut_ptr();
        assert!(
            k_lin
                .execute(
                    &[
                        TensorView::new(
                            DevicePtr(ptr.cast()),
                            DataType::Float32,
                            &shape,
                            &strides,
                            cpu,
                        ),
                        TensorView::new(
                            DevicePtr(updates.as_ptr().cast()),
                            DataType::Float32,
                            &upd_shape,
                            &upd_strides,
                            cpu,
                        ),
                        TensorView::new(
                            DevicePtr(bad_idx.as_ptr().cast()),
                            DataType::Int64,
                            &[2],
                            &[1],
                            cpu,
                        ),
                    ],
                    &mut [TensorMut::new(
                        DevicePtrMut(ptr.cast()),
                        DataType::Float32,
                        &shape,
                        &strides,
                        cpu,
                    )],
                )
                .is_err()
        );
        assert_eq!(cache, snapshot);
    }

    #[test]
    fn tensor_scatter_inplace_disjoint_uninit_overlapping_update_and_host_miri() {
        use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use std::mem::MaybeUninit;

        let cpu = DeviceId::cpu();
        let k = TensorScatterKernel {
            axis: -2,
            mode: WriteMode::Circular,
        };
        assert!(k.can_run_in_place(0));
        assert!(!k.can_run_in_place(1));
        assert!(!k.uses_workspace());

        // 1. Disjoint direct write into uninitialized MaybeUninit<f32> output.
        let past: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let upd: Vec<f32> = vec![100.0, 101.0, 102.0, 103.0];
        let idx = [3i64];
        let mut uninit = [MaybeUninit::<f32>::uninit(); 16];
        let shape = [1usize, 2, 4, 2];
        let strides = [16i64, 8, 2, 1];
        let upd_shape = [1usize, 2, 1, 2];
        let upd_strides = [4i64, 2, 2, 1];
        k.execute(
            &[
                TensorView::new(
                    DevicePtr(past.as_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(upd.as_ptr().cast()),
                    DataType::Float32,
                    &upd_shape,
                    &upd_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(idx.as_ptr().cast()),
                    DataType::Int64,
                    &[1],
                    &[1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                cpu,
            )],
        )
        .unwrap();
        let got: Vec<f32> = uninit.iter().map(|s| unsafe { s.assume_init() }).collect();
        assert_eq!(&got[6..8], &[100.0, 101.0]);
        assert_eq!(&got[14..16], &[102.0, 103.0]);
        assert_eq!(&got[0..6], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

        // 2. Exact-aliased past==present AND update aliasing inside present (must stage update).
        let mut cache: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let ptr = cache.as_mut_ptr();
        let idx2 = [0i64];
        k.execute(
            &[
                TensorView::new(
                    DevicePtr(ptr.cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    cpu,
                ),
                // update reads from the middle of `cache`
                TensorView::new(
                    DevicePtr(unsafe { ptr.add(2) }.cast()),
                    DataType::Float32,
                    &upd_shape,
                    &upd_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(idx2.as_ptr().cast()),
                    DataType::Int64,
                    &[1],
                    &[1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(ptr.cast()),
                DataType::Float32,
                &shape,
                &strides,
                cpu,
            )],
        )
        .unwrap();
        assert_eq!(&cache[0..2], &[2.0, 3.0]);
        assert_eq!(&cache[8..10], &[4.0, 5.0]);

        // 3. Reject non-host input and negative write_indices even with zero-sized update.
        let gpu_past = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cuda(0),
        );
        let mut out_ok = vec![0.0f32; 16];
        assert!(
            k.execute(
                &[
                    gpu_past,
                    TensorView::new(
                        DevicePtr(upd.as_ptr().cast()),
                        DataType::Float32,
                        &upd_shape,
                        &upd_strides,
                        cpu,
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(out_ok.as_mut_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    cpu,
                )],
            )
            .is_err()
        );

        let zero_upd_shape = [1usize, 2, 0, 2];
        let neg_idx = [-1i64];
        assert!(
            k.execute(
                &[
                    TensorView::new(
                        DevicePtr(past.as_ptr().cast()),
                        DataType::Float32,
                        &shape,
                        &strides,
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
                        DataType::Float32,
                        &zero_upd_shape,
                        &[0, 0, 2, 1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(neg_idx.as_ptr().cast()),
                        DataType::Int64,
                        &[1],
                        &[1],
                        cpu,
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(out_ok.as_mut_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    cpu,
                )],
            )
            .is_err()
        );

        // 4. Empty cache with huge batch & omitted write_indices must not allocate `batch` entries.
        let huge_empty_shape = [1usize << 50, 1, 0];
        let k_lin = TensorScatterKernel {
            axis: 1,
            mode: WriteMode::Linear,
        };
        k_lin
            .execute(
                &[
                    TensorView::new(
                        DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
                        DataType::Float32,
                        &huge_empty_shape,
                        &[0, 0, 1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
                        DataType::Float32,
                        &huge_empty_shape,
                        &[0, 0, 1],
                        cpu,
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
                    DataType::Float32,
                    &huge_empty_shape,
                    &[0, 0, 1],
                    cpu,
                )],
            )
            .unwrap();

        // 5. Linear mode with rows == 0 enforces `0 <= index <= capacity`; non-1D write_indices rejected;
        //    claim gate accepts absent optional 3rd slot (DataType::Undefined).
        assert!(
            tensor_scatter_unsupported_reason(&[
                DataType::Float32,
                DataType::Float32,
                DataType::Undefined,
            ])
            .is_none()
        );
        let k_lin_seq = TensorScatterKernel {
            axis: -2,
            mode: WriteMode::Linear,
        };
        let end_ok = [4i64];
        k_lin_seq
            .execute(
                &[
                    TensorView::new(
                        DevicePtr(past.as_ptr().cast()),
                        DataType::Float32,
                        &shape,
                        &strides,
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
                        DataType::Float32,
                        &zero_upd_shape,
                        &[0, 0, 2, 1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(end_ok.as_ptr().cast()),
                        DataType::Int64,
                        &[1],
                        &[1],
                        cpu,
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(out_ok.as_mut_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    cpu,
                )],
            )
            .unwrap();
        let end_oob = [5i64];
        assert!(
            k_lin_seq
                .execute(
                    &[
                        TensorView::new(
                            DevicePtr(past.as_ptr().cast()),
                            DataType::Float32,
                            &shape,
                            &strides,
                            cpu,
                        ),
                        TensorView::new(
                            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
                            DataType::Float32,
                            &zero_upd_shape,
                            &[0, 0, 2, 1],
                            cpu,
                        ),
                        TensorView::new(
                            DevicePtr(end_oob.as_ptr().cast()),
                            DataType::Int64,
                            &[1],
                            &[1],
                            cpu,
                        ),
                    ],
                    &mut [TensorMut::new(
                        DevicePtrMut(out_ok.as_mut_ptr().cast()),
                        DataType::Float32,
                        &shape,
                        &strides,
                        cpu,
                    )],
                )
                .is_err()
        );
        // Scalar write_indices (rank 0) rejected even for batch == 1.
        assert!(
            k_lin_seq
                .execute(
                    &[
                        TensorView::new(
                            DevicePtr(past.as_ptr().cast()),
                            DataType::Float32,
                            &shape,
                            &strides,
                            cpu,
                        ),
                        TensorView::new(
                            DevicePtr(upd.as_ptr().cast()),
                            DataType::Float32,
                            &upd_shape,
                            &upd_strides,
                            cpu,
                        ),
                        TensorView::new(
                            DevicePtr(idx2.as_ptr().cast()),
                            DataType::Int64,
                            &[],
                            &[],
                            cpu,
                        ),
                    ],
                    &mut [TensorMut::new(
                        DevicePtrMut(out_ok.as_mut_ptr().cast()),
                        DataType::Float32,
                        &shape,
                        &strides,
                        cpu,
                    )],
                )
                .is_err()
        );
    }
}
