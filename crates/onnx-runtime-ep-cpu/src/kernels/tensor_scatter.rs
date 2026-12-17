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

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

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
        _shapes: &[onnx_runtime_ir::Shape],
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

    let cache_elements = onnx_runtime_ir::checked_numel(past.shape).ok_or_else(|| {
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
    if exact_alias {
        return write_aliased_rows::<T>(past, update, present, axis, starts.as_deref());
    }

    let bytes_per_element = std::mem::size_of::<T>();
    let inner: usize = past.shape[axis + 1..].iter().product();
    let cache_slab = capacity * inner;
    let update_slab = rows * inner;
    let slabs_per_batch = cache_elements / (batch * cache_slab);

    // Zero-allocation direct-write fast path when `present` is contiguous, aligned,
    // and disjoint from both `past` and `update`: copy `past` once straight into
    // `present` and scatter `update` rows directly in place without allocating a
    // full cache-sized staging buffer.
    let mut staged: Vec<T> = Vec::new();
    let wrote_direct;
    {
        let past_cow = to_dense_borrowed::<T>("TensorScatter", past)?;
        let update_cow = to_dense_borrowed::<T>("TensorScatter", update)?;
        let mut read_ranges = Vec::with_capacity(2);
        if let Cow::Borrowed(s) = &past_cow {
            read_ranges.push(slice_byte_range(s));
        }
        if let Cow::Borrowed(s) = &update_cow {
            read_ranges.push(slice_byte_range(s));
        }
        wrote_direct =
            output_direct_write_eligible_typed::<T>(present, cache_elements, &read_ranges);
        if wrote_direct {
            let dst = present.data_ptr_mut::<u8>();
            // SAFETY: `output_direct_write_eligible_typed` proved aligned, contiguous
            // host output of `cache_elements` `T`s disjoint from borrowed reads.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    past_cow.as_ptr().cast::<u8>(),
                    dst,
                    cache_elements * bytes_per_element,
                );
                if rows > 0 {
                    scatter_into_raw_bytes(
                        &update_cow,
                        dst,
                        batch,
                        starts.as_deref(),
                        slabs_per_batch,
                        cache_slab,
                        update_slab,
                        inner,
                        rows,
                        capacity,
                        bytes_per_element,
                    );
                }
            }
        } else {
            staged = past_cow.into_owned();
            if rows > 0 {
                let update_slice: &[T] = &update_cow;
                for batch_idx in 0..batch {
                    let start = starts.as_deref().map_or(0, |s| s[batch_idx]);
                    let first_rows = (capacity - start).min(rows);
                    let wrap_rows = rows - first_rows;
                    for slab in 0..slabs_per_batch {
                        let prefix = batch_idx * slabs_per_batch + slab;
                        let src_base = prefix * update_slab;
                        let dst_base = prefix * cache_slab;
                        let first_elems = first_rows * inner;
                        staged[dst_base + start * inner..dst_base + start * inner + first_elems]
                            .copy_from_slice(&update_slice[src_base..src_base + first_elems]);
                        if wrap_rows > 0 {
                            let wrap_elems = wrap_rows * inner;
                            staged[dst_base..dst_base + wrap_elems].copy_from_slice(
                                &update_slice
                                    [src_base + first_elems..src_base + first_elems + wrap_elems],
                            );
                        }
                    }
                }
            }
        }
    }
    if wrote_direct {
        return Ok(());
    }
    write_dense::<T>(present, &staged)
}

#[allow(clippy::too_many_arguments)]
unsafe fn scatter_into_raw_bytes<T>(
    update_values: &[T],
    destination: *mut u8,
    batch: usize,
    starts: Option<&[usize]>,
    slabs_per_batch: usize,
    cache_slab: usize,
    update_slab: usize,
    inner: usize,
    rows: usize,
    capacity: usize,
    bytes_per_element: usize,
) {
    for batch_idx in 0..batch {
        let start = starts.map_or(0, |s| s[batch_idx]);
        let first_rows = (capacity - start).min(rows);
        let wrap_rows = rows - first_rows;
        let first_elems = first_rows * inner;
        let wrap_elems = wrap_rows * inner;
        for slab in 0..slabs_per_batch {
            let prefix = batch_idx * slabs_per_batch + slab;
            let src_base = prefix * update_slab;
            let dst_base = prefix * cache_slab;
            // SAFETY: caller proved `destination` covers the full cache byte range and
            // does not overlap `update_values`; byte copies support unaligned origins.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    update_values[src_base..].as_ptr().cast::<u8>(),
                    destination.add((dst_base + start * inner) * bytes_per_element),
                    first_elems * bytes_per_element,
                );
                if wrap_elems > 0 {
                    std::ptr::copy_nonoverlapping(
                        update_values[src_base + first_elems..]
                            .as_ptr()
                            .cast::<u8>(),
                        destination.add(dst_base * bytes_per_element),
                        wrap_elems * bytes_per_element,
                    );
                }
            }
        }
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
    past: &TensorView,
    update: &TensorView,
    present: &mut TensorMut,
    axis: usize,
    starts: Option<&[usize]>,
) -> Result<()> {
    let elements = present.validate()?;
    let rows = update.shape[axis];
    if rows == 0 {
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

    let capacity = past.shape[axis];
    let inner: usize = past.shape[axis + 1..].iter().product();
    let cache_slab = capacity * inner;
    let update_slab = rows * inner;
    let slabs_per_batch = elements / (past.shape[0] * cache_slab);
    let destination = present.data_ptr_mut::<u8>();
    // SAFETY: `destination` covers `elements` contiguous `T`s; `update_values` is
    // strictly disjoint from `destination` (either non-overlapping borrow or owned Vec).
    unsafe {
        scatter_into_raw_bytes(
            &update_values,
            destination,
            past.shape[0],
            starts,
            slabs_per_batch,
            cache_slab,
            update_slab,
            inner,
            rows,
            capacity,
            bytes_per_element,
        );
    }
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
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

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
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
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
