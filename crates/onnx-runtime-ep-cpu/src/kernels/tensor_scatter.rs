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

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::{check_arity, to_dense_i64};
use crate::dispatch_arith;
use crate::dtype::{NumericElem, to_dense, write_dense};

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
    if input_dtypes.len() == 3 && input_dtypes[2] != DataType::Int64 {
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
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("TensorScatter", inputs, outputs, 2, 3, 1)?;
        dispatch_arith!(inputs[0].dtype, "TensorScatter", T => {
            tensor_scatter_typed::<T>(self, inputs, outputs)
        })
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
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
    if max_sequence_length == 0 {
        return Err(EpError::KernelFailed(
            "TensorScatter: cache capacity must be non-zero".into(),
        ));
    }

    let batch = past.shape[0];
    let write_indices = match inputs.get(2).filter(|view| !view.is_absent()) {
        None => vec![0i64; batch],
        Some(view) => {
            if view.dtype != DataType::Int64 {
                return Err(EpError::KernelFailed(
                    "TensorScatter: write_indices must be Int64".into(),
                ));
            }
            let values = to_dense_i64(view)?;
            if values.len() != batch {
                return Err(EpError::KernelFailed(format!(
                    "TensorScatter: write_indices has {} entries but the batch is {batch}",
                    values.len()
                )));
            }
            values
        }
    };

    let present = &mut outputs[0];
    if !present.is_absent()
        && past.device == present.device
        && present.device.is_host_accessible()
        && past.is_contiguous()
        && present.is_contiguous()
        && past.data_ptr::<u8>() == present.data_ptr_mut::<u8>().cast_const()
    {
        return write_aliased_rows::<T>(past, update, present, axis, &write_indices, kernel.mode);
    }

    // The output starts as the untouched cache; only the written slice differs.
    let mut present = to_dense::<T>(past)?;
    let update_values = to_dense::<T>(update)?;
    if update_values.is_empty() {
        return write_dense::<T>(&mut outputs[0], &present);
    }
    let rows = sequence_length;
    let capacity = max_sequence_length;
    let starts = resolve_batch_starts(&write_indices, rows, capacity, kernel.mode)?;
    let inner: usize = past.shape[axis + 1..].iter().product();
    let cache_slab = capacity * inner;
    let update_slab = rows * inner;
    let slabs_per_batch = present.len() / (batch * cache_slab);
    for (batch_idx, start) in starts.into_iter().enumerate() {
        let first_rows = (capacity - start).min(rows);
        let wrap_rows = rows - first_rows;
        for slab in 0..slabs_per_batch {
            let prefix = batch_idx * slabs_per_batch + slab;
            let src_base = prefix * update_slab;
            let dst_base = prefix * cache_slab;
            let first_elems = first_rows * inner;
            present[dst_base + start * inner..dst_base + start * inner + first_elems]
                .copy_from_slice(&update_values[src_base..src_base + first_elems]);
            if wrap_rows > 0 {
                let wrap_elems = wrap_rows * inner;
                present[dst_base..dst_base + wrap_elems].copy_from_slice(
                    &update_values[src_base + first_elems..src_base + first_elems + wrap_elems],
                );
            }
        }
    }

    write_dense::<T>(&mut outputs[0], &present)
}

/// Validate all batch write indices up front before mutating any cache bytes.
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

/// The caller has established exact, contiguous past/present aliasing. Stage
/// only the update in case it is itself a view into the cache, and check all
/// batch offsets before touching any of the live backing.
fn write_aliased_rows<T: NumericElem>(
    past: &TensorView,
    update: &TensorView,
    present: &mut TensorMut,
    axis: usize,
    write_indices: &[i64],
    mode: WriteMode,
) -> Result<()> {
    past.validate()?;
    let elements = present.validate()?;
    let update_values = to_dense::<T>(update)?;
    if update_values.is_empty() {
        return Ok(());
    }
    let rows = update.shape[axis];
    let capacity = past.shape[axis];
    let starts = resolve_batch_starts(write_indices, rows, capacity, mode)?;
    let inner: usize = past.shape[axis + 1..].iter().product();
    let cache_slab = capacity * inner;
    let update_slab = rows * inner;
    let slabs_per_batch = elements / (past.shape[0] * cache_slab);
    let bytes_per_element = std::mem::size_of::<T>();
    let destination = present.data_ptr_mut::<u8>();
    for (batch, start) in starts.into_iter().enumerate() {
        let first_rows = (capacity - start).min(rows);
        let wrap_rows = rows - first_rows;
        let first_elems = first_rows * inner;
        let wrap_elems = wrap_rows * inner;
        for slab in 0..slabs_per_batch {
            let prefix = batch * slabs_per_batch + slab;
            let src_base = prefix * update_slab;
            let dst_base = prefix * cache_slab;
            // SAFETY: validated dense backing and every batch row range lie
            // inside the exclusive output. Source is an independent owned
            // buffer and byte copies work at unaligned tensor origins.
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
    let rank_i64 = rank as i64;
    let normalized = if axis < 0 { axis + rank_i64 } else { axis };
    if normalized < 0 || normalized >= rank_i64 {
        return Err(EpError::KernelFailed(format!(
            "TensorScatter: axis {axis} is out of range for rank {rank}"
        )));
    }
    Ok(normalized as usize)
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
}
