//! Strided-view access helpers shared by the CPU kernels (`docs/architecture/ORT2.md` §5).
//!
//! Every kernel input arrives as a [`TensorView`](onnx_runtime_ep_api::TensorView)
//! that may be **non-contiguous** — a transposed weight, a broadcast bias, a
//! sliced activation — carrying DLPack-style element strides (possibly negative)
//! and a byte offset to the element origin. These helpers turn that description
//! into safe row-major iteration and centralize the two unsafe operations the
//! CPU EP needs: reading and writing an element at a computed offset.
//!
//! ## Enforcing Holden's view-bounds invariant (ep-api safety review #1)
//!
//! A `TensorView` does not know the size of its backing allocation, so
//! [`TensorView::validate`](onnx_runtime_ep_api::TensorView::validate) cannot
//! check storage bounds. [`view_in_bounds`] closes that gap: given the backing
//! allocation length it verifies that **both** the minimum and maximum byte
//! addressed by the (shape, strides, byte_offset) triple — accounting for
//! negative strides — lie inside `[0, buffer_len)`. Callers that own the buffer
//! (the session, Track D) MUST call it before handing a view to a kernel.

use onnx_runtime_ep_api::{EpError, Result};

/// Advance a row-major multi-dimensional index in place.
///
/// Returns `true` if `index` now points at the next element, or `false` when
/// the iteration space is exhausted (the index wrapped back to all-zero). A
/// rank-0 (scalar) shape has exactly one element, so the first call returns
/// `false`.
pub fn next_index(shape: &[usize], index: &mut [usize]) -> bool {
    for axis in (0..shape.len()).rev() {
        index[axis] += 1;
        if index[axis] < shape[axis] {
            return true;
        }
        index[axis] = 0;
    }
    false
}

/// Element offset (in elements, may be negative) of `index` from the element
/// origin, given `strides` in elements.
pub fn elem_offset(strides: &[i64], index: &[usize]) -> isize {
    let mut offset = 0i64;
    for (stride, &i) in strides.iter().zip(index) {
        offset += stride * i as i64;
    }
    offset as isize
}

/// The number of elements described by `shape`.
pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Whether two stride slices agree on every non-unit (`dim > 1`) axis of `shape`.
///
/// Axes with `dim <= 1` have at most index `0`, so differing strides on unit
/// axes (for example from zero-copy `Slice` views) do not change physical
/// traversal order.
#[inline]
pub(crate) fn strides_match_nonunit(shape: &[usize], a: &[i64], b: &[i64]) -> bool {
    a.len() == shape.len()
        && b.len() == shape.len()
        && shape
            .iter()
            .enumerate()
            .all(|(i, &dim)| dim <= 1 || a[i] == b[i])
}

/// Decompose a forward host view into `(rows, cols, row_stride)` when its
/// trailing non-unit dimensions are contiguous (`cols` elements, stride 1) and
/// its outer non-unit dimensions step uniformly by `row_stride >= cols`.
#[inline]
pub(crate) fn row_strided_layout(
    shape: &[usize],
    strides: &[i64],
) -> Option<(usize, usize, usize)> {
    if shape.len() != strides.len() || shape.contains(&0) {
        return None;
    }
    let mut cols = 1usize;
    let mut idx = shape.len();
    while idx > 0 {
        idx -= 1;
        let dim = shape[idx];
        if dim == 1 {
            continue;
        }
        let stride = usize::try_from(strides[idx]).ok()?;
        if stride == cols {
            cols = cols.checked_mul(dim)?;
        } else {
            let row_stride = stride;
            if row_stride < cols {
                return None;
            }
            let mut rows = dim;
            let mut expected = row_stride.checked_mul(dim)?;
            while idx > 0 {
                idx -= 1;
                let outer_dim = shape[idx];
                if outer_dim == 1 {
                    continue;
                }
                if usize::try_from(strides[idx]).ok()? != expected {
                    return None;
                }
                rows = rows.checked_mul(outer_dim)?;
                expected = expected.checked_mul(outer_dim)?;
            }
            return Some((rows, cols, row_stride));
        }
    }
    Some((1, cols, cols))
}

/// Provenance-preserving `Send + Sync` wrapper around a read-only raw pointer
/// for scoped parallel row-strided kernels that must not form slices over
/// inter-row padding gaps.
#[derive(Clone, Copy)]
pub(crate) struct SyncConstPtr<T>(pub(crate) *const T);

impl<T> SyncConstPtr<T> {
    #[inline(always)]
    pub(crate) fn as_ptr(&self) -> *const T {
        self.0
    }
}

// SAFETY: Callers guarantee the pointed-to rows remain live and immutable for
// the duration of the synchronous parallel scope.
unsafe impl<T> Send for SyncConstPtr<T> {}
unsafe impl<T> Sync for SyncConstPtr<T> {}

/// Provenance-preserving `Send + Sync` wrapper around a mutable raw pointer
/// for scoped parallel kernels whose workers write strictly disjoint index
/// ranges across two synchronized outputs or exact-alias buffers.
#[derive(Clone, Copy)]
pub(crate) struct SyncMutPtr<T>(pub(crate) *mut T);

impl<T> SyncMutPtr<T> {
    #[inline(always)]
    pub(crate) fn as_ptr(&self) -> *mut T {
        self.0
    }
}

// SAFETY: Callers guarantee the pointed-to buffer remains live for the
// synchronous parallel scope and workers access strictly disjoint elements.
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}

/// Verify that every byte a view of `shape`/`strides`/`byte_offset` can address
/// falls within `[0, buffer_len)` for an element size of `esize` bytes.
///
/// This is the storage-bounds check that
/// [`TensorView::validate`](onnx_runtime_ep_api::TensorView::validate)
/// intentionally omits (it cannot see the allocation size). It upholds ep-api
/// safety-review invariant #1 and MUST run before any kernel dereferences a
/// view whose backing length is known to the caller.
pub fn view_in_bounds(
    shape: &[usize],
    strides: &[i64],
    byte_offset: usize,
    esize: usize,
    buffer_len: usize,
) -> Result<()> {
    let Some(range) = onnx_runtime_ir::ViewElementRange::new(shape, strides).map_err(|error| {
        EpError::InvalidTensorView {
            reason: error.to_string(),
        }
    })?
    else {
        return Ok(());
    };
    let (min_elem, max_elem) = (range.minimum(), range.maximum());
    // Compute the addressed byte range in i128 so the element→byte multiply and
    // the origin offset can never wrap: a huge static shape whose
    // `max_elem * esize` overflows i64 would otherwise wrap *below* buffer_len
    // and silently pass this gate, then read/write out of bounds. Any overflow
    // of even the i128 math is turned into a rejection, never a silent pass.
    let esize = esize as i128;
    let origin = byte_offset as i128;
    let lo = min_elem
        .checked_mul(esize)
        .and_then(|m| origin.checked_add(m));
    let hi = max_elem
        .checked_mul(esize)
        .and_then(|m| origin.checked_add(m))
        .and_then(|h| h.checked_add(esize)); // exclusive upper bound
    let (lo, hi) = match (lo, hi) {
        (Some(lo), Some(hi)) => (lo, hi),
        _ => {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "view address computation overflowed (shape {shape:?}, strides {strides:?}, \
                     byte_offset {byte_offset}, esize {esize})"
                ),
            });
        }
    };
    if lo < 0 || hi > buffer_len as i128 {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "view addresses bytes [{lo}, {hi}) outside backing allocation [0, {buffer_len})"
            ),
        });
    }
    Ok(())
}

/// Descriptor geometry only: not allocation bounds, initialization, alignment,
/// contiguity, ownership or lifetime permission. Constructed by typed validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostStorageGeometry {
    elements: usize,
    byte_span: Option<(usize, usize)>,
}
impl HostStorageGeometry {
    pub(crate) fn elements(self) -> usize {
        self.elements
    }
    pub(crate) fn overlaps_range(self, start: usize, end: usize) -> bool {
        self.byte_span
            .is_some_and(|(low, high)| start < high && low < end)
    }
    pub(crate) fn overlaps(self, other: Self) -> bool {
        match (self.byte_span, other.byte_span) {
            (Some((a, b)), Some((c, d))) => a < d && c < b,
            _ => false,
        }
    }
}

/// Validate fixed-width numeric Host storage before raw scalar/row reads.
/// Returns checked logical count and byte-span geometry. Allocation bounds and
/// lifetime remain the owning EP's contract. No payload is read or allocated.
pub(crate) fn validate_host_storage<T: crate::dtype::NumericElem>(
    op: &str,
    name: &str,
    view: &onnx_runtime_ep_api::TensorView,
) -> Result<HostStorageGeometry> {
    let count = view.validate().map_err(|e| {
        EpError::KernelFailed(format!(
            "{op}: invalid {name}: {e}; bind valid Host storage"
        ))
    })?;
    if view.dtype != T::DTYPE || !view.device.is_host_accessible() {
        return Err(EpError::KernelFailed(format!(
            "{op}: {name} must be Host-accessible {:?}, got {:?} on {:?}; explicitly transfer and bind the matching storage type",
            T::DTYPE,
            view.dtype,
            view.device
        )));
    }
    let invalid = || {
        EpError::KernelFailed(format!(
            "{op}: {name} shape {:?}, strides {:?}, byte_offset {} has an unaddressable span; bind valid Host backing with representable strides and offsets",
            view.shape, view.strides, view.byte_offset
        ))
    };
    if size_of::<T>() == 0 {
        return Err(invalid());
    }
    std::alloc::Layout::array::<T>(count).map_err(|_| invalid())?;
    let origin = (view.data.0 as usize)
        .checked_add(view.byte_offset)
        .ok_or_else(invalid)?;
    if count == 0 {
        return Ok(HostStorageGeometry {
            elements: 0,
            byte_span: None,
        });
    }
    let range = onnx_runtime_ir::ViewElementRange::new(view.shape, view.strides)
        .map_err(|_| invalid())?
        .expect("validated nonempty view has an element range");
    let (low, high) = (range.minimum(), range.maximum());
    let span = high
        .checked_sub(low)
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_mul(size_of::<T>() as i128))
        .ok_or_else(invalid)?;
    if span > isize::MAX as i128 {
        return Err(invalid());
    }
    let offset = |n: i128| {
        n.checked_mul(size_of::<T>() as i128)
            .and_then(|n| isize::try_from(n).ok())
            .ok_or_else(invalid)
    };
    let start = origin
        .checked_add_signed(offset(low)?)
        .ok_or_else(invalid)?;
    let end = origin
        .checked_add_signed(offset(high.checked_add(1).ok_or_else(invalid)?)?)
        .ok_or_else(invalid)?;
    Ok(HostStorageGeometry {
        elements: count,
        byte_span: Some((start, end)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_index_walks_row_major() {
        let shape = [2usize, 3];
        let mut idx = [0usize, 0];
        let mut seen = vec![idx];
        while next_index(&shape, &mut idx) {
            seen.push(idx);
        }
        assert_eq!(seen.len(), 6);
        assert_eq!(seen[0], [0, 0]);
        assert_eq!(seen[1], [0, 1]);
        assert_eq!(seen[3], [1, 0]);
        assert_eq!(seen[5], [1, 2]);
    }

    #[test]
    fn scalar_has_single_element() {
        let shape: [usize; 0] = [];
        let mut idx: [usize; 0] = [];
        assert!(!next_index(&shape, &mut idx));
    }

    #[test]
    fn offset_uses_strides() {
        // transposed [3,2] over [2,3] contiguous: strides [1,3]
        assert_eq!(elem_offset(&[1, 3], &[0, 0]), 0);
        assert_eq!(elem_offset(&[1, 3], &[2, 1]), 2 + 3);
    }

    #[test]
    fn bounds_accept_contiguous_and_reject_overrun() {
        // [2,3] f32 contiguous needs 24 bytes
        assert!(view_in_bounds(&[2, 3], &[3, 1], 0, 4, 24).is_ok());
        assert!(view_in_bounds(&[2, 3], &[3, 1], 0, 4, 23).is_err());
    }

    #[test]
    fn bounds_reject_negative_stride_underrun() {
        // stride -1 with origin at byte 0 would read before the buffer
        assert!(view_in_bounds(&[4], &[-1], 0, 4, 16).is_err());
        // ...but with the origin at the last element it is in bounds
        assert!(view_in_bounds(&[4], &[-1], 12, 4, 16).is_ok());
    }

    #[test]
    fn empty_tensor_is_in_bounds() {
        assert!(view_in_bounds(&[0, 5], &[5, 1], 0, 4, 0).is_ok());
        for shape in [[0, usize::MAX, 2], [usize::MAX, 0, 2], [usize::MAX, 2, 0]] {
            assert!(view_in_bounds(&shape, &[i64::MIN; 3], usize::MAX, 4, 0).is_ok());
            assert!(view_in_bounds(&shape, &[0; 2], 0, 4, 0).is_err());
        }
        assert!(view_in_bounds(&[], &[], 0, 4, 0).is_err());
        assert!(view_in_bounds(&[], &[], 0, 4, 4).is_ok());
    }

    /// H-D1 (bounds layer): a view whose `max_elem * esize` would overflow i64
    /// must be REJECTED. The old i64 gate wrapped this product below
    /// `buffer_len` and silently passed, enabling an out-of-bounds access on an
    /// under-sized buffer. The i128 computation makes the wrap impossible.
    #[test]
    fn bounds_reject_i64_element_product_and_sum_wraparound() {
        for (shape, strides) in [(vec![3], vec![i64::MAX]), (vec![2, 2], vec![i64::MAX; 2])] {
            let result = std::panic::catch_unwind(|| view_in_bounds(&shape, &strides, 8, 4, 12));
            assert!(
                result.is_ok(),
                "invalid view geometry must return an error, not panic"
            );
            assert!(
                result.unwrap().is_err(),
                "wrapped negative extents must not pass the backing gate"
            );
        }
    }

    #[test]
    fn bounds_reject_overflowing_address_math() {
        // max_elem = (2-1) * i64::MAX = i64::MAX; * esize (8) overflows i64.
        let shape = [2usize];
        let strides = [i64::MAX];
        let err = view_in_bounds(&shape, &strides, 0, 8, 1024);
        assert!(
            err.is_err(),
            "an address computation that overflows must be rejected, never wrap-passed"
        );
    }
}

#[cfg(test)]
mod host_geometry_tests {
    use super::*;
    use onnx_runtime_ep_api::{DevicePtr, TensorView};
    use onnx_runtime_ir::{DataType, DeviceId};

    #[test]
    fn geometry_keeps_actual_storage_width_negative_strides_and_offsets() {
        let f32_data = [0f32; 32];
        let f32_view = TensorView::new(
            DevicePtr(f32_data.as_ptr().cast()),
            DataType::Float32,
            &[2, 3],
            &[4, -1],
            DeviceId::cpu(),
        )
        .with_byte_offset(16);
        let f32_geometry =
            validate_host_storage::<f32>("geometry test", "f32 weights", &f32_view).unwrap();
        let base = f32_data.as_ptr() as usize;
        assert_eq!(f32_geometry.elements(), 6);
        assert_eq!(f32_geometry.byte_span, Some((base + 8, base + 36)));
        let half_data = [half::f16::ZERO; 32];
        let half_view = TensorView::new(
            DevicePtr(half_data.as_ptr().cast()),
            DataType::Float16,
            &[2, 3],
            &[4, -1],
            DeviceId::cpu(),
        )
        .with_byte_offset(8);
        let half_geometry =
            validate_host_storage::<half::f16>("geometry test", "half weights", &half_view)
                .unwrap();
        let base = half_data.as_ptr() as usize;
        assert_eq!(half_geometry.elements(), 6);
        assert_eq!(half_geometry.byte_span, Some((base + 4, base + 18)));
    }

    #[test]
    fn mixed_width_overlap_distinguishes_adjacent_empty_and_reversed_views() {
        let storage = [0u32; 32];
        let base = DevicePtr(storage.as_ptr().cast());
        let float = TensorView::new(base, DataType::Float32, &[4], &[1], DeviceId::cpu())
            .with_byte_offset(8);
        let reverse = TensorView::new(base, DataType::Float32, &[4], &[-1], DeviceId::cpu())
            .with_byte_offset(20);
        let a = validate_host_storage::<f32>("geometry test", "float", &float).unwrap();
        let b = validate_host_storage::<f32>("geometry test", "reverse", &reverse).unwrap();
        assert_eq!(a, b);
        assert!(a.overlaps(b));
        for (offset, overlap) in [(7, false), (8, true), (23, true), (24, false)] {
            let byte = TensorView::new(base, DataType::Uint8, &[1], &[1], DeviceId::cpu())
                .with_byte_offset(offset);
            let byte = validate_host_storage::<u8>("geometry test", "byte", &byte).unwrap();
            assert_eq!(a.overlaps(byte), overlap);
            assert_eq!(byte.overlaps(a), overlap);
        }
        let empty = TensorView::new(
            base,
            DataType::Float32,
            &[0, usize::MAX],
            &[i64::MAX, i64::MAX],
            DeviceId::cpu(),
        );
        let empty = validate_host_storage::<f32>("geometry test", "empty", &empty).unwrap();
        assert_eq!(empty.elements(), 0);
        assert_eq!(empty.byte_span, None);
        assert!(!empty.overlaps(a));
    }

    #[test]
    fn geometry_rejects_address_overflow_even_for_empty_origins_without_reads() {
        let base = DevicePtr((usize::MAX - 3) as *const _);
        let nonempty = TensorView::new(base, DataType::Float32, &[2], &[1], DeviceId::cpu());
        let empty = TensorView::new(base, DataType::Float32, &[0], &[1], DeviceId::cpu())
            .with_byte_offset(8);
        for view in [nonempty, empty] {
            let error =
                validate_host_storage::<f32>("geometry test", "weights", &view).unwrap_err();
            assert!(
                error.to_string().contains("weights")
                    && error.to_string().contains("unaddressable"),
                "{error}"
            );
        }
    }
}
