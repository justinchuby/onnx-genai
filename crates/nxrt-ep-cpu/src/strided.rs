//! Strided-view access helpers shared by the CPU kernels (`docs/architecture/ORT2.md` §5).
//!
//! Every kernel input arrives as a [`TensorView`](nxrt_ep_api::TensorView)
//! that may be **non-contiguous** — a transposed weight, a broadcast bias, a
//! sliced activation — carrying DLPack-style element strides (possibly negative)
//! and a byte offset to the element origin. These helpers turn that description
//! into safe row-major iteration and centralize the two unsafe operations the
//! CPU EP needs: reading and writing an element at a computed offset.
//!
//! ## Enforcing Holden's view-bounds invariant (ep-api safety review #1)
//!
//! A `TensorView` does not know the size of its backing allocation, so
//! [`TensorView::validate`](nxrt_ep_api::TensorView::validate) cannot
//! check storage bounds. [`nxrt_ep_api::tensor::view_in_bounds`] closes that gap: given the backing
//! allocation length it verifies that **both** the minimum and maximum byte
//! addressed by the (shape, strides, byte_offset) triple — accounting for
//! negative strides — lie inside `[0, buffer_len)`. Callers that own the buffer
//! (the session, Track D) MUST call it before handing a view to a kernel.

pub(crate) use nxrt_ep_api::tensor::host::{elem_offset, next_index};
use nxrt_ep_api::{EpError, Result};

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
    view: &nxrt_ep_api::TensorView,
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
    let range = nxrt_ir::ViewElementRange::new(view.shape, view.strides)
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
}

#[cfg(test)]
mod host_geometry_tests {
    use super::*;
    use nxrt_ep_api::{DevicePtr, TensorView};
    use nxrt_ir::{DataType, DeviceId};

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
