//! Zero-copy device tensor views (§5.4) and their DLPack alignment (§5.3).
//!
//! These are thin, non-owning views over device-resident memory used at the
//! kernel boundary. They intentionally use raw device pointers; the owning
//! session/EP guarantees the backing memory outlives the view.
//!
//! ## DLPack correspondence (§5.3)
//!
//! A [`TensorView`] carries exactly the fields a DLPack `DLTensor` needs to be
//! reconstructed, so import/export is a field-wise mapping rather than a copy:
//!
//! | `DLTensor`            | `TensorView`                |
//! |----------------------|-----------------------------|
//! | `data`               | [`TensorView::data`]        |
//! | `byte_offset`        | [`TensorView::byte_offset`] |
//! | `shape` / `ndim`     | [`TensorView::shape`]       |
//! | `strides` (elements) | [`TensorView::strides`]     |
//! | `device`             | [`TensorView::device`]      |
//! | `dtype`              | [`TensorView::dtype`]       |
//!
//! DLPack keeps `byte_offset` *separate* from `data` (the base pointer is the
//! allocation start; `byte_offset` selects the element origin) and permits
//! negative strides. Both are representable here: strides are `i64` and the
//! offset is applied lazily by [`TensorView::data_ptr`]. Use
//! [`TensorView::validate`] to check the invariants of an imported view before
//! handing it to a kernel.

pub use nxrt_ir::ExternalMmapRegion;
use nxrt_ir::{DataType, DeviceId, ViewElementRange};
use nxrt_memory_api::{AllocationIdentity, ProviderContextIdentity};
use std::marker::PhantomData;

use crate::error::{EpError, Result};

pub mod host;
pub mod host_broadcast;
pub mod host_concat;
pub mod host_payload;
pub mod host_permutation;
pub mod host_reshape;
pub mod host_slice;
pub mod host_tile;

/// An opaque immutable device pointer (a host pointer for CPU tensors).
#[derive(Clone, Copy, Debug)]
pub struct DevicePtr(pub *const std::ffi::c_void);

/// An opaque mutable device pointer.
#[derive(Clone, Copy, Debug)]
pub struct DevicePtrMut(pub *mut std::ffi::c_void);

/// Lifetime capability for one actual managed, physically stable allocation.
/// This grants neither immutability, exclusive access nor device completion.
///
/// # Safety
/// Implementations must report the exact original allocation identity, device,
/// base and extent, and retain its real owner, original grants and release/code
/// context until the final retained handle is dropped. `retain` must extend that
/// same ownership, never manufacture a replacement or merely pin a quota token.
/// Physical backing must remain unchanged for the entire retained lifetime.
/// Handles reporting the same complete allocation identity and device must
/// share the same original owner and permanent completion-invalidation state.
/// Query methods must not allocate, clone ownership or issue quota requests.
/// Consumers must validate the CURRENT view against this extent before export:
/// public TensorView fields may have changed since attachment.
pub unsafe trait RetainedInputBacking: std::fmt::Debug + Send + Sync {
    fn identity(&self) -> AllocationIdentity;
    fn device(&self) -> DeviceId;
    fn base(&self) -> DevicePtr;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Whether device completion still permits access to this original owner.
    fn completion_is_valid(&self) -> bool;
    /// Permanently revoke access after device completion could not be proven.
    /// Every retained clone must observe this state and final release must keep
    /// the original allocation and its funding quarantined.
    fn invalidate_completion(&self);
    /// Cold cache installation/replacement only. Queries borrow this handle.
    fn retain(&self) -> Box<dyn RetainedInputBacking>;
}

/// Provenance relevant to kernels that can consume lazy external weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TensorBacking {
    #[default]
    Opaque,
    /// Read-only bytes directly alias an ONNX external-data mmap.
    ExternalMmap(ExternalMmapRegion),
    /// Exact provider-owned immutable allocation selected by a kernel's
    /// constant-binding override.
    Sealed {
        provider_context: ProviderContextIdentity,
        allocation: AllocationIdentity,
    },
}

impl DevicePtr {
    /// Reinterpret as a typed const pointer. Caller ensures the element type.
    pub fn as_ptr<T>(self) -> *const T {
        self.0 as *const T
    }

    /// Whether the underlying address is null.
    pub fn is_null(self) -> bool {
        self.0.is_null()
    }
}

impl DevicePtrMut {
    /// Reinterpret as a typed mutable pointer. Caller ensures the element type.
    pub fn as_ptr<T>(self) -> *mut T {
        self.0 as *mut T
    }

    /// Whether the underlying address is null.
    pub fn is_null(self) -> bool {
        self.0.is_null()
    }
}

/// Validate every addressed byte of a fixed-width view against its backing.
///
/// [`TensorView::validate`] cannot see the allocation length. A caller that
/// owns the backing must check bounds before any kernel reads or writes it.
pub fn view_in_bounds(
    shape: &[usize],
    strides: &[i64],
    byte_offset: usize,
    esize: usize,
    buffer_len: usize,
) -> Result<()> {
    let Some(range) =
        ViewElementRange::new(shape, strides).map_err(|error| EpError::InvalidTensorView {
            reason: error.to_string(),
        })?
    else {
        return Ok(());
    };
    let esize = esize as i128;
    let origin = byte_offset as i128;
    // The extrema are signed. Reject overflow even in the widened arithmetic.
    let lo = range
        .minimum()
        .checked_mul(esize)
        .and_then(|m| origin.checked_add(m));
    let hi = range
        .maximum()
        .checked_mul(esize)
        .and_then(|m| origin.checked_add(m))
        .and_then(|h| h.checked_add(esize));
    let (Some(lo), Some(hi)) = (lo, hi) else {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "view address computation overflowed (shape {shape:?}, strides {strides:?}, \
                 byte_offset {byte_offset}, esize {esize})"
            ),
        });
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

/// Shared invariant check for both view kinds (§5.3 DLPack import path).
///
/// Verifies the properties a kernel relies on: matching rank between `shape`
/// and `strides`, a raw-view-representable dtype, and a `byte_offset` that is
/// a multiple of the element size. Base-pointer alignment is not guaranteed;
/// typed slice borrowers must check the actual element origin. Storage bounds cannot be
/// checked here — the view does not know its backing allocation size — so that
/// remains the backing owner's responsibility through [`view_in_bounds`].
fn validate_view(
    data_is_null: bool,
    dtype: DataType,
    shape: &[usize],
    strides: &[i64],
    byte_offset: usize,
) -> Result<usize> {
    if data_is_null {
        return Err(EpError::InvalidTensorView {
            reason: "data pointer is null".into(),
        });
    }
    if shape.len() != strides.len() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "rank mismatch: shape has {} dims but strides has {}",
                shape.len(),
                strides.len()
            ),
        });
    }
    if dtype == DataType::String {
        return Err(EpError::InvalidTensorView {
            reason: "String dtype has no fixed-width raw layout".into(),
        });
    }
    let count = nxrt_ir::checked_numel(shape).ok_or_else(|| EpError::InvalidTensorView {
        reason: format!("shape {shape:?} has a nonempty element count that overflows usize; reduce tensor dimensions"),
    })?;
    if dtype == DataType::Undefined {
        return Err(EpError::InvalidTensorView {
            reason: "Undefined dtype has no fixed-width raw layout; bind a concrete numeric dtype"
                .into(),
        });
    }
    dtype.checked_storage_bytes(count).ok_or_else(|| EpError::InvalidTensorView {
        reason: format!("dense byte count overflows usize for {dtype:?} shape {shape:?}; reduce tensor dimensions"),
    })?;
    // For fixed-width (non-sub-byte) types the element origin must land on an
    // element boundary; sub-byte packed types are addressed per byte.
    let esize = dtype.byte_size();
    if esize > 1 && !byte_offset.is_multiple_of(esize) {
        return Err(EpError::InvalidTensorView {
            reason: format!("byte_offset {byte_offset} is not a multiple of element size {esize}"),
        });
    }
    Ok(count)
}

/// Immutable, non-owning view of a tensor on any device.
#[derive(Clone, Copy)]
pub struct TensorView<'a> {
    pub data: DevicePtr,
    pub dtype: DataType,
    pub shape: &'a [usize],
    /// Strides in **elements** (may be negative, matching DLPack).
    pub strides: &'a [i64],
    /// Offset in **bytes** of the element origin from `data` (DLPack semantics).
    pub byte_offset: usize,
    pub device: DeviceId,
    pub backing: TensorBacking,
    retained_backing: Option<&'a dyn RetainedInputBacking>,
    mapped_source: Option<&'a [u8]>,
    #[cfg(feature = "ort-bridge")]
    mapped_source_retention: Option<crate::abi::resources::MappedSourceRetention<'a>>,
    _marker: PhantomData<&'a ()>,
}

impl<'a> TensorView<'a> {
    /// Construct a zero-offset view. `data` must remain valid for `'a`.
    pub fn new(
        data: DevicePtr,
        dtype: DataType,
        shape: &'a [usize],
        strides: &'a [i64],
        device: DeviceId,
    ) -> Self {
        Self {
            data,
            dtype,
            shape,
            strides,
            byte_offset: 0,
            device,
            backing: TensorBacking::Opaque,
            retained_backing: None,
            mapped_source: None,
            #[cfg(feature = "ort-bridge")]
            mapped_source_retention: None,
            _marker: PhantomData,
        }
    }

    /// Attach a live, certified immutable mapping covering this dense view.
    #[cfg(feature = "ort-bridge")]
    pub(crate) fn with_mapped_source(
        mut self,
        backing: &'a [u8],
        offset: usize,
        retention: crate::abi::resources::MappedSourceRetention<'a>,
    ) -> Self {
        if self.device.is_host_accessible()
            && self.is_contiguous()
            && !self.is_absent()
            && self.validate().is_ok()
            && backing.get(offset..).is_some_and(|tail| {
                tail.as_ptr() == self.data_ptr::<u8>() && self.byte_size() <= tail.len()
            })
        {
            self.mapped_source = Some(backing);
            self.mapped_source_retention = Some(retention);
        }
        self
    }

    /// Full immutable mapping proven by the host for this Compute input.
    pub fn mapped_source(&self) -> Option<&'a [u8]> {
        self.mapped_source
    }

    /// Stable identity of the mapped owner, when the host can retain it.
    #[cfg(feature = "ort-bridge")]
    pub fn mapped_source_identity(&self) -> Option<u64> {
        self.mapped_source_retention.map(|source| source.identity)
    }

    /// Acquire an owner only when a prepared device binding must outlive this call.
    #[cfg(feature = "ort-bridge")]
    pub fn retain_mapped_source(
        &self,
    ) -> Result<Option<crate::abi::resources::RetainedMappedSource>> {
        self.mapped_source_retention
            .zip(self.mapped_source)
            .map(|(source, backing)| source.retain(backing))
            .transpose()
    }

    /// Construct an **absent** view: the positional placeholder an executor
    /// passes for an *omitted optional input* (an ONNX empty-string input name).
    /// It carries a null pointer and an empty shape so it can never be read as a
    /// real tensor — kernels test [`TensorView::is_absent`] before touching an
    /// optional slot. This preserves positional arity so a later present input
    /// (e.g. `Slice`'s `steps` when `axes` is omitted) is not misread as the
    /// omitted one.
    pub fn absent(dtype: DataType) -> Self {
        Self {
            data: DevicePtr(std::ptr::null()),
            dtype,
            shape: &[],
            strides: &[],
            byte_offset: 0,
            device: DeviceId::cpu(),
            backing: TensorBacking::Opaque,
            retained_backing: None,
            mapped_source: None,
            #[cfg(feature = "ort-bridge")]
            mapped_source_retention: None,
            _marker: PhantomData,
        }
    }

    /// Whether this view is the [`TensorView::absent`] placeholder for an
    /// omitted optional input (null backing pointer). Kernels with optional
    /// inputs check this to distinguish "input not supplied" from a real,
    /// possibly-empty, tensor.
    pub fn is_absent(&self) -> bool {
        self.data.is_null()
    }

    /// Set the DLPack-style byte offset of the element origin.
    pub fn with_byte_offset(mut self, byte_offset: usize) -> Self {
        self.byte_offset = byte_offset;
        self
    }

    pub fn with_backing(mut self, backing: TensorBacking) -> Self {
        self.backing = backing;
        self
    }

    /// Attach an invocation-bounded lifetime capability. This does not certify
    /// the current shape/strides/address or grant access to its bytes. Aliases
    /// may inherit it; copies, casts, gathers and snapshots must start with None.
    pub fn with_retained_backing(mut self, backing: Option<&'a dyn RetainedInputBacking>) -> Self {
        self.retained_backing = backing;
        self
    }

    pub fn retained_backing(&self) -> Option<&'a dyn RetainedInputBacking> {
        self.retained_backing
    }

    /// Check invariants and return the logical element count. See
    /// [`validate_view`]; call this on any view imported from DLPack before use.
    pub fn validate(&self) -> Result<usize> {
        validate_view(
            self.data.is_null(),
            self.dtype,
            self.shape,
            self.strides,
            self.byte_offset,
        )
    }

    /// Whether the view is contiguous row-major.
    pub fn is_contiguous(&self) -> bool {
        nxrt_ir::is_contiguous(self.shape, self.strides)
    }

    /// Number of elements in a validated view. Panics on nonempty overflow;
    /// untrusted descriptors should use `checked_numel` or `validate` first.
    pub fn numel(&self) -> usize {
        self.checked_numel().expect(
            "tensor view element count overflow; validate the view before querying geometry",
        )
    }

    /// Logical element count, including zero for any empty shape.
    pub fn checked_numel(&self) -> Option<usize> {
        nxrt_ir::checked_numel(self.shape)
    }

    /// Dense storage bytes, or `None` for unrepresentable count/byte arithmetic.
    /// This sizing query does not validate raw dtype, pointers or strides.
    pub fn checked_byte_size(&self) -> Option<usize> {
        nxrt_ir::checked_expected_bytes(self.dtype, self.shape)
    }

    /// Logical element byte size (dense; ignores stride gaps). Uses
    /// `storage_bytes` so sub-byte (int4/uint4) types are counted correctly.
    pub fn byte_size(&self) -> usize {
        self.checked_byte_size().expect("tensor view dense byte count overflow or invalid dtype; validate the view before querying geometry")
    }

    /// Typed const pointer to the element origin, applying `byte_offset`.
    /// Computed with wrapping arithmetic (no deref) — safe to call.
    pub fn data_ptr<T>(&self) -> *const T {
        (self.data.0 as *const u8).wrapping_add(self.byte_offset) as *const T
    }
}

/// Mutable, non-owning view of a tensor on any device.
pub struct TensorMut<'a> {
    pub data: DevicePtrMut,
    pub dtype: DataType,
    pub shape: &'a [usize],
    /// Strides in **elements** (may be negative, matching DLPack).
    pub strides: &'a [i64],
    /// Offset in **bytes** of the element origin from `data` (DLPack semantics).
    pub byte_offset: usize,
    pub device: DeviceId,
    /// Whether this output slot is absent (scratch buffer for an omitted
    /// optional output). Kernels should skip dtype validation and treat
    /// writes as discarded.
    pub absent: bool,
    pub(crate) compact_kv_tail: bool,
    _marker: PhantomData<&'a mut ()>,
}

impl<'a> TensorMut<'a> {
    /// Construct a zero-offset mutable view. `data` must remain valid and
    /// exclusively borrowed for `'a`.
    pub fn new(
        data: DevicePtrMut,
        dtype: DataType,
        shape: &'a [usize],
        strides: &'a [i64],
        device: DeviceId,
    ) -> Self {
        Self {
            data,
            dtype,
            shape,
            strides,
            byte_offset: 0,
            device,
            absent: false,
            compact_kv_tail: false,
            _marker: PhantomData,
        }
    }

    /// Mark a certified caller-sized compact output for extent reporting during Compute.
    #[doc(hidden)]
    pub fn mark_compact_kv_tail(mut self) -> Self {
        self.compact_kv_tail = true;
        self
    }

    /// Set the DLPack-style byte offset of the element origin.
    pub fn with_byte_offset(mut self, byte_offset: usize) -> Self {
        self.byte_offset = byte_offset;
        self
    }

    /// Mark this TensorMut as absent (scratch buffer for an omitted optional
    /// output).
    ///
    /// # SAFETY INVARIANT
    ///
    /// The scratch buffer is allocated with `numel * max(byte_size, 8)` bytes.
    /// This padding tolerates writes up to 8 bytes/element (e.g., Float64),
    /// but **the `dtype` field still carries the slot's declared dtype**. Any
    /// kernel writing a wider type than `dtype` relies solely on the padding —
    /// there is no runtime enforcement. If future dtypes exceed 8 bytes/element,
    /// the `max(byte_size, 8)` constant in `compute.rs` must be updated.
    ///
    /// Kernels should call [`TensorMut::is_absent`] before writing and treat
    /// absent outputs as discard targets. Writes of a mismatched dtype are
    /// **tolerated** by the padding but are **not silently correct** — they
    /// are a sign that the kernel's output dtype disagrees with the graph's
    /// declared dtype.
    pub fn mark_absent(mut self) -> Self {
        self.absent = true;
        self
    }

    /// Whether this output is an absent optional (scratch buffer whose data
    /// is discarded).
    pub fn is_absent(&self) -> bool {
        self.absent
    }

    /// Validate that a write of `write_dtype` to this tensor is type-compatible.
    /// For absent outputs, warns (returns `Err`) if the write dtype exceeds
    /// the buffer's padding capacity (`max(declared_byte_size, 8)` bytes/elem).
    /// For present outputs, the dtypes must match exactly.
    ///
    /// **Note:** This is a contract-documenting helper exercised by tests — it is
    /// *not* called on the production write path. The actual runtime guard against
    /// oversized writes is `absent_output_scratch_bytes` in `compute.rs`, which sizes
    /// scratch buffers based on `output_dtypes[slot]`. This function exists to
    /// make the dtype contract explicit and testable, not to enforce it at runtime.
    pub fn validate_write_dtype(&self, write_dtype: DataType) -> Result<()> {
        if self.absent {
            let capacity_per_elem = self.dtype.byte_size().max(8);
            let write_size = write_dtype.byte_size();
            if write_size > capacity_per_elem {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "absent scratch buffer overflow: declared dtype {:?} \
                         (capacity {} bytes/elem) but write dtype {:?} requires {} bytes/elem",
                        self.dtype, capacity_per_elem, write_dtype, write_size
                    ),
                });
            }
            Ok(())
        } else if self.dtype != write_dtype {
            Err(EpError::InvalidTensorView {
                reason: format!(
                    "dtype mismatch: tensor declared as {:?} but write uses {:?}",
                    self.dtype, write_dtype
                ),
            })
        } else {
            Ok(())
        }
    }

    /// Check invariants and return the logical element count.
    pub fn validate(&self) -> Result<usize> {
        validate_view(
            self.data.is_null(),
            self.dtype,
            self.shape,
            self.strides,
            self.byte_offset,
        )
    }

    /// Whether the view is contiguous row-major.
    pub fn is_contiguous(&self) -> bool {
        nxrt_ir::is_contiguous(self.shape, self.strides)
    }

    /// Number of elements in a validated view. Panics on nonempty overflow;
    /// untrusted descriptors should use `checked_numel` or `validate` first.
    pub fn numel(&self) -> usize {
        self.checked_numel().expect(
            "tensor view element count overflow; validate the view before querying geometry",
        )
    }

    /// Logical element count, including zero for any empty shape.
    pub fn checked_numel(&self) -> Option<usize> {
        nxrt_ir::checked_numel(self.shape)
    }

    /// Dense storage bytes, or `None` for unrepresentable count/byte arithmetic.
    /// This sizing query does not validate raw dtype, pointers or strides.
    pub fn checked_byte_size(&self) -> Option<usize> {
        nxrt_ir::checked_expected_bytes(self.dtype, self.shape)
    }

    /// Logical element byte size (dense; ignores stride gaps). Uses
    /// `storage_bytes` so sub-byte (int4/uint4) types are counted correctly.
    pub fn byte_size(&self) -> usize {
        self.checked_byte_size().expect("tensor view dense byte count overflow or invalid dtype; validate the view before querying geometry")
    }

    /// Typed mutable pointer to the element origin, applying `byte_offset`.
    /// Computed with wrapping arithmetic (no deref) — safe to call.
    pub fn data_ptr_mut<T>(&mut self) -> *mut T {
        (self.data.0 as *mut u8).wrapping_add(self.byte_offset) as *mut T
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::compute_contiguous_strides;

    fn ptr(buf: &[u8]) -> DevicePtr {
        DevicePtr(buf.as_ptr() as *const std::ffi::c_void)
    }

    mod backing_bounds_tests {
        use super::view_in_bounds;

        #[test]
        fn bounds_accept_contiguous_and_reject_overrun() {
            assert!(view_in_bounds(&[2, 3], &[3, 1], 0, 4, 24).is_ok());
            assert!(view_in_bounds(&[2, 3], &[3, 1], 0, 4, 23).is_err());
        }

        #[test]
        fn bounds_reject_negative_stride_underrun() {
            assert!(view_in_bounds(&[4], &[-1], 0, 4, 16).is_err());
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

        #[test]
        fn bounds_reject_i64_element_product_and_sum_wraparound() {
            for (shape, strides) in [(vec![3], vec![i64::MAX]), (vec![2, 2], vec![i64::MAX; 2])] {
                assert!(view_in_bounds(&shape, &strides, 8, 4, 12).is_err());
            }
            assert!(view_in_bounds(&[2], &[i64::MAX], 0, 8, 1024).is_err());
        }
    }

    #[test]
    fn contiguous_view_roundtrips_invariants() {
        let buf = vec![0u8; 6 * 4];
        let shape = [2usize, 3];
        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        let v = TensorView::new(
            ptr(&buf),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        v.validate().unwrap();
        assert!(v.is_contiguous());
        assert_eq!(v.numel(), 6);
        assert_eq!(v.byte_size(), 24);
        assert_eq!(v.byte_offset, 0);
    }

    #[test]
    fn strided_noncontiguous_view_is_representable() {
        // A transposed [3,2] view over a [2,3] contiguous buffer: strides [1,3].
        let buf = vec![0u8; 6 * 4];
        let shape = [3usize, 2];
        let strides = [1i64, 3];
        let v = TensorView::new(
            ptr(&buf),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_byte_offset(4);
        v.validate().unwrap();
        assert!(!v.is_contiguous());
        assert_eq!(v.shape, &[3, 2]);
        assert_eq!(v.strides, &[1, 3]);
        assert_eq!(v.byte_offset, 4);
        // data_ptr applies the byte offset (one f32 in).
        let base = buf.as_ptr() as usize;
        assert_eq!(v.data_ptr::<f32>() as usize, base + 4);
    }

    #[test]
    fn negative_strides_are_representable() {
        // DLPack permits negative strides (reverse iteration).
        let buf = vec![0u8; 4 * 4];
        let shape = [4usize];
        let strides = [-1i64];
        let v = TensorView::new(
            ptr(&buf),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        v.validate().unwrap();
        assert!(!v.is_contiguous());
    }

    #[test]
    fn validation_returns_logical_count_for_input_and_output() {
        let mut buf = [0u8; 32];
        for (dtype, shape, strides, count) in [
            (DataType::Float32, &[][..], &[][..], 1),
            (DataType::Float32, &[2, 3][..], &[1, -2][..], 6),
            (DataType::Float32, &[usize::MAX, 0][..], &[0, 1][..], 0),
            (DataType::Uint4, &[7][..], &[1][..], 7),
        ] {
            let data = DevicePtr(buf.as_ptr().cast());
            let input = TensorView::new(data, dtype, shape, strides, DeviceId::cpu());
            assert_eq!(input.validate().unwrap(), count);
            let output = TensorMut::new(
                DevicePtrMut(buf.as_mut_ptr().cast()),
                dtype,
                shape,
                strides,
                DeviceId::cpu(),
            );
            assert_eq!(output.validate().unwrap(), count);
        }
    }

    #[test]
    fn validate_rejects_rank_mismatch() {
        let buf = vec![0u8; 8];
        let shape = [2usize, 2];
        let strides = [1i64]; // wrong rank
        let v = TensorView::new(
            ptr(&buf),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        assert!(v.validate().is_err());
    }

    #[test]
    fn validate_rejects_misaligned_offset_and_string_and_null() {
        let buf = vec![0u8; 16];
        let shape = [2usize];
        let strides = [1i64];
        // byte_offset not a multiple of f32 element size.
        let bad_off = TensorView::new(
            ptr(&buf),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_byte_offset(1);
        assert!(bad_off.validate().is_err());
        // String has no fixed-width raw layout.
        let bad_dt = TensorView::new(
            ptr(&buf),
            DataType::String,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        assert!(bad_dt.validate().is_err());
        // Null data pointer.
        let bad_null = TensorView::new(
            DevicePtr(std::ptr::null()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        assert!(bad_null.validate().is_err());
    }

    #[test]
    fn mut_view_offset_pointer() {
        let mut buf = vec![0u8; 4 * 4];
        let base = buf.as_ptr() as usize;
        let shape = [2usize];
        let strides = [1i64];
        let mut v = TensorMut::new(
            DevicePtrMut(buf.as_mut_ptr() as *mut std::ffi::c_void),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_byte_offset(8);
        v.validate().unwrap();
        assert_eq!(v.data_ptr_mut::<f32>() as usize, base + 8);
    }

    #[test]
    fn sub_byte_byte_size_uses_packing() {
        let buf = vec![0u8; 4];
        let shape = [5usize];
        let strides = [1i64];
        let v = TensorView::new(ptr(&buf), DataType::Int4, &shape, &strides, DeviceId::cpu());
        // 5 int4 elements pack into 3 bytes.
        assert_eq!(v.byte_size(), 3);
        v.validate().unwrap();
    }
}

#[cfg(test)]
mod geometry_regression {
    use super::*;
    #[test]
    fn empty_geometry_is_zero_for_every_axis_position_and_both_views() {
        for shape in [
            vec![usize::MAX, 2, 0],
            vec![0, usize::MAX, 2],
            vec![usize::MAX, 0, 2],
        ] {
            for dtype in [DataType::Float32, DataType::Float64, DataType::Uint4] {
                let view = TensorView::new(
                    DevicePtr(16usize as *const _),
                    dtype,
                    &shape,
                    &[0, 0, 0],
                    DeviceId::cuda(0),
                );
                let out = TensorMut::new(
                    DevicePtrMut(16usize as *mut _),
                    dtype,
                    &shape,
                    &[0, 0, 0],
                    DeviceId::cuda(0),
                );
                view.validate().unwrap();
                out.validate().unwrap();
                assert_eq!(
                    (view.checked_numel(), out.checked_numel()),
                    (Some(0), Some(0))
                );
                assert_eq!(
                    (view.numel(), out.numel(), view.byte_size(), out.byte_size()),
                    (0, 0, 0, 0)
                );
                assert_eq!(
                    (view.checked_byte_size(), out.checked_byte_size()),
                    (Some(0), Some(0))
                );
            }
        }
        let scalar = TensorView::new(
            DevicePtr(16usize as *const _),
            DataType::Float64,
            &[],
            &[],
            DeviceId::cpu(),
        );
        assert_eq!(
            (scalar.checked_numel(), scalar.checked_byte_size()),
            (Some(1), Some(8))
        );
    }
    #[test]
    fn validation_reports_nonempty_count_byte_overflow_and_unknown_dtype() {
        for (shape, dtype, detail) in [
            (vec![usize::MAX, 2], DataType::Float32, "element count"),
            (vec![usize::MAX / 4], DataType::Float64, "dense byte count"),
            (vec![0], DataType::Undefined, "concrete numeric dtype"),
        ] {
            let strides = vec![1; shape.len()];
            let view = TensorView::new(
                DevicePtr(16usize as *const _),
                dtype,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let out = TensorMut::new(
                DevicePtrMut(16usize as *mut _),
                dtype,
                &shape,
                &strides,
                DeviceId::cuda(0),
            );
            for error in [view.validate().unwrap_err(), out.validate().unwrap_err()] {
                assert!(error.to_string().contains(detail), "{error}");
            }
            assert_eq!(
                (view.checked_byte_size(), out.checked_byte_size()),
                (None, None)
            );
        }
    }
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn packed_views_can_have_element_totals_beyond_i64() {
        for (shape, strides, dtype) in [
            (vec![2, 1usize << 62], vec![1i64 << 62, 1], DataType::Uint4),
            (vec![usize::MAX], vec![1], DataType::Uint2),
        ] {
            let view = TensorView::new(
                DevicePtr(16usize as *const _),
                dtype,
                &shape,
                &strides,
                DeviceId::cuda(0),
            );
            let out = TensorMut::new(
                DevicePtrMut(16usize as *mut _),
                dtype,
                &shape,
                &strides,
                DeviceId::cuda(0),
            );
            view.validate().unwrap();
            out.validate().unwrap();
            let count = nxrt_ir::checked_numel(&shape).unwrap();
            assert_eq!((view.numel(), out.numel()), (count, count));
            assert_eq!(
                (view.byte_size(), out.byte_size()),
                (dtype.storage_bytes(count), dtype.storage_bytes(count))
            );
            assert!(view.is_contiguous() && out.is_contiguous());
        }
    }
}
