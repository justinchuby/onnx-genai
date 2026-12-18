//! Dense access to host-backed tensor views, including unaligned and strided storage.
//! The owning caller must have checked the view against its backing allocation.

use super::{TensorMut, TensorView};
use crate::{EpError, Result};
use nxrt_ir::DataType;

/// Validate an output before borrowing or writing it on the host.
pub fn validate_host_output(op: &str, out: &TensorMut) -> Result<()> {
    out.validate().map_err(|error| {
        EpError::KernelFailed(format!(
            "{op}: output view is invalid: {error}; bind valid Host-accessible storage"
        ))
    })?;
    if !out.device.is_host_accessible() {
        return Err(EpError::KernelFailed(format!(
            "{op}: output on {:?} is not Host-accessible; explicitly transfer it before CPU execution",
            out.device
        )));
    }
    Ok(())
}

/// Advance a row-major multi-dimensional index in place.
///
/// Returns `true` if `index` now points at the next element, or `false` when
/// the iteration space is exhausted (the index wrapped back to all-zero). A
/// rank-0 (scalar) shape has exactly one element, so the first call returns
/// `false`.
#[inline]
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
#[inline]
pub fn elem_offset(strides: &[i64], index: &[usize]) -> isize {
    let mut offset = 0i64;
    for (stride, &i) in strides.iter().zip(index) {
        offset += stride * i as i64;
    }
    offset as isize
}

/// Checked element and byte counts for a dense fixed-width tensor.
pub fn checked_dense_byte_len(shape: &[usize], esize: usize) -> Result<(usize, usize)> {
    if shape.contains(&0) {
        return Ok((0, 0));
    }
    let elems = shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "tensor shape {shape:?} element count overflows addressable capacity; reduce tensor dimensions"
            ))
        })
    })?;
    let bytes = elems.checked_mul(esize).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "tensor shape {shape:?} ({elems} elements * {esize} bytes) overflows addressable capacity; reduce tensor dimensions"
        ))
    })?;
    Ok((elems, bytes))
}

/// Materialize an `f32` view into a dense, row-major `Vec<f32>`, applying the
/// view's strides and byte offset. Rejects non-`Float32` views.
pub fn to_dense_f32(view: &TensorView) -> Result<Vec<f32>> {
    view.validate()?;
    require_dtype(view.dtype, DataType::Float32, "f32 kernel input")?;
    if !view.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "CPU f32 read requires Host-accessible input storage, got {:?}; transfer the tensor to CPU first",
                view.device
            ),
        });
    }
    let (n, byte_len) = checked_dense_byte_len(view.shape, std::mem::size_of::<f32>())?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if byte_len > isize::MAX as usize {
        return Err(EpError::KernelFailed(format!(
            "CPU f32 read: shape {:?} ({byte_len} bytes) exceeds addressable allocation limit; reduce tensor dimensions",
            view.shape
        )));
    }
    let mut out = Vec::<f32>::new();
    out.try_reserve_exact(n).map_err(|_| {
        EpError::KernelFailed(format!(
            "CPU f32 read: failed to allocate {n} f32 elements for shape {:?}",
            view.shape
        ))
    })?;
    let origin = view.data_ptr::<f32>();
    if view.is_contiguous() {
        // Contiguous row-major: the element origin addresses `n` consecutive
        // f32, so a single bulk copy replaces the per-element strided walk. This
        // is the common decode/prefill case (dense activations) and the strided
        // loop below is a serial, non-vectorized per-element hot path otherwise.
        //
        // SAFETY: identical read assumptions to the strided loop below -- the
        // validated host-accessible view describes `n` readable, contiguous f32
        // starting at `origin`, bounds-checked against the backing allocation by
        // the owning EP (ep-api safety invariant #1). `f32` has no invalid bit
        // patterns.
        // Copy bytes so a valid byte-backed view need not also satisfy f32
        // reference alignment. Vec capacity proves the destination byte extent;
        // every f32 bit pattern is valid, and the new allocation cannot alias.
        unsafe {
            std::ptr::copy_nonoverlapping(
                origin.cast::<u8>(),
                out.as_mut_ptr().cast::<u8>(),
                byte_len,
            );
            out.set_len(n);
        }
        return Ok(out);
    }
    let mut idx = vec![0usize; view.shape.len()];
    loop {
        let off = elem_offset(view.strides, &idx);
        // SAFETY: `origin` is the element origin of a validated view; `off` is
        // an in-shape element offset (each index component is `< shape[d]`), so
        // the address lies within the range the view describes. The owning EP
        // has already checked that range against the backing allocation via
        // `strided::view_in_bounds` (ep-api safety invariant #1). We never read
        // past the addressed extent, and `f32` has no invalid bit patterns.
        out.push(unsafe { origin.offset(off).read_unaligned() });
        if !next_index(view.shape, &mut idx) {
            break;
        }
    }
    Ok(out)
}

/// Borrow a contiguous host `Float32` tensor without materializing it.
pub fn contiguous_f32_slice<'a>(view: &'a TensorView<'_>) -> Result<&'a [f32]> {
    view.validate()?;
    require_dtype(view.dtype, DataType::Float32, "f32 kernel input")?;
    if !view.device.is_host_accessible() || !view.is_contiguous() {
        return Err(EpError::InvalidTensorView {
            reason: "direct f32 slice requires a contiguous host-accessible tensor".into(),
        });
    }
    if view.shape.contains(&0) {
        return Ok(&[]);
    }
    let elements = view
        .shape
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim));
    let len = elements.ok_or_else(|| EpError::InvalidTensorView {
        reason: "direct f32 slice element count overflow".into(),
    })?;
    len.checked_mul(std::mem::size_of::<f32>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| EpError::InvalidTensorView {
            reason: "direct f32 slice byte count overflow or exceeds isize::MAX".into(),
        })?;
    if !view.data_ptr::<f32>().is_aligned() {
        return Err(EpError::InvalidTensorView {
            reason: "direct f32 slice requires an aligned element origin; use the owned conversion for byte-backed unaligned storage".into(),
        });
    }
    // SAFETY: the validated contiguous host view covers `len` readable f32
    // values, the byte extent is addressable, and its element origin is aligned.
    Ok(unsafe { std::slice::from_raw_parts(view.data_ptr::<f32>(), len) })
}

/// Materialize an integer index view (`Int64` or `Int32`) into a dense
/// `Vec<i64>`. Used for `Gather` indices.
pub fn to_dense_i64(view: &TensorView) -> Result<Vec<i64>> {
    view.validate()?;
    if !view.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "CPU index read requires Host-accessible input storage, got {:?}; transfer the tensor to CPU first",
                view.device
            ),
        });
    }
    let (n, byte_len) = checked_dense_byte_len(view.shape, std::mem::size_of::<i64>())?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if byte_len > isize::MAX as usize {
        return Err(EpError::KernelFailed(format!(
            "CPU index read: shape {:?} ({byte_len} bytes) exceeds allocation limit; reduce tensor dimensions",
            view.shape
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| {
        EpError::KernelFailed(format!(
            "CPU index read: failed to allocate {n} i64 elements for shape {:?}",
            view.shape
        ))
    })?;
    let mut idx = vec![0usize; view.shape.len()];
    match view.dtype {
        DataType::Int64 => {
            let origin = view.data_ptr::<i64>();
            loop {
                let off = elem_offset(view.strides, &idx);
                // SAFETY: see `to_dense_f32` — in-shape offset over a validated,
                // bounds-checked view; `i64` has no invalid bit patterns.
                out.push(unsafe { origin.offset(off).read_unaligned() });
                if !next_index(view.shape, &mut idx) {
                    break;
                }
            }
        }
        DataType::Int32 => {
            let origin = view.data_ptr::<i32>();
            loop {
                let off = elem_offset(view.strides, &idx);
                // SAFETY: as above, for a 4-byte element type.
                out.push(unsafe { origin.offset(off).read_unaligned() } as i64);
                if !next_index(view.shape, &mut idx) {
                    break;
                }
            }
        }
        other => {
            return Err(EpError::InvalidTensorView {
                reason: format!("index tensor must be Int64 or Int32, got {other:?}"),
            });
        }
    }
    Ok(out)
}

/// Write a dense, row-major `f32` slice into `out`, applying the output view's
/// strides and byte offset. `data.len()` must equal the output element count.
pub fn write_dense_f32(out: &mut TensorMut, data: &[f32]) -> Result<()> {
    out.validate()?;
    require_dtype(out.dtype, DataType::Float32, "f32 kernel output")?;
    if !out.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "CPU f32 write requires Host-accessible output storage, got {:?}; allocate the output on CPU",
                out.device
            ),
        });
    }
    let (n, _) = checked_dense_byte_len(out.shape, std::mem::size_of::<f32>())?;
    if data.len() != n {
        return Err(EpError::KernelFailed(format!(
            "output element count {n} does not match produced {}",
            data.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    let origin = out.data_ptr_mut::<f32>();
    if out.is_contiguous() {
        // Contiguous row-major output: write `n` consecutive f32 in one bulk
        // copy instead of the per-element strided walk. This is the common
        // decode/prefill case and keeps the write off the serial hot path.
        //
        // SAFETY: identical write assumptions to the strided loop below -- the
        // validated host-accessible output describes `n` writable, contiguous
        // f32 starting at `origin`, bounds-checked against the backing
        // allocation by the owning EP (ep-api safety invariant #1). `data.len()`
        // was checked to equal `n` above, so every element is written once.
        // Byte copying preserves the bulk path for unaligned storage without
        // constructing an invalid typed reference. As with copy_from_slice,
        // the caller must not alias the source and destination storage.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                origin.cast::<u8>(),
                std::mem::size_of_val(data),
            );
        }
        return Ok(());
    }
    let strides = out.strides;
    let shape = out.shape;
    let mut idx = vec![0usize; shape.len()];
    let mut i = 0usize;
    loop {
        let off = elem_offset(strides, &idx);
        // SAFETY: `origin` is the element origin of a validated output view;
        // `off` is an in-shape offset, so it lies within the extent the view
        // describes (bounds-checked against the backing allocation by the EP
        // per invariant #1). Each address is written exactly once because the
        // row-major walk visits every logical index once.
        unsafe {
            origin.offset(off).write_unaligned(data[i]);
        }
        i += 1;
        if !next_index(shape, &mut idx) {
            break;
        }
    }
    Ok(())
}

/// The fixed element byte-width of `dtype`. Errors for variable-width
/// ([`DataType::String`]) and sub-byte-packed (`Int4`/`Uint4`) types, which the
/// dtype-generic byte movers below cannot address one-element-at-a-time.
pub fn elem_size(dtype: DataType) -> Result<usize> {
    let size = dtype.byte_size();
    if size == 0 {
        return Err(EpError::InvalidTensorView {
            reason: format!("dtype {dtype:?} has no fixed-width byte layout"),
        });
    }
    Ok(size)
}

/// Materialize any fixed-width view into a dense, row-major byte buffer,
/// applying the view's strides and byte offset. This is the dtype-agnostic
/// counterpart to [`to_dense_f32`]: it copies raw element bytes without
/// interpreting them, so it serves the pure data-movement ops (Unsqueeze,
/// Expand, Slice, Cast source read) uniformly across dtypes.
pub fn to_dense_bytes(view: &TensorView) -> Result<Vec<u8>> {
    view.validate()?;
    if !view.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "CPU byte read requires Host-accessible input storage, got {:?}; transfer the tensor to CPU first",
                view.device
            ),
        });
    }
    let esize = elem_size(view.dtype)?;
    let (n, total_bytes) = checked_dense_byte_len(view.shape, esize)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if total_bytes > isize::MAX as usize {
        return Err(EpError::KernelFailed(format!(
            "CPU byte read: shape {:?} ({total_bytes} bytes) exceeds addressable allocation limit; reduce tensor dimensions",
            view.shape
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total_bytes).map_err(|_| {
        EpError::KernelFailed(format!(
            "CPU byte read: failed to allocate {total_bytes} bytes for shape {:?}",
            view.shape
        ))
    })?;
    out.resize(total_bytes, 0u8);
    // Byte origin of the element at logical index 0 (applies `byte_offset`).
    let origin = view.data_ptr::<u8>();
    if view.is_contiguous() {
        // Contiguous row-major: the byte origin addresses `n * esize`
        // consecutive bytes, so one bulk copy replaces the per-element strided
        // walk. The walk below costs an `elem_offset` dot product, a
        // one-element `copy_nonoverlapping`, and a `next_index` carry chain per
        // element, which dominates whole-tensor reads of large weights -- a
        // 3584x3584 `Uint8` operand is 12.8M iterations of that loop. This
        // mirrors the fast paths `to_dense_f32` and `write_dense_bytes` already
        // have; `to_dense_bytes` was the one whole-tensor mover missing it.
        //
        // SAFETY: identical read assumptions to the strided loop below -- the
        // validated view describes `total_bytes` readable, contiguous bytes
        // starting at `origin`, bounds-checked against the backing allocation by
        // the owning EP (ep-api safety invariant #1). `u8` has no invalid bit
        // patterns and `out` is a fresh, uniquely-owned buffer of the same
        // length, so the regions cannot overlap.
        let src = unsafe { std::slice::from_raw_parts(origin, total_bytes) };
        out.copy_from_slice(src);
        return Ok(out);
    }
    let mut idx = vec![0usize; view.shape.len()];
    let mut w = 0usize;
    loop {
        let elem_off = elem_offset(view.strides, &idx);
        let byte_off = elem_off * esize as isize;
        // SAFETY: `origin` is the byte origin of a validated view; `elem_off` is
        // an in-shape element offset, so `byte_off .. byte_off + esize` lies
        // within the extent the view describes (bounds-checked against the
        // backing allocation by the EP per invariant #1). `out[w..w + esize]` is
        // a fresh, uniquely-owned buffer. The regions do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(origin.offset(byte_off), out.as_mut_ptr().add(w), esize);
        }
        w += esize;
        if !next_index(view.shape, &mut idx) {
            break;
        }
    }
    Ok(out)
}

/// Write a dense, row-major byte buffer into `out`, applying the output view's
/// strides and byte offset. `data.len()` must equal `numel(out) * elem_size`.
/// The dtype-agnostic counterpart to [`write_dense_f32`].
pub fn write_dense_bytes(out: &mut TensorMut, data: &[u8]) -> Result<()> {
    out.validate()?;
    if !out.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "CPU byte write requires Host-accessible output storage, got {:?}; allocate the output on CPU",
                out.device
            ),
        });
    }
    let esize = elem_size(out.dtype)?;
    let (n, total_bytes) = checked_dense_byte_len(out.shape, esize)?;
    if data.len() != total_bytes {
        return Err(EpError::KernelFailed(format!(
            "output byte count {total_bytes} does not match produced {}",
            data.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    let origin = out.data_ptr_mut::<u8>();
    if out.is_contiguous() {
        // Contiguous row-major output: write `n * esize` consecutive bytes in
        // one bulk copy instead of the per-element strided walk below, which
        // costs an `elem_offset` dot product, a one-element
        // `copy_nonoverlapping`, and a `next_index` carry chain per element.
        // Counterpart to the fast path in `to_dense_bytes`.
        //
        // SAFETY: identical write assumptions to the strided loop below -- the
        // validated output view describes `n * esize` writable, contiguous bytes
        // starting at `origin`, bounds-checked against the backing allocation by
        // the owning EP (ep-api safety invariant #1). `data.len()` was checked to
        // equal `n * esize` above, and writing through raw pointers avoids
        // requiring `origin` to be pre-initialized (e.g. fresh `HostAllocator` memory).
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), origin, data.len());
        }
        return Ok(());
    }
    let strides = out.strides;
    let shape = out.shape;
    let mut idx = vec![0usize; shape.len()];
    let mut r = 0usize;
    loop {
        let elem_off = elem_offset(strides, &idx);
        let byte_off = elem_off * esize as isize;
        // SAFETY: `origin` is the byte origin of a validated output view;
        // `byte_off .. byte_off + esize` is an in-shape offset lying within the
        // extent the view describes (bounds-checked by the EP per invariant #1).
        // Each destination range is written exactly once because the row-major
        // walk visits every logical index once; source and destination buffers
        // are distinct.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().add(r), origin.offset(byte_off), esize);
        }
        r += esize;
        if !next_index(shape, &mut idx) {
            break;
        }
    }
    Ok(())
}

/// Error out unless `got == want`.
fn require_dtype(got: DataType, want: DataType, ctx: &str) -> Result<()> {
    if got != want {
        return Err(EpError::InvalidTensorView {
            reason: format!("{ctx} requires {want:?}, got {got:?}"),
        });
    }
    Ok(())
}
