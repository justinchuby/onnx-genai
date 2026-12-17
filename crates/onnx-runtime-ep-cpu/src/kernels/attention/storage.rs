use std::borrow::Cow;
use std::marker::PhantomData;

use onnx_runtime_ep_api::{EpError, Result, TensorMut, TensorView};
use onnx_runtime_ir::DataType;

use crate::dtype::{
    to_dense_f32_widen, to_dense_float, validate_f32_widen_input, widen_bf16_slice_quieting_into,
    widen_f16_slice_into,
};

enum Storage<'a> {
    F32(Cow<'a, [f32]>),
    F16(Cow<'a, [u16]>),
    Bf16(Cow<'a, [u16]>),
    /// Strided rank-4 BHSD borrow stored as a base pointer rather than a single
    /// slice so uninitialized capacity gaps between heads are never covered by
    /// a Rust slice reference.
    StridedF32(*const f32, PhantomData<&'a ()>),
    StridedF16(*const u16, PhantomData<&'a ()>),
    StridedBf16(*const u16, PhantomData<&'a ()>),
}

// SAFETY: `Strided*` borrows an immutable Host tensor buffer for `'a`, matching
// the `Send + Sync` guarantees of `Cow<'a, [T]>`.
unsafe impl Send for Storage<'_> {}
unsafe impl Sync for Storage<'_> {}

impl Storage<'_> {
    /// Borrow `len` initialized contiguous elements starting at element `start`.
    #[inline]
    unsafe fn f32_slice(&self, start: usize, len: usize) -> Option<&[f32]> {
        match self {
            Self::F32(data) => Some(&data[start..start + len]),
            Self::StridedF32(ptr, _) => {
                Some(unsafe { std::slice::from_raw_parts(ptr.add(start), len) })
            }
            _ => None,
        }
    }

    #[inline]
    unsafe fn half_slice(&self, start: usize, len: usize) -> Option<&[u16]> {
        match self {
            Self::F16(data) | Self::Bf16(data) => Some(&data[start..start + len]),
            Self::StridedF16(ptr, _) | Self::StridedBf16(ptr, _) => {
                Some(unsafe { std::slice::from_raw_parts(ptr.add(start), len) })
            }
            _ => None,
        }
    }

    fn read(&self, start: usize, out: &mut [f32]) {
        let len = out.len();
        match self {
            Self::F32(data) => out.copy_from_slice(&data[start..start + len]),
            Self::F16(data) => widen_f16_slice_into(&data[start..start + len], out),
            Self::Bf16(data) => widen_bf16_slice_quieting_into(&data[start..start + len], out),
            Self::StridedF32(ptr, _) => {
                // SAFETY: caller verified `(b, h, s)` lies within initialized rows.
                out.copy_from_slice(unsafe { std::slice::from_raw_parts(ptr.add(start), len) });
            }
            Self::StridedF16(ptr, _) => {
                widen_f16_slice_into(
                    unsafe { std::slice::from_raw_parts(ptr.add(start), len) },
                    out,
                );
            }
            Self::StridedBf16(ptr, _) => {
                widen_bf16_slice_quieting_into(
                    unsafe { std::slice::from_raw_parts(ptr.add(start), len) },
                    out,
                );
            }
        }
    }
}

struct StoredTensor<'a> {
    data: Storage<'a>,
    shape: [usize; 4],
    sequence_major: bool,
    batch_stride: usize,
    head_stride: usize,
}

/// Check if a 4D rank-4 BHSD tensor has contiguous `(seq, dim)` head slabs
/// (`strides[3] == 1 && strides[2] == dim`) with non-negative outer strides
/// so each initialized `(batch, head)` slab can be read zero-copy even when the
/// KV cache has a larger capacity stride along `heads`.
fn strided_bhsd_borrow_strides(view: &TensorView<'_>, elem_align: usize) -> Option<(usize, usize)> {
    if view.shape.len() != 4 || view.strides.len() != 4 {
        return None;
    }
    let [batch, heads, seq, dim] = [view.shape[0], view.shape[1], view.shape[2], view.shape[3]];
    if batch == 0 || heads == 0 || seq == 0 || dim == 0 {
        return None;
    }
    if view.strides[3] != 1 || view.strides[2] != dim as i64 {
        return None;
    }
    let s0 = usize::try_from(view.strides[0]).ok()?;
    let s1 = usize::try_from(view.strides[1]).ok()?;
    if !(view.data_ptr::<u8>() as usize).is_multiple_of(elem_align) {
        return None;
    }
    let slab_elems = seq.checked_mul(dim)?;
    if heads > 1 && s1 < slab_elems {
        return None;
    }
    let batch_span = (heads - 1).checked_mul(s1)?.checked_add(slab_elems)?;
    if batch > 1 && s0 < batch_span {
        return None;
    }
    // Verify the highest addressed initialized element does not overflow `usize`.
    let _last_end = (batch - 1).checked_mul(s0)?.checked_add(batch_span)?;
    Some((s0, s1))
}

pub(super) fn tensor_shape(
    shape: &[usize],
    name: &str,
    heads: Option<usize>,
) -> Result<([usize; 4], bool)> {
    match shape {
        [batch, heads, seq, dim] => Ok(([*batch, *heads, *seq, *dim], false)),
        [batch, seq, hidden] => {
            let heads = heads.filter(|&heads| heads > 0).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "StorageAttention: rank-three {name} requires a positive q_num_heads (Q) or kv_num_heads (K/V) attribute; declare the source head geometry"
                ))
            })?;
            if hidden % heads != 0 {
                return Err(EpError::KernelFailed(format!(
                    "StorageAttention: {name} hidden width {hidden} is not divisible by head count {heads}; correct the input shape or head metadata"
                )));
            }
            Ok(([*batch, heads, *seq, hidden / heads], true))
        }
        shape => Err(EpError::KernelFailed(format!(
            "StorageAttention: {name} has shape {shape:?}; bind rank-three BSH or rank-four BHSD storage"
        ))),
    }
}

pub(super) fn joined_shape(
    mut current: [usize; 4],
    past: Option<[usize; 4]>,
    name: &str,
) -> Result<[usize; 4]> {
    if let Some(past) = past {
        if [past[0], past[1], past[3]] != [current[0], current[1], current[3]] {
            return Err(EpError::KernelFailed(format!(
                "StorageAttention: past {name} shape {past:?} is incompatible with current shape {current:?}; preserve batch, KV heads and per-head width across a conversation"
            )));
        }
        current[2] = current[2].checked_add(past[2]).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "StorageAttention: {name} cache sequence length overflows addressable storage; reduce retained context or the incoming chunk"
            ))
        })?;
    }
    Ok(current)
}

fn half_bits<'a>(view: &'a TensorView<'_>) -> Result<Cow<'a, [u16]>> {
    if view.numel() == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    if view.is_contiguous() && view.data_ptr::<u16>().is_aligned() {
        // The caller validated Host backing and a two-byte floating dtype.
        // Borrow only for this synchronous invocation, never by pointer identity.
        let data = unsafe { std::slice::from_raw_parts(view.data_ptr::<u16>(), view.numel()) };
        return Ok(Cow::Borrowed(data));
    }
    let bits = match view.dtype {
        DataType::Float16 => to_dense_float::<half::f16>(view)?
            .into_iter()
            .map(half::f16::to_bits)
            .collect(),
        DataType::BFloat16 => to_dense_float::<half::bf16>(view)?
            .into_iter()
            .map(half::bf16::to_bits)
            .collect(),
        other => {
            return Err(EpError::KernelFailed(format!(
                "StorageAttention: cannot read {other:?} as half storage; provide Float16 or BFloat16 KV tensors"
            )));
        }
    };
    Ok(Cow::Owned(bits))
}

impl<'a> StoredTensor<'a> {
    fn new(view: &'a TensorView<'_>, name: &str, heads: Option<usize>) -> Result<Self> {
        validate_f32_widen_input("StorageAttention", view)?;
        let (shape, sequence_major) = tensor_shape(view.shape, name, heads)?;
        let [_, h_count, s_count, d_count] = shape;
        let default_head_stride = s_count * d_count;
        let default_batch_stride = h_count * default_head_stride;
        if !sequence_major {
            match view.dtype {
                DataType::Float16 | DataType::BFloat16 => {
                    if let Some((s0, s1)) = strided_bhsd_borrow_strides(view, align_of::<u16>()) {
                        let ptr = view.data_ptr::<u16>();
                        let data = if view.dtype == DataType::Float16 {
                            Storage::StridedF16(ptr, PhantomData)
                        } else {
                            Storage::StridedBf16(ptr, PhantomData)
                        };
                        return Ok(Self {
                            data,
                            shape,
                            sequence_major: false,
                            batch_stride: s0,
                            head_stride: s1,
                        });
                    }
                }
                DataType::Float32 => {
                    if let Some((s0, s1)) = strided_bhsd_borrow_strides(view, align_of::<f32>()) {
                        return Ok(Self {
                            data: Storage::StridedF32(view.data_ptr::<f32>(), PhantomData),
                            shape,
                            sequence_major: false,
                            batch_stride: s0,
                            head_stride: s1,
                        });
                    }
                }
                _ => {}
            }
        }
        let data = match view.dtype {
            DataType::Float16 => Storage::F16(half_bits(view)?),
            DataType::BFloat16 => Storage::Bf16(half_bits(view)?),
            DataType::Float32 => Storage::F32(to_dense_f32_widen("StorageAttention", view)?),
            other => {
                return Err(EpError::KernelFailed(format!(
                    "StorageAttention: {name} uses {other:?}; use declared Float32, Float16 or BFloat16 storage without changing the query precision"
                )));
            }
        };
        Ok(Self {
            data,
            shape,
            sequence_major,
            batch_stride: default_batch_stride,
            head_stride: default_head_stride,
        })
    }

    #[inline]
    fn row_offset(&self, batch: usize, head: usize, seq: usize) -> usize {
        let [_, heads, sequences, dim] = self.shape;
        if self.sequence_major {
            ((batch * sequences + seq) * heads + head) * dim
        } else {
            batch * self.batch_stride + head * self.head_stride + seq * dim
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn f16_row(&self, batch: usize, head: usize, seq: usize) -> Option<&[u16]> {
        let dim = self.shape[3];
        let off = self.row_offset(batch, head, seq);
        match &self.data {
            Storage::F16(data) => Some(&data[off..off + dim]),
            Storage::StridedF16(ptr, _) => {
                // SAFETY: `(batch, head, seq)` is in bounds of the validated
                // initialized BHSD tensor and aligned to `u16`.
                Some(unsafe { std::slice::from_raw_parts(ptr.add(off), dim) })
            }
            _ => None,
        }
    }

    fn read_row(&self, batch: usize, head: usize, seq: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.shape[3]);
        self.data.read(self.row_offset(batch, head, seq), out);
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct F16HeadSlices<'a> {
    pub(crate) past: Option<&'a [u16]>,
    pub(crate) cur: Option<&'a [u16]>,
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct F32HeadSlices<'a> {
    pub(crate) past: Option<&'a [f32]>,
    pub(crate) cur: Option<&'a [f32]>,
}

/// Read-only, segmented KV storage. Only the requested rows become Float32;
/// constructing this view never expands or concatenates the retained cache.
pub(crate) struct Cache<'a> {
    current: StoredTensor<'a>,
    past: Option<StoredTensor<'a>>,
    dtype: DataType,
    shape: [usize; 4],
}

impl<'a> Cache<'a> {
    pub(crate) fn new(
        current: &'a TensorView<'_>,
        past: Option<&'a TensorView<'_>>,
        name: &str,
        heads: Option<usize>,
    ) -> Result<Self> {
        let dtype = current.dtype;
        if let Some(past) = past
            && past.dtype != dtype
        {
            return Err(EpError::KernelFailed(format!(
                "StorageAttention: current {name} is {dtype:?} but its past cache is {:?}; bind matching storage dtypes rather than implicitly changing retained history precision",
                past.dtype
            )));
        }
        let current = StoredTensor::new(current, name, heads)?;
        let past = past
            .map(|view| StoredTensor::new(view, name, heads))
            .transpose()?;
        let shape = joined_shape(current.shape, past.as_ref().map(|past| past.shape), name)?;
        Ok(Self {
            current,
            past,
            dtype,
            shape,
        })
    }

    pub(crate) fn shape(&self) -> [usize; 4] {
        self.shape
    }

    #[cfg(test)]
    fn dtype(&self) -> DataType {
        self.dtype
    }

    pub(crate) fn past_seq(&self) -> usize {
        self.past.as_ref().map_or(0, |past| past.shape[2])
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) fn is_f16(&self) -> bool {
        self.dtype == DataType::Float16
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn is_f32(&self) -> bool {
        self.dtype == DataType::Float32
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn f32_head_slices(&self, batch: usize, head: usize) -> Option<F32HeadSlices<'_>> {
        if self.dtype != DataType::Float32 || batch >= self.shape[0] || head >= self.shape[1] {
            return None;
        }
        fn head_slice<'b>(t: &'b StoredTensor<'_>, batch: usize, head: usize) -> Option<&'b [f32]> {
            if batch >= t.shape[0] || head >= t.shape[1] || (t.sequence_major && t.shape[2] > 1) {
                return None;
            }
            let elems = t.shape[2] * t.shape[3];
            let off = if t.sequence_major {
                (batch * t.shape[1] + head) * t.shape[3]
            } else {
                batch * t.batch_stride + head * t.head_stride
            };
            match &t.data {
                Storage::F32(data) => data.get(off..off + elems),
                Storage::StridedF32(ptr, _) => {
                    // SAFETY: `batch < t.shape[0]` and `head < t.shape[1]` verified above
                    // on a validated aligned BHSD backing of at least `off + elems` elements.
                    Some(unsafe { std::slice::from_raw_parts(ptr.add(off), elems) })
                }
                _ => None,
            }
        }
        let past = match &self.past {
            Some(p) if p.shape[2] > 0 => Some(head_slice(p, batch, head)?),
            _ => None,
        };
        let cur = if self.current.shape[2] > 0 {
            Some(head_slice(&self.current, batch, head)?)
        } else {
            None
        };
        Some(F32HeadSlices { past, cur })
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn f16_head_slices(&self, batch: usize, head: usize) -> Option<F16HeadSlices<'_>> {
        if self.dtype != DataType::Float16 || batch >= self.shape[0] || head >= self.shape[1] {
            return None;
        }
        fn head_slice<'b>(t: &'b StoredTensor<'_>, batch: usize, head: usize) -> Option<&'b [u16]> {
            if batch >= t.shape[0] || head >= t.shape[1] || (t.sequence_major && t.shape[2] > 1) {
                return None;
            }
            let elems = t.shape[2] * t.shape[3];
            let off = if t.sequence_major {
                (batch * t.shape[1] + head) * t.shape[3]
            } else {
                batch * t.batch_stride + head * t.head_stride
            };
            match &t.data {
                Storage::F16(data) => data.get(off..off + elems),
                Storage::StridedF16(ptr, _) => {
                    // SAFETY: `batch < t.shape[0]` and `head < t.shape[1]` verified above
                    // on a validated aligned BHSD backing of at least `off + elems` elements.
                    Some(unsafe { std::slice::from_raw_parts(ptr.add(off), elems) })
                }
                _ => None,
            }
        }
        let past = match &self.past {
            Some(p) if p.shape[2] > 0 => Some(head_slice(p, batch, head)?),
            _ => None,
        };
        let cur = if self.current.shape[2] > 0 {
            Some(head_slice(&self.current, batch, head)?)
        } else {
            None
        };
        Some(F16HeadSlices { past, cur })
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn f16_row(&self, batch: usize, head: usize, seq: usize) -> Option<&[u16]> {
        if let Some(past) = &self.past
            && seq < past.shape[2]
        {
            return past.f16_row(batch, head, seq);
        }
        self.current.f16_row(batch, head, seq - self.past_seq())
    }

    pub(crate) fn read_row(&self, batch: usize, head: usize, seq: usize, out: &mut [f32]) {
        if let Some(past) = &self.past
            && seq < past.shape[2]
        {
            past.read_row(batch, head, seq, out);
            return;
        }
        self.current
            .read_row(batch, head, seq - self.past_seq(), out);
    }

    pub(crate) fn write_present(&self, out: &mut TensorMut<'_>) -> Result<()> {
        out.validate()?;
        let [batch, heads, seq, dim] = self.shape;
        let shape_matches = out.shape == self.shape
            || (out.shape.len() == 4
                && out.shape[0] == batch
                && out.shape[1] == heads
                && out.shape[2] >= seq
                && out.shape[3] == dim);
        let strided_bhsd = if out.dtype == self.dtype && shape_matches {
            if out.shape == self.shape && out.is_contiguous() {
                let s1 = seq.checked_mul(dim);
                let s0 = s1.and_then(|s1| heads.checked_mul(s1));
                s0.zip(s1)
            } else if out.strides.len() == 4 && out.strides[3] == 1 && out.strides[2] == dim as i64
            {
                let slab_elems = seq.checked_mul(dim);
                let s0 = usize::try_from(out.strides[0]).ok();
                let s1 = usize::try_from(out.strides[1]).ok();
                match (s0, s1, slab_elems) {
                    (Some(s0), Some(s1), Some(slab_elems)) => {
                        let non_overlapping = if batch == 0 || heads == 0 || slab_elems == 0 {
                            true
                        } else {
                            let heads_ok = heads <= 1 || s1 >= slab_elems;
                            let batch_span = (heads - 1)
                                .checked_mul(s1)
                                .and_then(|v| v.checked_add(slab_elems));
                            let batch_ok = batch_span.is_some_and(|span| {
                                (batch <= 1 || s0 >= span)
                                    && (batch - 1)
                                        .checked_mul(s0)
                                        .and_then(|v| v.checked_add(span))
                                        .is_some()
                            });
                            heads_ok && batch_ok
                        };
                        non_overlapping.then_some((s0, s1))
                    }
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        };
        let Some((out_batch_stride, out_head_stride)) = strided_bhsd else {
            return Err(EpError::KernelFailed(format!(
                "StorageAttention: present cache has {:?} shape {:?} strides {:?}; allocate contiguous or non-overlapping capacity-strided BHSD {:?} shape {:?} to preserve retained-state precision",
                out.dtype, out.shape, out.strides, self.dtype, self.shape
            )));
        };
        if !out.device.is_host_accessible() {
            return Err(EpError::KernelFailed(
                "StorageAttention: present cache is not Host-accessible; bind CPU storage before executing this kernel".into(),
            ));
        }
        if batch == 0 || heads == 0 || seq == 0 || dim == 0 {
            return Ok(());
        }
        let past_seq = self.past_seq();
        let cur_seq = self.current.shape[2];
        let elem_bytes = self.dtype.storage_bytes(1);
        let out_base = out.data_ptr_mut::<u8>();

        // Write raw bytes directly (never forming overlapping `&mut [T]` slices
        // over aliased in-place past prefixes), quieting signaling NaNs in half
        // formats so bit-exactness with widen->narrow holds.
        #[inline]
        unsafe fn write_f32_raw(src: &[f32], dst: *mut u8) {
            if std::ptr::eq(src.as_ptr().cast::<u8>(), dst) {
                return;
            }
            // SAFETY: caller verified `dst` holds `src.len() * 4` valid bytes
            // and is disjoint from `src` (shifted overlaps are staged upfront).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().cast::<u8>(),
                    dst,
                    std::mem::size_of_val(src),
                );
            }
        }
        #[inline]
        unsafe fn write_half_raw(src: &[u16], dst: *mut u8, exp_mask: u16, quiet_bit: u16) {
            if std::ptr::eq(src.as_ptr().cast::<u8>(), dst) {
                return;
            }
            let has_nan = src
                .iter()
                .fold(false, |acc, &v| acc | ((v & 0x7fff) > exp_mask));
            if !has_nan {
                // SAFETY: caller verified `dst` holds `src.len() * 2` valid bytes
                // and is disjoint from `src`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr().cast::<u8>(),
                        dst,
                        std::mem::size_of_val(src),
                    );
                }
                return;
            }
            if (dst as usize).is_multiple_of(align_of::<u16>()) {
                let dst_u16 = dst.cast::<u16>();
                for (i, &v) in src.iter().enumerate() {
                    let q = if (v & 0x7fff) > exp_mask {
                        v | quiet_bit
                    } else {
                        v
                    };
                    // SAFETY: aligned and in-bounds for `src.len()` `u16` elements.
                    unsafe { dst_u16.add(i).write(q) };
                }
            } else {
                for (i, &v) in src.iter().enumerate() {
                    let q = if (v & 0x7fff) > exp_mask {
                        v | quiet_bit
                    } else {
                        v
                    };
                    // SAFETY: `dst` has `src.len() * 2` valid bytes.
                    unsafe { std::ptr::write_unaligned(dst.add(i * 2).cast::<u16>(), q) };
                }
            }
        }

        // Detect shifted overlap between any `past` slab and the full output
        // buffer (i.e. aliasing at a different stride/offset than the exact
        // in-place identity `src_slab == dst_slab`): stage `past` slabs to a
        // dense owned copy first so shifted aliases cannot clobber unread slabs.
        let out_end_addr = {
            let last_end_elems =
                (batch - 1) * out_batch_stride + (heads - 1) * out_head_stride + seq * dim;
            (out_base as usize).saturating_add(last_end_elems * elem_bytes)
        };
        let out_start_addr = out_base as usize;
        let past_needs_staging = self.past.as_ref().is_some_and(|past| {
            if past_seq == 0 {
                return false;
            }
            let src_base = match &past.data {
                Storage::F32(Cow::Borrowed(s)) => s.as_ptr().cast::<u8>() as usize,
                Storage::F16(Cow::Borrowed(s)) | Storage::Bf16(Cow::Borrowed(s)) => {
                    s.as_ptr().cast::<u8>() as usize
                }
                Storage::StridedF32(p, _) => (*p).cast::<u8>() as usize,
                Storage::StridedF16(p, _) | Storage::StridedBf16(p, _) => {
                    (*p).cast::<u8>() as usize
                }
                _ => return false,
            };
            let [pb, ph, ps, pd] = past.shape;
            let src_end_elems = if past.sequence_major {
                pb * ps * ph * pd
            } else {
                (pb - 1) * past.batch_stride + (ph - 1) * past.head_stride + ps * pd
            };
            let src_end = src_base.saturating_add(src_end_elems * elem_bytes);
            if src_end <= out_start_addr || out_end_addr <= src_base {
                return false;
            }
            // Exact in-place append: every `(b, h)` past slab already sits at
            // the exact output slab address (and `cur` writes only to
            // `past_seq..seq`, strictly disjoint from `0..past_seq`).
            let exact_in_place = !past.sequence_major
                && src_base == out_start_addr
                && (heads <= 1 || past.head_stride == out_head_stride)
                && (batch <= 1 || past.batch_stride == out_batch_stride);
            !exact_in_place
        });
        let staged_past: Option<StoredTensor<'static>> = if past_needs_staging {
            let past = self.past.as_ref().expect("past_needs_staging implies past");
            let [pb, ph, ps, pd] = past.shape;
            let total_elems = pb * ph * ps * pd;
            let data = match &past.data {
                Storage::F32(_) | Storage::StridedF32(_, _) => {
                    let mut buf = Vec::with_capacity(total_elems);
                    for b in 0..pb {
                        for h in 0..ph {
                            if !past.sequence_major {
                                let off = b * past.batch_stride + h * past.head_stride;
                                let s = unsafe { past.data.f32_slice(off, ps * pd).unwrap() };
                                buf.extend_from_slice(s);
                            } else {
                                for s in 0..ps {
                                    let off = ((b * ps + s) * ph + h) * pd;
                                    let r = unsafe { past.data.f32_slice(off, pd).unwrap() };
                                    buf.extend_from_slice(r);
                                }
                            }
                        }
                    }
                    Storage::F32(Cow::Owned(buf))
                }
                Storage::F16(_) | Storage::StridedF16(_, _) => {
                    let mut buf = Vec::with_capacity(total_elems);
                    for b in 0..pb {
                        for h in 0..ph {
                            if !past.sequence_major {
                                let off = b * past.batch_stride + h * past.head_stride;
                                let s = unsafe { past.data.half_slice(off, ps * pd).unwrap() };
                                buf.extend_from_slice(s);
                            } else {
                                for s in 0..ps {
                                    let off = ((b * ps + s) * ph + h) * pd;
                                    let r = unsafe { past.data.half_slice(off, pd).unwrap() };
                                    buf.extend_from_slice(r);
                                }
                            }
                        }
                    }
                    Storage::F16(Cow::Owned(buf))
                }
                Storage::Bf16(_) | Storage::StridedBf16(_, _) => {
                    let mut buf = Vec::with_capacity(total_elems);
                    for b in 0..pb {
                        for h in 0..ph {
                            if !past.sequence_major {
                                let off = b * past.batch_stride + h * past.head_stride;
                                let s = unsafe { past.data.half_slice(off, ps * pd).unwrap() };
                                buf.extend_from_slice(s);
                            } else {
                                for s in 0..ps {
                                    let off = ((b * ps + s) * ph + h) * pd;
                                    let r = unsafe { past.data.half_slice(off, pd).unwrap() };
                                    buf.extend_from_slice(r);
                                }
                            }
                        }
                    }
                    Storage::Bf16(Cow::Owned(buf))
                }
            };
            Some(StoredTensor {
                data,
                shape: past.shape,
                sequence_major: false,
                batch_stride: ph * ps * pd,
                head_stride: ps * pd,
            })
        } else {
            None
        };
        let past_src: Option<&StoredTensor<'_>> = staged_past.as_ref().or(self.past.as_ref());

        let total_slabs = batch * heads;
        let total_bytes = out.numel() * elem_bytes;
        let parallel = total_slabs > 1 && total_bytes >= 512 * 1024;
        #[derive(Clone, Copy)]
        struct SendPtr(*mut u8);
        // SAFETY: each `(b, h)` slab writes strictly disjoint output ranges
        // validated non-overlapping above.
        unsafe impl Send for SendPtr {}
        unsafe impl Sync for SendPtr {}
        let out_ptr = SendPtr(out_base);

        let write_slab = |src: &StoredTensor<'_>, dst_offset_elems: usize, slab: usize| {
            let [_, h_count, s_count, d_count] = src.shape;
            if s_count == 0 {
                return;
            }
            let b = slab / heads;
            let h = slab % heads;
            let base_elem = b * out_batch_stride + h * out_head_stride + dst_offset_elems * dim;
            let ptr = out_ptr;
            let dst_bytes = unsafe { ptr.0.add(base_elem * elem_bytes) };
            match &src.data {
                Storage::F32(_) | Storage::StridedF32(_, _) => {
                    if !src.sequence_major {
                        let src_off = b * src.batch_stride + h * src.head_stride;
                        unsafe {
                            let s = src.data.f32_slice(src_off, s_count * d_count).unwrap();
                            write_f32_raw(s, dst_bytes);
                        }
                    } else {
                        for s in 0..s_count {
                            let src_off = ((b * s_count + s) * h_count + h) * d_count;
                            unsafe {
                                let r = src.data.f32_slice(src_off, d_count).unwrap();
                                write_f32_raw(r, dst_bytes.add(s * d_count * 4));
                            }
                        }
                    }
                }
                Storage::F16(_) | Storage::StridedF16(_, _) => {
                    if !src.sequence_major {
                        let src_off = b * src.batch_stride + h * src.head_stride;
                        unsafe {
                            let s = src.data.half_slice(src_off, s_count * d_count).unwrap();
                            write_half_raw(s, dst_bytes, 0x7c00, 0x0200);
                        }
                    } else {
                        for s in 0..s_count {
                            let src_off = ((b * s_count + s) * h_count + h) * d_count;
                            unsafe {
                                let r = src.data.half_slice(src_off, d_count).unwrap();
                                write_half_raw(r, dst_bytes.add(s * d_count * 2), 0x7c00, 0x0200);
                            }
                        }
                    }
                }
                Storage::Bf16(_) | Storage::StridedBf16(_, _) => {
                    if !src.sequence_major {
                        let src_off = b * src.batch_stride + h * src.head_stride;
                        unsafe {
                            let s = src.data.half_slice(src_off, s_count * d_count).unwrap();
                            write_half_raw(s, dst_bytes, 0x7f80, 0x0040);
                        }
                    } else {
                        for s in 0..s_count {
                            let src_off = ((b * s_count + s) * h_count + h) * d_count;
                            unsafe {
                                let r = src.data.half_slice(src_off, d_count).unwrap();
                                write_half_raw(r, dst_bytes.add(s * d_count * 2), 0x7f80, 0x0040);
                            }
                        }
                    }
                }
            }
        };

        let run_slab = |slab: usize| {
            if let Some(past) = past_src {
                write_slab(past, 0, slab);
            }
            if cur_seq > 0 {
                write_slab(&self.current, past_seq, slab);
            }
        };

        if parallel {
            if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
                use rayon::prelude::*;
                (0..total_slabs).into_par_iter().for_each(run_slab);
            } else {
                crate::task_runtime::for_each_range(total_slabs, 1, |start, end| {
                    for slab in start..end {
                        run_slab(slab);
                    }
                });
            }
        } else {
            for slab in 0..total_slabs {
                run_slab(slab);
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn borrows_storage(&self) -> bool {
        let borrowed = |tensor: &StoredTensor<'_>| match &tensor.data {
            Storage::F32(data) => matches!(data, Cow::Borrowed(_)),
            Storage::F16(data) | Storage::Bf16(data) => matches!(data, Cow::Borrowed(_)),
            Storage::StridedF32(_, _) | Storage::StridedF16(_, _) | Storage::StridedBf16(_, _) => {
                true
            }
        };
        borrowed(&self.current) && self.past.as_ref().is_none_or(borrowed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    #[test]
    fn half_cache_borrows_backing_and_widens_only_requested_rows() {
        let dim = 9;
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let bits = match dtype {
                DataType::Float16 => [0, 0x8000, 1, 0x3c00, 0x7c00, 0xfc00, 0x7d01, 0x7e02, 0xfe03],
                _ => [0, 0x8000, 1, 0x3f80, 0x7f80, 0xff80, 0x7f81, 0x7fc2, 0xff83],
            };
            let owned = |seq| {
                let values = bits.repeat(2 * seq);
                if dtype == DataType::Float16 {
                    Owned::f16_bits(&[1, 2, seq, dim], &values)
                } else {
                    Owned::bf16_bits(&[1, 2, seq, dim], &values)
                }
            };
            let past = owned(2);
            let current = owned(1);
            let past_view = past.view();
            let current_view = current.view();
            let cache = Cache::new(&current_view, Some(&past_view), "K", None).unwrap();
            assert!(cache.borrows_storage());
            assert_eq!(cache.shape(), [1, 2, 3, dim]);
            assert_eq!(cache.dtype(), dtype);
            for head in 0..2 {
                for seq in 0..3 {
                    let (view, source_seq) = if seq < 2 {
                        (&past_view, seq)
                    } else {
                        (&current_view, seq - 2)
                    };
                    let full = to_dense_f32_widen("storage oracle", view).unwrap();
                    let base = (head * view.shape[2] + source_seq) * dim;
                    let mut row = vec![f32::NAN; dim];
                    cache.read_row(0, head, seq, &mut row);
                    assert_eq!(
                        row.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                        full[base..base + dim]
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        "{dtype:?} head {head} sequence {seq}"
                    );
                }
            }
            let past_dense = to_dense_f32_widen("past oracle", &past_view).unwrap();
            let current_dense = to_dense_f32_widen("current oracle", &current_view).unwrap();
            let mut concatenated = Vec::new();
            for head in 0..2 {
                concatenated.extend_from_slice(&past_dense[head * 2 * dim..(head + 1) * 2 * dim]);
                concatenated.extend_from_slice(&current_dense[head * dim..(head + 1) * dim]);
            }
            let mut expected = Owned::zeros(dtype, &[1, 2, 3, dim]);
            crate::dtype::write_dense_f32_narrow(
                "materialized present oracle",
                &mut expected.view_mut(),
                &concatenated,
            )
            .unwrap();
            let mut actual = Owned::zeros(dtype, &[1, 2, 3, dim]);
            cache.write_present(&mut actual.view_mut()).unwrap();
            let bits = |tensor: &Owned| -> Vec<u16> {
                if dtype == DataType::Float16 {
                    to_dense_float::<half::f16>(&tensor.view())
                        .unwrap()
                        .into_iter()
                        .map(half::f16::to_bits)
                        .collect()
                } else {
                    to_dense_float::<half::bf16>(&tensor.view())
                        .unwrap()
                        .into_iter()
                        .map(half::bf16::to_bits)
                        .collect()
                }
            };
            assert_eq!(
                bits(&actual),
                bits(&expected),
                "{dtype:?} present NaN/denormal bytes"
            );
        }
    }

    #[test]
    fn sequence_major_current_appends_to_head_major_cache_without_transpose() {
        let past_values: Vec<_> = (0..60).map(|value| value as f32 * 0.031).collect();
        let current_values: Vec<_> = (0..30).map(|value| 5. + value as f32 * 0.031).collect();
        let past = Owned::bf16(&[2, 3, 2, 5], &past_values);
        let current = Owned::bf16(&[2, 1, 15], &current_values);
        let past_view = past.view();
        let current_view = current.view();
        let cache = Cache::new(&current_view, Some(&past_view), "V", Some(3)).unwrap();
        assert!(cache.borrows_storage());
        assert_eq!(cache.shape(), [2, 3, 3, 5]);
        for batch in 0..2 {
            for head in 0..3 {
                for seq in 0..3 {
                    let (values, base) = if seq < 2 {
                        (&past_values, ((batch * 3 + head) * 2 + seq) * 5)
                    } else {
                        (&current_values, (batch * 3 + head) * 5)
                    };
                    let expected: Vec<_> = values[base..base + 5]
                        .iter()
                        .map(|&value| half::bf16::from_f32(value).to_f32())
                        .collect();
                    let mut row = [0.; 5];
                    cache.read_row(batch, head, seq, &mut row);
                    assert_eq!(row.as_slice(), expected);
                }
            }
        }
    }

    #[test]
    fn strided_half_storage_keeps_encoded_precision_and_dtype_mismatch_is_rejected() {
        let values: Vec<_> = (0..30).map(|value| value as f32 * 0.019).collect();
        let current = Owned::f16(&[1, 2, 3, 5], &values).with_view(&[1, 3, 2, 5], &[30, 5, 15, 1]);
        let current_view = current.view();
        let cache = Cache::new(&current_view, None, "K", None).unwrap();
        assert!(!cache.borrows_storage());
        let expected = to_dense_f32_widen("strided oracle", &current_view).unwrap();
        for head in 0..3 {
            for seq in 0..2 {
                let base = (head * 2 + seq) * 5;
                let mut row = [0.; 5];
                cache.read_row(0, head, seq, &mut row);
                assert_eq!(row.as_slice(), &expected[base..base + 5]);
            }
        }
        let wrong = Owned::bf16(&[1, 3, 1, 5], &[0.; 15]);
        let wrong_view = wrong.view();
        let error = Cache::new(&current_view, Some(&wrong_view), "K", None)
            .err()
            .expect("mixed retained storage must be rejected")
            .to_string();
        assert!(error.contains("past cache"));
        assert!(error.contains("matching storage dtypes"));
    }

    #[test]
    fn write_present_handles_unaligned_host_output_with_nan_quieting() {
        let f16_bits: [u16; 8] = [
            0x3c00, 0x4000, 0x7d01, 0xbc00, 0x4200, 0x7e02, 0x0000, 0xfe03,
        ];
        let past = Owned::f16_bits(&[1, 1, 2, 4], &f16_bits);
        let cur = Owned::f16_bits(&[1, 1, 1, 4], &[0x3c00, 0x7d05, 0x4000, 0x4400]);
        let (pv, cv) = (past.view(), cur.view());
        let cache = Cache::new(&cv, Some(&pv), "K", None).unwrap();

        let mut aligned = Owned::zeros(DataType::Float16, &[1, 1, 3, 4]);
        cache.write_present(&mut aligned.view_mut()).unwrap();

        // Force an odd (1-byte-offset) unaligned destination pointer.
        let mut raw = vec![0xAAu8; aligned.bytes.len() + 3];
        let unaligned_ptr = unsafe { raw.as_mut_ptr().add(1) };
        let shape = [1usize, 1, 3, 4];
        let strides = [12i64, 12, 4, 1];
        let mut unaligned_out = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(unaligned_ptr.cast()),
            DataType::Float16,
            &shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        cache.write_present(&mut unaligned_out).unwrap();
        assert_eq!(&raw[1..1 + aligned.bytes.len()], &aligned.bytes[..]);
        assert_eq!(raw[0], 0xAA);
        assert_eq!(raw[1 + aligned.bytes.len()], 0xAA);
    }

    #[test]
    fn write_present_appends_in_place_into_capacity_strided_bhsd_without_touching_padding() {
        let (heads, cap, past_seq, cur_seq, dim) = (2, 6, 2, 1, 4);
        let head_stride = cap * dim;
        let batch_stride = heads * head_stride;
        let sentinel: u16 = 0x55AA;
        let mut backing = vec![sentinel; batch_stride];
        for h in 0..heads {
            for s in 0..past_seq {
                for d in 0..dim {
                    backing[h * head_stride + s * dim + d] =
                        half::f16::from_f32((h * 10 + s * 4 + d) as f32).to_bits();
                }
            }
        }
        let cur_vals: Vec<f32> = (0..heads * cur_seq * dim)
            .map(|i| 100.0 + i as f32)
            .collect();
        let cur = Owned::f16(&[1, heads, cur_seq, dim], &cur_vals);
        let past_shape = [1usize, heads, past_seq, dim];
        let pres_shape = [1usize, heads, past_seq + cur_seq, dim];
        let strides = [batch_stride as i64, head_stride as i64, dim as i64, 1];
        let past_ptr = backing.as_ptr();
        let past_view = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(past_ptr.cast()),
            DataType::Float16,
            &past_shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let cur_view = cur.view();
        let cache = Cache::new(&cur_view, Some(&past_view), "K", None).unwrap();
        assert!(cache.borrows_storage());
        let mut pres_out = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
            DataType::Float16,
            &pres_shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        cache.write_present(&mut pres_out).unwrap();
        for h in 0..heads {
            for s in 0..past_seq {
                for d in 0..dim {
                    assert_eq!(
                        backing[h * head_stride + s * dim + d],
                        half::f16::from_f32((h * 10 + s * 4 + d) as f32).to_bits()
                    );
                }
            }
            for d in 0..dim {
                assert_eq!(
                    backing[h * head_stride + past_seq * dim + d],
                    half::f16::from_f32(100.0 + (h * dim + d) as f32).to_bits()
                );
            }
            for s in past_seq + cur_seq..cap {
                for d in 0..dim {
                    assert_eq!(backing[h * head_stride + s * dim + d], sentinel);
                }
            }
        }
    }

    #[test]
    fn write_present_f32_accepts_capacity_sized_present_shape_in_place() {
        let (heads, cap, past_seq, cur_seq, dim) = (2, 6, 2, 1, 4);
        let head_stride = cap * dim;
        let batch_stride = heads * head_stride;
        let sentinel = -999.25f32;
        let mut backing = vec![sentinel; batch_stride];
        for h in 0..heads {
            for s in 0..past_seq {
                for d in 0..dim {
                    backing[h * head_stride + s * dim + d] = (h * 10 + s * 4 + d) as f32;
                }
            }
        }
        let cur_vals: Vec<f32> = (0..heads * dim).map(|i| 100.0 + i as f32).collect();
        let cur = Owned::f32(&[1, heads, cur_seq, dim], &cur_vals);
        let past_shape = [1usize, heads, past_seq, dim];
        let cap_shape = [1usize, heads, cap, dim];
        let strides = [batch_stride as i64, head_stride as i64, dim as i64, 1];
        let past_view = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(backing.as_ptr().cast()),
            DataType::Float32,
            &past_shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let cur_view = cur.view();
        let cache = Cache::new(&cur_view, Some(&past_view), "K", None).unwrap();
        let mut pres_out = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
            DataType::Float32,
            &cap_shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        cache.write_present(&mut pres_out).unwrap();
        for h in 0..heads {
            for s in 0..past_seq {
                for d in 0..dim {
                    assert_eq!(
                        backing[h * head_stride + s * dim + d],
                        (h * 10 + s * 4 + d) as f32
                    );
                }
            }
            for d in 0..dim {
                assert_eq!(
                    backing[h * head_stride + past_seq * dim + d],
                    100.0 + (h * dim + d) as f32
                );
            }
            for s in past_seq + cur_seq..cap {
                for d in 0..dim {
                    assert_eq!(backing[h * head_stride + s * dim + d], sentinel);
                }
            }
        }
    }
}
