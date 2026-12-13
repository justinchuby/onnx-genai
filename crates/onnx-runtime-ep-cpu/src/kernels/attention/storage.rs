use std::borrow::Cow;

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
}

impl Storage<'_> {
    fn read(&self, start: usize, out: &mut [f32]) {
        let range = start..start + out.len();
        match self {
            Self::F32(data) => out.copy_from_slice(&data[range]),
            Self::F16(data) => widen_f16_slice_into(&data[range], out),
            Self::Bf16(data) => widen_bf16_slice_quieting_into(&data[range], out),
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
/// so each `(batch, head)` slab can be borrowed zero-copy even when the KV
/// cache has a larger capacity stride along `heads`.
fn strided_bhsd_borrow_span(
    view: &TensorView<'_>,
    elem_align: usize,
) -> Option<(usize, usize, usize)> {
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
    let last_head_end = (batch - 1)
        .checked_mul(s0)?
        .checked_add((heads - 1).checked_mul(s1)?)?
        .checked_add(seq.checked_mul(dim)?)?;
    Some((s0, s1, last_head_end))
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
                    if let Some((s0, s1, span)) = strided_bhsd_borrow_span(view, align_of::<u16>())
                    {
                        // SAFETY: validated Host half storage; `span` covers every
                        // `(b, h, 0..seq, 0..dim)` element in bounds with aligned pointer.
                        let slice =
                            unsafe { std::slice::from_raw_parts(view.data_ptr::<u16>(), span) };
                        let data = if view.dtype == DataType::Float16 {
                            Storage::F16(Cow::Borrowed(slice))
                        } else {
                            Storage::Bf16(Cow::Borrowed(slice))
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
                    if let Some((s0, s1, span)) = strided_bhsd_borrow_span(view, align_of::<f32>())
                    {
                        let slice =
                            unsafe { std::slice::from_raw_parts(view.data_ptr::<f32>(), span) };
                        return Ok(Self {
                            data: Storage::F32(Cow::Borrowed(slice)),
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
        let Storage::F16(data) = &self.data else {
            return None;
        };
        let dim = self.shape[3];
        let off = self.row_offset(batch, head, seq);
        Some(&data[off..off + dim])
    }

    fn read_row(&self, batch: usize, head: usize, seq: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.shape[3]);
        self.data.read(self.row_offset(batch, head, seq), out);
    }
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
        if out.dtype != self.dtype || out.shape != self.shape || !out.is_contiguous() {
            return Err(EpError::KernelFailed(format!(
                "StorageAttention: present cache has {:?} shape {:?}; allocate contiguous {:?} shape {:?} to preserve retained-state precision",
                out.dtype, out.shape, self.dtype, self.shape
            )));
        }
        if !out.device.is_host_accessible() {
            return Err(EpError::KernelFailed(
                "StorageAttention: present cache is not Host-accessible; bind CPU storage before executing this kernel".into(),
            ));
        }
        let [batch, heads, seq, dim] = self.shape;
        if out.numel() == 0 {
            return Ok(());
        }
        let past_seq = self.past_seq();
        let cur_seq = self.current.shape[2];

        // Copy raw storage elements directly per `(batch, head)` slab, quieting
        // signaling NaNs in half formats so bit-exactness with widen->narrow holds
        // without per-row F16<->F32 conversions or heap allocations.
        #[inline]
        fn copy_f16_quieting(src: &[u16], dst: &mut [u16]) {
            debug_assert_eq!(src.len(), dst.len());
            if std::ptr::eq(src.as_ptr(), dst.as_ptr()) {
                return;
            }
            // Branchless reduction auto-vectorizes cleanly to 16-wide SIMD comparisons.
            let has_nan = src
                .iter()
                .fold(false, |acc, &v| acc | ((v & 0x7fff) > 0x7c00));
            if !has_nan {
                dst.copy_from_slice(src);
                return;
            }
            for (d, &v) in dst.iter_mut().zip(src) {
                *d = if (v & 0x7fff) > 0x7c00 { v | 0x0200 } else { v };
            }
        }
        #[inline]
        fn copy_bf16_quieting(src: &[u16], dst: &mut [u16]) {
            debug_assert_eq!(src.len(), dst.len());
            if std::ptr::eq(src.as_ptr(), dst.as_ptr()) {
                return;
            }
            let has_nan = src
                .iter()
                .fold(false, |acc, &v| acc | ((v & 0x7fff) > 0x7f80));
            if !has_nan {
                dst.copy_from_slice(src);
                return;
            }
            for (d, &v) in dst.iter_mut().zip(src) {
                *d = if (v & 0x7fff) > 0x7f80 { v | 0x0040 } else { v };
            }
        }
        #[inline]
        fn copy_f32_quieting(src: &[f32], dst: &mut [f32]) {
            if std::ptr::eq(src.as_ptr(), dst.as_ptr()) {
                return;
            }
            dst.copy_from_slice(src);
        }

        let total_slabs = batch * heads;
        let total_bytes = out.numel() * self.dtype.storage_bytes(1);
        let parallel = total_slabs > 1 && total_bytes >= 512 * 1024;
        #[derive(Clone, Copy)]
        struct SendPtr(*mut u8);
        // SAFETY: each `(b, h)` slab writes strictly disjoint output ranges
        // `((b * heads + h) * seq * dim .. + seq * dim)`.
        unsafe impl Send for SendPtr {}
        unsafe impl Sync for SendPtr {}

        let out_ptr = SendPtr(out.data_ptr_mut::<u8>());
        let elem_align = match self.dtype {
            DataType::Float32 => align_of::<f32>(),
            DataType::Float16 | DataType::BFloat16 => align_of::<u16>(),
            _ => 1,
        };
        let out_aligned = (out_ptr.0 as usize).is_multiple_of(elem_align);

        // Unaligned-safe fallback for valid Host outputs whose base address is
        // not aligned to the element type; preserves exact sNaN quieting.
        #[inline]
        unsafe fn write_unaligned_f32(src: &[f32], dst: *mut u8) {
            // SAFETY: caller verified `dst` has `src.len() * 4` valid bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().cast::<u8>(),
                    dst,
                    std::mem::size_of_val(src),
                );
            }
        }
        #[inline]
        unsafe fn write_unaligned_half(src: &[u16], dst: *mut u8, exp_mask: u16, quiet_bit: u16) {
            let has_nan = src
                .iter()
                .fold(false, |acc, &v| acc | ((v & 0x7fff) > exp_mask));
            if !has_nan {
                // SAFETY: caller verified `dst` has `src.len() * 2` valid bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr().cast::<u8>(),
                        dst,
                        std::mem::size_of_val(src),
                    );
                }
                return;
            }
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

        let write_slab = |src: &StoredTensor<'_>, dst_offset_elems: usize, slab: usize| {
            let [_, h_count, s_count, d_count] = src.shape;
            if s_count == 0 {
                return;
            }
            let b = slab / heads;
            let h = slab % heads;
            let ptr = out_ptr;
            let base_elem = ((b * heads + h) * seq + dst_offset_elems) * dim;
            match &src.data {
                Storage::F32(data) => {
                    if out_aligned {
                        // SAFETY: aligned disjoint slab `base_elem..base_elem + s_count * d_count`.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                ptr.0.cast::<f32>().add(base_elem),
                                s_count * d_count,
                            )
                        };
                        if !src.sequence_major {
                            let src_off = b * src.batch_stride + h * src.head_stride;
                            copy_f32_quieting(&data[src_off..src_off + s_count * d_count], dst);
                        } else {
                            for s in 0..s_count {
                                let src_off = ((b * s_count + s) * h_count + h) * d_count;
                                copy_f32_quieting(
                                    &data[src_off..src_off + d_count],
                                    &mut dst[s * d_count..(s + 1) * d_count],
                                );
                            }
                        }
                    } else {
                        let dst_bytes = unsafe { ptr.0.add(base_elem * 4) };
                        if !src.sequence_major {
                            let src_off = b * src.batch_stride + h * src.head_stride;
                            unsafe {
                                write_unaligned_f32(
                                    &data[src_off..src_off + s_count * d_count],
                                    dst_bytes,
                                );
                            }
                        } else {
                            for s in 0..s_count {
                                let src_off = ((b * s_count + s) * h_count + h) * d_count;
                                unsafe {
                                    write_unaligned_f32(
                                        &data[src_off..src_off + d_count],
                                        dst_bytes.add(s * d_count * 4),
                                    );
                                }
                            }
                        }
                    }
                }
                Storage::F16(data) => {
                    if out_aligned {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                ptr.0.cast::<u16>().add(base_elem),
                                s_count * d_count,
                            )
                        };
                        if !src.sequence_major {
                            let src_off = b * src.batch_stride + h * src.head_stride;
                            copy_f16_quieting(&data[src_off..src_off + s_count * d_count], dst);
                        } else {
                            for s in 0..s_count {
                                let src_off = ((b * s_count + s) * h_count + h) * d_count;
                                copy_f16_quieting(
                                    &data[src_off..src_off + d_count],
                                    &mut dst[s * d_count..(s + 1) * d_count],
                                );
                            }
                        }
                    } else {
                        let dst_bytes = unsafe { ptr.0.add(base_elem * 2) };
                        if !src.sequence_major {
                            let src_off = b * src.batch_stride + h * src.head_stride;
                            unsafe {
                                write_unaligned_half(
                                    &data[src_off..src_off + s_count * d_count],
                                    dst_bytes,
                                    0x7c00,
                                    0x0200,
                                );
                            }
                        } else {
                            for s in 0..s_count {
                                let src_off = ((b * s_count + s) * h_count + h) * d_count;
                                unsafe {
                                    write_unaligned_half(
                                        &data[src_off..src_off + d_count],
                                        dst_bytes.add(s * d_count * 2),
                                        0x7c00,
                                        0x0200,
                                    );
                                }
                            }
                        }
                    }
                }
                Storage::Bf16(data) => {
                    if out_aligned {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                ptr.0.cast::<u16>().add(base_elem),
                                s_count * d_count,
                            )
                        };
                        if !src.sequence_major {
                            let src_off = b * src.batch_stride + h * src.head_stride;
                            copy_bf16_quieting(&data[src_off..src_off + s_count * d_count], dst);
                        } else {
                            for s in 0..s_count {
                                let src_off = ((b * s_count + s) * h_count + h) * d_count;
                                copy_bf16_quieting(
                                    &data[src_off..src_off + d_count],
                                    &mut dst[s * d_count..(s + 1) * d_count],
                                );
                            }
                        }
                    } else {
                        let dst_bytes = unsafe { ptr.0.add(base_elem * 2) };
                        if !src.sequence_major {
                            let src_off = b * src.batch_stride + h * src.head_stride;
                            unsafe {
                                write_unaligned_half(
                                    &data[src_off..src_off + s_count * d_count],
                                    dst_bytes,
                                    0x7f80,
                                    0x0040,
                                );
                            }
                        } else {
                            for s in 0..s_count {
                                let src_off = ((b * s_count + s) * h_count + h) * d_count;
                                unsafe {
                                    write_unaligned_half(
                                        &data[src_off..src_off + d_count],
                                        dst_bytes.add(s * d_count * 2),
                                        0x7f80,
                                        0x0040,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        };

        let run_slab = |slab: usize| {
            if let Some(past) = &self.past {
                write_slab(past, 0, slab);
            }
            if cur_seq > 0 {
                write_slab(&self.current, past_seq, slab);
            }
        };

        if parallel {
            if let Some(spmd) = crate::decode_spmd::pools() {
                spmd.dispatch_index_tasks(total_slabs, &run_slab);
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
}
