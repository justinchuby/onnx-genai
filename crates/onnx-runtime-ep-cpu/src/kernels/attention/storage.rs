use std::borrow::Cow;

use onnx_runtime_ep_api::{DevicePtrMut, EpError, Result, TensorMut, TensorView};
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
        })
    }

    fn read_row(&self, batch: usize, head: usize, seq: usize, out: &mut [f32]) {
        let [_, heads, sequences, dim] = self.shape;
        debug_assert_eq!(out.len(), dim);
        let row = if self.sequence_major {
            (batch * sequences + seq) * heads + head
        } else {
            (batch * heads + head) * sequences + seq
        };
        self.data.read(row * dim, out);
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
        let shape = [dim];
        let strides = [1];
        let element_bytes = self.dtype.storage_bytes(1);
        let origin = out.data_ptr_mut::<u8>();
        let mut row = vec![0.; dim];
        for b in 0..batch {
            for h in 0..heads {
                for s in 0..seq {
                    self.read_row(b, h, s, &mut row);
                    let offset = ((b * heads + h) * seq + s) * dim * element_bytes;
                    let mut destination = TensorMut::new(
                        DevicePtrMut(origin.wrapping_add(offset).cast()),
                        self.dtype,
                        &shape,
                        &strides,
                        out.device,
                    );
                    crate::dtype::write_dense_f32_narrow(
                        "StorageAttention present cache",
                        &mut destination,
                        &row,
                    )?;
                }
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
}
