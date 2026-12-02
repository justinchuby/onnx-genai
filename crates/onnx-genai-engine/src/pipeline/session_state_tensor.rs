//! Admitted, aligned host payloads for durable workflow state copies.
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray};
use anyhow::Context;
use onnx_genai_ort::{DataType, MemoryInfo, Value};
use std::io::Read;

/// Owns initialized numeric bytes and their exact allocation authority. The
/// u64 carrier provides the alignment required by every workflow Value dtype.
pub(super) struct SessionStateTensor {
    words: ProcessorArray<u64>,
    bytes: usize,
    shape: Vec<i64>,
    dtype: DataType,
}
impl SessionStateTensor {
    pub(super) fn capture(value: &Value, scope: &ProcessorAllocationScope) -> anyhow::Result<Self> {
        let source = value.as_raw_bytes().context("capture workflow state requires explicit Host residency; transfer device state through an admitted device participant")?;
        let expected = Self::payload_bytes(value.shape(), value.dtype())?;
        anyhow::ensure!(
            source.len() == expected,
            "workflow state raw payload has {} bytes but {:?} {:?} requires {expected}; repair the producer's tensor contract",
            source.len(),
            value.dtype(),
            value.shape()
        );
        let mut reader = source;
        Self::read_from(&mut reader, value.shape(), value.dtype(), scope)
    }
    pub(super) fn payload_bytes(shape: &[i64], dtype: DataType) -> anyhow::Result<usize> {
        let elements =
            shape.iter().try_fold(1_usize, |n, &dimension| {
                n.checked_mul(usize::try_from(dimension).context(
                    "workflow state has a negative dimension; restore a concrete tensor",
                )?)
                .context("workflow state element count overflows; reduce the state footprint")
            })?;
        elements
            .checked_mul(dtype.size_of())
            .context("workflow state byte count overflows; reduce the state footprint")
    }
    /// Read a declared numeric payload directly into admitted aligned backing.
    /// Shape/size validation and capacity admission precede the first reader
    /// operation. Short input and invalid Bool bits drop the complete owner.
    pub(super) fn read_from(
        reader: &mut impl Read,
        shape: &[i64],
        dtype: DataType,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        let bytes = Self::payload_bytes(shape, dtype)?;
        let words = bytes
            .checked_add(7)
            .context("workflow state alignment padding overflows; reduce the state footprint")?
            / 8;
        let mut storage = scope.allocate::<u64>(words, ProcessorAllocationRole::History)
            .context("admit aligned workflow state payload before copying; release retained session state or increase Host headroom")?;
        // SAFETY: u64 permits every bit pattern; the initialized, uniquely
        // owned word allocation covers bytes plus explicit alignment padding.
        let target = unsafe {
            std::slice::from_raw_parts_mut(storage.as_mut_slice().as_mut_ptr().cast::<u8>(), bytes)
        };
        reader.read_exact(target).with_context(|| format!(
            "read complete workflow state payload for {dtype:?} {shape:?} ({bytes} bytes); restore an untruncated state file"
        ))?;
        anyhow::ensure!(
            dtype != DataType::Bool || target.iter().all(|&byte| byte <= 1),
            "workflow Bool state contains invalid element bits; supply canonical zero/one values before capturing it"
        );
        Ok(Self {
            words: storage,
            bytes,
            shape: shape.to_vec(),
            dtype,
        })
    }
    pub(super) fn into_value(mut self) -> anyhow::Result<Value> {
        let pointer = self.words.as_mut_slice().as_mut_ptr().cast();
        let shape = self.shape.clone();
        let dtype = self.dtype;
        let bytes = self.bytes;
        let memory = MemoryInfo::cpu()?;
        // SAFETY: the carrier is aligned for all supported scalar dtypes and
        // remains allocated by the complete owning capsule retained in Value.
        // Payload length/shape and canonical Bool bits were validated above.
        unsafe {
            Value::from_external_memory_with_owner(
                pointer,
                bytes,
                &shape,
                dtype,
                &memory,
                Box::new(self),
            )
        }
        .context("publish admitted workflow state tensor without detaching its capacity owner")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn streaming_state_admits_before_read_and_refunds_failed_payloads() {
        let mut reader = std::io::Cursor::new(vec![7_u8; 17]);
        let denied = ProcessorAllocationScope::standalone(16);
        assert!(
            SessionStateTensor::read_from(&mut reader, &[17], DataType::Uint8, &denied).is_err()
        );
        assert_eq!(reader.position(), 0, "admission must precede payload reads");
        assert!(
            SessionStateTensor::read_from(&mut reader, &[-1], DataType::Uint8, &denied).is_err()
        );
        assert_eq!(reader.position(), 0, "shape validation must precede reads");
        let scope = ProcessorAllocationScope::standalone(24);
        let mut short = std::io::Cursor::new(vec![1_u8; 16]);
        let error = SessionStateTensor::read_from(&mut short, &[17], DataType::Uint8, &scope)
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("untruncated state file"));
        let value = SessionStateTensor::read_from(&mut reader, &[17], DataType::Uint8, &scope)
            .unwrap()
            .into_value()
            .unwrap();
        assert_eq!(value.as_raw_bytes().unwrap(), &[7_u8; 17]);
        drop(value);
        let mut bad_bool = std::io::Cursor::new([0_u8, 2]);
        assert!(
            SessionStateTensor::read_from(&mut bad_bool, &[2], DataType::Bool, &scope).is_err()
        );
        let value =
            SessionStateTensor::read_from(&mut &b"\x00\x01"[..], &[2], DataType::Bool, &scope)
                .unwrap()
                .into_value()
                .unwrap();
        assert_eq!(value.as_raw_bytes().unwrap(), &[0, 1]);
    }

    #[test]
    fn aligned_state_preserves_raw_dtype_bits_shapes_and_empty_geometry() {
        for dtype in [
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float8E4M3,
            DataType::Float8E5M2,
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::Uint8,
            DataType::Uint16,
            DataType::Uint32,
            DataType::Uint64,
            DataType::Bool,
        ] {
            for shape in [vec![2, 3], vec![2, 0, 3], vec![]] {
                let n = shape.iter().product::<i64>() as usize * dtype.size_of();
                let bytes: Vec<u8> = (0..n)
                    .map(|i| {
                        if dtype == DataType::Bool {
                            (i % 2) as u8
                        } else {
                            (i * 37) as u8
                        }
                    })
                    .collect();
                let input = Value::from_raw_bytes(bytes.clone(), &shape, dtype).unwrap();
                let scope = ProcessorAllocationScope::standalone(1024);
                let output = SessionStateTensor::capture(&input, &scope)
                    .unwrap()
                    .into_value()
                    .unwrap();
                drop(input);
                assert_eq!(output.dtype(), dtype);
                assert_eq!(output.shape(), shape);
                assert_eq!(output.as_raw_bytes().unwrap(), bytes);
                if n != 0 {
                    assert_eq!(output.data_ptr_addr().unwrap() % dtype.align_of(), 0);
                }
            }
        }
    }
    #[test]
    fn denied_capture_preserves_source_and_value_retains_then_refunds_capacity() {
        let scope = ProcessorAllocationScope::standalone(16);
        let too_large = Value::from_raw_bytes(vec![7; 17], &[17], DataType::Uint8).unwrap();
        let error = match SessionStateTensor::capture(&too_large, &scope) {
            Err(error) => error,
            Ok(_) => panic!("17 bytes need 24 admitted aligned bytes"),
        };
        assert!(format!("{error:#}").contains("admit aligned workflow state payload"));
        assert_eq!(too_large.as_raw_bytes().unwrap(), [7; 17]);
        let input = Value::from_vec_i64(vec![13, -9], &[2]).unwrap();
        let value = SessionStateTensor::capture(&input, &scope)
            .unwrap()
            .into_value()
            .unwrap();
        assert!(
            SessionStateTensor::capture(&input, &scope).is_err(),
            "published Value must retain the real 16-byte grant"
        );
        assert_eq!(value.to_vec_i64().unwrap(), [13, -9]);
        drop(value);
        assert!(
            SessionStateTensor::capture(&input, &scope).is_ok(),
            "final Value drop refunds its payload owner"
        );
    }
}
