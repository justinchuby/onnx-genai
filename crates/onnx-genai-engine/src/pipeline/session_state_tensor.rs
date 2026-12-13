//! Admitted, aligned host payloads for durable workflow state copies.
use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, ProcessorExternalAdmission,
};
use anyhow::Context;
use onnx_genai_model_io::DataType;
use onnx_genai_model_io::Value;
use onnx_genai_ort::MemoryInfo;
use std::io::Read;

/// Owns initialized numeric bytes and their exact allocation authority. The
/// u64 carrier provides the alignment required by every workflow Value dtype.
pub(super) struct SessionStateTensor {
    words: ProcessorArray<u64>,
    #[cfg(feature = "native-backend")]
    publication: Option<crate::native_file_publication::NativeFileReadLease>,
    bytes: usize,
    shape: Vec<i64>,
    dtype: DataType,
    scope: ProcessorAllocationScope,
    // Owned shape and boxed capsule backing drop before this admission.
    _descriptors: Option<ProcessorExternalAdmission>,
}
#[cfg(feature = "native-backend")]
impl Drop for SessionStateTensor {
    fn drop(&mut self) {
        if self
            .publication
            .as_ref()
            .is_some_and(crate::native_file_publication::NativeFileReadLease::is_pending)
        {
            self.words.require_backing_release();
        }
    }
}
impl SessionStateTensor {
    fn descriptor_bytes(rank: usize) -> anyhow::Result<u64> {
        // Box-to-Arc conversion holds two capsule allocations at its peak.
        // This conservative owner envelope remains attached to the capsule;
        // Value's distinct shape vector has a separate late-dropping grant.
        let header = (2 * std::mem::size_of::<usize>())
            .checked_next_multiple_of(std::mem::align_of::<Self>())
            .context("workflow owner Arc header alignment overflows")?;
        let bytes = rank
            .checked_mul(std::mem::size_of::<i64>())
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<Self>().checked_mul(2)?))
            .and_then(|bytes| bytes.checked_add(header))
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<ProcessorExternalAdmission>()))
            .and_then(|bytes| bytes.checked_add(2 * std::mem::size_of::<usize>()))
            .context(
                "workflow state shape/capsule descriptor size overflows; reduce the declared rank",
            )?;
        Ok(u64::try_from(bytes)?)
    }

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
            .checked_mul(dtype.byte_size())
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
        Self::read_with_publication(
            reader,
            shape,
            dtype,
            scope,
            #[cfg(feature = "native-backend")]
            None,
        )
    }
    fn read_with_publication(
        reader: &mut impl Read,
        shape: &[i64],
        dtype: DataType,
        scope: &ProcessorAllocationScope,
        #[cfg(feature = "native-backend")] publication: Option<
            crate::native_file_publication::NativeFileReadLease,
        >,
    ) -> anyhow::Result<Self> {
        #[cfg(feature = "native-backend")]
        if let Some(lease) = &publication {
            lease.verify_scope(scope)?;
        }
        let bytes = Self::payload_bytes(shape, dtype)?;
        let mut descriptors = scope.reserve_external(
            Self::descriptor_bytes(shape.len())?, ProcessorAllocationRole::History,
        ).context("admit workflow state shape and boxed capsule descriptors before copying; release Host headroom")?;
        let mut owned_shape = Vec::new();
        owned_shape
            .try_reserve_exact(shape.len())
            .context("reserve pre-admitted workflow state shape dimensions")?;
        owned_shape.extend_from_slice(shape);
        let actual = Self::descriptor_bytes(owned_shape.capacity())?;
        anyhow::ensure!(
            actual <= descriptors.bytes(),
            "workflow state shape capacity {actual} exceeds admitted {} bytes; retry with exact-capacity descriptor storage",
            descriptors.bytes()
        );
        descriptors.shrink_to(actual);
        let words = bytes
            .checked_add(7)
            .context("workflow state alignment padding overflows; reduce the state footprint")?
            / 8;
        let storage = scope.allocate::<u64>(words, ProcessorAllocationRole::History)
            .context("admit aligned workflow state payload before copying; release retained session state or increase Host headroom")?;
        let mut owner = Self {
            words: storage,
            #[cfg(feature = "native-backend")]
            publication,
            bytes,
            shape: owned_shape,
            dtype,
            scope: scope.clone(),
            _descriptors: Some(descriptors),
        };
        // SAFETY: u64 permits every bit pattern; the initialized, uniquely
        // owned word allocation covers bytes plus explicit alignment padding.
        let target = unsafe {
            std::slice::from_raw_parts_mut(
                owner.words.as_mut_slice().as_mut_ptr().cast::<u8>(),
                bytes,
            )
        };
        reader.read_exact(target).with_context(|| format!(
            "read complete workflow state payload for {dtype:?} {shape:?} ({bytes} bytes); restore an untruncated state file"
        ))?;
        anyhow::ensure!(
            dtype != DataType::Bool || target.iter().all(|&byte| byte <= 1),
            "workflow Bool state contains invalid element bits; supply canonical zero/one values before capturing it"
        );
        Ok(owner)
    }
    pub(super) fn into_state_value(mut self) -> anyhow::Result<WorkflowStateValue> {
        let pointer = self.words.as_mut_slice().as_mut_ptr().cast();
        let shape_bytes = self
            .shape
            .len()
            .checked_mul(std::mem::size_of::<i64>())
            .context("workflow publication shape size overflows; reduce the declared rank")?;
        let descriptors = self
            .scope
            .reserve_external(
                u64::try_from(shape_bytes)?,
                ProcessorAllocationRole::History,
            )
            .context("admit durable workflow Value shape before constructing its owning view")?;
        let value_scope = self.scope.clone();
        let mut temporary = self
            .scope
            .reserve_external(
                u64::try_from(shape_bytes)?,
                ProcessorAllocationRole::Scratch,
            )
            .context(
                "admit temporary workflow publication shape before copying; release Host headroom",
            )?;
        let mut shape = Vec::new();
        shape
            .try_reserve_exact(self.shape.len())
            .context("reserve admitted workflow publication shape")?;
        shape.extend_from_slice(&self.shape);
        let actual = u64::try_from(
            shape
                .capacity()
                .checked_mul(std::mem::size_of::<i64>())
                .context("workflow publication shape capacity overflows")?,
        )?;
        anyhow::ensure!(
            actual <= temporary.bytes(),
            "workflow publication shape capacity exceeds its admitted bytes; retry exact-capacity storage"
        );
        temporary.shrink_to(actual);
        let dtype = self.dtype;
        let bytes = self.bytes;
        let memory = MemoryInfo::cpu()?;
        // SAFETY: the carrier is aligned for all supported scalar dtypes and
        // remains allocated by the complete owning capsule retained in Value.
        // Payload length/shape and canonical Bool bits were validated above.
        let capsule_credit = self._descriptors.take().context(
            "workflow numeric capsule lost its original descriptor credit before publication",
        )?;
        let value = unsafe {
            Value::from_external_memory_with_owner(
                pointer,
                bytes,
                &shape,
                dtype,
                &memory,
                Box::new(self),
            )
        }
        .context("publish admitted workflow state tensor without detaching its capacity owner")?
        .with_owner(std::sync::Arc::new(capsule_credit))
        .context(
            "retain workflow capsule descriptor credit until after actual backing deallocation",
        )?;
        WorkflowStateValue::fund(descriptors, value_scope, value)
    }
}

/// Durable session value whose distinct owned shape backing remains charged.
/// Payload memory is retained by Value's actual opaque allocation owner.
pub struct WorkflowStateValue {
    value: Value,
    encoder_source: Option<super::encoder_source::EncoderSource>,
    scope: ProcessorAllocationScope,
    _descriptors: ProcessorExternalAdmission,
}
impl std::fmt::Debug for WorkflowStateValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkflowStateValue")
            .field("shape", &self.value.shape())
            .field("dtype", &self.value.dtype())
            .finish_non_exhaustive()
    }
}
impl std::ops::Deref for WorkflowStateValue {
    type Target = Value;
    fn deref(&self) -> &Value {
        &self.value
    }
}
impl WorkflowStateValue {
    pub(super) fn encoder_source(&self) -> Option<super::encoder_source::EncoderSource> {
        self.encoder_source
    }

    pub(super) fn with_encoder_source(
        mut self,
        source: Option<super::encoder_source::EncoderSource>,
    ) -> Self {
        self.encoder_source = source;
        self
    }

    /// Decode directly into a numeric carrier whose owner is Send + Sync;
    /// never claim those traits for Value/ORT handles themselves.
    #[cfg(feature = "native-backend")]
    pub(crate) fn read_ort_host_with_publication(
        reader: &mut impl Read,
        shape: &[i64],
        dtype: DataType,
        scope: &ProcessorAllocationScope,
        publication: Option<crate::native_file_publication::NativeFileReadLease>,
    ) -> anyhow::Result<Value> {
        struct Owner {
            _tensor: SessionStateTensor,
        }
        let header = |alignment| {
            (2 * std::mem::size_of::<usize>())
                .checked_next_multiple_of(alignment)
                .context("state tensor owner header alignment overflows")
        };
        let extra = std::mem::size_of::<Owner>()
            .checked_sub(std::mem::size_of::<SessionStateTensor>())
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| {
                n.checked_add(
                    header(std::mem::align_of::<Owner>())
                        .ok()?
                        .checked_sub(header(std::mem::align_of::<SessionStateTensor>()).ok()?)?,
                )
            })
            .and_then(|n| n.checked_add(shape.len().checked_mul(std::mem::size_of::<i64>())?))
            .and_then(|n| n.checked_add(std::mem::size_of::<ProcessorExternalAdmission>()))
            .context("state tensor numeric owner/view envelope overflows")?;
        let envelope = scope
            .reserve_external(
                u64::try_from(extra)?,
                ProcessorAllocationRole::SemanticState,
            )
            .context("admit imported numeric tensor owner/view before reading its payload")?;
        let mut tensor =
            SessionStateTensor::read_with_publication(reader, shape, dtype, scope, publication)?;
        let pointer = tensor.words.as_mut_slice().as_mut_ptr().cast();
        let bytes = tensor.bytes;
        let memory = MemoryInfo::cpu()?;
        let capsule_credit = tensor
            ._descriptors
            .take()
            .context("imported numeric capsule lost its original descriptor credit")?;
        let owner = Owner { _tensor: tensor };
        // SAFETY: Owner retains the admitted aligned numeric carrier; shape
        // and canonical bits were validated before publication. No Value or
        // foreign runtime handle is placed behind a Send + Sync assertion.
        unsafe {
            Value::from_external_memory_with_owner(
                pointer,
                bytes,
                shape,
                dtype,
                &memory,
                Box::new(owner),
            )
        }
        .context("publish complete imported numeric tensor owner without detaching its grants")?
        .with_owner(std::sync::Arc::new((capsule_credit, envelope)))
        .context("retain imported numeric capsule and view credits until actual external backing is destroyed")
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn retained_bytes(&self) -> anyhow::Result<u64> {
        anyhow::ensure!(
            self.value.is_host_accessible(),
            "retained numeric tensor accounting requires its actual Host carrier"
        );
        let payload = SessionStateTensor::payload_bytes(self.value.shape(), self.value.dtype())?;
        let padded = payload
            .checked_add(7)
            .context("retained tensor aligned payload overflows")?
            / 8
            * 8;
        u64::try_from(padded)?
            .checked_add(SessionStateTensor::descriptor_bytes(
                self.value.shape().len(),
            )?)
            .and_then(|n| n.checked_add(self._descriptors.bytes()))
            .context("durable state tensor retained charge overflows")
    }
    // Parameters drop backwards: Value backing precedes its grant on error.
    fn fund(
        mut descriptors: ProcessorExternalAdmission,
        scope: ProcessorAllocationScope,
        value: Value,
    ) -> anyhow::Result<Self> {
        let actual = u64::try_from(value.owned_descriptor_allocation_bytes()?)?;
        anyhow::ensure!(
            actual <= descriptors.bytes(),
            "durable workflow Value shape capacity {actual} exceeds its admitted {} bytes; retry exact-capacity shape storage",
            descriptors.bytes()
        );
        descriptors.shrink_to(actual);
        Ok(Self {
            value,
            encoder_source: None,
            scope,
            _descriptors: descriptors,
        })
    }
    /// Decode an immutable Host tensor view directly into its original scoped
    /// numeric owner; callers never need Value's mutable copy/alias surface.
    #[cfg(feature = "native-backend")]
    pub(crate) fn read_host(
        reader: &mut impl Read,
        shape: &[i64],
        dtype: DataType,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        SessionStateTensor::read_from(reader, shape, dtype, scope)?.into_state_value()
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn read_host_with_publication(
        reader: &mut impl Read,
        shape: &[i64],
        dtype: DataType,
        scope: &ProcessorAllocationScope,
        publication: crate::native_file_publication::NativeFileReadLease,
    ) -> anyhow::Result<Self> {
        SessionStateTensor::read_with_publication(reader, shape, dtype, scope, Some(publication))?
            .into_state_value()
    }
    pub(crate) fn capture(value: &Value, scope: &ProcessorAllocationScope) -> anyhow::Result<Self> {
        if value.is_host_accessible() {
            return SessionStateTensor::capture(value, scope)?.into_state_value();
        }
        // Keep the existing owning device participant. This is not a new
        // device payload copy or an advertisement of CPU-portable support.
        let shape_bytes = value.owned_descriptor_allocation_bytes()?;
        let descriptors = scope.reserve_external(
            u64::try_from(shape_bytes)?,
            ProcessorAllocationRole::History,
        )?;
        let view = value.try_alias_clone().context("device workflow state has no owning provider; retain an explicit admitted device participant")??;
        Self::fund(descriptors, scope.clone(), view)
    }
    pub(super) fn same_host_backing(&self, other: &Value) -> bool {
        self.value.dtype() == other.dtype()
            && self.value.shape() == other.shape()
            && matches!(
                (self.value.as_raw_bytes(), other.as_raw_bytes()),
                (Ok(a), Ok(b)) if a.len() == b.len() && a.as_ptr() == b.as_ptr()
            )
    }

    pub(super) fn try_clone(&self, scope: &ProcessorAllocationScope) -> anyhow::Result<Self> {
        if !self.scope.same_scope(scope) && self.value.is_host_accessible() {
            return Ok(Self::capture(&self.value, scope)?.with_encoder_source(self.encoder_source));
        }
        let shape_bytes = self.value.owned_descriptor_allocation_bytes()?;
        let descriptors = scope
            .reserve_external(
                u64::try_from(shape_bytes)?,
                ProcessorAllocationRole::History,
            )
            .context("admit new durable workflow alias shape before copying")?;
        let view = self
            .value
            .try_alias_clone()
            .context("durable workflow state lost its actual backing owner; reload the worker")??;
        Ok(Self::fund(descriptors, scope.clone(), view)?.with_encoder_source(self.encoder_source))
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
        let scope = ProcessorAllocationScope::standalone(
            SessionStateTensor::descriptor_bytes(1).unwrap() + 24 + 16,
        );
        let mut short = std::io::Cursor::new(vec![1_u8; 16]);
        let error = SessionStateTensor::read_from(&mut short, &[17], DataType::Uint8, &scope)
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("untruncated state file"));
        let value = SessionStateTensor::read_from(&mut reader, &[17], DataType::Uint8, &scope)
            .unwrap()
            .into_state_value()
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
                .into_state_value()
                .unwrap();
        assert_eq!(value.as_raw_bytes().unwrap(), &[0, 1]);
    }

    #[test]
    fn aligned_state_preserves_raw_dtype_bits_shapes_and_empty_geometry() {
        for dtype in [
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float8E4M3FN,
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
                let n = shape.iter().product::<i64>() as usize * dtype.byte_size();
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
                let payload_capacity =
                    n.div_ceil(std::mem::size_of::<u64>()) * std::mem::size_of::<u64>();
                let shape_peak = shape.len() * 2 * std::mem::size_of::<i64>();
                let budget = SessionStateTensor::descriptor_bytes(shape.len()).unwrap()
                    + u64::try_from(payload_capacity + shape_peak).unwrap();
                let scope = ProcessorAllocationScope::standalone(budget);
                let output = SessionStateTensor::capture(&input, &scope)
                    .unwrap()
                    .into_state_value()
                    .unwrap();
                drop(input);
                assert_eq!(output.dtype(), dtype);
                assert_eq!(output.shape(), shape);
                assert_eq!(output.as_raw_bytes().unwrap(), bytes);
                if n != 0 {
                    assert_eq!(output.data_ptr_addr().unwrap() % dtype.byte_size(), 0);
                }
                drop(output);
                assert_eq!(
                    scope
                        .memory_governor()
                        .used(onnx_runtime_memory_api::Tier::Host),
                    0
                );
            }
        }
    }
    #[test]
    fn durable_numeric_alias_retains_original_capsule_credit_after_source_drop() {
        let scope = ProcessorAllocationScope::standalone(1 << 20);
        let input = Value::from_vec_i64(vec![13, -9], &[2]).unwrap();
        let original = SessionStateTensor::capture(&input, &scope)
            .unwrap()
            .into_state_value()
            .unwrap();
        let alias = original.try_clone(&scope).unwrap();
        let before = scope
            .memory_governor()
            .used(onnx_runtime_memory_api::Tier::Host);
        drop(original);
        assert_eq!(alias.to_vec_i64().unwrap(), [13, -9]);
        let retained = scope
            .memory_governor()
            .used(onnx_runtime_memory_api::Tier::Host);
        assert!(
            retained > 16,
            "the surviving alias must retain original payload and capsule descriptors"
        );
        assert!(retained <= before);
        drop(alias);
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            0
        );
    }

    #[test]
    fn denied_capture_preserves_source_and_value_retains_then_refunds_capacity() {
        let descriptors = SessionStateTensor::descriptor_bytes(1).unwrap();
        let denied = ProcessorAllocationScope::standalone(descriptors + 16);
        let too_large = Value::from_raw_bytes(vec![7; 17], &[17], DataType::Uint8).unwrap();
        let error = match SessionStateTensor::capture(&too_large, &denied) {
            Err(error) => error,
            Ok(_) => panic!("17 bytes need 24 admitted aligned bytes"),
        };
        assert!(format!("{error:#}").contains("admit aligned workflow state payload"));
        assert_eq!(too_large.as_raw_bytes().unwrap(), [7; 17]);
        let scope = ProcessorAllocationScope::standalone(descriptors + 16 + 16);
        let input = Value::from_vec_i64(vec![13, -9], &[2]).unwrap();
        let value = SessionStateTensor::capture(&input, &scope)
            .unwrap()
            .into_state_value()
            .unwrap();
        assert!(
            SessionStateTensor::capture(&input, &scope).is_err(),
            "published Value must retain its payload and descriptor grants"
        );
        assert_eq!(value.to_vec_i64().unwrap(), [13, -9]);
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            descriptors + 16 + 8
        );
        drop(value);
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            0
        );
        assert!(
            SessionStateTensor::capture(&input, &scope).is_ok(),
            "final Value drop refunds its payload owner"
        );
    }
}

#[cfg(test)]
mod descriptor_tests {
    use super::*;
    use onnx_runtime_memory_api::Tier;

    #[test]
    fn zero_payload_high_rank_shape_requires_and_retains_its_own_descriptor_owner() {
        let shape = vec![0; 257];
        let descriptors = SessionStateTensor::descriptor_bytes(shape.len()).unwrap();
        let denied = ProcessorAllocationScope::standalone(descriptors - 1);
        let mut reader = std::io::Cursor::new([]);
        assert!(
            SessionStateTensor::read_from(&mut reader, &shape, DataType::Uint8, &denied).is_err()
        );
        assert_eq!(reader.position(), 0);
        assert_eq!(denied.memory_governor().used(Tier::Host), 0);
        let scope = ProcessorAllocationScope::standalone(descriptors + (shape.len() * 16) as u64);
        let value = SessionStateTensor::read_from(&mut reader, &shape, DataType::Uint8, &scope)
            .unwrap()
            .into_state_value()
            .unwrap();
        assert!(value.as_raw_bytes().unwrap().is_empty());
        assert_eq!(value.shape(), shape);
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            descriptors + u64::try_from(shape.len() * std::mem::size_of::<i64>()).unwrap()
        );
        assert!(
            SessionStateTensor::read_from(&mut reader, &shape, DataType::Uint8, &scope).is_err()
        );
        drop(value);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    }
}
