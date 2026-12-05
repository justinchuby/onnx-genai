//! One admitted realtime mask, with explicit bool-to-wire serialization and
//! exact physical wire ownership transferred to the workflow Value.
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray};
use anyhow::Context as _;
use onnx_genai_model_io::DataType;
use onnx_genai_model_io::Value;
use onnx_genai_ort::MemoryInfo;
use std::{ops::Deref, sync::Arc};

pub(super) struct RealtimeMask {
    allowed: Arc<ProcessorArray<bool>>,
    wire: Value,
}
impl RealtimeMask {
    pub(super) fn allocate(
        scope: &ProcessorAllocationScope,
        length: usize,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<(ProcessorArray<bool>, ProcessorArray<u8>)> {
        i64::try_from(length).context(
            "realtime mask vocabulary exceeds int64 geometry; load an addressable tokenizer",
        )?;
        let allowed = scope.allocate(length, role)?;
        let bytes = scope.allocate(length, role)?;
        Ok((allowed, bytes))
    }
    pub(super) fn finish(
        allowed: ProcessorArray<bool>,
        mut bytes: ProcessorArray<u8>,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            allowed.len() == bytes.len(),
            "realtime allowed mask has {} entries but prepared wire has {}; prepare identical vocabulary geometry",
            allowed.len(),
            bytes.len()
        );
        for (byte, &flag) in bytes.as_mut_slice().iter_mut().zip(allowed.as_slice()) {
            *byte = u8::from(flag);
        }
        let length = bytes.len();
        let shape = [i64::try_from(length).context("realtime mask exceeds int64 tensor shape")?];
        let pointer = bytes.as_mut_slice().as_mut_ptr().cast::<std::ffi::c_void>();
        let memory = MemoryInfo::cpu()?;
        // SAFETY: this exact u8 allocation contains one explicitly serialized
        // 0/1 Bool byte per entry. Box owns the ProcessorArray itself, not a
        // separate accounting token; it retains the buffer/provider/grants
        // until this Value and every no-copy alias are gone. No bool byte view
        // or uninitialized/padded representation is exposed.
        let wire = unsafe {
            Value::from_external_memory_with_owner(
                pointer,
                length,
                &shape,
                DataType::Bool,
                &memory,
                Box::new(bytes),
            )
        }?;
        Ok(Self {
            allowed: Arc::new(allowed),
            wire,
        })
    }
    pub(super) fn blank(scope: &ProcessorAllocationScope, length: usize) -> anyhow::Result<Self> {
        let (allowed, bytes) = Self::allocate(scope, length, ProcessorAllocationRole::History)?;
        Self::finish(allowed, bytes)
    }
    pub(super) fn try_clone(&self) -> anyhow::Result<Self> {
        Ok(Self {
            allowed: self.allowed.clone(),
            wire: self.wire_value()?,
        })
    }
    pub(super) fn wire_value(&self) -> anyhow::Result<Value> {
        Ok(self.wire.try_alias_clone().context("realtime mask lost its owned external wire allocation; rebuild the grammar mask before executing a quantum")??)
    }
}
impl Deref for RealtimeMask {
    type Target = [bool];
    fn deref(&self) -> &[bool] {
        self.allowed.as_slice()
    }
}
impl std::fmt::Debug for RealtimeMask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.allowed.as_slice().fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_memory_api::Tier;
    #[test]
    fn mask_value_transfers_exact_serialized_owner_and_alias_retains_funding_after_source_drop() {
        let scope = ProcessorAllocationScope::standalone(6);
        let (mut allowed, bytes) =
            RealtimeMask::allocate(&scope, 3, ProcessorAllocationRole::Scratch).unwrap();
        allowed.as_mut_slice().copy_from_slice(&[false, true, true]);
        let pointer = bytes.as_slice().as_ptr() as usize;
        let mask = RealtimeMask::finish(allowed, bytes).unwrap();
        assert_eq!(mask.wire.data_ptr_addr().unwrap(), pointer);
        assert_eq!(mask.wire.to_vec_bool().unwrap(), vec![false, true, true]);
        #[expect(
            clippy::arc_with_non_send_sync,
            reason = "Value is deliberately thread-affine; its no-copy offset alias API requires Arc ownership without making Value Send or Sync"
        )]
        let wire = Arc::new(mask.wire_value().unwrap());
        assert_eq!(wire.data_ptr_addr().unwrap(), pointer);
        let alias = Value::alias_with_offset(wire.clone(), 1, &[2]).unwrap();
        assert_eq!(alias.data_ptr_addr().unwrap(), pointer + 1);
        drop(mask);
        drop(wire);
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            3,
            "only the exact three wire bytes must remain funded through the alias"
        );
        assert_eq!(alias.to_vec_bool().unwrap(), vec![true, true]);
        drop(alias);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    }
    #[test]
    fn terminal_mask_reuses_exact_physical_owners_under_exhausted_payload_quota() {
        let scope = ProcessorAllocationScope::standalone(4);
        let terminal = RealtimeMask::blank(&scope, 2).unwrap();
        assert!(
            scope
                .allocate::<u8>(1, ProcessorAllocationRole::Scratch)
                .is_err()
        );
        let copy = terminal.try_clone().unwrap();
        assert_eq!(copy.as_ptr(), terminal.as_ptr());
        assert_eq!(
            copy.wire.data_ptr_addr().unwrap(),
            terminal.wire.data_ptr_addr().unwrap()
        );
        assert_eq!(copy.wire.to_vec_bool().unwrap(), vec![false, false]);
        assert_eq!(scope.memory_governor().used(Tier::Host), 4);
        drop(terminal);
        assert_eq!(scope.memory_governor().used(Tier::Host), 4);
        drop(copy);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    }
}
