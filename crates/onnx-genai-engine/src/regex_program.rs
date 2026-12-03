//! Request policy for borrowed model programs. Imported bytes are actual
//! retained requested layouts, not newly allocated runtime backing or RSS.
use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, processor_memory::PendingProcessorArray,
};
use anyhow::{Context, ensure};
use fancy_regex::budget::ExecutionBudget;
use tokenizers::decoders::DecoderWrapper;

#[derive(Debug, thiserror::Error)]
#[error(
    "allocate caller-owned immutable Regex import index: {0}; release Host/process headroom and retry without changing the grammar"
)]
pub(crate) struct ImportAllocationError(#[source] anyhow::Error);

#[derive(Debug, thiserror::Error)]
#[error(
    "adopting actual borrowed Regex allocations needs at least {requested} requested bytes with a {limit}-byte immutable-program policy; increase GenerateOptions::max_decoder_program_bytes or reduce decoder programs without changing the final output limit"
)]
pub(crate) struct ProgramPolicyExceeded {
    pub(crate) requested: u64,
    pub(crate) limit: u64,
}

// Existing decoder-only preparation retains its caller-scope traffic policy.
// A prepared shared response request additionally registers the same actual
// arrays in its one live workspace and shared traffic counter. No second grant
// is issued for the registration and no mutable complete owner can escape.
enum ImportColumn {
    Scoped(PendingProcessorArray<usize>),
    Shared(fancy_regex::budget::TrackedExternalArray<PendingProcessorArray<usize>>),
}
impl ImportColumn {
    fn allocate(
        length: usize,
        scope: &ProcessorAllocationScope,
        shared: Option<&std::sync::Arc<ExecutionBudget>>,
    ) -> anyhow::Result<Self> {
        match shared {
            Some(budget) => {
                let bytes = length
                    .checked_mul(std::mem::size_of::<usize>())
                    .context("response import column layout overflows")?;
                budget.admit_allocation(u64::try_from(bytes)?)?;
                budget
                    .track_external_array(length, || {
                        scope
                            .allocate::<usize>(length, ProcessorAllocationRole::Scratch)
                            .map(PendingProcessorArray::new)
                            .map_err(|error| {
                                fancy_regex::Error::Budget(
                                    fancy_regex::budget::BudgetError::AdmissionRejected(
                                        std::sync::Arc::from(error.into_boxed_dyn_error()),
                                    ),
                                )
                            })
                    })
                    .map(Self::Shared)
                    .map_err(anyhow::Error::new)
                    .map_err(|error| ImportAllocationError(error).into())
            }
            None => scope
                .allocate::<usize>(length, ProcessorAllocationRole::Scratch)
                .map(PendingProcessorArray::new)
                .map(Self::Scoped)
                .map_err(|error| ImportAllocationError(error).into()),
        }
    }
    fn len(&self) -> usize {
        self.as_slice().len()
    }
    fn as_slice(&self) -> &[usize] {
        match self {
            Self::Scoped(array) => array.as_slice(),
            Self::Shared(array) => array.as_slice(),
        }
    }
    fn as_mut_slice(&mut self) -> &mut [usize] {
        match self {
            Self::Scoped(array) => array.as_mut_slice(),
            Self::Shared(array) => array.as_mut_slice(),
        }
    }
}

pub(crate) struct ProgramImports {
    identities: ImportColumn,
    bytes: ImportColumn,
    used: usize,
    pub(crate) requested_bytes: u64,
}
pub(crate) fn visit(
    decoder: &DecoderWrapper,
    callback: &mut impl FnMut(&tokenizers::normalizers::replace::Replace) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    match decoder {
        DecoderWrapper::Sequence(sequence) => {
            for decoder in sequence.get_decoders() {
                visit(decoder, callback)?;
            }
        }
        DecoderWrapper::Replace(replace) => callback(replace)?,
        _ => {}
    }
    Ok(())
}
impl ProgramImports {
    pub(crate) fn prepare(
        decoder: &DecoderWrapper,
        policy_limit: usize,
        scope: &ProcessorAllocationScope,
        work: &ExecutionBudget,
    ) -> anyhow::Result<Self> {
        Self::prepare_inner(
            |callback| {
                visit(decoder, &mut |replace| {
                    callback(replace.compiled_regex().as_ref())
                })
            },
            policy_limit,
            scope,
            work,
            None,
        )
    }
    pub(crate) fn prepare_programs(
        visit_programs: impl FnMut(
            &mut dyn FnMut(&fancy_regex::Regex) -> anyhow::Result<()>,
        ) -> anyhow::Result<()>,
        policy_limit: usize,
        scope: &ProcessorAllocationScope,
        budget: &std::sync::Arc<ExecutionBudget>,
    ) -> anyhow::Result<Self> {
        Self::prepare_inner(visit_programs, policy_limit, scope, budget, Some(budget))
    }
    fn prepare_inner(
        mut visit_programs: impl FnMut(
            &mut dyn FnMut(&fancy_regex::Regex) -> anyhow::Result<()>,
        ) -> anyhow::Result<()>,
        policy_limit: usize,
        scope: &ProcessorAllocationScope,
        work: &ExecutionBudget,
        shared: Option<&std::sync::Arc<ExecutionBudget>>,
    ) -> anyhow::Result<Self> {
        let limit = u64::try_from(policy_limit)?;
        let mut capacity = 0usize;
        visit_programs(&mut |program| {
            work.charge_work(1)?;
            let profile = program
                .immutable_profile()
                .context("read the exact tokenizer Replace program prepared at model load")?;
            if profile.requested_bytes() > limit {
                return Err(ProgramPolicyExceeded {
                    requested: profile.requested_bytes(),
                    limit,
                }
                .into());
            }
            capacity = capacity.checked_add(profile.allocation_count()).context(
                "immutable Regex import count overflows; reduce declared decoder metadata",
            )?;
            Ok(())
        })?;
        let initialized = capacity
            .checked_mul(std::mem::size_of::<usize>())
            .and_then(|bytes| bytes.checked_mul(2))
            .context(
                "immutable Regex import index size overflows; reduce declared decoder metadata",
            )?;
        work.charge_work(u64::try_from(initialized)?)?;
        // This index is private scratch through the complete prepared plan.
        // A later import/prefix refusal never publishes either new column.
        let identities = ImportColumn::allocate(capacity, scope, shared)?;
        let bytes = ImportColumn::allocate(capacity, scope, shared)?;
        let mut imported = Self {
            identities,
            bytes,
            used: 0,
            requested_bytes: 0,
        };
        visit_programs(&mut |program| {
            for (identity, bytes) in program.immutable_profile()?.allocations() {
                imported.admit(identity, bytes, limit, work)?;
            }
            Ok(())
        })?;
        Ok(imported)
    }
    fn admit(
        &mut self,
        identity: usize,
        bytes: usize,
        limit: u64,
        work: &ExecutionBudget,
    ) -> anyhow::Result<()> {
        work.charge_work(u64::from(usize::BITS - self.used.leading_zeros()) + 1)?;
        match self.identities.as_slice()[..self.used].binary_search(&identity) {
            Ok(index) => ensure!(
                self.bytes.as_slice()[index] == bytes,
                "shared immutable Regex allocation has inconsistent actual requested extents; retain the model and report the program/profile invariant failure"
            ),
            Err(index) => {
                let next=self.requested_bytes.checked_add(u64::try_from(bytes)?).context("imported immutable Regex total size overflows; reduce declared decoder metadata")?;
                if next > limit {
                    return Err(ProgramPolicyExceeded {
                        requested: next,
                        limit,
                    }
                    .into());
                }
                ensure!(
                    self.used < self.identities.len(),
                    "immutable Regex import exceeds its pre-counted metadata capacity; report mutation of the supposedly immutable model decoder"
                );
                work.charge_work(u64::try_from(
                    (self.used - index)
                        .checked_mul(std::mem::size_of::<usize>())
                        .and_then(|bytes| bytes.checked_mul(2))
                        .context("immutable Regex import move size overflows")?,
                )?)?;
                self.identities
                    .as_mut_slice()
                    .copy_within(index..self.used, index + 1);
                self.bytes
                    .as_mut_slice()
                    .copy_within(index..self.used, index + 1);
                self.identities.as_mut_slice()[index] = identity;
                self.bytes.as_mut_slice()[index] = bytes;
                self.used += 1;
                self.requested_bytes = next;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, atomic::AtomicBool};
    fn loaded() -> tokenizers::Tokenizer {
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&serde_json::json!({
            "version":"1.0","added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,
            "decoder":{"type":"Replace","pattern":{"Regex":"a+"},"content":"X"},
            "model":{"type":"WordLevel","vocab":{"a":0},"unk_token":"a"}
        })).unwrap()).unwrap()
    }
    fn work(cancelled: bool) -> Arc<ExecutionBudget> {
        ExecutionBudget::accounting(1_000_000, 1_000_000, Arc::new(AtomicBool::new(cancelled)))
    }
    #[test]
    fn actual_shared_programs_count_once_and_import_columns_keep_their_real_scope_until_drop() {
        let model = loaded();
        let DecoderWrapper::Replace(replace) = model.get_decoder().unwrap() else {
            panic!("authored Replace missing")
        };
        let original = replace.compiled_regex().clone();
        let profile = original.immutable_profile().unwrap();
        let expected = profile.requested_bytes();
        let capacity = profile.allocation_count() * 2;
        let payload = capacity * std::mem::size_of::<usize>() * 2;
        let decoder =
            DecoderWrapper::Sequence(tokenizers::decoders::sequence::Sequence::new(vec![
                DecoderWrapper::Replace(replace.clone()),
                DecoderWrapper::Replace(replace.clone()),
            ]));
        let scope = ProcessorAllocationScope::standalone(payload as u64);
        let imported =
            ProgramImports::prepare(&decoder, expected as usize, &scope, &work(false)).unwrap();
        assert_eq!(
            imported.requested_bytes, expected,
            "same actual Arc/graph/profile allocations are never charged twice"
        );
        assert!(
            scope
                .reserve_external(1, ProcessorAllocationRole::Scratch)
                .is_err(),
            "both index columns must have real payload owners"
        );
        let column = payload / 2;
        let other = ProcessorAllocationScope::standalone(column as u64);
        let failed = ProgramImports::prepare(&decoder, expected as usize, &other, &work(false))
            .err()
            .expect("the second real column must exceed this independent Scope");
        assert!(crate::decoded_text_resource_limit(&failed));
        drop(
            other
                .reserve_external(column as u64, ProcessorAllocationRole::Scratch)
                .unwrap(),
        );
        assert!(
            scope
                .reserve_external(1, ProcessorAllocationRole::Scratch)
                .is_err(),
            "other-authority refusal must not release the first import's actual payload"
        );
        drop(imported);
        drop(
            scope
                .reserve_external(payload as u64, ProcessorAllocationRole::Scratch)
                .unwrap(),
        );
        assert!(Arc::ptr_eq(&original, replace.compiled_regex()));
    }
    #[test]
    fn actual_program_policy_and_cancellation_refuse_without_language_rejection_then_retry() {
        let model = loaded();
        let decoder = model.get_decoder().unwrap();
        let DecoderWrapper::Replace(replace) = decoder else {
            panic!("authored Replace missing")
        };
        let requested = replace
            .compiled_regex()
            .immutable_profile()
            .unwrap()
            .requested_bytes();
        assert!(requested > 0);
        let scope = ProcessorAllocationScope::standalone(1024 * 1024);
        let denied =
            ProgramImports::prepare(decoder, (requested - 1) as usize, &scope, &work(false))
                .err()
                .expect("zero runtime compilation cannot make the borrowed program free");
        assert!(denied.is::<ProgramPolicyExceeded>());
        assert!(crate::decoded_text_resource_limit(&denied));
        let cancelled = ProgramImports::prepare(decoder, requested as usize, &scope, &work(true))
            .err()
            .expect("cancel must be checked before allocating import columns");
        assert!(
            crate::decoded_text_control::classify(cancelled).is::<crate::GenerationCancelled>()
        );
        let retried =
            ProgramImports::prepare(decoder, requested as usize, &scope, &work(false)).unwrap();
        assert_eq!(retried.requested_bytes, requested);
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn managed_private_import_columns_refund_policy_late_error_unwind_and_retry_without_retiring_old_owner()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
        };
        use std::sync::atomic::{AtomicBool, Ordering};
        let first = loaded();
        let mut encoded = serde_json::to_value(&first)?;
        encoded["decoder"]["pattern"]["Regex"] = serde_json::json!("b+");
        let second = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&encoded)?)
            .map_err(anyhow::Error::from_boxed)?;
        let decoder =
            DecoderWrapper::Sequence(tokenizers::decoders::sequence::Sequence::new(vec![
                first.get_decoder().unwrap().clone(),
                second.get_decoder().unwrap().clone(),
            ]));
        let mut allocations = std::collections::BTreeMap::new();
        let mut largest = 0u64;
        visit(&decoder, &mut |replace| {
            let profile = replace.compiled_regex().immutable_profile()?;
            largest = largest.max(profile.requested_bytes());
            for (identity, bytes) in profile.allocations() {
                allocations.insert(identity, bytes);
            }
            Ok(())
        })?;
        let total = allocations.values().copied().sum::<usize>();
        assert!(total as u64 > largest);
        let manager = ProcessMemoryManager::new()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1 << 20,
            0,
        )));
        let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone())?;
        let scope = ProcessorAllocationScope::host(
            books.clone(),
            &manager,
            crate::processor_memory::tests::allocator_in_memory(memory.clone()),
        )?;
        let mut old = scope.allocate::<u32>(2, ProcessorAllocationRole::History)?;
        old.as_mut_slice().copy_from_slice(&[11, 13]);
        let pointer = old.as_slice().as_ptr();
        let identity = manager.snapshot()?.allocations[0].identity;
        let verify = || -> anyhow::Result<()> {
            assert_eq!(old.as_slice(), &[11, 13]);
            assert_eq!(old.as_slice().as_ptr(), pointer);
            assert_eq!(books.used(Tier::Host), 8);
            assert_eq!(manager.process_used(Tier::Host), 8);
            assert_eq!(
                memory.retained_bytes(),
                0,
                "failed private imports may not become funded idle"
            );
            let snapshot = manager.snapshot()?;
            assert_eq!(snapshot.allocations.len(), 1);
            assert_eq!(snapshot.allocations[0].identity, identity);
            Ok(())
        };
        let saw_columns = Arc::new(AtomicBool::new(false));
        let observed_work = ExecutionBudget::accounting_with_probe(1_000_000, 1_000_000, {
            let manager = manager.clone();
            let saw_columns = saw_columns.clone();
            Arc::new(move || {
                if manager.snapshot().unwrap().allocations.len() >= 3 {
                    saw_columns.store(true, Ordering::SeqCst);
                }
                false
            })
        });
        let rejected = ProgramImports::prepare(&decoder, total - 1, &scope, &observed_work)
            .err()
            .unwrap();
        assert!(rejected.is::<ProgramPolicyExceeded>());
        assert!(crate::decoded_text_resource_limit(&rejected));
        assert!(
            saw_columns.load(Ordering::SeqCst),
            "observe both actual Native columns before late union-policy refusal"
        );
        verify()?;
        let late = (|| -> anyhow::Result<()> {
            let _private = ProgramImports::prepare(&decoder, total, &scope, &work(false))?;
            anyhow::bail!("later response prefix refused")
        })()
        .unwrap_err();
        assert!(late.to_string().contains("later response prefix"));
        verify()?;
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _private = ProgramImports::prepare(&decoder, total, &scope, &work(false)).unwrap();
            panic!("unpublished response plan unwound")
        }));
        assert!(unwind.is_err());
        verify()?;
        let retry = ProgramImports::prepare(&decoder, total, &scope, &work(false))?;
        assert_eq!(retry.requested_bytes, total as u64);
        assert!(books.used(Tier::Host) > 8);
        assert!(manager.process_used(Tier::Host) > 8);
        drop(retry);
        verify()?;
        // This distinct already-published buffer keeps its normal idle policy.
        // All failure baselines above were checked before this control retires.
        drop(old);
        assert!(memory.retained_bytes() >= 8);
        memory.trim_idle(u64::MAX)?;
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        Ok(())
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn shared_response_imports_register_original_native_columns_once_and_refund_refusal_and_retry()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
        };
        let tokenizer = loaded();
        let decoder = tokenizer.get_decoder().unwrap();
        let manager = ProcessMemoryManager::new()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1 << 20,
            0,
        )));
        let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone())?;
        let scope = ProcessorAllocationScope::host(
            books.clone(),
            &manager,
            crate::processor_memory::tests::allocator_in_memory(memory.clone()),
        )?;
        let mut old = scope.allocate::<u32>(2, ProcessorAllocationRole::History)?;
        old.as_mut_slice().copy_from_slice(&[11, 13]);
        let pointer = old.as_slice().as_ptr();
        let identity = manager.snapshot()?.allocations[0].identity;
        let baseline = || -> anyhow::Result<()> {
            assert_eq!(old.as_slice(), &[11, 13]);
            assert_eq!(old.as_slice().as_ptr(), pointer);
            assert_eq!(books.used(Tier::Host), 8);
            assert_eq!(manager.process_used(Tier::Host), 8);
            assert_eq!(memory.retained_bytes(), 0);
            let snapshot = manager.snapshot()?;
            assert_eq!(snapshot.allocations.len(), 1);
            assert_eq!(snapshot.allocations[0].identity, identity);
            Ok(())
        };
        let authority = |workspace| {
            ExecutionBudget::owned_precompiled(
                1_000_000,
                32_000_000,
                Some(workspace),
                Arc::new(|| false),
                crate::regex_memory::authority(&scope),
            )
        };
        let prepare = |budget: &Arc<ExecutionBudget>| {
            ProgramImports::prepare_programs(
                |callback| {
                    visit(decoder, &mut |replace| {
                        callback(replace.compiled_regex().as_ref())
                    })
                },
                1 << 20,
                &scope,
                budget,
            )
        };
        let refused = authority(1);
        let error = prepare(&refused).err().unwrap();
        assert!(crate::decoded_text_resource_limit(&error));
        assert_eq!(refused.snapshot().reserved_live_bytes, 0);
        assert_eq!(refused.snapshot().pending_backing_bytes, 0);
        baseline()?;
        let shared = authority(1 << 20);
        let imported = prepare(&shared)?;
        let payload =
            (imported.identities.len() + imported.bytes.len()) * std::mem::size_of::<usize>();
        assert!(payload > 0);
        assert_eq!(shared.snapshot().reserved_live_bytes, payload as u64);
        assert_eq!(shared.snapshot().pending_backing_bytes, 0);
        assert_eq!(shared.snapshot().live_owners, 2);
        assert_eq!(books.used(Tier::Host), 8 + payload as u64);
        assert_eq!(manager.process_used(Tier::Host), 8 + payload as u64);
        assert_eq!(
            manager.snapshot()?.allocations.len(),
            3,
            "register two real Native columns without issuing duplicate regex provider grants"
        );
        drop(imported);
        assert_eq!(shared.snapshot().reserved_live_bytes, 0);
        baseline()?;
        let late = (|| -> anyhow::Result<()> {
            let _candidate = prepare(&shared)?;
            anyhow::bail!("later boundary prefix admission refused")
        })()
        .unwrap_err();
        assert!(late.to_string().contains("later boundary"));
        assert_eq!(shared.snapshot().reserved_live_bytes, 0);
        baseline()?;
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _candidate = prepare(&shared).unwrap();
            panic!("response request candidate unwound before publication");
        }));
        assert!(unwound.is_err());
        assert_eq!(shared.snapshot().reserved_live_bytes, 0);
        assert_eq!(shared.snapshot().pending_backing_bytes, 0);
        baseline()?;
        let retry = prepare(&shared)?;
        assert_eq!(shared.snapshot().reserved_live_bytes, payload as u64);
        drop(retry);
        baseline()?;
        drop(old);
        assert!(memory.retained_bytes() >= 8);
        memory.trim_idle(u64::MAX)?;
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        Ok(())
    }
}
