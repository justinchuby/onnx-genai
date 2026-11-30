//! Request policy for borrowed model programs. Imported bytes are actual
//! retained requested layouts, not newly allocated runtime backing or RSS.
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray};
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

pub(crate) struct ProgramImports {
    identities: ProcessorArray<usize>,
    bytes: ProcessorArray<usize>,
    used: usize,
    pub(crate) requested_bytes: u64,
}
fn visit(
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
        let limit = u64::try_from(policy_limit)?;
        let mut capacity = 0usize;
        visit(decoder, &mut |replace| {
            work.charge_work(1)?;
            let profile = replace
                .compiled_regex()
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
        let identities = scope
            .allocate::<usize>(capacity, ProcessorAllocationRole::Scratch)
            .map_err(ImportAllocationError)?;
        let bytes = scope
            .allocate::<usize>(capacity, ProcessorAllocationRole::Scratch)
            .map_err(ImportAllocationError)?;
        let mut imported = Self {
            identities,
            bytes,
            used: 0,
            requested_bytes: 0,
        };
        visit(decoder, &mut |replace| {
            for (identity, bytes) in replace.compiled_regex().immutable_profile()?.allocations() {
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
                self.bytes[index] == bytes,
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
}
