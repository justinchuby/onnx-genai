//! Admitted stored processor history; per-step contexts only borrow these owners.
use crate::processor_memory::PendingProcessorArray;
use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, ProcessorContext, TokenId,
};
use anyhow::Context as _;

macro_rules! buffer {
    ($name:ident,$element:ty) => {
        struct $name { data:Option<ProcessorArray<$element>>,length:usize,limit:usize }
        impl $name {
            fn new(limit:usize)->Self {Self{data:None,length:0,limit}}
            fn slice(&self)->&[$element] {self.data.as_ref().map_or(&[],|data|&data.as_slice()[..self.length])}
            fn prepare(&self,scope:&ProcessorAllocationScope,additional:usize)->anyhow::Result<Option<PendingProcessorArray<$element>>> {
                let needed=self.length.checked_add(additional).context("processor history length overflow; shorten generation")?;
                anyhow::ensure!(needed<=self.limit,"processor history needs {needed} elements, exceeding its {}-element retained limit; shorten generation or increase the explicit history limit",self.limit);
                let capacity=self.data.as_ref().map_or(0,ProcessorArray::len);
                if needed>capacity {
                    let next=needed.max(if capacity==0 {32.min(self.limit)} else {capacity.saturating_mul(2).min(self.limit)});
                    // Old and new owners coexist; publish capacity only after admission/copy.
                    let mut replacement=PendingProcessorArray::new(scope.allocate(next,ProcessorAllocationRole::History)?);
                    replacement.as_mut_slice()[..self.length].copy_from_slice(self.slice());
                    return Ok(Some(replacement));
                }
                Ok(None)
            }
            fn append(&mut self,scope:&ProcessorAllocationScope,values:&[$element])->anyhow::Result<()> {
                let replacement=self.prepare(scope,values.len())?;
                let needed=self.length+values.len();
                if let Some(mut replacement)=replacement {replacement.as_mut_slice()[self.length..needed].copy_from_slice(values);self.data=Some(replacement.publish());self.length=needed;return Ok(());}
                if !values.is_empty() {
                    self.data.as_mut().context("nonempty processor history lost its admitted backing; report this invariant failure")?.as_mut_slice()[self.length..needed].copy_from_slice(values);
                }
                self.length=needed;
                Ok(())
            }
        }
    }
}
buffer!(Tokens, TokenId);
buffer!(Text, u8);

pub(crate) struct PreparedHistoryTokens {
    revision: u64,
    identity: std::sync::Arc<()>,
    replacement: Option<PendingProcessorArray<TokenId>>,
    length: usize,
    capacity: usize,
    additional: usize,
}
pub(crate) struct ProcessorHistory {
    // None permanently exhausts the epoch: no wrapping or stale-proof ABA.
    revision: Option<u64>,
    identity: std::sync::Arc<()>,
    tokens: Tokens,
    text: Text,
    scope: ProcessorAllocationScope,
}
impl ProcessorHistory {
    pub(crate) fn new(
        scope: ProcessorAllocationScope,
        max_tokens: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            revision: Some(0),
            identity: std::sync::Arc::new(()),
            tokens: Tokens::new(max_tokens),
            text: Text::new(max_bytes),
            scope,
        }
    }
    /// Reset logical content while retaining the original funded capacity.
    /// A recognizer replay must not drop/recreate a committed numeric owner.
    pub(crate) fn clear(&mut self) {
        self.revision = self.revision.and_then(|revision| revision.checked_add(1));
        self.tokens.length = 0;
        self.text.length = 0;
    }
    fn next_revision(&self) -> anyhow::Result<u64> {
        self.revision.and_then(|revision| revision.checked_add(1)).context(
            "processor history revision exhausted; start fresh response history before further preparation or mutation instead of reusing stale proofs")
    }
    pub(crate) fn tokens(&self) -> &[TokenId] {
        self.tokens.slice()
    }
    pub(crate) fn text(&self) -> &str {
        // SAFETY: the private visible text prefix is written only by append_text,
        // which accepts valid &str and appends at an existing UTF-8 boundary.
        // Capacity padding is never exposed, and no mutable byte view escapes.
        unsafe { std::str::from_utf8_unchecked(self.text.slice()) }
    }
    /// Keep a possible replacement separately until every admission stage and
    /// the authored quantum succeeds. Dropping this proof leaves history and
    /// its original allocation untouched.
    pub(crate) fn prepare_tokens(
        &self,
        additional: usize,
    ) -> anyhow::Result<PreparedHistoryTokens> {
        self.next_revision()?;
        Ok(PreparedHistoryTokens {
            revision: self
                .revision
                .context("processor history epoch is exhausted; create fresh response history")?,
            identity: self.identity.clone(),
            replacement: self.tokens.prepare(&self.scope, additional)?,
            length: self.tokens.length,
            capacity: self.tokens.data.as_ref().map_or(0, ProcessorArray::len),
            additional,
        })
    }
    pub(crate) fn commit_tokens(
        &mut self,
        prepared: PreparedHistoryTokens,
        tokens: &[TokenId],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            std::sync::Arc::ptr_eq(&prepared.identity, &self.identity)
                && Some(prepared.revision) == self.revision
                && prepared.length == self.tokens.length
                && prepared.capacity == self.tokens.data.as_ref().map_or(0, ProcessorArray::len)
                && tokens.len() <= prepared.additional,
            "processor history preparation no longer matches its owner/logical revision/token prefix/capacity or admitted quantum; prepare a fresh token append before native execution"
        );
        let revision = self.next_revision()?;
        let needed = self.tokens.length + tokens.len();
        if let Some(mut replacement) = prepared.replacement {
            replacement.as_mut_slice()[self.tokens.length..needed].copy_from_slice(tokens);
            self.tokens.data = Some(replacement.publish());
        } else if !tokens.is_empty() {
            self.tokens
                .data
                .as_mut()
                .context(
                    "prepared processor history lost its backing; report this invariant failure",
                )?
                .as_mut_slice()[self.tokens.length..needed]
                .copy_from_slice(tokens);
        }
        self.tokens.length = needed;
        self.revision = Some(revision);
        Ok(())
    }
    pub(crate) fn append_tokens(&mut self, tokens: &[TokenId]) -> anyhow::Result<()> {
        let revision = self.next_revision()?;
        self.tokens.append(&self.scope, tokens)?;
        self.revision = Some(revision);
        Ok(())
    }
    pub(crate) fn append_text(&mut self, text: &str) -> anyhow::Result<()> {
        let revision = self.next_revision()?;
        self.text.append(&self.scope, text.as_bytes())?;
        self.revision = Some(revision);
        Ok(())
    }
    pub(crate) fn view<'a>(
        &'a self,
        prompt_tokens: &'a [TokenId],
        step: usize,
    ) -> ProcessorContext<'a> {
        ProcessorContext {
            prompt_tokens,
            generated_tokens: self.tokens(),
            generated_text: self.text(),
            step,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "native-backend")]
    #[test]
    fn managed_history_unpublished_replacements_restore_physical_baseline_and_retry_without_trimming()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
        };
        use std::sync::Arc;
        let manager = ProcessMemoryManager::new()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            4096,
            0,
        )));
        let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone())?;
        let cpu = Arc::new(
            onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
                onnx_runtime_ep_cpu::CpuMemoryResources::default()
                    .with_buffer_memory(memory.clone())?,
            )?,
        );
        let mut graph = onnx_runtime_ir::Graph::new();
        graph.opset_imports.insert(String::new(), 17);
        let input = graph.create_named_value(
            "input",
            onnx_runtime_ir::DataType::Uint8,
            onnx_runtime_ir::static_shape([0]),
        );
        graph.add_input(input);
        graph.add_output(input);
        let session = onnx_runtime_session::InferenceSession::from_graph_with_provider(
            graph,
            Arc::new(onnx_runtime_loader::WeightStore::new()),
            std::path::Path::new("."),
            cpu,
            None,
        )?;
        let scope = ProcessorAllocationScope::host(
            books.clone(),
            &manager,
            session.host_tensor_allocator()?,
        )?;
        drop(session);
        let mut history = ProcessorHistory::new(scope.clone(), 128, 0);
        history.append_tokens(&[7])?;
        let pointer = history.tokens().as_ptr();
        let original = manager.snapshot()?.allocations[0].identity;
        let baseline = books.used(Tier::Host);
        let process_baseline = manager.process_used(Tier::Host);
        assert_eq!(baseline, 128);
        assert_eq!(process_baseline, 128);
        assert_eq!(memory.retained_bytes(), 0);
        let verify = |history: &ProcessorHistory, expected: &[TokenId]| -> anyhow::Result<()> {
            assert_eq!(history.tokens(), expected);
            assert_eq!(history.tokens().as_ptr(), pointer);
            assert_eq!(books.used(Tier::Host), baseline);
            assert_eq!(manager.process_used(Tier::Host), process_baseline);
            assert_eq!(memory.retained_bytes(), 0);
            let snapshot = manager.snapshot()?;
            assert_eq!(snapshot.allocations.len(), 1);
            assert_eq!(snapshot.allocations[0].identity, original);
            Ok(())
        };
        let pending = history.prepare_tokens(32)?;
        assert_eq!(books.used(Tier::Host), 384);
        assert_eq!(manager.process_used(Tier::Host), 384);
        drop(pending);
        verify(&history, &[7])?;
        let later_error = (|| -> anyhow::Result<()> {
            let _candidate = history.prepare_tokens(32)?;
            anyhow::bail!("later callback denied after history admission")
        })()
        .unwrap_err();
        verify(&history, &[7])?;
        assert!(later_error.to_string().contains("later callback"));
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _candidate = history.prepare_tokens(32).unwrap();
            panic!("later callback unwind")
        }));
        assert!(unwind.is_err());
        verify(&history, &[7])?;
        let stale = history.prepare_tokens(32)?;
        history.append_tokens(&[8])?;
        let stale_error = history.commit_tokens(stale, &[9]).unwrap_err();
        verify(&history, &[7, 8])?;
        assert!(
            stale_error
                .to_string()
                .contains("preparation no longer matches")
        );
        let aba = history.prepare_tokens(31)?;
        history.clear();
        history.append_tokens(&[11, 12])?;
        let aba_error = history.commit_tokens(aba, &[9]).unwrap_err();
        verify(&history, &[11, 12])?;
        assert!(
            aba_error
                .to_string()
                .contains("preparation no longer matches")
        );
        let text_changed = history.prepare_tokens(31)?;
        history.append_text("")?;
        let text_error = history.commit_tokens(text_changed, &[9]).unwrap_err();
        verify(&history, &[11, 12])?;
        assert!(
            text_error
                .to_string()
                .contains("preparation no longer matches")
        );
        let mut foreign = ProcessorHistory::new(scope.clone(), 128, 0);
        let wrong_owner = history.prepare_tokens(32)?;
        let owner_error = foreign.commit_tokens(wrong_owner, &[9]).unwrap_err();
        verify(&history, &[11, 12])?;
        assert!(foreign.tokens().is_empty());
        assert!(
            owner_error
                .to_string()
                .contains("preparation no longer matches")
        );
        let oversized = history.prepare_tokens(31)?;
        let geometry_error = history.commit_tokens(oversized, &[9; 32]).unwrap_err();
        verify(&history, &[11, 12])?;
        assert!(
            geometry_error
                .to_string()
                .contains("preparation no longer matches")
        );
        let retry = history.prepare_tokens(31)?;
        history.commit_tokens(retry, &[9; 31])?;
        assert_eq!(&history.tokens()[..2], &[11, 12]);
        assert_eq!(&history.tokens()[2..], &[9; 31]);
        assert_ne!(history.tokens().as_ptr(), pointer);
        // This former owner was actually published: ordinary idle retention is
        // allowed after successful replacement, unlike every failed candidate.
        assert_eq!(memory.retained_bytes(), 128);
        assert_eq!(books.used(Tier::Host), 384);
        assert_eq!(manager.process_used(Tier::Host), 384);
        assert_eq!(manager.snapshot()?.allocations.len(), 2);
        drop(foreign);
        drop(history);
        drop(scope);
        assert_eq!(memory.retained_bytes(), 384);
        drop(memory);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot()?.allocations.is_empty());
        Ok(())
    }

    #[test]
    fn history_checked_revision_exhaustion_never_wraps_or_revalidates_old_preparation()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(1024);
        let mut history = ProcessorHistory::new(scope, 64, 64);
        history.append_tokens(&[7])?;
        let pointer = history.tokens().as_ptr();
        let unchanged = history.prepare_tokens(0)?;
        let revision = history.revision;
        assert!(history.append_tokens(&[8; 64]).is_err());
        assert!(history.append_text(&"x".repeat(65)).is_err());
        assert_eq!(
            history.revision, revision,
            "failed writes preserve the exact logical revision"
        );
        history.commit_tokens(unchanged, &[])?;
        history.revision = Some(u64::MAX - 1);
        let stale = history.prepare_tokens(32)?;
        history.clear();
        assert_eq!(history.revision, Some(u64::MAX));
        assert!(history.append_tokens(&[8]).is_err());
        assert!(history.append_text("x").is_err());
        assert!(history.prepare_tokens(1).is_err());
        assert!(history.commit_tokens(stale, &[9]).is_err());
        assert!(history.tokens().is_empty());
        assert_eq!(history.tokens().as_ptr(), pointer);
        history.clear();
        assert_eq!(history.revision, None);
        assert!(history.prepare_tokens(0).is_err());
        assert!(history.append_tokens(&[]).is_err());
        assert!(history.tokens().is_empty());
        Ok(())
    }

    #[test]
    fn history_growth_refusal_preserves_numeric_utf8_and_retries_with_real_owned_headroom()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(128);
        let mut history = ProcessorHistory::new(scope.clone(), 2, 64);
        history.append_tokens(&[7])?;
        history.append_text(&"é".repeat(16))?;
        let text = history.text().to_owned();
        let pointer = history.text().as_ptr();
        let pressure = scope.allocate::<u8>(32, ProcessorAllocationRole::Scratch)?;
        assert!(history.append_text("!").is_err());
        assert_eq!(history.text(), text);
        assert_eq!(history.text().as_ptr(), pointer);
        assert_eq!(history.tokens(), [7]);
        assert!(history.append_tokens(&[8, 9]).is_err());
        assert_eq!(history.tokens(), [7]);
        drop(pressure);
        history.append_text("!")?;
        history.append_tokens(&[8])?;
        let view = history.view(&[11, 12], 2);
        assert_eq!(view.generated_tokens, [7, 8]);
        assert_eq!(view.prompt_tokens, [11, 12]);
        assert_eq!(view.generated_text, format!("{text}!"));
        drop(history);
        let full = scope.allocate::<u8>(128, ProcessorAllocationRole::History)?;
        assert_eq!(
            full.len(),
            128,
            "all prior history allocations must have released their funding"
        );
        Ok(())
    }
}
