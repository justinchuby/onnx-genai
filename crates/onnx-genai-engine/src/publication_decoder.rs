//! Actual request-owned publication capability. Prepared replays fork mutable
//! workspace while sharing the already-admitted immutable catalogue. Consumers
//! without a preparation first admit their own compilation before creating state.
use crate::byte_stream::ByteStreamContract;
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission};
use anyhow::Context as _;
use onnx_genai_ort::Tokenizer;
use std::{collections::BTreeSet, num::NonZeroUsize, sync::Arc};

struct PreparedCatalogue {
    contract: Arc<ByteStreamContract>,
    // The initial envelope includes the catalogue compilation peak and the
    // original request's mutable decoder/constraint workspace. Retain it whole:
    // a subview cannot refund physical funding still used by another view.
    tokenizer: Tokenizer,
    preserved: BTreeSet<u32>,
    _request_workspace: ProcessorExternalAdmission,
}
enum MutableWorkspace {
    RequestEnvelope,
    Replay {
        _admission: ProcessorExternalAdmission,
    },
}
pub(crate) struct PreparedPublicationDecoder {
    catalogue: Arc<PreparedCatalogue>,
    _workspace: MutableWorkspace,
    limit: NonZeroUsize,
    scope: ProcessorAllocationScope,
}
impl PreparedPublicationDecoder {
    pub(crate) fn prepare(
        tokenizer: &Tokenizer,
        options: &crate::GenerateOptions,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Option<Arc<Self>>> {
        let Some(workspace) = crate::byte_stream::reserve_workspace(tokenizer, options, scope)?
        else {
            return Ok(None);
        };
        let limit=NonZeroUsize::new(options.max_constraint_bytes).context("literal publication requires a nonzero explicit byte budget; repair max_constraint_bytes before preparing decoder output")?;
        let contract=crate::byte_stream::prepare_literal_output(tokenizer,&options.effective_preserved_tokens())?.context("admitted literal publication did not resolve its byte catalogue; report the tokenizer/decoder capability mismatch")?;
        Ok(Some(Arc::new(Self {
            catalogue: Arc::new(PreparedCatalogue {
                contract,
                tokenizer: tokenizer.clone(),
                preserved: options.effective_preserved_tokens(),
                _request_workspace: workspace,
            }),
            _workspace: MutableWorkspace::RequestEnvelope,
            limit,
            scope: scope.clone(),
        })))
    }
    pub(crate) fn contract(&self) -> &Arc<ByteStreamContract> {
        &self.catalogue.contract
    }
    pub(crate) fn limit(&self) -> usize {
        self.limit.get()
    }
    pub(crate) fn fork_for_replay(
        &self,
        limit: NonZeroUsize,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Arc<Self>> {
        // The replay owns another simultaneously-live mutable stream. Only its
        // buffers are new: catalogue/spec/lookup compilation remains shared.
        let buffers = u64::try_from(limit.get())?
            .checked_mul(8)
            .context("literal replay workspace size overflows; shorten the selected output")?;
        let descriptors = u64::try_from(self.contract().state_descriptor_bytes()?)?
            .checked_mul(4)
            .context("literal replay state descriptor budget overflows; reduce decoder stages")?;
        let bytes = buffers
            .checked_add(descriptors)
            .context("literal replay workspace size overflows; shorten output or decoder stages")?;
        let admission=scope.reserve_external(bytes,ProcessorAllocationRole::Scratch).context("admit another mutable literal replay stream before allocating its state; release retained output or increase Host/process headroom")?;
        Ok(Arc::new(Self {
            catalogue: self.catalogue.clone(),
            _workspace: MutableWorkspace::Replay {
                _admission: admission,
            },
            limit,
            scope: scope.clone(),
        }))
    }
    pub(crate) fn fork_snapshot(&self) -> anyhow::Result<Arc<Self>> {
        self.fork_for_replay(self.limit, &self.scope)
    }
    pub(crate) fn replay(
        tokenizer: &Tokenizer,
        preserved: &BTreeSet<u32>,
        limit: NonZeroUsize,
        scope: &ProcessorAllocationScope,
        prepared: Option<&Arc<Self>>,
    ) -> anyhow::Result<Option<Arc<Self>>> {
        if let Some(prepared) = prepared {
            anyhow::ensure!(
                std::ptr::eq(tokenizer.inner(), prepared.catalogue.tokenizer.inner())
                    && preserved == &prepared.catalogue.preserved,
                "literal replay preparation belongs to another tokenizer or preserved-token policy; prepare a matching request decoder before publication"
            );
            return prepared.fork_for_replay(limit, scope).map(Some);
        }
        Self::prepare(
            tokenizer,
            &crate::GenerateOptions {
                max_constraint_bytes: limit.get(),
                preserved_tokens: preserved.clone(),
                ..Default::default()
            },
            scope,
        )
    }
}

/// One allocation authority plus an optional already-owned immutable catalogue.
/// The optional value selects a canonical decoder capability, never a governor.
#[derive(Clone, Copy)]
pub(crate) struct PublicationContext<'a> {
    pub(crate) scope: &'a ProcessorAllocationScope,
    pub(crate) prepared: Option<&'a Arc<PreparedPublicationDecoder>>,
}
impl<'a> PublicationContext<'a> {
    pub(crate) fn scoped(scope: &'a ProcessorAllocationScope) -> Self {
        Self {
            scope,
            prepared: None,
        }
    }
    pub(crate) fn from_chain(chain: &'a crate::ProcessorChain) -> Self {
        Self {
            scope: chain.allocation_scope(),
            prepared: chain.publication_preparation(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor as _, ProcessMemoryLimits, ProcessMemoryManager,
    };
    fn tokenizer() -> anyhow::Result<Tokenizer> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(
                &serde_json::json!({"version":"1.0","added_tokens":[],"decoder":{"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":"a"},"content":"7"}]},"model":{"type":"BPE","vocab":{"a":0,"b":1,"<0xC3>":2,"<0xA9>":3},"merges":[],"byte_fallback":true}}),
            )?,
        )?;
        Tokenizer::from_file(path).map_err(Into::into)
    }
    #[test]
    fn prepared_replay_shares_catalogue_but_admits_an_independent_mutable_owner_before_fork()
    -> anyhow::Result<()> {
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 32 * 1024 * 1024,
            ..ProcessMemoryLimits::UNLIMITED
        })?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64 * 1024 * 1024,
            0,
        )));
        let scope = ProcessorAllocationScope::external_host(books.clone(), &manager)?;
        let tokenizer = tokenizer()?;
        let options = crate::GenerateOptions {
            max_constraint_bytes: 32,
            ..Default::default()
        };
        let prepared = PreparedPublicationDecoder::prepare(&tokenizer, &options, &scope)?
            .context("literal fixture needs owned preparation")?;
        let baseline = manager.process_used(Tier::Host);
        let pressure = scope.allocate::<u8>(
            usize::try_from(32 * 1024 * 1024 - baseline)?,
            ProcessorAllocationRole::Scratch,
        )?;
        let before = books.used(Tier::Host);
        assert!(
            prepared
                .fork_for_replay(NonZeroUsize::new(256).unwrap(), &scope)
                .is_err()
        );
        assert_eq!(books.used(Tier::Host), before);
        assert_eq!(manager.process_used(Tier::Host), 32 * 1024 * 1024);
        drop(pressure);
        let replay = prepared.fork_for_replay(NonZeroUsize::new(256).unwrap(), &scope)?;
        assert!(
            Arc::ptr_eq(prepared.contract(), replay.contract()),
            "replay must not duplicate the actual immutable catalogue"
        );
        assert!(
            manager.process_used(Tier::Host) > baseline,
            "simultaneously-live mutable state requires its own actual process capacity"
        );
        drop(prepared);
        drop(scope);
        let mut decoder =
            crate::tokenization::TokenTextDecoder::with_preserved_tokens(&Default::default());
        decoder.bind_preparation(replay);
        let mut text = decoder.step(&tokenizer, 0)?;
        text.push_str(&decoder.finish(&tokenizer)?);
        assert_eq!(text, "7");
        drop(decoder);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        Ok(())
    }
    #[test]
    fn prepared_replay_rejects_another_tokenizer_or_preservation_policy_before_charging()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(64 * 1024 * 1024);
        let tokenizer = tokenizer()?;
        let options = crate::GenerateOptions {
            max_constraint_bytes: 32,
            ..Default::default()
        };
        let prepared = PreparedPublicationDecoder::prepare(&tokenizer, &options, &scope)?.unwrap();
        let before = scope.memory_governor().used(Tier::Host);
        let other = self::tokenizer()?;
        assert!(
            PreparedPublicationDecoder::replay(
                &other,
                &Default::default(),
                NonZeroUsize::new(256).unwrap(),
                &scope,
                Some(&prepared)
            )
            .is_err()
        );
        assert!(
            PreparedPublicationDecoder::replay(
                &tokenizer,
                &[3].into_iter().collect(),
                NonZeroUsize::new(256).unwrap(),
                &scope,
                Some(&prepared)
            )
            .is_err()
        );
        assert_eq!(scope.memory_governor().used(Tier::Host), before);
        drop(prepared);
        assert_eq!(
            scope
                .allocate::<u8>(64 * 1024 * 1024, ProcessorAllocationRole::Scratch)?
                .len(),
            64 * 1024 * 1024
        );
        Ok(())
    }
    #[test]
    fn invalid_zero_literal_budget_is_configuration_error_before_process_quota_admission()
    -> anyhow::Result<()> {
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 1,
            ..ProcessMemoryLimits::UNLIMITED
        })?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1,
            0,
        )));
        let scope = ProcessorAllocationScope::external_host(books.clone(), &manager)?;
        let tokenizer = tokenizer()?;
        let options = crate::GenerateOptions {
            max_constraint_bytes: 0,
            ..Default::default()
        };
        let error = PreparedPublicationDecoder::prepare(&tokenizer, &options, &scope)
            .err()
            .context("zero literal decoder budget must be rejected deterministically")?;
        assert!(
            error.is::<crate::ProcessorConfigurationError>(),
            "{error:#}"
        );
        assert!(format!("{error:#}").contains("max_constraint_bytes must be positive"));
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        Ok(())
    }
}
