//! Actual request-owned publication capability. Prepared replays fork mutable
//! workspace while sharing the already-admitted immutable catalogue. Consumers
//! without a preparation first admit their own compilation before creating state.
use crate::byte_stream::ByteStreamContract;
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission};
use anyhow::Context as _;
use onnx_genai_ort::Tokenizer;
use std::{collections::BTreeSet, num::NonZeroUsize, sync::Arc};

/// Fixed already-selected input, not a guessed request or future-token clock.
/// Replays admit their own mutable storage under the explicit caller scope.
#[derive(Clone, Copy)]
pub(crate) struct ReplayTokens<'a>(&'a [crate::TokenId]);
impl<'a> ReplayTokens<'a> {
    pub(crate) fn selected(ids: &'a [crate::TokenId]) -> Self {
        Self(ids)
    }
    fn capacity(self) -> usize {
        self.0.len().max(1)
    }
}

struct PreparedCatalogue {
    contract: Option<Arc<ByteStreamContract>>,
    contextual: Option<Arc<crate::contextual_decoder::ContextualDecoderPlan>>,
    // The initial envelope includes the catalogue compilation peak and the
    // original request's mutable decoder/constraint workspace. Retain it whole:
    // a subview cannot refund physical funding still used by another view.
    tokenizer: Tokenizer,
    preserved: BTreeSet<u32>,
    _request_workspace: Option<ProcessorExternalAdmission>,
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
        execution: Option<Arc<crate::text_execution::PreparedTextExecution>>,
    ) -> anyhow::Result<Option<Arc<Self>>> {
        if let Some(matcher) = options
            .response_projection
            .as_ref()
            .and_then(|projection| projection.prepared())
        {
            matcher.validate_scope(scope)?;
        }
        if let Some(contextual) = crate::contextual_decoder::ContextualDecoderPlan::prepare(
            tokenizer, options, scope, execution,
        )? {
            // Structural fusion is proved by the canonical stage plan. Each
            // Regex stage shares that plan's immutable compiler authority;
            // non-fused chains retain their full string-list terminal codec.
            let (contract, workspace) = if contextual.streaming_shape() {
                let workspace = contextual.reserve_workspace(scope)?;
                let contract = ByteStreamContract::resolve_contextual(
                    tokenizer,
                    crate::tokenization::SpecialTokenHandling::Preserve,
                    &contextual,
                    scope,
                )?
                .context("proved contextual streaming shape did not resolve a byte contract")?;
                let contract = Arc::new(contract);
                contextual.install_streaming_contract(contract.clone())?;
                (Some(contract), Some(workspace))
            } else {
                (None, None)
            };
            return Ok(Some(Arc::new(Self {
                catalogue: Arc::new(PreparedCatalogue {
                    contract,
                    contextual: Some(contextual),
                    tokenizer: tokenizer.clone(),
                    preserved: options.effective_preserved_tokens(),
                    _request_workspace: workspace,
                }),
                _workspace: MutableWorkspace::RequestEnvelope,
                limit: NonZeroUsize::new(options.max_constraint_bytes)
                    .context("contextual publication byte budget must be positive")?,
                scope: scope.clone(),
            })));
        }
        let Some(workspace) = crate::byte_stream::reserve_workspace(tokenizer, options, scope)?
        else {
            return Ok(None);
        };
        let limit=NonZeroUsize::new(options.max_constraint_bytes).context("literal publication requires a nonzero explicit byte budget; repair max_constraint_bytes before preparing decoder output")?;
        let contract=crate::byte_stream::prepare_literal_output(tokenizer,&options.effective_preserved_tokens())?.context("admitted literal publication did not resolve its byte catalogue; report the tokenizer/decoder capability mismatch")?;
        Ok(Some(Arc::new(Self {
            catalogue: Arc::new(PreparedCatalogue {
                contract: Some(contract),
                contextual: None,
                tokenizer: tokenizer.clone(),
                preserved: options.effective_preserved_tokens(),
                _request_workspace: Some(workspace),
            }),
            _workspace: MutableWorkspace::RequestEnvelope,
            limit,
            scope: scope.clone(),
        })))
    }
    pub(crate) fn text_execution(
        &self,
    ) -> Option<&Arc<crate::text_execution::PreparedTextExecution>> {
        self.catalogue
            .contextual
            .as_ref()
            .and_then(|plan| plan.text_execution())
    }
    pub(crate) fn allocation_scope(&self) -> &ProcessorAllocationScope {
        &self.scope
    }
    pub(crate) fn stream_work(&self) -> crate::byte_stream::StreamWork {
        if let Some(plan) = self.contextual() {
            crate::byte_stream::StreamWork::with_matcher_budget(
                usize::try_from(plan.limits().work).unwrap_or(usize::MAX),
                plan.operation_budget(crate::decoded_text_control::probe(), &self.scope),
            )
        } else {
            crate::byte_stream::StreamWork::new(self.limit.get().saturating_mul(64).max(4096))
        }
    }
    pub(crate) fn contract(&self) -> Option<&Arc<ByteStreamContract>> {
        self.catalogue.contract.as_ref()
    }
    pub(crate) fn contextual(
        &self,
    ) -> Option<&Arc<crate::contextual_decoder::ContextualDecoderPlan>> {
        self.catalogue.contextual.as_ref()
    }
    pub(crate) fn contextual_state(
        &self,
    ) -> anyhow::Result<crate::contextual_decoder::ContextualTextState> {
        crate::contextual_decoder::ContextualTextState::new(
            self.contextual()
                .context("prepared decoder is not contextual")?
                .clone(),
            &self.scope,
        )
    }
    pub(crate) fn limit(&self) -> usize {
        self.limit.get()
    }
    pub(crate) fn fork_for_replay(
        &self,
        limit: NonZeroUsize,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Arc<Self>> {
        if self.contextual().is_some() && self.contract().is_none() {
            // Mutable contextual state admits its own exact authority when it
            // is actually constructed/forked. Merely sharing immutable code
            // must not retain an unused replacement-capacity reservation.
            return Ok(Arc::new(Self {
                catalogue: self.catalogue.clone(),
                _workspace: MutableWorkspace::RequestEnvelope,
                limit,
                scope: scope.clone(),
            }));
        }
        // The replay owns another simultaneously-live mutable stream. Only its
        // buffers are new: catalogue/spec/lookup compilation remains shared.
        if let Some(contextual) = self.contextual() {
            let admission = contextual.reserve_workspace(scope)?;
            return Ok(Arc::new(Self {
                catalogue: self.catalogue.clone(),
                _workspace: MutableWorkspace::Replay {
                    _admission: admission,
                },
                limit,
                scope: scope.clone(),
            }));
        }
        let buffers = u64::try_from(limit.get())?
            .checked_mul(8)
            .context("literal replay workspace size overflows; shorten the selected output")?;
        let descriptors = u64::try_from(
            self.contract()
                .map(|contract| contract.state_descriptor_bytes())
                .transpose()?
                .unwrap_or(0),
        )?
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
        selected: ReplayTokens<'_>,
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
            if let Some(contextual) = prepared.contextual() {
                anyhow::ensure!(
                    selected.0.len() <= contextual.limits().history_tokens,
                    "selected replay contains {} tokens but its request-owned preparation admits {}; propagate the actual request token budget before replaying",
                    selected.0.len(),
                    contextual.limits().history_tokens
                );
            }
            return prepared.fork_for_replay(limit, scope).map(Some);
        }
        Self::prepare(
            tokenizer,
            &crate::GenerateOptions {
                max_new_tokens: selected.capacity(),
                max_constraint_bytes: limit.get(),
                preserved_tokens: preserved.clone(),
                ..Default::default()
            },
            scope,
            None,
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
        let prepared = PreparedPublicationDecoder::prepare(&tokenizer, &options, &scope, None)?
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
            Arc::ptr_eq(prepared.contract().unwrap(), replay.contract().unwrap()),
            "replay must not duplicate the actual immutable catalogue"
        );
        assert!(
            manager.process_used(Tier::Host) > baseline,
            "simultaneously-live mutable state requires its own actual process capacity"
        );
        drop(prepared);
        drop(scope);
        let mut decoder = crate::tokenization::TokenTextDecoder::default();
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
        let prepared =
            PreparedPublicationDecoder::prepare(&tokenizer, &options, &scope, None)?.unwrap();
        let before = scope.memory_governor().used(Tier::Host);
        let other = self::tokenizer()?;
        assert!(
            PreparedPublicationDecoder::replay(
                &other,
                &Default::default(),
                ReplayTokens::selected(&[]),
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
                ReplayTokens::selected(&[]),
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
        let error = PreparedPublicationDecoder::prepare(&tokenizer, &options, &scope, None)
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

#[cfg(test)]
pub(crate) fn test_budget_regex_tokenizer() -> anyhow::Result<Tokenizer> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("tokenizer.json");
    std::fs::write(
        &path,
        serde_json::to_vec(
            &serde_json::json!({"version":"1.0","added_tokens":[],"decoder":{"type":"Sequence","decoders":[{"type":"Fuse"},{"type":"Replace","pattern":{"Regex":"a(?=b)"},"content":"7"}]},"model":{"type":"BPE","vocab":{"a":0,"b":1,"z":2},"merges":[],"byte_fallback":false}}),
        )?,
    )?;
    Ok(Tokenizer::from_file(path)?)
}
#[cfg(test)]
mod selected_clock_tests {
    use super::*;
    use onnx_runtime_memory_api::Tier;
    #[test]
    fn selected_replay_uses_actual_corpus_over_default_clock_and_rejects_underprepared_requests()
    -> anyhow::Result<()> {
        let tokenizer = test_budget_regex_tokenizer()?;
        let ids: Vec<_> = (0..512).map(|index| index % 2).collect();
        let original = upstream_tokenizers::Tokenizer::from_bytes(
            tokenizer
                .inner()
                .to_string(false)
                .map_err(anyhow::Error::from_boxed)?
                .as_bytes(),
        )
        .map_err(anyhow::Error::from_boxed)?;
        let expected = original
            .decode(&ids, true)
            .map_err(anyhow::Error::from_boxed)?;
        let scope = ProcessorAllocationScope::standalone(64 * 1024 * 1024);
        {
            let prepared = PreparedPublicationDecoder::replay(
                &tokenizer,
                &Default::default(),
                ReplayTokens::selected(&ids),
                NonZeroUsize::new(4096).unwrap(),
                &scope,
                None,
            )?
            .unwrap();
            assert_eq!(
                prepared.contextual().unwrap().limits().history_tokens,
                ids.len()
            );
            let mut decoder = crate::tokenization::TokenTextDecoder::default();
            decoder.bind_preparation(prepared);
            let mut text = String::new();
            for &id in &ids {
                text.push_str(&decoder.step(&tokenizer, id)?);
            }
            text.push_str(&decoder.finish(&tokenizer)?);
            assert_eq!(text, expected);
        }
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
        {
            let smaller = PreparedPublicationDecoder::prepare(
                &tokenizer,
                &crate::GenerateOptions {
                    max_constraint_bytes: 4096,
                    ..Default::default()
                },
                &scope,
                None,
            )?
            .unwrap();
            let before = scope.memory_governor().used(Tier::Host);
            let error = PreparedPublicationDecoder::replay(
                &tokenizer,
                &Default::default(),
                ReplayTokens::selected(&ids),
                NonZeroUsize::new(4096).unwrap(),
                &scope,
                Some(&smaller),
            )
            .err()
            .expect(
                "a128-token request preparation cannot be silently reused for512 selected tokens",
            );
            assert!(format!("{error:#}").contains("propagate the actual request token budget"));
            assert_eq!(scope.memory_governor().used(Tier::Host), before);
        }
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
        Ok(())
    }
}
