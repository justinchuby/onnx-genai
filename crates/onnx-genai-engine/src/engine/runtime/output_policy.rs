use super::*;

/// Commit-only token publication owned by one native decoder turn.
///
/// Native decode mutates its KV/session participants before it knows whether
/// the whole turn will complete. Holding the externally visible payloads here
/// makes an execution error after any selected token indistinguishable from a
/// turn that produced no output at all. `flush` consumes the journal, so a
/// successful turn cannot publish the same token twice through this authority.
#[cfg(feature = "native-backend")]
pub(crate) struct CommitOnlyTokenStager {
    limit: usize,
    pub(super) tokens: Vec<crate::config::GenerateToken>,
}

#[cfg(feature = "native-backend")]
impl CommitOnlyTokenStager {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            limit,
            tokens: Vec::new(),
        }
    }

    pub(super) fn stage(&mut self, token: crate::config::GenerateToken) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.tokens.len() < self.limit,
            "atomic native output staging exhausted its {}-token admission after buffering {} \
             token(s); generation must not publish output beyond its admitted token budget",
            self.limit,
            self.tokens.len()
        );
        self.tokens
            .try_reserve(1)
            .context("failed to reserve the next atomic native output staging entry")?;
        self.tokens.push(token);
        Ok(())
    }

    /// Reject a divergent internal result before the turn commits. The callback
    /// journal is the exact output the decoder selected, not a reconstruction
    /// from a later result.
    fn validate(&self, result: &GenerateResult) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.tokens.len() == result.token_ids.len(),
            "native generation staged {} token event(s), but returned {} token id(s); refusing \
             to commit divergent output",
            self.tokens.len(),
            result.token_ids.len()
        );
        for (index, (staged, token_id)) in self.tokens.iter().zip(&result.token_ids).enumerate() {
            anyhow::ensure!(
                staged.token_id == *token_id,
                "native generation staged token {} at output index {index}, but returned token \
                 {token_id}; refusing to commit divergent output",
                staged.token_id
            );
        }
        Ok(())
    }

    /// Finish all fallible validation before changing any staged event. The
    /// complete table is built while the Native turn can still abort.
    pub(super) fn prepare_channels(&mut self, result: &GenerateResult) -> anyhow::Result<()> {
        self.validate(result)?;
        crate::text_publication::validate_channel_fragments(result)?;
        for (index, token) in self.tokens.iter_mut().enumerate() {
            token.channels = result.channel_fragments.get(index).cloned();
        }
        Ok(())
    }

    /// Deliver a committed, immutable journal in original token order.
    ///
    /// A receiver failure here is a post-commit delivery failure, matching the
    /// decoder-turn contract: it cannot turn an already committed result into
    /// an abort after any token may have reached its consumer.
    pub(super) fn flush(
        self,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<()> {
        let Some(callback) = callback else {
            return Ok(());
        };
        for token in self.tokens {
            callback(token)?;
        }
        Ok(())
    }
}

#[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
thread_local! {
    pub(super) static TEST_NATIVE_OUTPUT_STAGE_LIMIT: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(all(test, feature = "native-backend"))]
type NativeOwnerAdmissionHook = Box<dyn FnOnce(u64) -> anyhow::Result<()>>;
#[cfg(all(test, feature = "native-backend"))]
thread_local! {
    pub(super) static TEST_NATIVE_OWNER_ADMISSION: std::cell::RefCell<Option<NativeOwnerAdmissionHook>> =
        const { std::cell::RefCell::new(None) };
}
#[cfg(all(test, feature = "native-backend"))]
pub(crate) fn with_native_owner_admission_hook<T>(
    hook: impl FnOnce(u64) -> anyhow::Result<()> + 'static,
    operation: impl FnOnce() -> T,
) -> T {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            TEST_NATIVE_OWNER_ADMISSION.with(|slot| slot.borrow_mut().take());
        }
    }
    TEST_NATIVE_OWNER_ADMISSION.with(|slot| {
        assert!(slot.borrow().is_none(), "owner admission hooks cannot nest");
        *slot.borrow_mut() = Some(Box::new(hook));
    });
    let _clear = Clear;
    operation()
}

#[cfg(feature = "native-backend")]
pub(crate) fn native_output_stage_limit(admitted_limit: usize) -> usize {
    #[cfg(any(test, feature = "test-output-staging"))]
    if let Some(limit) = TEST_NATIVE_OUTPUT_STAGE_LIMIT.with(std::cell::Cell::get) {
        return limit;
    }
    admitted_limit
}

#[cfg(all(test, feature = "native-backend"))]
pub(super) fn with_native_output_stage_limit_for_test<T>(
    limit: usize,
    operation: impl FnOnce() -> T,
) -> T {
    TEST_NATIVE_OUTPUT_STAGE_LIMIT.with(|stage_limit| {
        let previous = stage_limit.replace(Some(limit));
        let output = operation();
        stage_limit.set(previous);
        output
    })
}

/// Validated package end-of-generation roles, including the preferred end of turn.
#[derive(Clone)]
pub(crate) struct EndTokenPolicy {
    eos: Vec<TokenId>,
    eot: Option<TokenId>,
}
impl EndTokenPolicy {
    pub(crate) fn new(eos: Vec<TokenId>, eot: Option<TokenId>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            eot.is_none_or(|id| eos.contains(&id)),
            "eot_token_id must belong to the package eos_token_id set; declare its end-of-turn role in the stop set"
        );
        Ok(Self { eos, eot })
    }
}

/// Apply a model's end tokens to a request.
///
/// The one implementation, shared by the single-row path, the continuous batch
/// manager and static batching. Three copies of this is how a model stops
/// correctly on one route and runs past its end on another — which is
/// unobservable from the API and shows up as a serving-only bug.
pub(crate) fn apply_eos_policy(
    options: &mut GenerateOptions,
    policy: &EndTokenPolicy,
) -> anyhow::Result<()> {
    if let Some(id) = options.eos_token_id {
        if !options.eos_token_ids.contains(&id) {
            options.eos_token_ids.push(id);
        }
    } else if !options.eos_token_ids.is_empty() {
        options.eos_token_id = options.eos_token_ids.first().copied();
    } else {
        options.eos_token_ids.extend_from_slice(&policy.eos);
        options.eos_token_id = options.eos_token_ids.first().copied();
    }
    if let Some(id) = options.eot_token_id {
        anyhow::ensure!(
            options.eos_token_ids.contains(&id),
            "eot_token_id {id} is absent from the effective eos_token_id set; include it in the stop set or omit the override"
        );
    } else {
        options.eot_token_id = policy.eot.filter(|id| options.eos_token_ids.contains(id));
    }
    Ok(())
}

pub(super) fn preserve_tool_protocol_markers(
    tokenizer: &onnx_genai_model_io::Tokenizer,
    protocol: onnx_genai_metadata::ToolProtocol,
    preserved: &mut std::collections::BTreeSet<TokenId>,
) -> anyhow::Result<()> {
    for marker in protocol.syntax_markers() {
        let ids = tokenizer.encode_with_options(
            marker,
            onnx_genai_model_io::TokenizationOptions {
                add_special: false,
                parse_special: true,
            },
        )?;
        if let [id] = ids.as_slice()
            && tokenizer.decode_with_special_tokens(&[*id]).ok().as_deref() == Some(*marker)
        {
            preserved.insert(*id);
        }
    }
    Ok(())
}
