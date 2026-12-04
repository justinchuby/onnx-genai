//! Immutable logical Native history. Snapshot aliases share payload funding;
//! shorter logical views retain the whole backing until the final owner drops.
use super::*;
#[cfg(test)]
use onnx_runtime_memory_governor::MemoryGovernor;

impl Engine {
    pub(super) fn admit_native_token_history(
        &self,
        scope: crate::ProcessorAllocationScope,
        prompt: &[TokenId],
        generated: &[TokenId],
    ) -> anyhow::Result<TokenIds> {
        if prompt.is_empty() && generated.is_empty() {
            return Ok(TokenIds::empty());
        }
        TokenIds::copy_from_slices(scope,prompt,generated,crate::ProcessorAllocationRole::History).context("admit Native logical history before publication; release retained sessions/snapshots or increase Host headroom")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, NativeDecodeDevice,
        ResourceLimit,
    };
    use onnx_runtime_memory_api::Tier;
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    fn engine() -> anyhow::Result<Engine> {
        let mut config = EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        };
        config.limits.host_ram_limit = ResourceLimit::Bytes(64 * 1024 * 1024);
        Engine::from_dir(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine"),
            config,
        )
    }
    fn request(tokens: Vec<TokenId>) -> GenerateRequest {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(tokens));
        request.options.session_prompt_mode = crate::SessionPromptMode::Full;
        request.options.max_new_tokens = 1;
        request.options.greedy = true;
        request.options.temperature = 0.;
        request.options.stop_on_eos = false;
        request
    }
    #[test]
    fn native_history_quota_failure_after_forward_preserves_boundary_and_same_engine_retry()
    -> anyhow::Result<()> {
        let mut engine = engine()?;
        let session = engine.create_session()?;
        engine.generate_in_session(session, request(vec![4]))?;
        assert_eq!(engine.native_sessions[&session].tokens.as_slice(), [4, 1]);
        let prior = engine.native_sessions[&session].tokens.clone();
        let past = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let stamp = engine.native_access_counter;
        let memory = engine.governor.memory().clone();
        let blocker = Arc::new(Mutex::new(None));
        let pressure = blocker.clone();
        let authority = memory.clone();
        let forwards = Arc::new(AtomicUsize::new(0));
        let observed = forwards.clone();
        let control = crate::GenerationControl::new().with_checkpoint(move |boundary| {
            if boundary == crate::GenerationBoundary::AfterDecoderForward {
                observed.fetch_add(1, Ordering::SeqCst);
            }
            if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
                assert!(observed.load(Ordering::SeqCst) > 0, "history pressure follows a real Native forward and prepared result/callback payloads");
                let mut guard = pressure.lock().unwrap();
                if guard.is_none() {
                    let bytes = authority.available(Tier::Host).saturating_sub(1);
                    *guard = Some(authority.reserve(
                        Tier::Host,
                        bytes,
                        memory_plan::Holder::NativeTokenHistory.role(),
                        memory_plan::Holder::NativeTokenHistory.id(),
                    )?);
                }
            }
            Ok(())
        });
        let mut published = Vec::new();
        let mut callback = |token: crate::GenerateToken| {
            published.push(token);
            Ok(())
        };
        let error = engine
            .generate_in_session_with_control_callbacks(
                session,
                request(vec![5, 4]),
                control,
                None,
                Some(&mut callback),
            )
            .expect_err("history grant must fail before durable publication");
        assert!(
            format!("{error:#}").contains("Native logical history"),
            "{error:#}"
        );
        assert!(
            error
                .chain()
                .any(|cause| cause.is::<onnx_runtime_memory_api::MemoryError>()),
            "history quota must preserve its typed resource cause: {error:#}"
        );
        assert!(forwards.load(Ordering::SeqCst) > 0);
        assert!(published.is_empty());
        assert_eq!(engine.native_sessions[&session].tokens, prior);
        assert_eq!(engine.native_access_counter, stamp);
        assert!(engine.native_sessions[&session].poison.is_none());
        // The typed history refusal/publication/state facts above are checked
        // while the real blocker remains. Only the diagnostic deep copy needs
        // its own additional payload/descriptor headroom.
        drop(blocker.lock().unwrap().take());
        let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(restored.host_contents(), past.host_contents());
        assert_eq!(restored.cpu_kv_snapshot(), past.cpu_kv_snapshot());
        drop(restored);
        drop(past);
        let result = engine.generate_in_session(session, request(vec![5, 4]))?;
        assert_eq!(result.token_ids, vec![1]);
        assert_eq!(
            engine.native_sessions[&session].tokens.as_slice(),
            [5, 4, 1]
        );
        assert_eq!(
            prior.as_slice(),
            [4, 1],
            "new history must not mutate shared snapshot data"
        );
        drop(prior);
        drop(engine);
        assert_eq!(result.token_ids.as_slice(), [1]);
        assert!(
            memory.used(Tier::Host) > 0,
            "the returned token payload retains its funding after the Engine drops"
        );
        drop(result);
        assert_eq!(memory.used(Tier::Host), 0);
        Ok(())
    }
    #[test]
    fn native_history_snapshots_share_funding_and_shorter_views_keep_capacity() -> anyhow::Result<()>
    {
        let mut engine = engine()?;
        let session = engine.create_session()?;
        engine.generate_in_session(session, request(vec![4, 5]))?;
        let memory = engine.governor.memory().clone();
        let before = memory.used(Tier::Host);
        let history = engine.native_sessions[&session].tokens.clone();
        let mut shorter = history.clone();
        shorter.truncate(1);
        assert_eq!(shorter.as_slice(), [4]);
        assert_eq!(history.as_slice(), [4, 5, 1]);
        assert!(std::ptr::eq(
            shorter.as_slice().as_ptr(),
            history.as_slice().as_ptr()
        ));
        assert_eq!(memory.used(Tier::Host), before);
        engine.reset_session(session)?;
        assert!(engine.native_sessions[&session].tokens.is_empty());
        assert_eq!(history.as_slice(), [4, 5, 1]);
        assert_eq!(shorter.as_slice(), [4]);
        drop(engine);
        let retained = memory.used(Tier::Host);
        assert!(
            retained >= 12,
            "shared history capacity must remain funded after source reset/drop"
        );
        drop(history);
        assert_eq!(
            memory.used(Tier::Host),
            retained,
            "short view must retain full capacity funding"
        );
        drop(shorter);
        assert_eq!(memory.used(Tier::Host), 0);
        Ok(())
    }
}
