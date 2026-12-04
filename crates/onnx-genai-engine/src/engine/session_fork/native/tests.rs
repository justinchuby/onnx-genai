use super::*;

fn engine(fixture: &str) -> anyhow::Result<Engine> {
    Engine::from_dir(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .join(fixture),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )
}

fn request(tokens: impl AsRef<[TokenId]>, count: usize) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(tokens.as_ref().to_vec()));
    request.options.session_prompt_mode = crate::SessionPromptMode::Full;
    request.options.max_new_tokens = count;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    request
}

#[test]
fn native_core_fork_copies_actual_rng_kv_and_pending_cursor() -> anyhow::Result<()> {
    let mut hidden_verified = false;
    for fixture in [
        "tiny-native-random-state",
        "tiny-native-scalar-gqa",
        "tiny-native-engine",
        "tiny-mtp-full",
    ] {
        let mut engine = engine(fixture)?;
        let source = engine.create_session()?;
        engine.generate_in_session(source, request([0], 2))?;
        let tokens = engine.native_sessions[&source].tokens.clone();
        let physical = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert!(physical.len() < tokens.len());
        let plan = engine.prepare_session_fork(source, SessionPosition::new(tokens.len()))?;
        let active = engine.native_active_session;
        let child = engine.fork_session(plan)?;
        assert_eq!(
            engine.native_active_session, active,
            "publishing does not switch physical owners"
        );
        assert_eq!(
            engine.native_sessions[&child].tokens.as_slice(),
            tokens.as_slice()
        );
        let expected = engine.generate_in_session(source, request(&tokens, 4))?;
        let expected_state = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let expected_hidden = engine
            .native_session
            .as_ref()
            .unwrap()
            .primary_conditioning()
            .map(<[f32]>::to_vec);
        hidden_verified |= expected_hidden.is_some();
        let actual = engine.generate_in_session(child, request(&tokens, 4))?;
        let actual_state = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(
            engine
                .native_session
                .as_ref()
                .unwrap()
                .primary_conditioning(),
            expected_hidden.as_deref()
        );
        assert_eq!(
            actual_state.semantic_contents(),
            expected_state.semantic_contents()
        );
        assert_eq!(actual_state.host_contents(), expected_state.host_contents());
        assert_eq!(
            actual_state.cpu_kv_snapshot(),
            expected_state.cpu_kv_snapshot()
        );
        assert_eq!(
            actual.token_ids, expected.token_ids,
            "actual capsule continuation: {fixture}"
        );
        let source_history = engine.native_sessions[&source].tokens.clone();
        let child_history = engine.native_sessions[&child].tokens.clone();
        let a = engine.generate_in_session(source, request(&source_history, 2))?;
        let b = engine.generate_in_session(child, request(&child_history, 2))?;
        assert_eq!(
            a.token_ids, b.token_ids,
            "independent later continuation: {fixture}"
        );
    }
    assert!(
        hidden_verified,
        "the fixture set must exercise actual hidden state ownership"
    );
    Ok(())
}

#[test]
fn native_core_fork_dormant_capsule_and_empty_boundary() -> anyhow::Result<()> {
    let mut engine = engine("tiny-native-random-state")?;
    let source = engine.create_session()?;
    let empty = engine.prepare_session_fork(source, SessionPosition::new(0))?;
    let initial_child = engine.fork_session(empty)?;
    let a = engine.generate_in_session(source, request([0], 2))?;
    let b = engine.generate_in_session(initial_child, request([0], 2))?;
    assert_eq!(a.token_ids, b.token_ids);
    let tokens = engine.native_sessions[&source].tokens.clone();
    assert_ne!(engine.native_active_session, Some(source));
    let plan = engine.prepare_session_fork(source, SessionPosition::new(tokens.len()))?;
    let child = engine.fork_session(plan)?;
    let a = engine.generate_in_session(source, request(&tokens, 3))?;
    let b = engine.generate_in_session(child, request(&tokens, 3))?;
    assert_eq!(a.token_ids, b.token_ids);
    Ok(())
}

#[test]
fn native_core_fork_stale_reset_close_and_semantic_version() -> anyhow::Result<()> {
    let mut engine = engine("tiny-native-random-state")?;
    let source = engine.create_session()?;
    engine.generate_in_session(source, request([0], 2))?;
    let tokens = engine.native_sessions[&source].tokens.clone();
    let position = SessionPosition::new(tokens.len());
    let plan = engine.prepare_session_fork(source, position)?;
    // A distinct committed executable boundary may have exactly equal history.
    // The independent semantic authority, never token equality, invalidates it.
    let next = engine.native_sessions[&source].commit_version.next()?;
    engine
        .native_sessions
        .get_mut(&source)
        .unwrap()
        .commit_version = next;
    assert!(matches!(
        engine.fork_session(plan),
        Err(SessionForkError::StalePlan { .. })
    ));
    let plan = engine.prepare_session_fork(source, position)?;
    engine.reset_session(source)?;
    assert!(matches!(
        engine.fork_session(plan),
        Err(SessionForkError::StalePlan { .. })
    ));
    let plan = engine.prepare_session_fork(source, SessionPosition::new(0))?;
    engine.close_session(source)?;
    assert!(matches!(
        engine.fork_session(plan),
        Err(SessionForkError::SessionNotFound { .. })
    ));
    Ok(())
}

#[test]
fn native_core_fork_funding_denial_and_shared_owner_lifetime() -> anyhow::Result<()> {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let mut engine = engine("tiny-native-scalar-gqa")?;
    let source = engine.create_session()?;
    engine.generate_in_session(source, request([0], 2))?;
    let position = SessionPosition::new(engine.native_sessions[&source].tokens.len());
    let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let count = engine.native_sessions.len();
    let memory = engine.governor.memory().clone();
    let pressure = super::super::super::native_session_snapshot::reserve(
        &memory,
        engine.governor.snapshot().host_ram.headroom,
    )?;
    let error = engine.prepare_session_fork(source, position).unwrap_err();
    assert!(error.to_string().contains("admit complete source capsule"));
    assert_eq!(engine.native_sessions.len(), count);
    drop(pressure);
    assert_eq!(
        engine
            .native_session
            .as_mut()
            .unwrap()
            .snapshot_past()?
            .host_contents(),
        before.host_contents()
    );
    let used_before = MemoryGovernor::used(&memory, Tier::Host);
    let plan = engine.prepare_session_fork(source, position)?;
    let used_captured = MemoryGovernor::used(&memory, Tier::Host);
    assert!(used_captured > used_before);
    let child = engine.fork_session(plan)?;
    let child_plan = engine.prepare_session_fork(child, position)?;
    assert_eq!(
        MemoryGovernor::used(&memory, Tier::Host),
        used_captured,
        "dormant immutable boundary sharing keeps its original lease, without a duplicate charge"
    );
    let second_child = engine.fork_session(child_plan)?;
    engine.close_session(child)?;
    assert_eq!(
        MemoryGovernor::used(&memory, Tier::Host),
        used_captured,
        "the last capsule owner still funds the physical backing"
    );
    engine.close_session(second_child)?;
    assert_eq!(MemoryGovernor::used(&memory, Tier::Host), used_before);
    Ok(())
}

#[test]
fn native_core_fork_capacity_and_position_are_nonmutating() -> anyhow::Result<()> {
    let mut engine = engine("tiny-native-engine")?;
    let source = engine.create_session()?;
    engine.generate_in_session(source, request([0], 2))?;
    let len = engine.native_sessions[&source].tokens.len();
    assert!(matches!(
        engine.prepare_session_fork(source, SessionPosition::new(len + 1)),
        Err(SessionForkError::PositionOutOfBounds { .. })
    ));
    assert!(matches!(
        engine.prepare_session_fork(source, SessionPosition::new(len - 1)),
        Err(SessionForkError::PositionNotCommitted { .. })
    ));
    let plan = engine.prepare_session_fork(source, SessionPosition::new(len))?;
    engine.native_max_sessions = engine.native_sessions.len();
    let count = engine.native_sessions.len();
    let active = engine.native_active_session;
    assert!(matches!(
        engine.fork_session(plan),
        Err(SessionForkError::SessionLimit { .. })
    ));
    assert_eq!(engine.native_sessions.len(), count);
    assert_eq!(engine.native_active_session, active);
    assert_eq!(engine.native_sessions[&source].tokens.len(), len);
    engine.native_max_sessions = 0;
    let plan = engine.prepare_session_fork(source, SessionPosition::new(len))?;
    engine.fork_session(plan)?;
    Ok(())
}

#[test]
fn native_core_fork_foreign_engine_and_provider_reject_before_publication() -> anyhow::Result<()> {
    let mut a = engine("tiny-native-engine")?;
    let mut b = engine("tiny-native-engine")?;
    let source = a.create_session()?;
    a.generate_in_session(source, request([0], 2))?;
    let position = SessionPosition::new(a.native_sessions[&source].tokens.len());
    let plan = a.prepare_session_fork(source, position)?;
    let before = b.native_sessions.len();
    assert!(b.fork_session(plan).is_err());
    assert_eq!(b.native_sessions.len(), before);
    let plan = a.prepare_session_fork(source, position)?;
    let count = a.native_sessions.len();
    std::mem::swap(&mut a.native_session, &mut b.native_session);
    let error = a.fork_session(plan).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("different decoder/provider instance")
    );
    assert_eq!(a.native_sessions.len(), count);
    Ok(())
}

#[test]
fn native_core_fork_actual_no_emission_commit_invalidates_plan() -> anyhow::Result<()> {
    let mut engine = engine("tiny-native-random-state")?;
    let source = engine.default_native_session()?;
    let prefill = PrefillRequest {
        prompt: GeneratePrompt::TokenIds(vec![0]),
        max_context: None,
        cold_start: false,
    };
    engine.prefill(prefill.clone())?;
    let plan = engine.prepare_session_fork(source, SessionPosition::new(1))?;
    let tokens = engine.native_sessions[&source].tokens.clone();
    let version = engine.native_sessions[&source].commit_version;
    engine.prefill(prefill)?;
    assert_eq!(
        engine.native_sessions[&source].tokens.as_slice(),
        tokens.as_slice()
    );
    assert_ne!(engine.native_sessions[&source].commit_version, version);
    assert!(matches!(
        engine.fork_session(plan),
        Err(SessionForkError::StalePlan { .. })
    ));
    Ok(())
}

#[test]
fn native_core_fork_postcommit_delivery_failure_invalidates_plan() -> anyhow::Result<()> {
    let mut engine = engine("tiny-native-random-state")?;
    let source = engine.create_session()?;
    engine.generate_in_session(source, request([0], 2))?;
    let tokens = engine.native_sessions[&source].tokens.clone();
    let plan = engine.prepare_session_fork(source, SessionPosition::new(tokens.len()))?;
    let version = engine.native_sessions[&source].commit_version;
    let authority = crate::GenerationControl::new().into_streaming()?;
    let error = engine
        .generate_committed_stream_with_tool_policy_callbacks(
            Some(source),
            request(&tokens, 2),
            crate::ToolCallPolicy::Disabled,
            authority,
            None,
            Some(&mut |_| anyhow::bail!("injected postcommit delivery failure")),
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("injected postcommit delivery failure"));
    assert_ne!(engine.native_sessions[&source].commit_version, version);
    assert!(matches!(
        engine.fork_session(plan),
        Err(SessionForkError::StalePlan { .. })
    ));
    Ok(())
}

fn assert_actual_fork_continuation(engine: &mut Engine, prompt: &[TokenId]) -> anyhow::Result<()> {
    let source = engine.create_session()?;
    engine.generate_in_session(source, request(prompt, 2))?;
    let tokens = engine.native_sessions[&source].tokens.clone();
    let plan = engine.prepare_session_fork(source, SessionPosition::new(tokens.len()))?;
    assert!(
        plan.participants()
            .iter()
            .any(|p| p.kind == SessionForkParticipantKind::RecurrentOrConvolution)
    );
    let child = engine.fork_session(plan)?;
    let expected = engine.generate_in_session(source, request(&tokens, 3))?;
    let expected_state = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let actual = engine.generate_in_session(child, request(&tokens, 3))?;
    let actual_state = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual_state.host_contents(), expected_state.host_contents());
    assert_eq!(
        actual_state.cpu_kv_snapshot(),
        expected_state.cpu_kv_snapshot()
    );
    assert_eq!(
        actual_state.semantic_contents(),
        expected_state.semantic_contents()
    );
    Ok(())
}

#[test]
fn native_core_fork_recurrent_carries_are_independent() -> anyhow::Result<()> {
    let mut engine = crate::engine::tests::native_prefix_snapshot_test_engine()?;
    assert_actual_fork_continuation(&mut engine, &[1, 2, 3])
}

#[test]
fn native_core_fork_compressed_records_and_partial_carries_are_independent() -> anyhow::Result<()> {
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny-deepseek-v4-csa");
    let directory = tempfile::tempdir()?;
    for name in ["inference_metadata.yaml", "model.onnx.textproto"] {
        std::fs::copy(source.join(name), directory.path().join(name))?;
    }
    let metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(
        source.join("inference_metadata.yaml"),
    )?)?;
    let count = metadata["package"]["tokenizer"]["vocab_size"]
        .as_u64()
        .context("compressed fixture vocabulary size")?;
    let vocabulary: serde_json::Map<String, serde_json::Value> = (0..count)
        .map(|id| (format!("t{id}"), serde_json::json!(id)))
        .collect();
    std::fs::write(
        directory.path().join("tokenizer.json"),
        serde_json::to_vec(
            &serde_json::json!({"version":"1.0", "truncation":null, "padding":null,
        "added_tokens":[], "normalizer":null, "pre_tokenizer":{"type":"Whitespace"}, "post_processor":null, "decoder":null,
        "model":{"type":"WordLevel", "vocab":vocabulary, "unk_token":"t0"}}),
        )?,
    )?;
    let mut engine = Engine::from_dir(
        directory.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?;
    assert_actual_fork_continuation(&mut engine, &[1, 2, 3, 4, 5, 6, 7])
}

mod ngram_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_ngram_decoder.rs"
    ));
}

#[test]
fn native_core_fork_starts_derived_ngram_cache_cold_without_changing_continuation()
-> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let cycle = ngram_fixture::build_cycle(
        directory.path(),
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        ["tok22", "tok23", "tok24"],
    )?;
    let mut engine = Engine::from_dir(
        directory.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            speculative_mode: SpeculativeMode::NgramMap(crate::NgramMapConfig::new(
                crate::NgramMapKind::Key,
                crate::NgramKeyWidth::new(1)?,
                crate::NgramDraftWidth::new(2)?,
                crate::NgramMapMinHits::new(1)?,
            )),
            ..EngineConfig::default()
        },
    )?;
    let source = engine.create_session()?;
    let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
    engine.generate_in_session(source, request(&prompt, 5))?;
    assert!(engine.native_sessions[&source].ngram_checkpoint.is_some());
    let tokens = engine.native_sessions[&source].tokens.clone();
    let plan = engine.prepare_session_fork(source, SessionPosition::new(tokens.len()))?;
    let child = engine.fork_session(plan)?;
    assert!(engine.native_sessions[&child].ngram_checkpoint.is_none());
    let expected = engine.generate_in_session(source, request(&tokens, 5))?;
    let actual = engine.generate_in_session(child, request(&tokens, 5))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    let expected_state = engine.native_sessions[&source]
        .retained_execution
        .as_ref()
        .unwrap()
        .snapshot();
    let actual_state = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(actual_state.host_contents(), expected_state.host_contents());
    assert_eq!(
        actual_state.cpu_kv_snapshot(),
        expected_state.cpu_kv_snapshot()
    );
    Ok(())
}
