use onnx_genai_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, GenerationBoundary,
    GenerationControl, SessionPromptMode,
};

fn engine(backend: EngineDecodeBackend) -> anyhow::Result<Engine> {
    Engine::from_dir(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"),
        EngineConfig {
            decode_backend: backend,
            #[cfg(feature = "native-backend")]
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )
}

fn request(tokens: &[u32], mode: SessionPromptMode) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(tokens.to_vec()));
    request.options.session_prompt_mode = mode;
    request.options.max_new_tokens = 2;
    request.options.temperature = 0.0;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request
}

fn boundaries(backend: EngineDecodeBackend) -> anyhow::Result<()> {
    let mut engine = engine(backend)?;
    let session = engine.create_session()?;
    let other = engine.create_session()?;
    let mut history = vec![2, 4, 3];
    let first =
        engine.generate_in_session(session, request(&history, SessionPromptMode::Append))?;
    history.extend_from_slice(&first.token_ids);
    engine.generate_in_session(other, request(&[2, 5, 3], SessionPromptMode::Append))?;
    let other_count = engine.session_token_count(other)?;

    // An input equal to the old prefix is still a delta when Append is explicit.
    let delta = [2, 4, 3];
    let appended =
        engine.generate_in_session(session, request(&delta, SessionPromptMode::Append))?;
    history.extend_from_slice(&delta);
    history.extend_from_slice(&appended.token_ids);
    assert_eq!(engine.session_token_count(session)?, history.len());
    assert_eq!(engine.session_token_count(other)?, other_count);

    // Full-hit continuation includes the selected last token, which may still
    // be pending in the physical decoder, then extends the authoritative prompt.
    for suffix in [&[][..], &[6][..]] {
        history.extend_from_slice(suffix);
        let fresh = engine.create_session()?;
        let expected =
            engine.generate_in_session(fresh, request(&history, SessionPromptMode::Full))?;
        let actual =
            engine.generate_in_session(session, request(&history, SessionPromptMode::Full))?;
        assert_eq!(actual.token_ids, expected.token_ids);
        history.extend_from_slice(&actual.token_ids);
        assert_eq!(engine.session_token_count(session)?, history.len());
        engine.close_session(fresh)?;
    }

    // Both shortening and divergence are replacements, checked against a cold session.
    for replacement in [&[2, 4][..], &[2, 7, 3][..]] {
        let fresh = engine.create_session()?;
        let expected =
            engine.generate_in_session(fresh, request(replacement, SessionPromptMode::Full))?;
        let actual =
            engine.generate_in_session(session, request(replacement, SessionPromptMode::Full))?;
        assert_eq!(actual.token_ids, expected.token_ids);
        history = replacement.to_vec();
        history.extend_from_slice(&actual.token_ids);
        assert_eq!(engine.session_token_count(session)?, history.len());
        engine.close_session(fresh)?;
    }

    // Abort after real forward work; replacing Full must leave the old session
    // usable, for cancellation and for an ordinary checkpoint failure.
    for cancel_turn in [false, true] {
        let control = GenerationControl::new();
        let cancel = control.clone();
        let reached = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let witness = reached.clone();
        let control = control.with_checkpoint(move |boundary| {
            if boundary == GenerationBoundary::BeforeSemanticCommit {
                witness.store(true, std::sync::atomic::Ordering::SeqCst);
                if cancel_turn {
                    assert!(cancel.cancel());
                } else {
                    anyhow::bail!("injected Full replacement failure after forward");
                }
            }
            Ok(())
        });
        engine
            .generate_in_session_with_control_callbacks(
                session,
                request(&[2, 8, 3], SessionPromptMode::Full),
                control,
                None,
                None,
            )
            .expect_err("aborted replacement must roll back");
        assert!(reached.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(engine.session_token_count(session)?, history.len());
        let fresh = engine.create_session()?;
        let mut next = history.clone();
        next.push(9);
        let expected =
            engine.generate_in_session(fresh, request(&next, SessionPromptMode::Full))?;
        let actual =
            engine.generate_in_session(session, request(&[9], SessionPromptMode::Append))?;
        assert_eq!(actual.token_ids, expected.token_ids);
        history = next;
        history.extend_from_slice(&actual.token_ids);
        engine.close_session(fresh)?;
    }
    assert_eq!(engine.session_token_count(other)?, other_count);
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_session_prompt_boundaries_and_transactional_replacement() -> anyhow::Result<()> {
    boundaries(EngineDecodeBackend::Native)
}

#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_session_prompt_boundaries_and_transactional_replacement() -> anyhow::Result<()> {
    boundaries(EngineDecodeBackend::Ort)
}
