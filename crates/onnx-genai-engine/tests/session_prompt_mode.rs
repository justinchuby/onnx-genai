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

fn context_capped_engine(
    backend: EngineDecodeBackend,
) -> anyhow::Result<(tempfile::TempDir, Engine)> {
    let root = tempfile::tempdir()?;
    let source =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    for name in [
        "inference_metadata.yaml",
        "model.onnx.textproto",
        "tokenizer.json",
        "manifest.json",
    ] {
        std::fs::copy(source.join(name), root.path().join(name))?;
    }
    let path = root.path().join("inference_metadata.yaml");
    let text = std::fs::read_to_string(&path)?;
    assert!(text.contains("max_sequence_length: 16"));
    std::fs::write(
        path,
        text.replace("max_sequence_length: 16", "max_sequence_length: 32"),
    )?;
    let engine = Engine::from_dir(
        root.path(),
        EngineConfig {
            decode_backend: backend,
            #[cfg(feature = "native-backend")]
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            context_limit: std::num::NonZeroUsize::new(16),
            ..Default::default()
        },
    )?;
    Ok((root, engine))
}
fn count_context_forwards(
    count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
) -> GenerationControl {
    GenerationControl::new().with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        Ok(())
    })
}
fn assert_typed_context_error(error: &anyhow::Error) {
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<onnx_genai_engine::ContextLimitError>()),
        "{error:#}"
    );
}
fn explicit_global_context_admission(backend: EngineDecodeBackend) -> anyhow::Result<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let (_root, mut engine) = context_capped_engine(backend)?;
    let forwards = Arc::new(AtomicUsize::new(0));
    for extent in [16, 20] {
        let mut input = request(&vec![4; extent], SessionPromptMode::Full);
        input.options.max_context = Some(64);
        let error = engine
            .generate_with_control_callbacks(
                input,
                count_context_forwards(forwards.clone()),
                None,
                None,
            )
            .unwrap_err();
        assert_typed_context_error(&error);
        assert_eq!(
            forwards.load(Ordering::SeqCst),
            0,
            "actual oversized prefill must not execute"
        );
    }
    let short = engine.generate_with_control_callbacks(
        request(&[2, 4, 3], SessionPromptMode::Full),
        count_context_forwards(forwards.clone()),
        None,
        None,
    )?;
    assert!(
        forwards.load(Ordering::SeqCst) > 0,
        "the same forward witness must observe real healthy execution"
    );
    assert_eq!(
        short.finish_reason,
        onnx_genai_engine::FinishReason::MaxTokens,
        "a requested budget already below reachable capacity keeps its original stop cause"
    );
    let mut near_boundary = request(&[4; 15], SessionPromptMode::Full);
    near_boundary.options.max_new_tokens = 64;
    near_boundary.options.max_context = Some(64);
    let result = engine.generate_with_control_callbacks(
        near_boundary,
        count_context_forwards(forwards.clone()),
        None,
        None,
    )?;
    assert_eq!(result.token_ids.len(), 1);
    assert_eq!(
        result.finish_reason,
        onnx_genai_engine::FinishReason::Length,
        "normalizing the unreachable owned budget must retain the actual context stop"
    );
    let selected = result.token_ids[0];
    let mut eos_boundary = request(&[4; 15], SessionPromptMode::Full);
    eos_boundary.options.max_new_tokens = 64;
    eos_boundary.options.stop_on_eos = true;
    eos_boundary.options.eos_token_id = Some(selected);
    eos_boundary.options.eos_token_ids = vec![selected];
    let eos = engine.generate_with_control_callbacks(
        eos_boundary,
        count_context_forwards(forwards.clone()),
        None,
        None,
    )?;
    assert_eq!(
        eos.finish_reason,
        onnx_genai_engine::FinishReason::EosToken,
        "a genuine EOS selection retains priority over a simultaneous context boundary"
    );
    let session = engine.create_session()?;
    engine.generate_in_session(session, request(&[2, 4, 3], SessionPromptMode::Append))?;
    let old_len = engine.session_token_count(session)?;
    assert!(old_len < 16);
    for mode in [SessionPromptMode::Append, SessionPromptMode::Full] {
        let tokens = if mode == SessionPromptMode::Append {
            vec![5; 16 - old_len]
        } else {
            vec![5; 20]
        };
        let before = forwards.load(Ordering::SeqCst);
        let error = engine
            .generate_in_session_with_control_callbacks(
                session,
                request(&tokens, mode),
                count_context_forwards(forwards.clone()),
                None,
                None,
            )
            .unwrap_err();
        assert_typed_context_error(&error);
        assert_eq!(forwards.load(Ordering::SeqCst), before);
        assert_eq!(
            engine.session_token_count(session)?,
            old_len,
            "refused turn must preserve original history"
        );
    }
    // Full is replacement, so a short prompt may retry even after carried history.
    engine.generate_in_session(session, request(&[2, 5, 3], SessionPromptMode::Full))?;
    // Prefill is not generation: occupying exactly the ceiling remains valid.
    let prefill = engine.prefill(onnx_genai_engine::PrefillRequest {
        prompt: GeneratePrompt::TokenIds(vec![4; 16]),
        max_context: Some(64),
        cold_start: true,
    })?;
    assert_eq!(prefill.prompt_tokens, 16);
    Ok(())
}
#[cfg(feature = "native-backend")]
#[test]
fn native_explicit_context_cap_refuses_cold_and_normalized_session_prefill_before_forward()
-> anyhow::Result<()> {
    explicit_global_context_admission(EngineDecodeBackend::Native)
}
#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_explicit_context_cap_refuses_cold_and_normalized_session_prefill_before_forward()
-> anyhow::Result<()> {
    explicit_global_context_admission(EngineDecodeBackend::Ort)
}
#[cfg(feature = "native-backend")]
#[test]
fn native_stream_explicit_context_cap_refuses_before_forward_and_retries() -> anyhow::Result<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let (_root, mut engine) = context_capped_engine(EngineDecodeBackend::Native)?;
    let forwards = Arc::new(AtomicUsize::new(0));
    for extent in [16, 20] {
        let control = count_context_forwards(forwards.clone()).into_streaming()?;
        let error = engine
            .generate_committed_stream_with_tool_policy_callbacks(
                None,
                request(&vec![4; extent], SessionPromptMode::Full),
                onnx_genai_engine::ToolCallPolicy::Disabled,
                control,
                None,
                None,
            )
            .unwrap_err();
        assert_typed_context_error(&error);
        assert_eq!(forwards.load(Ordering::SeqCst), 0);
    }
    engine.generate_committed_stream_with_tool_policy_callbacks(
        None,
        request(&[2, 4, 3], SessionPromptMode::Full),
        onnx_genai_engine::ToolCallPolicy::Disabled,
        count_context_forwards(forwards.clone()).into_streaming()?,
        None,
        None,
    )?;
    assert!(forwards.load(Ordering::SeqCst) > 0);
    Ok(())
}
