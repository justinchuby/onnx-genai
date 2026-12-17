use super::*;

#[cfg(feature = "native-backend")]
#[test]
fn native_zero_count_rewind_does_not_touch_materialized_state() {
    let mut tokens = (0..10).collect::<Vec<_>>();
    let mut physical_called = false;
    apply_native_rewind(
        |target| tokens.truncate(target),
        10,
        Some(8),
        |_| {
            physical_called = true;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(tokens.len(), 10);
    assert!(!physical_called);
}

#[cfg(feature = "native-backend")]
#[test]
fn native_logical_tail_can_shrink_without_rewinding_materialized_state() {
    let mut tokens = (0..10).collect::<Vec<_>>();
    let mut physical_called = false;
    apply_native_rewind(
        |target| tokens.truncate(target),
        9,
        Some(8),
        |_| {
            physical_called = true;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(tokens.len(), 9);
    assert!(!physical_called);
}

#[cfg(feature = "native-backend")]
#[test]
fn native_failed_physical_rewind_is_retryable_without_logical_drift() {
    let mut tokens = (0..10).collect::<Vec<_>>();
    let before = tokens.clone();
    let mut attempts = Vec::new();
    let error = apply_native_rewind(
        |target| tokens.truncate(target),
        7,
        Some(8),
        |target| {
            attempts.push(target);
            anyhow::bail!("synthetic physical refusal")
        },
    )
    .unwrap_err();
    assert_eq!(error.to_string(), "synthetic physical refusal");
    assert_eq!(tokens, before);

    apply_native_rewind(
        |target| tokens.truncate(target),
        7,
        Some(8),
        |target| {
            attempts.push(target);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(attempts, [7, 7]);
    assert_eq!(tokens, (0..7).collect::<Vec<_>>());
}

#[cfg(feature = "native-backend")]
use crate::ProcessorChain;
use std::path::Path;
#[cfg(feature = "native-backend")]
use std::path::PathBuf;

#[test]
fn ort_and_native_generation_use_scheduler_admission() {
    assert!(generate_uses_scheduler(EngineDecodeBackend::Ort));
    assert!(generate_uses_scheduler(EngineDecodeBackend::Native));
    assert!(generate_uses_scheduler(EngineDecodeBackend::Auto));
}

fn assert_decoder_cancellation_preserves_session(
    make_engine: impl Fn() -> anyhow::Result<Engine>,
    cancel_before_commit: bool,
) -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut engine = make_engine()?;
    let session = engine.create_session()?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 1;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    engine.generate_in_session(session, request.clone())?;
    let baseline = engine.session_token_count(session)?;
    #[cfg(feature = "native-backend")]
    let native_baseline = engine.native_sessions.get(&session).map(|state| {
        (
            state.tokens.clone(),
            state.last_access,
            engine.native_access_counter,
        )
    });
    request.options.max_new_tokens = 4;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = forwards.clone();
    let authority = GenerationControl::new();
    let cancellation = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            let count = observed.fetch_add(1, Ordering::SeqCst) + 1;
            if !cancel_before_commit && count == 2 {
                assert!(cancellation.cancel());
            }
        }
        if cancel_before_commit && boundary == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancellation.cancel());
        }
        Ok(())
    });
    let mut published = Vec::new();
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            request.clone(),
            control,
            None,
            Some(&mut |token| {
                published.push(token.token_id);
                Ok(())
            }),
        )
        .expect_err("request cancellation must abort before semantic commit");
    let expected_boundary = if cancel_before_commit {
        GenerationBoundary::BeforeSemanticCommit
    } else {
        GenerationBoundary::AfterDecoderForward
    };
    assert_eq!(
        error
            .downcast_ref::<GenerationCancelled>()
            .map(|error| error.boundary),
        Some(expected_boundary),
        "{error:#}"
    );
    assert_eq!(
        forwards.load(Ordering::SeqCst),
        if cancel_before_commit { 4 } else { 2 }
    );
    assert!(
        published.is_empty(),
        "aborted tokens must never reach the transport"
    );
    assert_eq!(engine.session_token_count(session)?, baseline);
    #[cfg(feature = "native-backend")]
    assert_eq!(
        engine.native_sessions.get(&session).map(|state| (
            state.tokens.clone(),
            state.last_access,
            engine.native_access_counter
        )),
        native_baseline,
        "cancelled native turns must preserve both token history and LRU stamps"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    let actual = engine.generate_in_session(session, request.clone())?;
    let mut independent = make_engine()?;
    let expected_session = independent.create_session()?;
    let mut warm = request.clone();
    warm.options.max_new_tokens = 1;
    independent.generate_in_session(expected_session, warm)?;
    let expected = independent.generate_in_session(expected_session, request)?;
    assert_eq!(
        actual.token_ids, expected.token_ids,
        "retry must start from the committed baseline"
    );
    Ok(())
}

#[test]
fn request_cancellation_stops_ort_decoder_and_restores_session() -> anyhow::Result<()> {
    for cancel_before_commit in [false, true] {
        assert_decoder_cancellation_preserves_session(
            || {
                Engine::from_dir(
                    &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"),
                    crate::fixture_engine_config(),
                )
            },
            cancel_before_commit,
        )?;
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn request_cancellation_stops_native_decoder_and_restores_session() -> anyhow::Result<()> {
    for cancel_before_commit in [false, true] {
        assert_decoder_cancellation_preserves_session(
            tiny_native_cold_engine,
            cancel_before_commit,
        )?;
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_fim_rejects_unknown_public_additional_stop_tokens() -> anyhow::Result<()> {
    let engine = tiny_native_cold_engine()?;
    let config = FimConfig {
        prefix_token: "hello".into(),
        middle_token: "world".into(),
        suffix_token: "the".into(),
        format: crate::InfillOrder::Psm,
        extra_context_template: None,
        additional_stop_tokens: vec!["missing-explicit-fim-terminator".into()],
    };
    let error = engine
        .fim_options(&config, GenerateOptions::default())
        .unwrap_err();
    let error = error.to_string();
    assert!(
        error.contains("FimConfig.additional_stop_tokens"),
        "{error}"
    );
    assert!(error.contains("missing-explicit-fim-terminator"), "{error}");
    let mut invalid_role = config;
    invalid_role.additional_stop_tokens.clear();
    invalid_role.prefix_token = "missing-explicit-fim-prefix".into();
    let error = engine
        .fim_options(&invalid_role, GenerateOptions::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("FimConfig.prefix_token"), "{error}");
    assert!(error.contains("missing-explicit-fim-prefix"), "{error}");
    Ok(())
}

#[cfg(feature = "native-backend")]
fn tiny_native_cold_engine() -> anyhow::Result<Engine> {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )
}

#[cfg(all(
    feature = "native-backend",
    any(target_os = "linux", target_os = "macos")
))]
#[test]
fn resident_named_turn_uses_commit_and_abort_boundary() -> anyhow::Result<()> {
    for growing in [false, true] {
        check_resident_named_turn(growing)
            .with_context(|| format!("resident named turn, growing={growing}"))?;
    }
    Ok(())
}

#[cfg(all(
    feature = "native-backend",
    any(target_os = "linux", target_os = "macos")
))]
fn check_resident_named_turn(growing: bool) -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let (_directory, decoder) =
        crate::native_decode::resident::fixture_decoder(engine.governor(), growing)?;
    engine.native_session = Some(decoder);
    exercise_resident_named_turn(&mut engine, growing)
}

#[cfg(all(
    feature = "native-backend",
    any(target_os = "linux", target_os = "macos")
))]
#[test]
fn resident_named_turn_reuses_the_configured_cuda_factory() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let (_directory, decoder) =
        crate::native_decode::resident::configured_cuda_fixture_decoder(engine.governor())?;
    engine.native_session = Some(decoder);
    exercise_resident_named_turn(&mut engine, false)
}

#[cfg(all(
    feature = "native-backend",
    any(target_os = "linux", target_os = "macos")
))]
#[test]
#[ignore = "requires NVIDIA CUDA device 0 and a trusted CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn resident_named_growing_governed_cuda_shared_image() -> anyhow::Result<()> {
    use nxrt_session::plugin_interop::{CudaPluginFactoryHandle, PluginDeviceGeometry};
    let path = std::env::var_os("NXRT_CUDA_PLUGIN_PATH")
        .context("set NXRT_CUDA_PLUGIN_PATH to the separately built CUDA-enabled plugin cdylib")?;
    let library = std::path::PathBuf::from(path)
        .canonicalize()
        .context("resolve NXRT_CUDA_PLUGIN_PATH to an existing trusted CUDA plugin image")?;
    let authority =
        crate::DeviceMemoryAuthority::new(crate::DeviceCompatibilityDomain::Cuda(0), 64 << 20);
    let memory = nxrt_ep_api::abi::GovernedDeviceMemory::new(0, Arc::new(authority.clone()))?;
    // SAFETY: the runner supplies the trusted CUDA plugin. Its Cast/Concat
    // path checks concrete output geometry and fences work before readback.
    let factory = unsafe { CudaPluginFactoryHandle::open_path(&library, 0, None, Some(memory)) }?;
    let trusted =
        crate::StrictDevicePluginSpec::from_cuda_factory(factory, PluginDeviceGeometry::Symbolic)?;
    let directory = tempfile::tempdir()?;
    let mut engine = tiny_native_cold_engine()?;
    engine.native_session = Some(crate::native_decode::resident::load_resident_fixture(
        engine.governor(),
        directory.path(),
        true,
        trusted,
    )?);
    exercise_resident_named_turn(&mut engine, true)?;
    assert!(
        authority.used_bytes() >= 5 * size_of::<f32>() as u64,
        "the five-element committed CUDA owner must remain charged to the supplied Device authority"
    );
    drop(engine);
    // The CUDA release worker may retire allocations after the Engine drops.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let remaining = authority.used_bytes();
        if remaining == 0 {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{remaining} Device bytes remain funded after waiting for CUDA retirement"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    Ok(())
}

#[cfg(all(
    feature = "native-backend",
    any(target_os = "linux", target_os = "macos")
))]
fn exercise_resident_named_turn(engine: &mut Engine, growing: bool) -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationControl, StreamingGenerationControl};

    let owner = engine.create_session()?;
    let other = engine.create_session()?;
    let request = |token| {
        let mut request = GenerateRequest::new(vec![token]);
        request.options.max_new_tokens = 1;
        request.options.temperature = 0.0;
        request.options.stop_on_eos = false;
        request
    };
    let first = engine.generate_in_session(owner, request(7))?;
    assert_eq!(first.token_ids, [0]);
    assert_eq!(first.retained_cache_tokens, 1);
    let supports_stateless = engine
        .native_session
        .as_ref()
        .unwrap()
        .supports_resident_stateless();
    for cold_start in [false, true] {
        let mut stateless = request(7);
        stateless.options.cold_start = cold_start;
        if supports_stateless {
            let result = engine.generate(stateless)?;
            assert_eq!(result.token_ids, [0]);
            assert_eq!(result.retained_cache_tokens, 0);
            assert_eq!(engine.native_active_session, Some(owner));
            assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
        } else {
            let error = engine.generate(stateless).unwrap_err();
            assert!(format!("{error:#}").contains("does not support stateless generation"));
        }
        let error = engine
            .prefill(PrefillRequest {
                prompt: vec![1].into(),
                max_context: None,
                cold_start,
            })
            .unwrap_err();
        assert!(format!("{error:#}").contains("does not support standalone prefill"));
    }
    let error = engine
        .generate_committed_stream_with_tool_policy_callbacks(
            Some(owner),
            request(1),
            ToolCallPolicy::Disabled,
            StreamingGenerationControl::new(),
            None,
            None,
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("does not support resumable streaming"));
    let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
    let chain = crate::ProcessorChain::new(crate::ProcessorAllocationScope::standalone(64));
    let error = engine
        .generate_native_from_token_ids(&[1], &request(1).options, &chain, &tokenizer)
        .unwrap_err();
    assert!(format!("{error:#}").contains("does not support teacher-forced generation"));
    let error = engine.external_kv_model_path().unwrap_err();
    assert!(format!("{error:#}").contains("does not support external KV"));
    let error = engine
        .generate_with_pipeline_request(crate::pipeline::PipelineGenerateRequest::new(request(1)))
        .unwrap_err();
    assert!(format!("{error:#}").contains("does not support pipeline generation"));
    assert!(engine.native_decode_session_mut().is_none());
    assert!(engine.reset_session(owner).is_err());
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
    assert_eq!(engine.session_token_count(owner)?, 2);
    let error = engine.generate_in_session(other, request(1)).unwrap_err();
    assert!(format!("{error:#}").contains("one named, append-only conversation"));
    let error = engine
        .rewind_session_to(owner, SessionPosition::new(0))
        .unwrap_err();
    assert!(format!("{error:#}").contains("cannot rewind resident state"));
    let authority = GenerationControl::new();
    let cancellation = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancellation.cancel());
        }
        Ok(())
    });
    let error = engine
        .generate_in_session_with_control_callbacks(owner, request(9), control, None, None)
        .unwrap_err();
    assert!(
        error
            .downcast_ref::<crate::pipeline::GenerationCancelled>()
            .is_some(),
        "{error:#}"
    );
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
    assert_eq!(engine.session_token_count(owner)?, 2);
    let retry = engine.generate_in_session(owner, request(9))?;
    assert_eq!(retry.token_ids, [0]);
    assert_eq!(retry.retained_cache_tokens, 3);
    if growing {
        let mut over_limit = request(12);
        over_limit.prompt = vec![12, 13].into();
        let error = engine.generate_in_session(owner, over_limit).unwrap_err();
        assert!(
            format!("{error:#}").contains("above its authored maximum"),
            "{error:#}"
        );
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 3);
        assert_eq!(engine.session_token_count(owner)?, 4);
        let continued = engine.generate_in_session(owner, request(12))?;
        assert_eq!(continued.retained_cache_tokens, 5);
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn cpu_hybrid_exact_checkpoint_restores_aborted_admitted_turn() -> anyhow::Result<()> {
    use crate::native_decode::{NativeDecodeSession, state_coupled_hybrid_decoder};

    let mut engine = tiny_native_cold_engine()?;
    let id = engine.create_session()?;
    let mut decoder = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())?;
    decoder.decode(&[1, 2], 0)?;
    engine.native_session = Some(decoder);
    engine.native_active_session = Some(id);
    engine
        .native_sessions
        .get_mut(&id)
        .context("new session missing")?
        .tokens = crate::TokenIds::copy_from(
        crate::ProcessorAllocationScope::standalone(64),
        &[1, 2, 4],
        crate::ProcessorAllocationRole::History,
    )?;
    let baseline = engine
        .native_session
        .as_ref()
        .unwrap()
        .host_present_kv("past_key_values.1.key")
        .context("initial append state missing")?;

    let prompt = [1, 2, 4, 5];
    let mut turn = NativeDecoderTurnParticipant::admit(
        &mut engine,
        NativeSessionTarget::Conversation(id),
        &prompt,
    )?;
    let mut prepared = crate::decode_loop::PreparedPrompt::Reused { tokens: 2 };
    turn.retain_exact_cpu_baseline(&mut engine, &prompt, &mut prepared)?;
    assert!(matches!(
        prepared,
        crate::decode_loop::PreparedPrompt::Exact { tokens: 2 }
    ));
    assert!(matches!(turn.baseline, NativeTurnBaseline::ExactCpu(_)));
    engine.native_session.as_mut().unwrap().decode(&[9], 2)?;
    turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
    let decoder = engine.native_session.as_mut().unwrap();
    assert_eq!(decoder.current_len(), 2);
    assert_eq!(
        decoder.host_present_kv("past_key_values.1.key"),
        Some(baseline)
    );
    assert_eq!(engine.native_sessions[&id].tokens.as_slice(), &[1, 2, 4]);
    let mut serial = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())?;
    serial.decode(&[1, 2], 0)?;
    assert_eq!(decoder.decode(&[4], 2)?[0], serial.decode(&[4], 2)?[0]);
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn indentation_stops_commit_real_native_and_reference_decoder_prefixes() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    drop(native_speculative_per_position_fixture(directory.path())?);
    let path = directory.path().join("tokenizer.json");
    let mut tokenizer: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let vocabulary = tokenizer["model"]["vocab"]
        .as_object_mut()
        .context("fixture vocabulary")?;
    let original = vocabulary
        .iter()
        .find(|(_, id)| **id == serde_json::json!(1))
        .map(|(word, _)| word.clone())
        .context("fixture token 1")?;
    vocabulary.remove(&original);
    vocabulary.insert("head\n bad".into(), serde_json::json!(1));
    if tokenizer["model"]["unk_token"] == original {
        tokenizer["model"]["unk_token"] = serde_json::json!("head\n bad");
    }
    if let Some(tokens) = tokenizer["added_tokens"].as_array_mut() {
        tokens.retain(|token| token["id"] != 1);
    }
    std::fs::write(path, serde_json::to_vec(&tokenizer)?)?;
    for (backend, speculative) in [
        (EngineDecodeBackend::Native, false),
        (EngineDecodeBackend::Native, true),
        (EngineDecodeBackend::Ort, false),
    ] {
        for streaming in [false, true] {
            let mut engine = Engine::from_dir(
                directory.path(),
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            let mut request = tiny_native_cold_request(speculative);
            request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
            request.options.max_new_tokens = 8;
            request.options.minimum_indent = 2;
            request.options.cold_start = true;
            request.options.num_speculative_tokens = speculative.then_some(4);
            let mut reference = Engine::from_dir(
                directory.path(),
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            let mut reference_request = request.clone();
            reference_request.options.minimum_indent = 0;
            reference_request.options.max_new_tokens = 3;
            let reference_result = reference.generate(reference_request)?;
            assert_eq!(reference_result.token_ids, [1, 1, 1]);
            let mut delivered = Vec::new();
            let mut callback = |token| {
                delivered.push(token);
                Ok(())
            };
            let result = engine.generate_with_callbacks(
                request.clone(),
                None,
                if streaming { Some(&mut callback) } else { None },
            )?;
            assert_eq!(
                result.token_ids,
                [1, 1, 1],
                "{backend:?} speculative={speculative}"
            );
            assert_eq!(result.text, "head\n ");
            assert_eq!(result.finish_reason, FinishReason::IndentationLimit);
            if backend == EngineDecodeBackend::Native {
                assert_eq!(
                    result.retained_cache_tokens,
                    reference_result.retained_cache_tokens
                );
                assert_eq!(
                    engine
                        .native_slot_state()
                        .context("Native indentation prefix")?
                        .materialized_tokens,
                    reference_result.retained_cache_tokens
                );
            }
            if streaming {
                assert_eq!(delivered.len(), 3);
                assert_eq!(
                    delivered.last().unwrap().finish_reason,
                    Some(FinishReason::IndentationLimit)
                );
            }
            request.options.minimum_indent = 0;
            request.options.max_new_tokens = 2;
            request.options.speculative_mode = None;
            request.options.num_speculative_tokens = None;
            assert_eq!(engine.generate(request)?.token_ids, [1, 1]);
        }
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn prediction_time_limit_commits_real_decoder_output_and_preserves_retry_state()
-> anyhow::Result<()> {
    use std::time::Duration;
    let directory = tempfile::tempdir()?;
    drop(native_speculative_per_position_fixture(directory.path())?);
    let tokenizer_path = directory.path().join("tokenizer.json");
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&tokenizer_path)?)?;
    let vocabulary = tokenizer["model"]["vocab"]
        .as_object_mut()
        .context("test WordLevel vocabulary")?;
    let original = vocabulary
        .iter()
        .find(|(_, id)| **id == serde_json::json!(1))
        .map(|(token, _)| token.clone())
        .context("fixture target token 1")?;
    vocabulary.remove(&original);
    vocabulary.insert("\n".into(), serde_json::json!(1));
    if tokenizer["model"]["unk_token"] == original {
        tokenizer["model"]["unk_token"] = serde_json::json!("\n");
    }
    if let Some(tokens) = tokenizer["added_tokens"].as_array_mut() {
        tokens.retain(|token| token["id"] != 1);
    }
    std::fs::write(&tokenizer_path, serde_json::to_vec(&tokenizer)?)?;
    for (backend, speculative) in [
        (EngineDecodeBackend::Native, false),
        (EngineDecodeBackend::Native, true),
        (EngineDecodeBackend::Ort, false),
    ] {
        for streaming in [false, true] {
            let mut engine = Engine::from_dir(
                directory.path(),
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            let mut request = tiny_native_cold_request(speculative);
            request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
            request.options.max_new_tokens = 8;
            request.options.cold_start = true;
            request.options.num_speculative_tokens = speculative.then_some(2);
            request.options.max_prediction_time =
                Some(Duration::from_millis(if speculative { 50 } else { 1 }));
            let delay = Duration::from_millis(if speculative { 60 } else { 10 });
            let control = crate::GenerationControl::new().with_checkpoint(move |boundary| {
                if matches!(
                    boundary,
                    crate::GenerationBoundary::AfterDecoderForward
                        | crate::GenerationBoundary::BeforeProposer
                ) {
                    std::thread::sleep(delay);
                }
                Ok(())
            });
            let mut events = Vec::new();
            let mut callback = |token| {
                events.push(token);
                Ok(())
            };
            let result = engine.generate_with_control_callbacks(
                request.clone(),
                control,
                None,
                if streaming { Some(&mut callback) } else { None },
            )?;
            assert_eq!(
                result.finish_reason,
                FinishReason::PredictionTimeLimit,
                "{backend:?}, speculative={speculative}"
            );
            assert!(
                result.token_ids.len() >= 2 && result.token_ids.len() < 8,
                "{result:?}"
            );
            assert!(result.text.contains('\n'));
            assert!(result.token_ids.iter().all(|id| *id == 1));
            assert_eq!(engine.scheduler.running_count(), 0);
            if speculative {
                assert!(
                    engine.last_speculative_stats().multi_token_accepts > 0,
                    "{:?}",
                    engine.last_speculative_stats()
                );
            }

            if backend == EngineDecodeBackend::Native {
                assert_eq!(
                    result.retained_cache_tokens,
                    engine
                        .native_slot_state()
                        .context("Native slot after timed commit")?
                        .materialized_tokens
                );
            }
            if streaming {
                assert_eq!(
                    events
                        .iter()
                        .map(|token: &crate::GenerateToken| token.token_id)
                        .collect::<Vec<_>>(),
                    result.token_ids
                );
                assert_eq!(
                    events.last().unwrap().finish_reason,
                    Some(FinishReason::PredictionTimeLimit)
                );
            }
            request.options.max_prediction_time = None;
            request.options.max_new_tokens = 2;
            request.options.speculative_mode = None;
            request.options.num_speculative_tokens = None;
            assert_eq!(engine.generate(request)?.token_ids, vec![1, 1]);
        }
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn prediction_time_limit_stop_observers_trim_unpublished_speculative_kv_before_commit()
-> anyhow::Result<()> {
    use crate::logits::StopSequence;
    for (stop, fail_repair) in [
        (StopSequence::Tokens(vec![1]), false),
        (StopSequence::Tokens(vec![1]), true),
        (StopSequence::Text("unk".into()), false),
        (StopSequence::Text("unk".into()), true),
    ] {
        let directory = tempfile::tempdir()?;
        let mut engine = native_speculative_per_position_fixture(directory.path())?;
        let mut request = tiny_native_cold_request(true);
        request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
        request.options.max_new_tokens = 8;
        request.options.num_speculative_tokens = Some(2);
        request.options.stop_sequences = vec![stop];
        if fail_repair {
            engine
                .native_session
                .as_mut()
                .context("Native decoder")?
                .fail_rewind_after_for_test(2);
        }
        let mut events = Vec::new();
        let result = engine.generate_with_callbacks(
            request.clone(),
            None,
            Some(&mut |token| {
                events.push(token);
                Ok(())
            }),
        );
        if fail_repair {
            let error =
                result.expect_err("the stop-prefix rewind must encounter the injected failure");
            assert!(
                format!("{error:#}").contains("injected native decoder rewind failure"),
                "{error:#}"
            );
            assert!(events.is_empty());
            assert_eq!(engine.scheduler.running_count(), 0);
            let retry = engine.generate(request)?;
            assert_eq!(retry.token_ids, vec![1]);
            assert_eq!(retry.retained_cache_tokens, 5);
        } else {
            let result = result?;
            assert_eq!(result.token_ids, vec![1]);
            assert_eq!(
                result.finish_reason,
                FinishReason::StopSequence { index: 0 }
            );
            assert!(engine.last_speculative_stats().multi_token_accepts > 0);
            assert_eq!(
                result.retained_cache_tokens, 5,
                "five prompt tokens remain materialized while the selected stop token stays pending"
            );
            assert_eq!(engine.native_slot_state().unwrap().materialized_tokens, 5);
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].timings, result.timings);
        }
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
fn content_dependent_kv_fixture(source: &str) -> anyhow::Result<String> {
    use nxrt_loader::proto::onnx::{AttributeProto, attribute_proto::AttributeType};
    let mut model = onnx_std::textproto::from_textproto(source)?.to_proto()?;
    let graph = model
        .graph
        .as_mut()
        .context("native cancellation fixture needs a graph")?;
    let cast = graph
        .node
        .iter_mut()
        .find(|node| node.output == ["cast_input_ids"])
        .context("native cancellation fixture needs the input Cast")?;
    anyhow::ensure!(
        cast.op_type == "Cast" && cast.input == ["attention_mask"],
        "native cancellation fixture's Cast no longer consumes attention_mask"
    );
    cast.input = vec!["input_ids".into()];
    for kind in ["key", "value"] {
        let output = format!("present.0.{kind}");
        let node = graph
            .node
            .iter_mut()
            .find(|node| node.output == [output.as_str()])
            .with_context(|| format!("native cancellation fixture needs {output}"))?;
        anyhow::ensure!(
            node.op_type == "Identity" && node.input == ["current_kv"],
            "native cancellation fixture's {output} is no longer the current_kv identity"
        );
        node.op_type = "Concat".into();
        node.input = vec![format!("past_key_values.0.{kind}"), "current_kv".into()];
        node.attribute = vec![AttributeProto {
            name: "axis".into(),
            i: Some(2),
            r#type: AttributeType::Int as i32,
            ..AttributeProto::default()
        }];
    }
    Ok(onnx_std::textproto::to_textproto(
        &onnx_std::Model::from_proto(model)?,
    )?)
}

#[cfg(feature = "native-backend")]
#[test]
fn native_content_dependent_kv_fixture_ignores_text_format_whitespace() -> anyhow::Result<()> {
    let source =
        include_str!("../../../../../tests/fixtures/tiny-native-engine/model.onnx.textproto");
    let expected = content_dependent_kv_fixture(source)?;
    let lf = source.lines().collect::<Vec<_>>().join("\n");
    for spelling in [
        lf.replace('\n', "\r\n"),
        lf.lines().map(str::trim).collect::<Vec<_>>().join(" "),
    ] {
        assert_eq!(content_dependent_kv_fixture(&spelling)?, expected);
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_cancelled_prompt_replacement_restores_exact_kv_contents() -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let directory = tempfile::tempdir()?;
    for name in ["inference_metadata.yaml", "tokenizer.json"] {
        std::fs::copy(source.join(name), directory.path().join(name))?;
    }
    // This fixture's KV must depend on token content; its constant logits
    // alone cannot distinguish an overwritten prefix from the old state.
    let graph = content_dependent_kv_fixture(&std::fs::read_to_string(
        source.join("model.onnx.textproto"),
    )?)?;
    std::fs::write(directory.path().join("model.onnx.textproto"), graph)?;
    let mut engine = Engine::from_dir(
        directory.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?;
    let session = engine.create_session()?;
    let mut request = tiny_native_cold_request(false);
    request.options.max_new_tokens = 1;
    engine.generate_in_session(session, request.clone())?;
    let cache = || "past_key_values.0.key";
    let baseline = engine
        .native_session
        .as_ref()
        .unwrap()
        .host_present_kv(cache())
        .context("warm KV")?;
    assert_eq!(baseline.0, [0.0]);
    let memory = engine.governor.memory().clone();
    let used = || nxrt_memory_governor::MemoryGovernor::used(&memory, nxrt_memory_api::Tier::Host);
    let before = used();
    let mut append = engine.native_sessions[&session].tokens.to_vec();
    append.push(0);
    let append_turn = NativeDecoderTurnParticipant::admit(
        &mut engine,
        NativeSessionTarget::Conversation(session),
        &append,
    )?;
    assert!(matches!(
        &append_turn.baseline,
        NativeTurnBaseline::PreservedPrefix { .. }
    ));
    assert_eq!(used(), before, "an append must not copy the full KV cache");
    append_turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
    let snapshot_bytes = engine
        .native_session
        .as_mut()
        .unwrap()
        .past_snapshot_bytes()?;
    let replacement_turn = NativeDecoderTurnParticipant::admit(
        &mut engine,
        NativeSessionTarget::Conversation(session),
        &[1],
    )?;
    assert!(matches!(
        &replacement_turn.baseline,
        NativeTurnBaseline::Complete { .. }
    ));
    anyhow::ensure!(
        engine
            .native_session
            .as_ref()
            .unwrap()
            .inference_session()
            .host_tensor_allocator()?
            .host_payload_funding()
            .is_none(),
        "this legacy snapshot-quota fixture requires the ordinary Native target payload profile; add managed-payload charges explicitly when changing its resource profile"
    );
    let complete_charge = match &replacement_turn.baseline {
        NativeTurnBaseline::Complete { snapshot, _lease } => {
            assert_eq!(
                snapshot.bytes(),
                snapshot_bytes,
                "payload inventory semantics remain unchanged"
            );
            snapshot
                .retained_bytes()?
                .checked_sub(snapshot.bytes())
                .and_then(|descriptors| descriptors.checked_add(_lease.bytes()))
                .context("test complete snapshot charge overflow")?
        }
        _ => anyhow::bail!("replacement fixture requires a complete rollback boundary"),
    };
    assert_eq!(
        used(),
        before + complete_charge,
        "copied descriptors and the explicit legacy payload quota must exactly match actual Host charges before mutation"
    );

    replacement_turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
    assert_eq!(
        used(),
        before,
        "resolved turn must release its snapshot reservation"
    );
    let authority = GenerationControl::new();
    let cancellation = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancellation.cancel());
        }
        Ok(())
    });
    request.prompt = GeneratePrompt::TokenIds(vec![1]);
    request.options.max_new_tokens = 4;
    let error = engine
        .generate_in_session_with_control_callbacks(session, request, control, None, None)
        .expect_err("replacement must cancel before commit");
    assert!(
        error.downcast_ref::<GenerationCancelled>().is_some(),
        "{error:#}"
    );
    assert_eq!(
        engine
            .native_session
            .as_ref()
            .unwrap()
            .host_present_kv(cache())
            .context("restored KV")?,
        baseline,
        "rewinding length alone cannot restore bytes overwritten by prompt replacement"
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
fn compressed_native_engine(directory: &Path, prefix_reusable: bool) -> anyhow::Result<Engine> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-deepseek-v4-csa");
    for name in ["inference_metadata.yaml", "model.onnx.textproto"] {
        std::fs::copy(source.join(name), directory.join(name))?;
    }
    let metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(
        source.join("inference_metadata.yaml"),
    )?)?;
    let vocab_size = metadata["package"]["tokenizer"]["vocab_size"]
        .as_u64()
        .context("fixture vocabulary size")?;
    let vocab: serde_json::Map<String, serde_json::Value> = (0..vocab_size)
        .map(|token| (format!("t{token}"), serde_json::json!(token)))
        .collect();
    std::fs::write(
        directory.join("tokenizer.json"),
        serde_json::to_vec(&serde_json::json!({
            "version":"1.0", "truncation":null, "padding":null, "added_tokens":[], "normalizer":null,
            "pre_tokenizer":{"type":"Whitespace"}, "post_processor":null, "decoder":null,
            "model":{"type":"WordLevel", "vocab":vocab, "unk_token":"t0"}
        }))?,
    )?;
    if prefix_reusable {
        let path = directory.join("inference_metadata.yaml");
        let metadata = std::fs::read_to_string(&path)?;
        anyhow::ensure!(
            metadata.contains("prefix_reusable: false"),
            "compressed fixture must declare prefix-reuse authority"
        );
        std::fs::write(
            path,
            metadata.replace("prefix_reusable: false", "prefix_reusable: true"),
        )?;
    }
    Engine::from_dir(
        directory,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )
}

#[cfg(feature = "native-backend")]
#[test]
fn native_compressed_prompt_replacement_cancellation_restores_complete_state() -> anyhow::Result<()>
{
    let directory = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(directory.path(), false)?;
    let session = engine.create_session()?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2, 3, 4, 5, 6, 7]));
    request.options.max_new_tokens = 1;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    request.options.semantic_prefix_len = Some(4);
    engine.generate_in_session(session, request.clone())?;
    assert_eq!(
        engine.native_recurrent_prefix_stats.stores, 0,
        "complete rollback checkpoints must not override a package's prefix_reusable=false contract"
    );
    let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let tokens = engine.native_sessions[&session].tokens.clone();
    let authority = crate::GenerationControl::new();
    let cancel = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    request.prompt = GeneratePrompt::TokenIds(vec![1, 2, 3, 21, 22]);
    request.options.max_new_tokens = 2;
    let mut published = Vec::new();
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            request.clone(),
            control,
            None,
            Some(&mut |token| {
                published.push(token.token_id);
                Ok(())
            }),
        )
        .expect_err("compressed replacement must cancel at the semantic commit boundary");
    assert!(
        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
        "{error:#}"
    );
    assert!(published.is_empty());
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(tokens)[..]
    );
    let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(restored.len(), baseline.len());
    assert_eq!(
        restored.host_contents(),
        baseline.host_contents(),
        "all compressed records, cursors and partial carries must survive cancellation"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    assert_eq!(
        engine
            .generate_in_session(session, request.clone())?
            .token_ids
            .len(),
        2
    );
    assert_eq!(engine.generate(request.clone())?.token_ids.len(), 2);
    request.prompt = GeneratePrompt::TokenIds(vec![1, 2, 3, 31, 32]);
    assert_eq!(
        engine.generate(request)?.token_ids.len(),
        2,
        "stateless replacement must reset a non-reusable partial prefix, not attempt an invalid record rewind"
    );
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 0);
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_inplace_prompt_replacement_restores_complete_snapshot() -> anyhow::Result<()> {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-scalar-gqa");
    let mut engine = Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?;
    let session = engine.create_session()?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 1;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    engine.generate_in_session(session, request.clone())?;
    let native = engine.native_session.as_mut().unwrap();
    let baseline = native.snapshot_past()?;
    assert!(
        baseline.cpu_kv_snapshot().is_some(),
        "fixture must exercise an in-place backend"
    );
    let materialized = native.current_len();
    assert!(materialized > 0);
    let tokens = engine.native_sessions[&session].tokens.clone();
    let stamp = engine.native_sessions[&session].last_access;
    let authority = crate::GenerationControl::new();
    let cancel = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    let mut replacement = request.clone();
    replacement.prompt = GeneratePrompt::TokenIds(vec![1]);
    replacement.options.max_new_tokens = 4;
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            replacement.clone(),
            control,
            None,
            None,
        )
        .expect_err("cancelled replacement must abort");
    assert!(
        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
        "{error:#}"
    );
    let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(
        restored.cpu_kv_snapshot(),
        baseline.cpu_kv_snapshot(),
        "cancelled replacement must restore every live in-place KV row"
    );
    assert_eq!(
        engine.native_session.as_ref().unwrap().current_len(),
        materialized
    );
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(tokens)[..]
    );
    assert_eq!(engine.native_sessions[&session].last_access, stamp);
    assert_eq!(engine.scheduler.running_count(), 0);
    replacement.options.max_new_tokens = 1;
    assert_eq!(
        engine
            .generate_in_session(session, replacement)?
            .token_ids
            .len(),
        1
    );
    // Stateless requests own only a discardable implementation cache, so
    // replacing it must keep working even without conversation snapshots.
    assert_eq!(engine.generate(request.clone())?.token_ids.len(), 1);
    request.prompt = GeneratePrompt::TokenIds(vec![1]);
    assert_eq!(engine.generate(request)?.token_ids.len(), 1);
    Ok(())
}

#[cfg(feature = "native-backend")]
fn tiny_native_cold_request(speculative: bool) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 3;
    request.options.temperature = 0.0;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    if speculative {
        request.options.speculative_mode = Some(crate::SpeculativeMode::PromptLookup {
            ngram: 1,
            max_tokens: 2,
        });
    }
    request
}

#[cfg(feature = "native-backend")]
#[test]
fn prompt_progress_failure_does_not_publish_a_provisional_semantic_snapshot() -> anyhow::Result<()>
{
    use crate::pipeline::GenerationControl;
    let prompt = vec![1, 2, 3, 4, 5, 6, 7];
    for failure_at in [0, 3, prompt.len()] {
        let directory = tempfile::tempdir()?;
        let mut engine = compressed_native_engine(directory.path(), true)?;
        let session = engine.create_session()?;
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.clone()));
        request.options.max_new_tokens = 1;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        request.options.semantic_prefix_len = Some(3);
        let control = GenerationControl::new().with_prompt_progress(move |progress| {
            if progress.processed == failure_at {
                anyhow::bail!("injected semantic-prefix progress failure");
            }
            Ok(())
        });
        let error = engine
            .generate_in_session_with_tool_policy_callbacks(
                session,
                request.clone(),
                ToolCallPolicy::Disabled,
                Some(control),
                None,
                None,
            )
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("injected semantic-prefix progress failure"),
            "{error:#}"
        );
        assert_eq!(engine.session_token_count(session)?, 0);
        assert_eq!(engine.scheduler.running_count(), 0);
        assert_eq!(engine.native_recurrent_prefix_stats.stores, 0);
        let key = native_semantic_prefix_key(engine.native_session.as_ref().unwrap(), &prompt[..3]);
        assert!(
            engine
                .prefix_cache
                .lookup_snapshot::<NativePrefixSnapshot>(&key)
                .is_none(),
            "an aborted turn must not publish its provisional semantic prefix"
        );
        let retry = engine.generate_in_session(session, request)?;
        assert_eq!(retry.token_ids.len(), 1);
        assert_eq!(retry.prefix_cache_hit_len, 0);
        assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);
        assert!(
            engine
                .prefix_cache
                .lookup_snapshot::<NativePrefixSnapshot>(&key)
                .is_some()
        );
        engine.close_session(session)?;
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn prompt_progress_distinguishes_new_semantic_prefill_from_reused_snapshot() -> anyhow::Result<()> {
    use crate::pipeline::GenerationControl;
    use std::sync::{Arc, Mutex};
    let directory = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(directory.path(), true)?;
    assert!(engine.prefix_reuse_permitted());
    assert!(
        engine
            .native_session
            .as_ref()
            .unwrap()
            .has_recurrent_state()
    );
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2, 3, 4, 5, 6, 7]));
    request.options.max_new_tokens = 1;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.semantic_prefix_len = Some(3);
    let mut results = Vec::new();
    for reused in [false, true] {
        let session = engine.create_session()?;
        let updates = Arc::new(Mutex::new(Vec::new()));
        let sink = updates.clone();
        let control = GenerationControl::new().with_prompt_progress(move |progress| {
            sink.lock().unwrap().push(progress);
            Ok(())
        });
        let result = engine.generate_in_session_with_tool_policy_callbacks(
            session,
            request.clone(),
            ToolCallPolicy::Disabled,
            Some(control),
            None,
            None,
        )?;
        let updates = updates.lock().unwrap();
        assert_eq!(updates.len(), if reused { 2 } else { 3 });
        assert_eq!(updates[0].processed, if reused { 3 } else { 0 });
        for update in updates.iter() {
            assert_eq!(update.total, 7);
            assert_eq!(update.cache, if reused { 3 } else { 0 });
        }
        assert_eq!(updates.last().unwrap().processed, 7);
        if !reused {
            assert_eq!(updates[1].processed, 3);
            assert!(updates[1].elapsed > std::time::Duration::ZERO);
        }
        assert_eq!(result.prefix_cache_hit_len, if reused { 3 } else { 0 });
        let timing = result.timings.unwrap();
        assert_eq!(timing.cached_prompt_tokens, result.prefix_cache_hit_len);
        assert_eq!(timing.prompt_tokens, if reused { 4 } else { 7 });
        assert_eq!(timing.prompt_elapsed, updates.last().unwrap().elapsed);
        results.push(result.token_ids);
    }
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);
    assert_eq!(engine.native_recurrent_prefix_stats.hits, 1);
    assert_eq!(
        results[0], results[1],
        "restored record partial-carry state must match its freshly evaluated prefix"
    );
    let mut oracle = compressed_native_engine(directory.path(), true)?;
    request.options.semantic_prefix_len = None;
    assert_eq!(oracle.generate(request)?.token_ids, results[0]);
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_semantic_prefix_rejects_foreign_state_and_requires_exact_boundary() -> anyhow::Result<()>
{
    let directory = tempfile::tempdir()?;
    let mut source = compressed_native_engine(directory.path(), true)?;
    let mut destination = compressed_native_engine(directory.path(), true)?;
    let prompt = vec![1, 2, 3, 4, 5, 6, 7];
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.clone()));
    request.options.max_new_tokens = 1;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.semantic_prefix_len = Some(3);
    let source_owner = source.create_session()?;
    let expected = source
        .generate_in_session(source_owner, request.clone())?
        .token_ids;
    let key = native_semantic_prefix_key(source.native_session.as_ref().unwrap(), &prompt[..3]);
    let (_, foreign) = source
        .prefix_cache
        .lookup_snapshot::<NativePrefixSnapshot>(&key)
        .unwrap();
    destination.prefix_cache.insert_snapshot(&key, foreign);
    let target = destination.create_session()?;
    let error = destination
        .generate_in_session(target, request.clone())
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("original physical owner"),
        "{error:#}"
    );
    assert_eq!(destination.session_token_count(target)?, 0);
    assert_eq!(destination.native_recurrent_prefix_stats.hits, 0);

    request.options.semantic_prefix_len = Some(4);
    let result = destination.generate_in_session(target, request.clone())?;
    assert_eq!(
        result.prefix_cache_hit_len, 0,
        "three tokens cannot supply a four-token boundary"
    );
    assert_eq!(result.token_ids, expected);
    let peer = destination.create_session()?;
    let result = destination.generate_in_session(peer, request)?;
    assert_eq!(result.prefix_cache_hit_len, 4);
    assert_eq!(result.token_ids, expected);
    let mut different = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2, 0, 4, 5, 6, 7]));
    different.options.max_new_tokens = 1;
    different.options.greedy = true;
    different.options.stop_on_eos = false;
    different.options.semantic_prefix_len = Some(4);
    let peer = destination.create_session()?;
    assert_eq!(
        destination
            .generate_in_session(peer, different)?
            .prefix_cache_hit_len,
        0
    );
    assert_eq!(source.session_token_count(source_owner)?, prompt.len() + 1);
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn prompt_progress_observes_real_forwards_and_precedes_committed_output() -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationControl};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        for cold in [true, false] {
            let updates = Arc::new(Mutex::new(Vec::new()));
            let forward_seen = Arc::new(AtomicBool::new(false));
            let output_seen = Arc::new(AtomicBool::new(false));
            let seen = forward_seen.clone();
            let observed = updates.clone();
            let forwarded = forward_seen.clone();
            let published = output_seen.clone();
            let control = GenerationControl::new()
                .with_checkpoint(move |boundary| {
                    if boundary == GenerationBoundary::AfterDecoderForward {
                        seen.store(true, Ordering::SeqCst);
                    }
                    Ok(())
                })
                .with_prompt_progress(move |progress| {
                    assert!(!published.load(Ordering::SeqCst));
                    assert_eq!(
                        forwarded.load(Ordering::SeqCst),
                        progress.processed == progress.total
                    );
                    observed.lock().unwrap().push(progress);
                    Ok(())
                });
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
            request.options.max_new_tokens = 2;
            request.options.greedy = true;
            request.options.stop_on_eos = false;
            request.options.cold_start = cold;
            let mut callback = |_: crate::config::GenerateToken| {
                output_seen.store(true, Ordering::SeqCst);
                Ok(())
            };
            let result = engine.generate_with_tool_policy_callbacks(
                request,
                ToolCallPolicy::Disabled,
                Some(control),
                None,
                Some(&mut callback),
            )?;
            let updates = updates.lock().unwrap();
            assert_eq!(updates.len(), 2);
            assert_eq!(updates[0].total, 3);
            assert_eq!(updates[0].cache, result.prefix_cache_hit_len);
            assert_eq!(updates[0].processed, updates[0].cache);
            assert_eq!(updates[0].elapsed, std::time::Duration::ZERO);
            assert_eq!(updates[1].total, 3);
            assert_eq!(updates[1].cache, updates[0].cache);
            assert_eq!(updates[1].processed, 3);
            assert_eq!(updates[1].elapsed, result.timings.unwrap().prompt_elapsed);
            assert!(output_seen.load(Ordering::SeqCst));
        }
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn prompt_progress_observer_failures_abort_without_publishing_tokens_or_history()
-> anyhow::Result<()> {
    use crate::pipeline::GenerationControl;
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        for fail_after_forward in [false, true] {
            let mut engine = Engine::from_dir(
                &fixture,
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            let session = engine.create_session()?;
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
            request.options.max_new_tokens = 2;
            request.options.greedy = true;
            request.options.stop_on_eos = false;
            let control = GenerationControl::new().with_prompt_progress(move |progress| {
                if (progress.processed == progress.total) == fail_after_forward {
                    anyhow::bail!("injected prompt progress receiver failure");
                }
                Ok(())
            });
            let mut published = Vec::new();
            let mut callback = |token: crate::config::GenerateToken| {
                published.push(token.token_id);
                Ok(())
            };
            let error = engine
                .generate_in_session_with_tool_policy_callbacks(
                    session,
                    request.clone(),
                    ToolCallPolicy::Disabled,
                    Some(control),
                    None,
                    Some(&mut callback),
                )
                .unwrap_err();
            assert!(
                format!("{error:#}").contains("injected prompt progress receiver failure"),
                "{error:#}"
            );
            assert!(published.is_empty());
            assert_eq!(engine.session_token_count(session)?, 0);
            assert_eq!(engine.scheduler.running_count(), 0);
            assert_eq!(
                engine
                    .generate_in_session(session, request)?
                    .token_ids
                    .len(),
                2
            );
            engine.close_session(session)?;
        }
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn generation_timings_survive_commit_only_native_and_ort_publication() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        for cold in [true, false] {
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
            request.options.max_new_tokens = 3;
            request.options.greedy = true;
            request.options.stop_on_eos = false;
            request.options.cold_start = cold;
            let mut snapshots = Vec::new();
            let mut callback = |token: crate::config::GenerateToken| {
                snapshots.push(token.timings);
                Ok(())
            };
            let result = engine.generate_with_callback(request, Some(&mut callback))?;
            assert_eq!(snapshots.len(), 3);
            assert_eq!(snapshots.last().copied().flatten(), result.timings);
            for (index, sample) in snapshots.into_iter().enumerate() {
                let sample =
                    sample.context("ordinary decoder must preserve measured token timing")?;
                assert_eq!(sample.generated_tokens, index + 1);
                assert_eq!(sample.prompt_tokens + sample.cached_prompt_tokens, 3);
                assert!(!sample.prompt_elapsed.is_zero());
                assert!(!sample.generation_elapsed.is_zero());
                if cold {
                    assert_eq!(sample.cached_prompt_tokens, 0);
                }
            }
            let last = result.timings.unwrap();
            assert_eq!(last.cached_prompt_tokens, result.prefix_cache_hit_len);
        }
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn generation_cache_reports_materialized_retention_after_cold_and_warm_turns() -> anyhow::Result<()>
{
    let directory = tempfile::tempdir()?;
    let mut engine = native_prefill_content_engine(directory.path(), true)?;
    let mut request = tiny_native_cold_request(false);
    request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 2]);
    request.options.cold_start = true;
    let first = engine.generate(request.clone())?;
    assert_eq!(first.prefix_cache_hit_len, 0);
    assert_eq!(
        first.retained_cache_tokens,
        engine.native_session.as_ref().unwrap().current_len()
    );
    assert!(first.retained_cache_tokens > 0);
    let second = engine.generate(request.clone())?;
    assert_eq!(second.prefix_cache_hit_len, 0);
    assert_eq!(second.token_ids, first.token_ids);
    assert_eq!(second.retained_cache_tokens, first.retained_cache_tokens);
    assert!(engine.native_active_session.is_some());
    request.options.cold_start = false;
    let warm = engine.generate(request)?;
    assert!(warm.prefix_cache_hit_len > 0);
    assert_eq!(warm.token_ids, first.token_ids);
    assert_eq!(
        warm.retained_cache_tokens,
        engine.native_session.as_ref().unwrap().current_len()
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn request_cancellation_stops_cold_native_and_prompt_lookup_without_publication()
-> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
    for speculative in [false, true] {
        let mut engine = tiny_native_cold_engine()?;
        let mut request = tiny_native_cold_request(speculative);
        request.options.cold_start = true;
        let authority = GenerationControl::new();
        let cancellation = authority.clone();
        let boundary = if speculative {
            GenerationBoundary::BeforeWorkflowNode
        } else {
            GenerationBoundary::AfterDecoderForward
        };
        let control = authority.with_checkpoint(move |observed| {
            if observed == boundary {
                assert!(cancellation.cancel());
            }
            Ok(())
        });
        let mut published = Vec::new();
        let error = engine
            .generate_with_control_callbacks(
                request.clone(),
                control,
                None,
                Some(&mut |token| {
                    published.push(token.token_id);
                    Ok(())
                }),
            )
            .expect_err("cancelled cold generation must abort");
        assert!(
            error.downcast_ref::<GenerationCancelled>().is_some(),
            "{error:#}"
        );
        assert!(published.is_empty());
        assert_eq!(engine.scheduler.running_count(), 0);
        let actual = engine.generate(request.clone())?;
        let expected = tiny_native_cold_engine()?.generate(request)?;
        assert_eq!(
            actual.token_ids, expected.token_ids,
            "cancelled cold state leaked into retry"
        );
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
fn native_speculative_per_position_fixture(directory: &Path) -> anyhow::Result<Engine> {
    use nxrt_loader::proto::onnx::{self, AttributeProto, NodeProto, TensorProto};
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    for file in ["inference_metadata.yaml", "tokenizer.json"] {
        std::fs::copy(source.join(file), directory.join(file))?;
    }
    let mut model = onnx_std::textproto::from_textproto(&std::fs::read_to_string(
        source.join("model.onnx.textproto"),
    )?)?
    .to_proto()?;
    let graph = model.graph.as_mut().context("speculative fixture graph")?;
    let constant = graph
        .node
        .iter_mut()
        .find(|node| node.output == ["logits"])
        .context("fixture logits constant")?;
    constant.output = vec!["base_logits".into()];
    graph.initializer.push(TensorProto {
        name: "vocab_width".into(),
        dims: vec![1],
        data_type: onnx::tensor_proto::DataType::Int64 as i32,
        int64_data: vec![2],
        ..Default::default()
    });
    graph.node.extend([
        NodeProto {
            op_type: "Shape".into(),
            input: vec!["input_ids".into()],
            output: vec!["token_shape".into()],
            ..Default::default()
        },
        NodeProto {
            op_type: "Concat".into(),
            input: vec!["token_shape".into(), "vocab_width".into()],
            output: vec!["logits_shape".into()],
            attribute: vec![AttributeProto {
                name: "axis".into(),
                i: Some(0),
                r#type: onnx::attribute_proto::AttributeType::Int as i32,
                ..Default::default()
            }],
            ..Default::default()
        },
        NodeProto {
            op_type: "Expand".into(),
            input: vec!["base_logits".into(), "logits_shape".into()],
            output: vec!["logits".into()],
            ..Default::default()
        },
    ]);
    let output = graph
        .output
        .iter_mut()
        .find(|port| port.name == "logits")
        .context("fixture logits output")?;
    let Some(onnx::type_proto::Value::TensorType(tensor)) =
        output.r#type.as_mut().and_then(|kind| kind.value.as_mut())
    else {
        anyhow::bail!("fixture logits tensor type");
    };
    tensor.shape.as_mut().context("fixture logits shape")?.dim[1].value = Some(
        onnx::tensor_shape_proto::dimension::Value::DimParam("sequence".into()),
    );
    std::fs::write(
        directory.join("model.onnx.textproto"),
        onnx_std::textproto::to_textproto(&onnx_std::Model::from_proto(model)?)?,
    )?;
    // This authored graph emits per-row constants and appends exact cast
    // mask values to KV. It has no sequence reduction or mutable kernel;
    // every retained row is exactly the same under successive one-row calls.
    let metadata_path = directory.join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&metadata_path)?)?;
    metadata["model"]["target_verification"] =
        serde_yaml::Value::String("prefix_equivalent".into());
    std::fs::write(metadata_path, serde_yaml::to_string(&metadata)?)?;
    Engine::from_dir(
        directory,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
}

#[cfg(feature = "native-backend")]
#[test]
fn native_speculative_reporting_supports_sequential_last_only_rows_and_rejects_false_batch_proof()
-> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let mut request = tiny_native_cold_request(true);
    request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
    request.options.max_new_tokens = 8;
    let mut output = Vec::new();
    let actual = engine.generate_with_callback(
        request.clone(),
        Some(&mut |token| {
            output.push(token.token_id);
            Ok(())
        }),
    )?;
    let mut reference_request = request.clone();
    reference_request.options.speculative_mode = None;
    let expected = tiny_native_cold_engine()?.generate(reference_request)?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(output.as_slice(), actual.token_ids.as_ref());
    assert_eq!(actual.retained_cache_tokens, actual.token_ids.len() + 5 - 1);
    assert_eq!(engine.scheduler.running_count(), 0);

    // A deliberately false batched-row declaration must still reject the
    // real one-row graph before publishing any selected token.
    let mut engine = tiny_native_cold_engine()?;
    engine
        .native_session
        .as_mut()
        .context("Native target")?
        .declare_target_verification(nxrt_metadata::TargetVerification::PrefixEquivalent)?;
    output.clear();
    let error = engine
        .generate_with_callback(
            request.clone(),
            Some(&mut |token| {
                output.push(token.token_id);
                Ok(())
            }),
        )
        .unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("1 logits row(s) for 2 draft tokens"),
        "{message}"
    );
    assert!(message.contains("num_speculative_tokens=1"), "{message}");
    assert!(output.is_empty());
    assert_eq!(engine.scheduler.running_count(), 0);
    request.options.speculative_mode = None;
    assert_eq!(
        engine.generate(request.clone())?.token_ids,
        tiny_native_cold_engine()?.generate(request)?.token_ids
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_speculative_reporting_preserves_multi_token_counts_and_commit_only_delivery()
-> anyhow::Result<()> {
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };
    let directory = tempfile::tempdir()?;
    let mut engine = native_speculative_per_position_fixture(directory.path())?;
    let mut request = tiny_native_cold_request(true);
    request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
    request.options.max_new_tokens = 8;
    let updates = Arc::new(Mutex::new(Vec::new()));
    let published = Arc::new(AtomicBool::new(false));
    let progress = updates.clone();
    let publication = published.clone();
    let control = crate::GenerationControl::new().with_prompt_progress(move |update| {
        assert!(
            !publication.load(Ordering::SeqCst),
            "progress must precede committed output"
        );
        progress.lock().unwrap().push(update);
        Ok(())
    });
    let mut tokens = Vec::new();
    let result = engine.generate_with_control_callbacks(
        request.clone(),
        control,
        None,
        Some(&mut |token| {
            published.store(true, Ordering::SeqCst);
            tokens.push(token);
            Ok(())
        }),
    )?;
    assert!(engine.last_speculative_stats().multi_token_accepts > 0);
    assert_eq!(
        result.token_ids,
        native_speculative_per_position_fixture(directory.path())?
            .generate({
                request.options.speculative_mode = None;
                request
            })?
            .token_ids
    );
    assert_eq!(tokens.len(), 8);
    let updates = updates.lock().unwrap();
    assert_eq!(updates.len(), 2);
    assert_eq!(updates[0].processed, 0);
    assert_eq!(updates[1].processed, 5);
    for update in updates.iter() {
        assert_eq!(update.total, 5);
        assert_eq!(update.cache, 0);
    }
    let timing = result.timings.context("native speculative final timing")?;
    assert_eq!(timing.prompt_tokens, 5);
    assert_eq!(timing.cached_prompt_tokens, 0);
    assert_eq!(timing.generated_tokens, 8);
    assert_eq!(timing.speculative, Some(engine.last_speculative_stats()));
    assert!(timing.speculative.unwrap().proposed_tokens > 0);
    assert_eq!(timing.prompt_elapsed, updates[1].elapsed);
    assert!(!timing.prompt_elapsed.is_zero());
    assert!(!timing.generation_elapsed.is_zero());
    for (index, token) in tokens.iter().enumerate() {
        let sample = token.timings.context("native speculative token timing")?;
        assert_eq!(sample.generated_tokens, index + 1);
        let stats = sample
            .speculative
            .context("committed speculative counters")?;
        assert!(stats.proposed_tokens >= stats.accepted_tokens);
        assert!(stats.proposed_tokens <= timing.speculative.unwrap().proposed_tokens);
        if index > 0 {
            let previous = tokens[index - 1].timings.unwrap().speculative.unwrap();
            assert!(stats.proposed_tokens >= previous.proposed_tokens);
            assert!(stats.accepted_tokens >= previous.accepted_tokens);
        }
        assert_eq!(sample.prompt_elapsed, timing.prompt_elapsed);
        if index > 0 {
            assert!(
                sample.generation_elapsed >= tokens[index - 1].timings.unwrap().generation_elapsed
            );
        }
    }
    assert_eq!(tokens.last().unwrap().timings, result.timings);
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_speculative_reporting_failures_and_phase_cancellation_abort_without_output()
-> anyhow::Result<()> {
    for at in [0, 3] {
        for cancel in [false, true] {
            let mut engine = tiny_native_cold_engine()?;
            let mut request = tiny_native_cold_request(true);
            request.prompt = GeneratePrompt::TokenIds(vec![1, 1, 1]);
            let authority = crate::GenerationControl::new();
            let cancellation = authority.clone();
            let control = authority.with_prompt_progress(move |update| {
                if update.processed == at {
                    if cancel {
                        cancellation.cancel();
                    } else {
                        anyhow::bail!("injected speculative progress failure");
                    }
                }
                Ok(())
            });
            let mut output = Vec::new();
            let error = engine
                .generate_with_control_callbacks(
                    request.clone(),
                    control,
                    None,
                    Some(&mut |token| {
                        output.push(token);
                        Ok(())
                    }),
                )
                .unwrap_err();
            assert!(output.is_empty());
            assert_eq!(engine.scheduler.running_count(), 0);
            if cancel {
                assert!(
                    error.downcast_ref::<crate::GenerationCancelled>().is_some(),
                    "{error:#}"
                );
            } else {
                assert!(format!("{error:#}").contains("injected speculative progress failure"));
            }
            let retry = engine.generate(request.clone())?;
            let clean = tiny_native_cold_engine()?.generate(request)?;
            assert_eq!(retry.token_ids, clean.token_ids);
            assert_eq!(
                retry.timings.unwrap().speculative,
                clean.timings.unwrap().speculative
            );
        }
    }
    for boundary in [
        crate::GenerationBoundary::AfterProposer,
        crate::GenerationBoundary::AfterVerifier,
    ] {
        let mut engine = tiny_native_cold_engine()?;
        let authority = crate::GenerationControl::new();
        let cancellation = authority.clone();
        let control = authority.with_checkpoint(move |at| {
            if at == boundary {
                cancellation.cancel();
            }
            Ok(())
        });
        let mut output = Vec::new();
        let mut request = tiny_native_cold_request(true);
        request.prompt = GeneratePrompt::TokenIds(vec![1, 1, 1]);
        let error = engine
            .generate_with_control_callbacks(
                request.clone(),
                control,
                None,
                Some(&mut |token| {
                    output.push(token);
                    Ok(())
                }),
            )
            .unwrap_err();
        assert!(
            error.downcast_ref::<crate::GenerationCancelled>().is_some(),
            "{error:#}"
        );
        assert!(output.is_empty());
        assert_eq!(engine.scheduler.running_count(), 0);
        let retry = engine.generate(request.clone())?;
        let clean = tiny_native_cold_engine()?.generate(request)?;
        assert_eq!(retry.token_ids, clean.token_ids);
        assert_eq!(
            retry.timings.unwrap().speculative,
            clean.timings.unwrap().speculative
        );
    }
    Ok(())
}

/// The callback the server passes here emits `DriverEvent::Token`
/// immediately. Both routes must therefore retain all callback payloads
/// until their native turn has committed.
#[cfg(feature = "native-backend")]
#[test]
fn cold_native_and_prompt_lookup_flush_staged_tokens_once_in_order() -> anyhow::Result<()> {
    for (route, speculative) in [("cold native", false), ("native prompt lookup", true)] {
        let mut engine = tiny_native_cold_engine()?;
        let request = tiny_native_cold_request(speculative);
        let mut observed = Vec::new();
        let mut callback = |token: crate::GenerateToken| -> anyhow::Result<()> {
            observed.push(token.token_id);
            Ok(())
        };

        let result = engine.generate_with_callback(request, Some(&mut callback))?;
        assert_eq!(
            observed, result.token_ids,
            "{route} must flush each committed staged token once and in order"
        );
        assert_eq!(
            observed.len(),
            result.token_ids.len(),
            "{route} must neither omit nor duplicate a staged token"
        );
    }
    Ok(())
}

/// A one-token staging limit injects an error only after the first native
/// token has been selected and buffered. It exercises the same public cold
/// route the server calls, whose callback directly publishes token events.
#[cfg(feature = "native-backend")]
#[test]
fn cold_native_and_prompt_lookup_abort_after_staging_without_publishing_tokens()
-> anyhow::Result<()> {
    for (route, speculative) in [("cold native", false), ("native prompt lookup", true)] {
        let mut engine = tiny_native_cold_engine()?;
        let request = tiny_native_cold_request(speculative);
        let mut externally_published = Vec::new();
        let mut callback = |token: crate::GenerateToken| -> anyhow::Result<()> {
            externally_published.push(token.token_id);
            Ok(())
        };

        let error = with_native_output_stage_limit_for_test(1, || {
            engine.generate_with_callback(request.clone(), Some(&mut callback))
        })
        .expect_err("{route} must fail when its second staged token exceeds the test limit");
        let message = format!("{error:#}");
        assert!(
            message.contains("output staging exhausted its 1-token admission after buffering 1"),
            "{route} must fail after staging token one, got: {message}"
        );
        assert!(
            externally_published.is_empty(),
            "{route} must not publish a DriverEvent::Token-shaped callback from an aborted turn"
        );
        assert_eq!(
            engine.native_active_session, None,
            "{route} must restore the cold native-session baseline"
        );
        assert_eq!(
            engine
                .native_session
                .as_ref()
                .expect("native engine owns its decode session")
                .current_len(),
            0,
            "{route} must restore the cold native decoder baseline"
        );

        let mut retry_events = Vec::new();
        let mut retry_callback = |token: crate::GenerateToken| -> anyhow::Result<()> {
            retry_events.push(token.token_id);
            Ok(())
        };
        let retry = engine.generate_with_callback(request.clone(), Some(&mut retry_callback))?;
        let mut control = tiny_native_cold_engine()?;
        let expected = control.generate(request)?;
        assert_eq!(
            retry.token_ids, expected.token_ids,
            "{route} retry after an aborted staged turn must be deterministic"
        );
        assert_eq!(
            retry_events, retry.token_ids,
            "{route} retry must publish only its committed stream"
        );
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_poison_is_generation_scoped_and_siblings_keep_dispatching() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let poisoned = engine.create_session()?;
    let sibling = engine.create_session()?;
    let poisoned_identity = engine.ensure_native_session_dispatchable(poisoned)?;
    assert!(poison_native_generation(
        &mut engine.native_sessions,
        poisoned_identity,
        "synthetic rollback failure".to_string(),
    ));

    let request = tiny_native_cold_request(false);
    let sibling_result = engine.generate_in_session(sibling, request.clone())?;
    assert!(!sibling_result.token_ids.is_empty());
    assert_eq!(engine.native_active_session, Some(sibling));
    let sibling_tokens = engine.native_sessions[&sibling].tokens.clone();
    let sibling_access = engine.native_sessions[&sibling].last_access;
    let access_counter = engine.native_access_counter;
    let speculative_stats = engine.last_speculative_stats;
    let connector_stats = engine.connector.stats().clone();

    let refusal = engine
        .generate_in_session(poisoned, request.clone())
        .expect_err("the poisoned logical generation must fail closed");
    let refusal = format!("{refusal:#}");
    assert!(
        refusal.contains(&format!(
            "native logical session {poisoned} generation 1 is poisoned"
        )) && refusal.contains("reset the session"),
        "poison refusal must name the exact repair: {refusal}"
    );
    assert_eq!(engine.native_active_session, Some(sibling));
    assert_eq!(
        &(engine.native_sessions[&sibling].tokens)[..],
        &(sibling_tokens)[..]
    );
    assert_eq!(engine.native_sessions[&sibling].last_access, sibling_access);
    assert_eq!(engine.native_access_counter, access_counter);
    assert_eq!(engine.last_speculative_stats, speculative_stats);
    assert_eq!(engine.connector.stats(), &connector_stats);

    engine.reset_session(poisoned)?;
    let reset = &engine.native_sessions[&poisoned];
    assert_eq!(reset.generation, 2);
    assert!(reset.poison.is_none());
    assert!(reset.tokens.is_empty());
    assert_eq!(
        &(engine.native_sessions[&sibling].tokens)[..],
        &(sibling_tokens)[..]
    );
    let recovered = engine.generate_in_session(poisoned, request)?;
    assert!(!recovered.token_ids.is_empty());
    assert_eq!(engine.native_active_session, Some(poisoned));

    assert!(
        !poison_native_generation(
            &mut engine.native_sessions,
            poisoned_identity,
            "stale generation".to_string(),
        ),
        "a stale generation must not poison the reset session"
    );
    assert!(engine.native_sessions[&poisoned].poison.is_none());

    engine.close_session(poisoned)?;
    assert!(!engine.native_sessions.contains_key(&poisoned));
    assert!(engine.native_sessions.contains_key(&sibling));
    assert!(engine.close_session(poisoned).is_err());

    for cycle in 0..64 {
        let id = engine.create_session()?;
        let identity = engine.ensure_native_session_dispatchable(id)?;
        assert!(poison_native_generation(
            &mut engine.native_sessions,
            identity,
            format!("cycle {cycle}"),
        ));
        engine.close_session(id)?;
        assert_eq!(
            engine.native_sessions.len(),
            1,
            "poison tombstones must leave with their logical session"
        );
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn failed_active_turn_poisons_only_its_logical_generation() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let failed = engine.create_session()?;
    let sibling = engine.create_session()?;
    engine.generate_in_session(failed, tiny_native_cold_request(false))?;
    assert_eq!(engine.native_active_session, Some(failed));

    let mut append = tiny_native_cold_request(false);
    let mut prompt = engine.native_sessions[&failed].tokens.as_slice().to_vec();
    prompt.push(0);
    append.prompt = GeneratePrompt::TokenIds(prompt);
    engine
        .native_session
        .as_mut()
        .context("native decoder")?
        .fail_rewind_after_for_test(0);
    let failure =
        with_native_output_stage_limit_for_test(1, || engine.generate_in_session(failed, append))
            .expect_err("the active turn's rollback must hit the injected rewind failure");
    let failure = format!("{failure:#}");
    assert!(
        failure.contains("injected native decoder rewind failure")
            && failure.contains(&format!(
                "logical session {failed} generation 1 was poisoned and detached"
            )),
        "failed rollback must identify the exact logical generation: {failure}"
    );
    assert_eq!(engine.native_active_session, None);
    assert!(
        engine.native_sessions[&failed]
            .poison
            .as_deref()
            .is_some_and(|reason| reason.contains("injected native decoder rewind failure"))
    );

    let sibling_result = engine.generate_in_session(sibling, tiny_native_cold_request(false))?;
    assert!(!sibling_result.token_ids.is_empty());
    assert_eq!(engine.native_active_session, Some(sibling));
    let sibling_tokens = engine.native_sessions[&sibling].tokens.clone();
    let sibling_access = engine.native_sessions[&sibling].last_access;
    let access_counter = engine.native_access_counter;
    let refusal = engine
        .generate_in_session(failed, tiny_native_cold_request(false))
        .expect_err("the poisoned generation must refuse a retry before mutation");
    assert!(format!("{refusal:#}").contains(&format!(
        "native logical session {failed} generation 1 is poisoned"
    )));
    assert_eq!(engine.native_active_session, Some(sibling));
    assert_eq!(
        &(engine.native_sessions[&sibling].tokens)[..],
        &(sibling_tokens)[..]
    );
    assert_eq!(engine.native_sessions[&sibling].last_access, sibling_access);
    assert_eq!(engine.native_access_counter, access_counter);

    engine.reset_session(failed)?;
    assert_eq!(engine.native_sessions[&failed].generation, 2);
    assert!(engine.native_sessions[&failed].poison.is_none());
    let retry = engine.generate_in_session(failed, tiny_native_cold_request(false))?;
    assert!(!retry.token_ids.is_empty());
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_reset_and_close_publish_only_after_physical_retirement() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let session = engine.create_session()?;
    engine.native_default_session = Some(session);
    engine.generate_in_session(session, tiny_native_cold_request(false))?;
    assert_eq!(engine.native_active_session, Some(session));

    let before_tokens = engine.native_sessions[&session].tokens.clone();
    let before_generation = engine.native_sessions[&session].generation;
    let before_access = engine.native_sessions[&session].last_access;
    let before_counter = engine.native_access_counter;
    engine
        .native_session
        .as_mut()
        .context("native decoder")?
        .fail_next_reset_for_test();
    let reset = engine
        .reset_session(session)
        .expect_err("injected physical reset must abort logical reset");
    assert!(
        format!("{reset:#}").contains("injected native decoder reset failure"),
        "reset error must retain its physical cause: {reset:#}"
    );
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(before_tokens)[..]
    );
    assert_eq!(
        engine.native_sessions[&session].generation,
        before_generation
    );
    assert_eq!(engine.native_sessions[&session].last_access, before_access);
    assert_eq!(engine.native_access_counter, before_counter);
    assert_eq!(engine.native_active_session, Some(session));
    assert_eq!(engine.native_default_session, Some(session));

    engine.reset_session(session)?;
    assert!(engine.native_sessions[&session].tokens.is_empty());
    assert_eq!(
        engine.native_sessions[&session].generation,
        before_generation + 1
    );
    assert_eq!(engine.native_active_session, None);
    assert_eq!(engine.native_default_session, Some(session));
    engine.reset_session(session)?;
    assert_eq!(
        engine.native_sessions[&session].generation,
        before_generation + 2,
        "repeated reset starts another clean, defined generation"
    );

    engine.generate_in_session(session, tiny_native_cold_request(false))?;
    let before_close_tokens = engine.native_sessions[&session].tokens.clone();
    let before_close_generation = engine.native_sessions[&session].generation;
    let before_close_access = engine.native_sessions[&session].last_access;
    let before_close_counter = engine.native_access_counter;
    engine
        .native_session
        .as_mut()
        .context("native decoder")?
        .fail_next_reset_for_test();
    let close = engine
        .close_session(session)
        .expect_err("injected physical retirement must abort logical close");
    assert!(
        format!("{close:#}").contains("injected native decoder reset failure"),
        "close error must retain its physical cause: {close:#}"
    );
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(before_close_tokens)[..]
    );
    assert_eq!(
        engine.native_sessions[&session].generation,
        before_close_generation
    );
    assert_eq!(
        engine.native_sessions[&session].last_access,
        before_close_access
    );
    assert_eq!(engine.native_access_counter, before_close_counter);
    assert_eq!(engine.native_active_session, Some(session));
    assert_eq!(engine.native_default_session, Some(session));

    engine.close_session(session)?;
    assert!(!engine.native_sessions.contains_key(&session));
    assert_eq!(engine.native_active_session, None);
    assert_eq!(engine.native_default_session, None);
    assert!(engine.close_session(session).is_err());
    Ok(())
}

fn prefill_request(tokens: &[TokenId]) -> PrefillRequest {
    PrefillRequest {
        prompt: GeneratePrompt::TokenIds(tokens.to_vec()),
        max_context: None,
        cold_start: false,
    }
}

#[test]
fn generation_cache_prioritized_result_captures_committed_session_state() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            ..Default::default()
        },
    )?;
    let session_id = engine.create_session()?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
    request.options.max_new_tokens = 2;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    let results = engine.drive_prioritized_requests(vec![PrioritizedGenerateRequest {
        session_id,
        request,
        priority: Priority::Normal,
    }])?;
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].result.prefix_cache_hit_len, 0);
    let timing = results[0]
        .result
        .timings
        .context("prioritized decoder timing")?;
    assert_eq!(timing.prompt_tokens, 3);
    assert_eq!(timing.generated_tokens, 2);
    assert!(!timing.prompt_elapsed.is_zero());
    let state = &engine.sessions[&session_id];
    assert!(state.kv_token_count >= 3);
    assert_eq!(
        results[0].result.retained_cache_tokens,
        state.kv_token_count
    );
    engine.close_session(session_id)?;
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn prompt_only_progress_reports_actual_work_without_observer_time_or_generated_tokens()
-> anyhow::Result<()> {
    use std::sync::{Arc, Mutex};
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        for cold in [true, false] {
            let updates = Arc::new(Mutex::new(Vec::new()));
            let sink = updates.clone();
            let control = crate::GenerationControl::new().with_prompt_progress(move |progress| {
                sink.lock().unwrap().push(progress);
                // Observer work is not model work and must not enter the
                // accumulated execution time reported by later updates.
                std::thread::sleep(std::time::Duration::from_millis(20));
                Ok(())
            });
            let mut request = prefill_request(&[2, 4, 3]);
            request.cold_start = cold;
            let result = engine.prefill_with_callbacks(request, Some(control), None)?;
            let updates = updates.lock().unwrap();
            assert_eq!(updates.len(), 2);
            let cache = if cold {
                0
            } else if backend == EngineDecodeBackend::Native {
                3
            } else {
                2
            };
            assert_eq!(result.prefix_cache_hit_len, cache);
            assert_eq!(result.timings.cached_prompt_tokens, cache);
            assert_eq!(result.timings.prompt_tokens, 3 - cache);
            assert_eq!(result.timings.generated_tokens, 0);
            assert_eq!(result.timings.generation_elapsed, std::time::Duration::ZERO);
            assert_eq!(updates[0].processed, cache);
            assert_eq!(updates[0].elapsed, std::time::Duration::ZERO);
            assert_eq!(updates[1].processed, 3);
            assert_eq!(updates[1].elapsed, result.timings.prompt_elapsed);
            for progress in updates.iter() {
                assert_eq!(progress.total, 3);
                assert_eq!(progress.cache, cache);
            }
            if cache == 3 {
                assert_eq!(result.timings.prompt_elapsed, std::time::Duration::ZERO);
            } else {
                assert!(!result.timings.prompt_elapsed.is_zero());
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn prompt_only_progress_observer_error_or_cancel_never_publishes_provisional_cache()
-> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        for at in [0, 3] {
            for cancel in [false, true] {
                let mut engine = Engine::from_dir(
                    &fixture,
                    EngineConfig {
                        decode_backend: backend,
                        native_device: Some(crate::NativeDecodeDevice::Cpu),
                        ..Default::default()
                    },
                )?;
                let authority = crate::GenerationControl::new();
                let cancellation = authority.clone();
                let control = authority.with_prompt_progress(move |progress| {
                    if progress.processed == at {
                        if cancel {
                            cancellation.cancel();
                        } else {
                            anyhow::bail!("injected prompt-only progress failure");
                        }
                    }
                    Ok(())
                });
                let error = engine
                    .prefill_with_callbacks(prefill_request(&[2, 4, 3]), Some(control), None)
                    .unwrap_err();
                if cancel {
                    assert!(
                        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
                        "{error:#}"
                    );
                } else {
                    assert!(format!("{error:#}").contains("injected prompt-only progress failure"));
                }
                assert_eq!(engine.scheduler.running_count(), 0);
                let result = engine.prefill(prefill_request(&[2, 4, 3]))?;
                assert_eq!(
                    result.prefix_cache_hit_len, 0,
                    "failed work must be recomputed: {backend:?}, {at}, {cancel}"
                );
                assert_eq!(result.retained_cache_tokens, 3);
            }
        }
    }
    Ok(())
}

#[test]
fn prompt_only_prefill_publishes_real_ort_cache_without_output() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: crate::EngineDecodeBackend::Ort,
            ..EngineConfig::default()
        },
    )?;
    let prompt = [2, 4, 3];
    let result = engine.prefill(prefill_request(&prompt))?;
    assert_eq!(
        result,
        PrefillResult {
            timings: result.timings,
            prompt_tokens: 3,
            prefix_cache_hit_len: 0,
            retained_cache_tokens: 3,
        }
    );
    assert!(
        engine.sessions.is_empty(),
        "ephemeral prefill session must be closed"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    assert_eq!(
        engine
            .prefix_cache
            .lookup_snapshot::<OrtPrefixSnapshot>(&prompt)
            .unwrap()
            .0,
        3,
        "the real evaluated KV must outlive its ephemeral session"
    );
    let snapshot = engine
        .prefix_cache
        .lookup_snapshot::<OrtPrefixSnapshot>(&prompt)
        .unwrap()
        .1;
    assert!(
        snapshot
            .tensors
            .iter()
            .any(|tensor| tensor.bytes.iter().any(|&byte| byte != 0)),
        "this fixture must expose nonzero computed KV bytes"
    );
    // A cache hit must install actual physical state, not just publish a
    // token-match count. No forward is executed by this preparation call.
    let inspection = engine.create_session()?;
    let mut state = engine.sessions.remove(&inspection).unwrap();
    assert_eq!(
        engine.prepare_session_prefix(inspection, &mut state, &prompt)?,
        2
    );
    assert_eq!(state.decode_state.runner_len(), 2);
    let restored = state.decode_state.export_runner_kv()?;
    assert!(!restored.is_empty());
    for (name, tensor) in restored {
        let source = snapshot
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .unwrap();
        assert_eq!(tensor.dtype(), source.dtype);
        let mut strides = vec![1usize; source.shape.len()];
        for axis in (0..strides.len() - 1).rev() {
            strides[axis] = strides[axis + 1] * source.shape[axis + 1] as usize;
        }
        let size = source.dtype.byte_size();
        let mut expected = Vec::new();
        for mut linear in 0..tensor.numel() {
            let mut offset = 0;
            for (axis, &extent) in tensor.shape().iter().enumerate().rev() {
                offset += (linear % extent as usize) * strides[axis];
                linear /= extent as usize;
            }
            expected.extend_from_slice(&source.bytes[offset * size..(offset + 1) * size]);
        }
        assert_eq!(
            tensor.to_raw_bytes()?,
            expected,
            "restored physical KV for {name}"
        );
    }
    engine.sessions.insert(inspection, state);
    engine.close_session(inspection)?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.to_vec()));
    request.options.max_new_tokens = 2;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    let generated = engine.generate(request.clone())?;
    assert!(generated.prefix_cache_hit_len > 0);
    assert!(generated.retained_cache_tokens >= prompt.len());
    let mut cold = request.clone();
    cold.options.cold_start = true;
    let cold_result = engine.generate(cold)?;
    assert_eq!(cold_result.prefix_cache_hit_len, 0);
    assert!(cold_result.retained_cache_tokens >= prompt.len());
    assert_eq!(cold_result.token_ids, generated.token_ids);
    assert!(engine.generate(request.clone())?.prefix_cache_hit_len > 0);
    let oracle = Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: crate::EngineDecodeBackend::Ort,
            ..EngineConfig::default()
        },
    )?
    .generate(request)?;
    assert_eq!(generated.token_ids, oracle.token_ids);
    assert_eq!(generated.text, oracle.text);
    Ok(())
}

#[test]
fn prompt_only_prefill_honors_declared_no_prefix_reuse() -> anyhow::Result<()> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let directory = tempfile::tempdir()?;
    for name in ["model.onnx.textproto", "tokenizer.json"] {
        std::fs::copy(source.join(name), directory.path().join(name))?;
    }
    let metadata = std::fs::read_to_string(source.join("inference_metadata.yaml"))?
        .replace("prefix_reusable: true", "prefix_reusable: false");
    std::fs::write(directory.path().join("inference_metadata.yaml"), metadata)?;
    let mut engine = Engine::from_dir(
        directory.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            ..EngineConfig::default()
        },
    )?;
    let prompt = [2, 4, 3];
    engine.prefill(prefill_request(&prompt))?;
    assert!(
        engine
            .prefix_cache
            .lookup_snapshot::<OrtPrefixSnapshot>(&prompt)
            .is_none()
    );
    assert_eq!(
        engine
            .prefill(prefill_request(&prompt))?
            .prefix_cache_hit_len,
        0
    );
    Ok(())
}

#[test]
fn prompt_only_prefill_cache_restore_budget_shortfall_recomputes_honestly() -> anyhow::Result<()> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &source,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            ..EngineConfig::default()
        },
    )?;
    let prompt = [2, 4, 3];
    engine.prefill(prefill_request(&prompt))?;
    let memory = engine.governor.memory();
    let available =
        nxrt_memory_governor::MemoryGovernor::available(memory, nxrt_memory_api::Tier::Host);
    let _pressure = nxrt_memory_governor::MemoryGovernor::reserve(
        memory,
        nxrt_memory_api::Tier::Host,
        available,
        Holder::OrtPrefixSnapshot.role(),
        Holder::OrtPrefixSnapshot.id(),
    )?;
    let result = engine.prefill(prefill_request(&prompt))?;
    assert_eq!(result.prefix_cache_hit_len, 0);
    assert_eq!(result.prompt_tokens, prompt.len());
    assert_eq!(engine.scheduler.running_count(), 0);
    Ok(())
}

#[test]
fn prompt_only_prefill_cold_start_resets_connector_request_counters() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            kv_connector: KvConnectorConfig {
                backend: KvConnectorBackend::LocalTiered(nxrt_kv::LocalTieredConfig {
                    chunk_size: 2,
                    page_size: 2,
                    ..Default::default()
                }),
                chunk_size: 2,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let mut request = prefill_request(&[2, 4, 3, 5]);
    engine.prefill(request.clone())?;
    assert!(engine.last_connector_stats().stores > 0);
    request.cold_start = true;
    engine.prefill(request.clone())?;
    let first_cold = engine.last_connector_stats();
    assert_eq!(first_cold.lookups, 0);
    engine.prefill(request)?;
    assert_eq!(engine.last_connector_stats(), first_cold);
    Ok(())
}

#[test]
fn cancelled_prompt_only_prefill_restores_ort_and_does_not_publish_prefix() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            ..EngineConfig::default()
        },
    )?;
    let prompt = [2, 4, 3];
    let authority = crate::GenerationControl::new();
    let cancel = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let error = engine
        .prefill_with_callbacks(prefill_request(&prompt), Some(control), None)
        .unwrap_err();
    assert!(
        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
        "{error:#}"
    );
    assert!(
        engine
            .prefix_cache
            .lookup_snapshot::<OrtPrefixSnapshot>(&prompt)
            .is_none()
    );
    assert!(engine.sessions.is_empty());
    assert_eq!(engine.scheduler.running_count(), 0);
    assert_eq!(
        engine
            .prefill(prefill_request(&prompt))?
            .prefix_cache_hit_len,
        0
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
fn native_prefill_content_engine(directory: &Path, reusable: bool) -> anyhow::Result<Engine> {
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let metadata = std::fs::read_to_string(source.join("inference_metadata.yaml"))?;
    let metadata = if reusable {
        metadata
    } else {
        anyhow::ensure!(
            metadata.contains("prefix_reusable: true"),
            "fixture must declare its reuse policy"
        );
        metadata.replace("prefix_reusable: true", "prefix_reusable: false")
    };
    std::fs::write(directory.join("inference_metadata.yaml"), metadata)?;
    std::fs::copy(
        source.join("tokenizer.json"),
        directory.join("tokenizer.json"),
    )?;
    std::fs::write(
        directory.join("model.onnx.textproto"),
        content_dependent_kv_fixture(&std::fs::read_to_string(
            source.join("model.onnx.textproto"),
        )?)?,
    )?;
    Engine::from_dir(
        directory,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
}
#[cfg(feature = "native-backend")]
#[test]
fn prompt_only_prefill_native_cache_reuses_real_kv_and_recomputes_changed_suffixes()
-> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let mut engine = native_prefill_content_engine(directory.path(), true)?;
    for (tokens, expected, cold) in [
        (vec![4, 5, 6], 0, false),
        (vec![4, 5, 6], 3, false),
        (vec![4, 5, 6, 7, 8], 3, false),
        (vec![4, 5, 9, 10], 2, false),
        (vec![4, 5], 2, false),
        (vec![11, 12, 13], 0, false),
        (vec![11, 12, 13], 0, true),
        (vec![14; 16], 0, false),
        (vec![14; 16], 16, false),
    ] {
        let mut request = prefill_request(&tokens);
        request.cold_start = cold;
        let result = engine.prefill(request.clone())?;
        assert_eq!(result.prompt_tokens, tokens.len());
        assert_eq!(result.retained_cache_tokens, tokens.len());
        assert_eq!(
            result.prefix_cache_hit_len, expected,
            "{tokens:?}, cold={cold}"
        );
        let mut oracle = Engine::from_dir(
            directory.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        request.cold_start = true;
        oracle.prefill(request)?;
        for port in ["past_key_values.0.key", "past_key_values.0.value"] {
            let actual = engine
                .native_session
                .as_ref()
                .unwrap()
                .host_present_kv(port)
                .context("materialized native prefill KV")?;
            let expected = oracle
                .native_session
                .as_ref()
                .unwrap()
                .host_present_kv(port)
                .context("cold prefill oracle KV")?;
            assert_eq!(actual, expected, "physical KV {port} for {tokens:?}");
        }
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            tokens.len()
        );
        assert_eq!(engine.scheduler.running_count(), 0);
    }
    Ok(())
}
#[cfg(feature = "native-backend")]
#[test]
fn prompt_only_prefill_native_cache_honors_policy_and_does_not_reset_a_full_hit()
-> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let mut engine = native_prefill_content_engine(directory.path(), false)?;
    for _ in 0..2 {
        assert_eq!(
            engine
                .prefill(prefill_request(&[4, 5, 6]))?
                .prefix_cache_hit_len,
            0
        );
    }
    let directory = tempfile::tempdir()?;
    let mut engine = native_prefill_content_engine(directory.path(), true)?;
    let request = prefill_request(&[4, 5, 6]);
    engine.prefill(request.clone())?;
    engine
        .native_session
        .as_mut()
        .unwrap()
        .fail_next_reset_for_test();
    assert_eq!(engine.prefill(request.clone())?.prefix_cache_hit_len, 3);
    let mut cold = request.clone();
    cold.cold_start = true;
    let error = engine.prefill(cold).unwrap_err();
    assert!(
        format!("{error:#}").contains("injected native decoder reset failure"),
        "{error:#}"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    assert_eq!(engine.prefill(request)?.prefix_cache_hit_len, 3);
    let other = engine.create_session()?;
    let mut generation = GenerateRequest::new(GeneratePrompt::TokenIds(vec![4, 5, 6]));
    generation.options.max_new_tokens = 1;
    generation.options.temperature = 0.0;
    generation.options.stop_on_eos = false;
    engine.generate_in_session(other, generation)?;
    let other_history = engine.native_sessions[&other].tokens.clone();
    assert_eq!(engine.native_active_session, Some(other));
    assert_eq!(
        engine
            .prefill(prefill_request(&[4, 5, 6]))?
            .prefix_cache_hit_len,
        0,
        "matching logical tokens owned by another physical session cannot count as reuse"
    );
    assert_eq!(
        &(engine.native_sessions[&other].tokens)[..],
        &(other_history)[..]
    );
    assert_eq!(
        engine
            .prefill(prefill_request(&[4, 5, 6]))?
            .prefix_cache_hit_len,
        3
    );
    Ok(())
}
#[cfg(feature = "native-backend")]
#[test]
fn prompt_only_prefill_retains_exact_native_prompt_and_cancellation_is_atomic() -> anyhow::Result<()>
{
    let mut engine = tiny_native_cold_engine()?;
    let prompt = [0, 0, 0];
    let result = engine.prefill(prefill_request(&prompt))?;
    assert_eq!(result.prompt_tokens, prompt.len());
    let session = engine.native_default_session.unwrap();
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(prompt)[..]
    );
    assert_eq!(
        engine.native_session.as_ref().unwrap().current_len(),
        prompt.len()
    );
    let access = engine.native_sessions[&session].last_access;
    let authority = crate::GenerationControl::new();
    let cancel = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let error = engine
        .prefill_with_callbacks(prefill_request(&[0, 0]), Some(control), None)
        .unwrap_err();
    assert!(
        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
        "{error:#}"
    );
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(prompt)[..]
    );
    assert_eq!(engine.native_sessions[&session].last_access, access);
    assert_eq!(engine.native_active_session, Some(session));
    assert_eq!(
        engine.native_session.as_ref().unwrap().current_len(),
        prompt.len()
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    engine.prefill(prefill_request(&prompt))?;
    assert_eq!(
        engine.native_session.as_ref().unwrap().current_len(),
        prompt.len()
    );
    let mut request = tiny_native_cold_request(false);
    request.prompt = GeneratePrompt::TokenIds(prompt.to_vec());
    let actual = engine.generate(request.clone())?;
    assert_eq!(
        actual.token_ids,
        tiny_native_cold_engine()?.generate(request)?.token_ids
    );
    Ok(())
}

#[test]
fn prompt_only_prefill_refuses_empty_invalid_and_over_context_before_admission()
-> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(&fixture, crate::fixture_engine_config())?;
    for (tokens, limit, field) in [
        (vec![], None, "at least one"),
        (vec![999999], None, "token id"),
        (vec![2, 4, 3], Some(2), "max_context"),
        (vec![2], Some(0), "max_context"),
    ] {
        let mut request = prefill_request(&tokens);
        request.max_context = limit;
        let mut admitted = false;
        let error = engine
            .prefill_with_callbacks(request, None, Some(&mut || admitted = true))
            .unwrap_err();
        assert!(format!("{error:#}").contains(field), "{error:#}");
        assert!(!admitted);
        assert_eq!(engine.scheduler.running_count(), 0);
    }
    Ok(())
}

#[test]
fn aborted_turn_restores_tier_journal_and_preserves_sibling_session() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-llm")
        .canonicalize()?;
    let chunk_size = 2;
    let config = EngineConfig {
        decode_backend: EngineDecodeBackend::Ort,
        kv_connector: KvConnectorConfig {
            backend: KvConnectorBackend::LocalTiered(nxrt_kv::LocalTieredConfig {
                chunk_size,
                page_size: chunk_size,
                ..nxrt_kv::LocalTieredConfig::default()
            }),
            isolation: crate::config::KvConnectorIsolation::SharedDomain(
                "atomic-tier-rollback".to_string(),
            ),
            chunk_size,
            ..KvConnectorConfig::default()
        },
        ..crate::fixture_engine_config()
    };
    let mut engine = Engine::from_dir(&fixture, config)?;
    let prompt = vec![10, 11, 12, 13, 14, 15];
    let mut warm = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.clone()));
    warm.options.max_new_tokens = 1;
    warm.options.temperature = 0.0;
    warm.options.stop_on_eos = false;
    engine.generate(warm)?;
    assert!(engine.last_connector_stats().stores > 0);

    let sibling = engine.create_session()?;
    let mut sibling_request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
    sibling_request.options.max_new_tokens = 1;
    sibling_request.options.temperature = 0.0;
    sibling_request.options.stop_on_eos = false;
    engine.generate_in_session(sibling, sibling_request)?;
    let sibling_len = engine.session_token_count(sibling)?;
    assert!(sibling_len > 0);
    let committed_connector_stats = engine.last_connector_stats();

    engine.prefix_cache = PrefixCache::new();
    let target = engine.create_session()?;
    let mut state = engine
        .sessions
        .remove(&target)
        .context("target session exists")?;
    let turn = DecoderTurnParticipant::admit(
        engine.workflow.next_turn_transaction_id(),
        &mut state,
        engine.last_speculative_stats,
        engine.connector.stats().clone(),
    )?;

    let restored = engine.prepare_session_prefix(target, &mut state, &prompt)?;
    assert!(restored > 0, "the aborted turn must exercise tier restore");
    assert!(
        engine.last_connector_stats().fetched_tokens > 0,
        "tier restore activity must be staged inside the admitted turn"
    );
    assert!(state.kv_token_count > 0);

    turn.abort(
        &mut engine,
        target,
        &mut state,
        crate::pipeline::TurnAbortReason::ExecutionFailure,
    )?;
    assert!(state.tokens.is_empty());
    assert_eq!(state.kv_token_count, 0);
    assert_eq!(engine.kv_cache.len(target)?, 0);
    engine.sessions.insert(target, state);
    assert_eq!(engine.session_token_count(target)?, 0);
    assert_eq!(engine.session_token_count(sibling)?, sibling_len);
    assert_eq!(
        engine.last_connector_stats(),
        committed_connector_stats,
        "an aborted tier restore must not replace the last committed activity journal"
    );

    let mut retry = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.clone()));
    retry.options.max_new_tokens = 2;
    retry.options.temperature = 0.0;
    retry.options.stop_on_eos = false;
    let actual = engine.generate_in_session(target, retry.clone())?;
    let expected = Engine::from_dir(&fixture, crate::fixture_engine_config())?.generate(retry)?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(engine.session_token_count(sibling)?, sibling_len);
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn speculative_workspace_rows_follow_the_exact_runtime_plan() {
    let chain = ProcessorChain::new(crate::ProcessorAllocationScope::standalone(
        1024 * 1024 * 1024,
    ));
    let mut options = GenerateOptions {
        greedy: true,
        temperature: 0.0,
        speculative_mode: Some(SpeculativeMode::PromptLookup {
            ngram: 1,
            max_tokens: 4,
        }),
        ..GenerateOptions::default()
    };
    let plan = native_speculation_plan(&options, &chain).unwrap();
    assert_eq!(native_workspace_query_rows(1, Some(&plan), 8, None), 4);
    assert_eq!(native_workspace_query_rows(8, Some(&plan), 8, None), 8);

    options.num_speculative_tokens = Some(1024);
    let widened = native_speculation_plan(&options, &chain).unwrap();
    assert_eq!(widened.width, 1024);
    assert_eq!(native_workspace_query_rows(1, Some(&widened), 1, None), 1);
    assert_eq!(
        native_workspace_query_rows(1, Some(&widened), 8, Some(3)),
        2
    );
    let runtime_width = crate::native_speculative::verification_width(widened.width, 5, 3);
    assert_eq!(
        native_workspace_query_rows(1, Some(&widened), 5, Some(4)),
        1usize.max(runtime_width)
    );

    options.num_speculative_tokens = None;
    options.speculative_mode = Some(SpeculativeMode::Mtp(crate::config::MtpConfig {
        head_model: PathBuf::from("mtp.onnx"),
        target_hidden_output: "hidden".to_string(),
        embedding_weights: PathBuf::from("embedding.bin"),
        lm_head_weights: PathBuf::from("lm_head.bin"),
        vocab_size: 1,
        hidden_size: 1,
        kv_mode: nxrt_ort::MtpDraftKvMode::GrowCache,
        num_speculative_tokens: 3,
    }));
    let mtp = native_speculation_plan(&options, &chain).unwrap();
    assert_eq!(mtp.width, 4);
    assert_eq!(native_workspace_query_rows(1, Some(&mtp), 8, None), 4);

    assert_eq!(native_workspace_query_rows(3, None, 8, None), 3);
}

/// An engine whose package the interpreter drives, sharing one scheduler.
///
/// `holds_decode_core()` is false here (no `session`, no `native_session`),
/// so generation takes the no-decode-core branch #1723 introduced and #1900
/// wired admission into. `budget_bytes` is the whole KV byte budget, which
/// is what decides whether a request is admitted at all.
///
/// This literal was written out three times across these tests before it
/// was a helper; every field but the budget was identical in all three, and
/// a fixture that is copied is a fixture that drifts.
#[cfg(feature = "native-backend")]
fn interpreted_engine_with_byte_budget(budget_bytes: u64) -> anyhow::Result<Engine> {
    interpreted_engine_inner(
        budget_bytes,
        crate::pipeline::generation::TestSessionShape::Stateless,
    )
}

/// The same fixture over a package that declares session-scoped state.
///
/// `create_session` refuses a package that publishes tokens and declares no
/// conversation, so a test that opens a session needs one that does. Kept
/// as a separate constructor rather than a flag on every call site: the
/// stateless fixture is the right one everywhere a session is not opened,
/// and the two differ in exactly one declared property.
#[cfg(feature = "native-backend")]
fn interpreted_session_engine_with_byte_budget(budget_bytes: u64) -> anyhow::Result<Engine> {
    interpreted_engine_inner(
        budget_bytes,
        crate::pipeline::generation::TestSessionShape::LoopCarriedSession,
    )
}

/// An engine whose package carries its conversation as a prompt prefix,
/// which is the only shape whose turns cost more than the request states.
#[cfg(feature = "native-backend")]
fn interpreted_conversation_engine_with_byte_budget(budget_bytes: u64) -> anyhow::Result<Engine> {
    interpreted_engine_inner(
        budget_bytes,
        crate::pipeline::generation::TestSessionShape::PromptPrefixConversation,
    )
}

#[cfg(feature = "native-backend")]
fn interpreted_engine_inner(
    budget_bytes: u64,
    shape: crate::pipeline::generation::TestSessionShape,
) -> anyhow::Result<Engine> {
    let tokenizer_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-llm/tokenizer.json")
        .canonicalize()?;
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?;
    let scheduler_config = nxrt_scheduler::SchedulerConfig {
        bytes_per_token: Some(10),
        ..nxrt_scheduler::SchedulerConfig::default()
    };
    let governor = EngineResourceGovernor::new(
        ResourceLimits::default(),
        false,
        ModelKvConfig::known(10, 1),
        0,
    )?;
    let mut engine = Engine {
        context_limit: None,
        #[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
        native_stream_test_gate: None,
        #[cfg(feature = "workflow-test-support")]
        workflow_selection_test_gate: None,
        session_fork_origin: SessionForkOrigin::new(),
        workflow: Box::new(match shape {
            crate::pipeline::generation::TestSessionShape::Stateless => {
                crate::pipeline::generation::test_decoder_runtime()?
            }
            crate::pipeline::generation::TestSessionShape::LoopCarriedSession => {
                crate::pipeline::generation::test_session_decoder_runtime()?
            }
            crate::pipeline::generation::TestSessionShape::PromptPrefixConversation => {
                crate::pipeline::generation::test_conversation_decoder_runtime()?
            }
        }),
        workflow_sessions: HashMap::new(),
        workflow_session_ids: SharedSessionIds::new(),
        decode_backend: EngineDecodeBackend::Native,
        metadata: InferenceMetadata::default(),
        metadata_hints: MetadataHints::default(),
        kv_cache: PagedKvCache::new(1, 1),
        prefix_cache: PrefixCache::new(),
        kv_model: None,
        decode_path: ModelDecodePath::Generic,
        scheduler: Scheduler::with_byte_budget(
            scheduler_config,
            nxrt_scheduler::ByteBudget::new(budget_bytes),
        ),
        governor: Arc::new(governor),
        sessions: HashMap::new(),
        session: None,
        native_session: None,
        resident_decoder_state: Default::default(),
        #[cfg(feature = "native-backend")]
        native_adapters: None,
        weight_placement: None,
        memory_strategy_plan: MemoryStrategyPlan::unknown(0, None, "test engine fixture"),
        native_sessions: HashMap::new(),
        native_active_session: None,
        native_session_ids: SharedSessionIds::new(),
        native_access_counter: 0,
        native_default_session: None,
        native_max_sessions: 8,
        native_recurrent_prefix_stats: RecurrentPrefixCacheStats::default(),
        tiered_prefix_store: None,
        tiered_prefix_model_hint: Vec::new(),
        draft: None,
        ort_mtp: None,
        #[cfg(feature = "native-backend")]
        native_proposer: None,
        proposer_pool: Arc::new(std::sync::Mutex::new(
            crate::speculative::pool::ProposerPool::new(),
        )),
        #[cfg(feature = "native-backend")]
        sidecar_load_context: None,
        eagle3: None,
        tokenizer: Some(Arc::new(tokenizer)),
        fim_config: None,
        num_speculative_tokens: 1,
        speculative_mode: SpeculativeMode::None,
        last_speculative_stats: SpeculativeStats::default(),
        connector: ConnectorBridge::null(),
        _shared_memory_plan: None,
        #[cfg(feature = "native-backend")]
        external_kv_request: None,
        _prepared_model: None,
        _environment: None,
    };
    // This fixture's actual hosted workflow is ORT reference and owns no
    // Native components. Prove the mismatched Native claim is rejected,
    // then use its declared backend for scheduler acceptance/error tests.
    let error = engine.processor_allocation_scope().err().context(
        "a Native claim without loaded Native components must refuse processor allocation",
    )?;
    anyhow::ensure!(
        format!("{error:#}").contains("require loaded Native components"),
        "{error:#}"
    );
    engine.decode_backend = EngineDecodeBackend::Ort;
    Ok(engine)
}

#[cfg(feature = "native-backend")]
#[test]
fn native_generate_rejects_over_kv_byte_budget_before_backend_run() -> anyhow::Result<()> {
    let mut engine = interpreted_engine_with_byte_budget(10)?;
    // This refusal deliberately requests Native without loading a decoder:
    // the scheduler must reject before touching that unavailable provider.
    engine.decode_backend = EngineDecodeBackend::Native;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1]));
    request.options.max_new_tokens = 1;
    request.options.stop_on_eos = false;

    let mut admitted = false;
    let mut on_admitted = || admitted = true;
    let error = engine
        .generate_with_callbacks(request, Some(&mut on_admitted), None)
        .unwrap_err()
        .to_string();

    assert!(
        error.contains("scheduler admission failed: KV byte budget"),
        "{error}"
    );
    assert!(
        !error.contains("native decoder session is unavailable"),
        "native backend was touched before scheduler admission rejected: {error}"
    );
    assert!(!admitted, "refused requests must not signal admission");
    Ok(())
}

/// The reject direction for the fixture the test below accepts.
///
/// That test needs a package declaring `scope: session` state, so it uses a
/// fixture built to have some. A fixture that grants what it is meant to
/// test is worth exactly nothing unless the ungranted case is shown to be
/// refused, and both fixtures come from one builder differing in one flag —
/// so this pins that the flag is what the refusal turns on.
///
/// It is also the only unit test of the refusal itself. #1892 added the
/// gate; how it was discovered to be load-bearing is that it silently broke
/// a test written for something else, which is a slower way to find out.
#[cfg(feature = "native-backend")]
#[test]
fn create_session_refuses_a_package_that_declares_no_conversation() -> anyhow::Result<()> {
    let mut engine = interpreted_engine_with_byte_budget(10)?;
    assert!(!engine.holds_decode_core());

    let error = engine
        .create_session()
        .expect_err("a package publishing tokens with no session state cannot hold a session");

    assert_eq!(
        crate::engine::package_execution_error(&error),
        Some(PackageExecutionError::NoSessionState),
        "the refusal must be the typed one a front end reads for its status code, \
         not prose that happens to say something similar: {error}"
    );
    Ok(())
}

/// The cold-call test above exercises `generate_interpreted`; a
/// continuing workflow session reaches the exact same no-decode-core
/// branch through [`Engine::generate_in_workflow_session`] instead (the
/// path a server session-continuation route uses), and must be admitted
/// through the identical scheduler mechanism rather than skip it because
/// the request already names a session.
#[cfg(feature = "native-backend")]
#[test]
fn native_generate_in_workflow_session_rejects_over_kv_byte_budget() -> anyhow::Result<()> {
    let mut engine = interpreted_session_engine_with_byte_budget(10)?;

    // No decode core: this engine's sessions are workflow sessions,
    // opened through the same public `create_session` a real caller
    // (e.g. a server session-continuation route) would use.
    assert!(!engine.holds_decode_core());
    let session_id = engine.create_session()?;

    let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest::new(
        GeneratePrompt::TokenIds(vec![1]),
    ));
    request.request.options.max_new_tokens = 1;
    request.request.options.stop_on_eos = false;

    let mut admitted = false;
    let mut on_admitted = || admitted = true;
    let error = engine
        .generate_in_workflow_session(session_id, request, Some(&mut on_admitted), None)
        .unwrap_err()
        .to_string();

    assert!(
        error.contains("scheduler admission failed: KV byte budget"),
        "{error}"
    );
    assert!(
        !error.contains("references unavailable value"),
        "a continuing session must be rejected at admission, not deep inside node \
         execution once an unbound loop value goes missing: {error}"
    );
    assert!(!admitted, "refused requests must not signal admission");
    Ok(())
}

/// A continuing turn is admitted for the conversation it carries, not just
/// for the tokens the request states.
///
/// `generate_with_pipeline_callbacks` reuses the session's own scheduler id
/// when the request names a live workflow session, and mints a fresh one
/// otherwise. That choice is not bookkeeping: it is the whole input to the
/// carry lookup in `admit_interpreted_generate_request`, which adds
/// `session_prepended_prompt_len` only when the id it was handed is a
/// session it knows. Under a fresh id the carry silently reads 0 and turn N
/// of a conversation is admitted as though it were turn 1 -- verbatim the
/// under-reservation that function's own comment warns about, on exactly
/// the turns that need the most.
///
/// Nothing caught that. Making the reuse arm unreachable
/// (`Some(id) if false && ...`) left the whole lib suite green, because the
/// only other test reaching this branch asserts a *refusal* -- and a
/// refusal arrives identically under a reused id and a fresh one.
///
/// Both arms open a real session on one engine and differ **only** by
/// whether that session has heard anything. Not "session vs no session":
/// that would also change which branch runs, and a refusal could then be
/// blamed on the path rather than on the prefix. Holding the path fixed is
/// what makes the carried conversation the sole explanation for the
/// difference between them.
#[cfg(feature = "native-backend")]
#[test]
fn a_continuing_turn_is_admitted_for_the_conversation_it_carries() -> anyhow::Result<()> {
    // 10 B/token, so this budget holds 3 tokens. A turn stating 1 prompt
    // token and 1 new token needs 2 of them and fits. The same turn on a
    // session already holding 3 tokens needs 5 and cannot.
    let mut engine = interpreted_conversation_engine_with_byte_budget(30)?;
    assert!(!engine.holds_decode_core());

    let fresh = engine.create_session()?;
    let continuing = engine.create_session()?;
    engine
        .workflow
        .seed_session_conversation(&continuing.to_string(), &[7, 8, 9])?;

    // The seed has to be readable through the declaration the scheduler
    // reads, or both arms would cost the same and this test would be
    // pinning the budget rather than the carry.
    assert_eq!(
        engine
            .workflow
            .session_prepended_prompt_len(&continuing.to_string()),
        3,
        "the seeded conversation must be visible to the accounting under test"
    );
    assert_eq!(
        engine
            .workflow
            .session_prepended_prompt_len(&fresh.to_string()),
        0,
        "a session that has heard nothing carries nothing"
    );

    let mut wrong = Vec::new();
    for (label, session_id, refuse) in [
        ("a session that has heard nothing", fresh, false),
        ("a session holding 3 tokens", continuing, true),
    ] {
        let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest::new(
            GeneratePrompt::TokenIds(vec![1]),
        ));
        request.request.options.max_new_tokens = 1;
        request.request.options.stop_on_eos = false;

        let mut admitted = false;
        let mut on_admitted = || admitted = true;
        let error = engine
            .generate_in_workflow_session(session_id, request, Some(&mut on_admitted), None)
            .map(|_| String::from("<generation succeeded>"))
            .unwrap_or_else(|error| error.to_string());
        // The fixture's interpreted decoder cannot finish a generation, so
        // the admitted arm still returns `Err`. Matching the admission
        // refusal specifically is what keeps "was not refused" from being
        // satisfied by any other failure.
        let refused = error.contains("scheduler admission failed: KV byte budget");
        match (refuse, refused) {
            (true, false) => wrong.push(format!(
                "{label}: a turn whose carried conversation exceeds the budget was \
                 admitted; got: {error}"
            )),
            (false, true) => wrong.push(format!(
                "{label}: a turn the budget has room for was refused: {error}"
            )),
            _ => {}
        }
        if admitted == refuse {
            wrong.push(format!(
                "{label}: on_admitted() {} the scheduler {} this turn; generation result: {error}",
                if admitted {
                    "fired although"
                } else {
                    "stayed silent although"
                },
                if refuse { "refused" } else { "admitted" }
            ));
        }
    }

    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

/// #2251: the carried prefix is charged from the map that holds it, not
/// gated on a second map that merely agrees today.
///
/// `admit_interpreted_generate_request` used to gate the carry on
/// `workflow_sessions` (engine-side, keyed by `SessionId`) while reading
/// its value from `workflow.worker.session_state` (pipeline-side, keyed by
/// `(String, cell)`). `session_prepended_prompt_len` is already total --
/// it returns 0 for a session it does not know -- so when the two maps
/// agree the gate is redundant, and when they diverge it can only discard
/// a real prefix and under-reserve. No input exists for which it helps.
///
/// A redundant gate cannot be tested through the agreeing case, which is
/// why deleting it left the rest of the suite green. This builds the
/// divergence the gate purported to handle: a conversation still live in
/// the pipeline while the engine map has forgotten it, which is what any
/// future close/reset/eviction path that skips `forget_session` leaves
/// behind. The failure mode is silent -- an admission that should have
/// been a refusal -- so no existing assertion reaches it.
///
/// Each arm gets its own engine. Sharing one would let the admitted arm's
/// reservation, which `admit_*` takes and only `complete()` returns, pay
/// for the other arm's refusal and let this pass with the carry ignored.
#[cfg(feature = "native-backend")]
#[test]
fn a_carried_conversation_is_charged_even_when_the_engine_map_forgot_the_session()
-> anyhow::Result<()> {
    let mut wrong = Vec::new();
    for (label, seed, refuse) in [
        ("a forgotten session that has heard nothing", &[][..], false),
        ("a forgotten session holding 3 tokens", &[7, 8, 9][..], true),
    ] {
        // 10 B/token, so this budget holds 3 tokens. A turn stating 1
        // prompt token and 1 new token needs 2 and fits; the same turn
        // carrying 3 earlier tokens needs 5 and cannot.
        let mut engine = interpreted_conversation_engine_with_byte_budget(30)?;
        let session_id = engine.create_session()?;
        if !seed.is_empty() {
            engine
                .workflow
                .seed_session_conversation(&session_id.to_string(), seed)?;
        }

        // The divergence itself. `create_session` is what put the id in the
        // engine-side map, so this genuinely removes it rather than being a
        // no-op -- asserted below, because a silently-failed removal would
        // send both arms down the agreeing path and pass while proving
        // nothing.
        assert!(
            engine.workflow_sessions.remove(&session_id).is_some(),
            "{label}: the engine-side map must have held the session for removing it to mean \
             anything"
        );
        assert_eq!(
            engine
                .workflow
                .session_prepended_prompt_len(&session_id.to_string()),
            seed.len(),
            "{label}: the conversation must still be readable from the map the carry is read \
             from, or this arm is not testing the carry"
        );

        let prompt = GeneratePrompt::TokenIds(vec![1]);
        let error = engine
            .admit_interpreted_generate_request(session_id, &prompt, 1)
            .map(|_| String::from("<admitted>"))
            .unwrap_or_else(|error| error.to_string());
        // Matching the budget refusal specifically keeps "was refused"
        // from being satisfied by an unrelated failure.
        let refused = error.contains("scheduler admission failed: KV byte budget");
        match (refuse, refused) {
            (true, false) => wrong.push(format!(
                "{label}: the carried conversation was not charged, so a turn over budget was \
                 admitted; got: {error}"
            )),
            (false, true) => wrong.push(format!(
                "{label}: a turn the budget has room for was refused: {error}"
            )),
            _ => {}
        }
    }

    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

/// The half of #1900 that a rejection test cannot reach: the reservation an
/// admitted request takes is handed back when it finishes.
///
/// Both tests above assert a *refusal*, and a refusal is equally consistent
/// with an engine that admits nothing and with one that admits correctly
/// but never releases. So `scheduler.complete()` on this path was not under
/// test: deleting that one line left the whole 618-test lib suite green.
///
/// The observable chosen here is the user-visible consequence rather than
/// the internal counter. On a budget sized for exactly one request, a leak
/// makes the *second* request fail admission -- the first never let go.
/// A test that asserts "refused because over budget" and a test that
/// asserts "not refused, because the previous request released" are
/// falsified by opposite mutations, which is the point of having both.
///
/// The fixture cannot complete a generation -- its interpreted decoder
/// wants a KV value no component produces -- so neither call returns `Ok`.
/// That is exactly the case the release has to survive: `complete()` runs
/// on the error path too, and a request that admits and then fails must not
/// strand its bytes.
#[cfg(feature = "native-backend")]
#[test]
fn an_admitted_interpreted_request_releases_its_reservation_for_the_next_one() -> anyhow::Result<()>
{
    // One prompt token plus one new token at 10 bytes each, and nothing to
    // spare: enough for a single request at a time, never for two at once.
    let mut engine = interpreted_engine_with_byte_budget(20)?;
    assert!(!engine.holds_decode_core());

    let mut refusals = Vec::new();
    let mut admissions = 0usize;
    for _ in 0..2 {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1]));
        request.options.max_new_tokens = 1;
        request.options.stop_on_eos = false;
        let mut on_admitted = || admissions += 1;
        if let Err(error) = engine.generate_with_callbacks(request, Some(&mut on_admitted), None) {
            let error = error.to_string();
            if error.contains("scheduler admission failed") {
                refusals.push(error);
            }
        }
    }

    assert!(
        refusals.is_empty(),
        "a request must not be refused for bytes an earlier finished request still holds: {}",
        refusals.join(" | ")
    );
    assert_eq!(
        admissions, 2,
        "the admission callback fires once per request the scheduler accepted"
    );
    assert_eq!(
        engine.scheduler.running_count(),
        0,
        "no sequence may still be running once every request has finished"
    );
    Ok(())
}

/// The accept direction for a tensor-bound request: it is admitted, and it
/// signals admission exactly once.
///
/// `on_admitted` carries two contracts at that call site. To the server it
/// means "you may begin streaming": `run_generation`'s success arm never
/// touches the admission sender (only its error arm does), so this callback
/// is the *only* thing that ever resolves that oneshot with `Ok` on a
/// request that succeeds. Drop the call and every successful tensor-bound
/// request becomes a 500 at the awaiting end while the generation itself
/// completes perfectly. To the engine it means "the scheduler admitted
/// this".
///
/// #1964 added this test when those two had come apart: the branch fired
/// the callback without taking a reservation, so the engine contract was
/// false and only the server one held. #1891 closed that, and the test is
/// kept because it now pins *both* -- which is strictly more than it could
/// pin before, and it is the only guard on the server-facing half.
///
/// The asymmetry #1964 identified is why the obvious falsifier is still the
/// wrong one. Asserting `!admitted` passes under the change that deletes
/// the call, and therefore goes green exactly when serving breaks. This
/// asserts the contract a mutation can actually violate.
///
/// The budget is the load-bearing number: it must leave room, or the
/// request is now refused and never reaches the callback at all. That is
/// itself the discriminator between the two behaviours -- shrink it to `1`
/// and this test passes on the pre-#1891 branch and fails after it, which
/// is how the fix was verified rather than assumed. Its sibling
/// [`a_bound_tensor_does_not_exempt_a_request_from_scheduler_admission`]
/// owns the refuse direction.
///
/// Limitation, stated rather than implied: this fixture's interpreted
/// decoder cannot complete a generation, so what is pinned is that the
/// branch signals admission, not that it does so on a run returning `Ok`.
/// The signal is unconditional and precedes the work, so it is the same
/// line either way -- but an end-to-end version needs a package the
/// interpreter can finish, and that fixture does not exist yet.
#[cfg(feature = "native-backend")]
#[test]
fn a_tensor_bound_request_signals_admission_exactly_once() -> anyhow::Result<()> {
    // Room for the request: after #1891 a tensor-bound request takes a real
    // reservation, so a budget that refuses it would never reach the
    // callback this test exists to pin.
    let mut engine = interpreted_engine_with_byte_budget(20)?;
    assert!(!engine.holds_decode_core());

    let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest::new(
        GeneratePrompt::TokenIds(vec![1]),
    ));
    request.request.options.max_new_tokens = 1;
    request.request.options.stop_on_eos = false;
    let request = request.with_input(
        "pixel_values",
        nxrt_model_io::Value::from_slice_i64(&[0], &[1])?,
    );

    // Assert the precondition rather than trusting the test's name: a
    // request that lost its inputs takes the prompt path instead, where a
    // different call site signals admission, and this test would then pass
    // for a reason that has nothing to do with binding tensors.
    assert!(
        !request.inputs.is_empty(),
        "this test is only about the branch a tensor-carrying request takes"
    );

    let mut admissions = 0usize;
    {
        let mut on_admitted = || admissions += 1;
        let _ = engine.generate_with_pipeline_callbacks(request, Some(&mut on_admitted), None);
    }

    assert_eq!(
        admissions, 1,
        "a tensor-bound request must signal admission exactly once: the server's \
         admission oneshot has no other resolver on a successful generation"
    );
    Ok(())
}

/// #1891's residual, and the one case none of the three tests above can
/// reach: a request that binds a tensor.
///
/// Every admission test written for #1900/#1904 sends a *prompt*, and
/// `generate_with_pipeline_callbacks` splits on exactly that -- a request
/// carrying inputs or component overrides is not prompt-only, takes the
/// `!prompt_only` branch, and that branch fires `on_admitted()` and runs
/// the workflow without ever consulting the scheduler. So the byte budget
/// #1900 wired in is enforced for `generate("hello")` and not for the same
/// engine, same budget, same prompt plus one bound tensor.
///
/// The control is the point: both arms use one engine constructor and one
/// budget, and differ only by the tensor. If the fixture simply failed for
/// its own reasons, or the budget refused everything, both arms would read
/// the same. They do not, and the arm that differs is the one that skipped
/// admission.
///
/// The second assertion is the one that cannot be satisfied by a symptom
/// fix: `on_admitted()` firing when nothing admitted is a lie to whatever
/// is on the other end of it -- for the server driver that callback is a
/// oneshot that tells a waiting client "you are in", so it must not be sent
/// by a path that made no such decision.
#[cfg(feature = "native-backend")]
#[test]
fn a_bound_tensor_does_not_exempt_a_request_from_scheduler_admission() -> anyhow::Result<()> {
    // Same shape as `native_generate_rejects_over_kv_byte_budget_before_backend_run`:
    // one prompt token plus one new token at 10 bytes each needs 20, and
    // this engine has 10. Every arm below is over budget by construction.
    fn over_budget_request() -> crate::pipeline::PipelineGenerateRequest {
        let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest::new(
            GeneratePrompt::TokenIds(vec![1]),
        ));
        request.request.options.max_new_tokens = 1;
        request.request.options.stop_on_eos = false;
        request
    }

    // Both ways a request stops being prompt-only, because a fix that
    // admits bound tensors and forgets overrides leaves the same hole open
    // through the other door. The last arm is the other polarity: three
    // refusals are equally consistent with a path that admits correctly and
    // with one that refuses everything it cannot recognise, and only an arm
    // that must be *accepted* tells those apart.
    fn bound_tensor() -> anyhow::Result<nxrt_model_io::Value> {
        Ok(nxrt_model_io::Value::from_slice_i64(&[0], &[1])?)
    }
    let arms = vec![
        ("prompt-only (control)", 10u64, true, over_budget_request()),
        (
            "one bound tensor",
            10,
            true,
            over_budget_request().with_input("pixel_values", bound_tensor()?),
        ),
        (
            "one component override",
            10,
            true,
            over_budget_request().with_component_override("decoder", "decoder"),
        ),
        (
            "one bound tensor, inside budget",
            10_000,
            false,
            over_budget_request().with_input("pixel_values", bound_tensor()?),
        ),
    ];

    let mut wrong = Vec::new();
    for (label, budget, refuse, request) in arms {
        let mut engine = interpreted_engine_with_byte_budget(budget)?;
        assert!(!engine.holds_decode_core());
        let mut admitted = false;
        let mut on_admitted = || admitted = true;
        let error = engine
            .generate_with_pipeline_callbacks(request, Some(&mut on_admitted), None)
            .map(|_| String::from("<generation succeeded>"))
            .unwrap_or_else(|error| error.to_string());
        let refused = error.contains("scheduler admission failed: KV byte budget");
        match (refuse, refused) {
            (true, false) => wrong.push(format!(
                "{label}: over-budget request was not refused at the door; got: {error}"
            )),
            (false, true) => wrong.push(format!(
                "{label}: a request the budget has room for was refused: {error}"
            )),
            _ => {}
        }
        // The callback reports the decision the scheduler made, so it fires
        // exactly when the request was admitted -- never on a refusal, and
        // never on a path that reached the workflow without asking.
        if admitted == refuse {
            wrong.push(format!(
                "{label}: on_admitted() {} the scheduler {} this request",
                if admitted {
                    "fired although"
                } else {
                    "stayed silent although"
                },
                if refuse { "refused" } else { "admitted" }
            ));
        }
    }

    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_backend_batching_capability_reports_single_sequence() -> anyhow::Result<()> {
    let tokenizer_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-llm/tokenizer.json")
        .canonicalize()?;
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?;
    let governor = EngineResourceGovernor::new(
        ResourceLimits::default(),
        false,
        ModelKvConfig::known(10, 1),
        0,
    )?;
    // A native engine reports batch=1 even when the model's KV I/O shape
    // (here StaticCache, which batches under ORT) would otherwise support
    // batching: the cap is a property of the native decode path, not the
    // model. This is the honesty guarantee -- capability is not read off the
    // decode_path alone.
    let mut engine = Engine {
        context_limit: None,
        #[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
        native_stream_test_gate: None,
        #[cfg(feature = "workflow-test-support")]
        workflow_selection_test_gate: None,
        session_fork_origin: SessionForkOrigin::new(),
        workflow: Box::new(crate::pipeline::generation::test_decoder_runtime()?),
        workflow_sessions: HashMap::new(),
        workflow_session_ids: SharedSessionIds::new(),
        decode_backend: EngineDecodeBackend::Native,
        metadata: InferenceMetadata::default(),
        metadata_hints: MetadataHints::default(),
        kv_cache: PagedKvCache::new(1, 1),
        prefix_cache: PrefixCache::new(),
        kv_model: None,
        decode_path: ModelDecodePath::StaticCache { max_len: 16 },
        scheduler: Scheduler::with_byte_budget(
            nxrt_scheduler::SchedulerConfig::default(),
            nxrt_scheduler::ByteBudget::new(10),
        ),
        governor: Arc::new(governor),
        sessions: HashMap::new(),
        session: None,
        native_session: None,
        resident_decoder_state: Default::default(),
        #[cfg(feature = "native-backend")]
        native_adapters: None,
        weight_placement: None,
        memory_strategy_plan: MemoryStrategyPlan::unknown(0, None, "test engine fixture"),
        native_sessions: HashMap::new(),
        native_active_session: None,
        native_session_ids: SharedSessionIds::new(),
        native_access_counter: 0,
        native_default_session: None,
        native_max_sessions: 8,
        native_recurrent_prefix_stats: RecurrentPrefixCacheStats::default(),
        tiered_prefix_store: None,
        tiered_prefix_model_hint: Vec::new(),
        draft: None,
        ort_mtp: None,
        #[cfg(feature = "native-backend")]
        native_proposer: None,
        proposer_pool: Arc::new(std::sync::Mutex::new(
            crate::speculative::pool::ProposerPool::new(),
        )),
        #[cfg(feature = "native-backend")]
        sidecar_load_context: None,
        eagle3: None,
        tokenizer: Some(Arc::new(tokenizer)),
        fim_config: None,
        num_speculative_tokens: 1,
        speculative_mode: SpeculativeMode::None,
        last_speculative_stats: SpeculativeStats::default(),
        connector: ConnectorBridge::null(),
        _shared_memory_plan: None,
        #[cfg(feature = "native-backend")]
        external_kv_request: None,
        _prepared_model: None,
        _environment: None,
    };

    let capability = engine.batching_capability();
    assert_eq!(
        capability.max_concurrent_sequences(),
        Some(1),
        "native decode path pins batch to 1"
    );
    assert!(!capability.supports_batching());
    assert!(!capability.allows(2));
    assert_eq!(capability.effective_max_batch(4), 1);
    assert!(
        capability.reason().contains("native"),
        "reason must name the backend: {}",
        capability.reason()
    );
    // Tie the reported capability to reality: the native engine cannot
    // actually build a batched manager for more than one sequence.
    assert!(
        engine.continuous_batch_manager(2).is_err(),
        "native backend must not build a >1 continuous batch manager"
    );
    Ok(())
}
