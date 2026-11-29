use onnx_genai_engine::{
    Engine, EngineConfig, GeneratePrompt, GenerateRequest, MtpConfig, SpeculativeMode,
};
use onnx_genai_ort::{MtpDraftKvMode, SessionOptions};
use std::path::{Path, PathBuf};

fn fixture() -> anyhow::Result<PathBuf> {
    Ok(Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-mtp-full")
        .canonicalize()?)
}

/// Resolve a model path to whichever of the binary `.onnx` or the git-friendly
/// `.onnx.textproto` fixture actually exists. In-sandbox the binary head cannot
/// be rebuilt (Mobius is not importable), so only the textproto is checked in;
/// `Session::new` transparently converts textproto fixtures.
fn resolve_model(binary: &Path) -> PathBuf {
    if binary.exists() {
        return binary.to_path_buf();
    }
    let textproto = binary.with_extension("onnx.textproto");
    if textproto.exists() {
        return textproto;
    }
    binary.to_path_buf()
}

fn engine(fixture: &Path, speculative_mode: SpeculativeMode) -> anyhow::Result<Engine> {
    Engine::from_dir_with_session_options(
        fixture,
        EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
            speculative_mode,
            ..Default::default()
        },
        SessionOptions::default().with_intra_op_threads(1),
    )
}

fn request() -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::Text("hello".to_string()));
    request.options.max_new_tokens = 8;
    request.options.temperature = 0.0;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request
}

fn pre_phase1_mtp_mode(fixture: &Path) -> SpeculativeMode {
    SpeculativeMode::Mtp(MtpConfig {
        head_model: resolve_model(&fixture.join("mtp/model.onnx")),
        target_hidden_output: "hidden_states.0".into(),
        embedding_weights: fixture.join("embedding.f32"),
        lm_head_weights: fixture.join("lm_head.f32"),
        vocab_size: 32,
        hidden_size: 16,
        kv_mode: MtpDraftKvMode::HiddenThreaded,
        num_speculative_tokens: 4,
    })
}

#[test]
fn pre_phase1_mtp_config_literal_remains_source_compatible() {
    let mode = pre_phase1_mtp_mode(Path::new("tiny-mtp-full"));
    assert!(matches!(mode, SpeculativeMode::Mtp(_)));
}

#[test]
#[ignore = "random Mobius fixture; run explicitly to exercise target -> MTP head -> verify"]
fn mtp_speculative_generation_matches_plain_greedy() -> anyhow::Result<()> {
    let fixture = fixture()?;
    let mut baseline = engine(&fixture, SpeculativeMode::None)?;
    let mut mtp = engine(&fixture, pre_phase1_mtp_mode(&fixture))?;

    let expected = baseline.generate(request())?;
    let actual = mtp.generate(request())?;
    let stats = mtp.last_speculative_stats();

    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.finish_reason, expected.finish_reason);
    assert!(stats.proposed_tokens > 0, "{stats:?}");
    assert!(stats.verification_steps > 0, "{stats:?}");
    Ok(())
}

/// Fresh real target/head execution, distinct from the historical ignored
/// Mobius parity smoke. The independent ordinary decoder supplies output oracle;
/// metrics and per-turn stats must share guaranteed-seed provenance.
#[test]
fn actual_mtp_head_seed_metrics_reconcile_generic_and_native_stats() -> anyhow::Result<()> {
    use onnx_genai_engine::execution_metrics::{ExecutionMetrics, ExecutionObservation};
    use std::sync::Arc;
    let fixture = fixture()?;
    for backend in [
        onnx_genai_engine::EngineDecodeBackend::Ort,
        onnx_genai_engine::EngineDecodeBackend::Native,
    ] {
        if backend == onnx_genai_engine::EngineDecodeBackend::Native
            && !cfg!(feature = "native-backend")
        {
            continue;
        }
        let mut plain = Engine::from_dir_with_session_options(
            &fixture,
            EngineConfig {
                decode_backend: backend,
                native_device: Some(
                    onnx_genai_engine::native_decode_device::NativeDecodeDevice::Cpu,
                ),
                ..Default::default()
            },
            SessionOptions::default().with_intra_op_threads(1),
        )?;
        let expected = plain.generate(request())?;
        let mut engine = Engine::from_dir_with_session_options(
            &fixture,
            EngineConfig {
                decode_backend: backend,
                native_device: Some(
                    onnx_genai_engine::native_decode_device::NativeDecodeDevice::Cpu,
                ),
                speculative_mode: pre_phase1_mtp_mode(&fixture),
                ..Default::default()
            },
            SessionOptions::default().with_intra_op_threads(1),
        )?;
        let metrics = Arc::new(ExecutionMetrics::default());
        let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
        let owner = metrics.queued();
        let mut request = request();
        request.options.execution_ticket = Some(owner.ticket());
        let actual = engine.generate(request)?;
        assert_eq!(actual.token_ids, expected.token_ids, "{backend:?}");
        let stats = engine.last_speculative_stats();
        let observed = metrics.snapshot();
        assert!(
            stats.proposed_tokens > 0 && stats.verification_steps > 0,
            "{backend:?}: {stats:?}"
        );
        assert_eq!(observed.draft_tokens, stats.proposed_tokens as u64);
        assert_eq!(observed.accepted_tokens, stats.accepted_tokens as u64);
        assert_eq!(
            observed.accepted_positions.iter().sum::<u64>(),
            observed.accepted_tokens
        );
        assert_eq!(observed.verification_steps, stats.verification_steps as u64);
        // Every real MTP proposal has one target-guaranteed seed in addition
        // to its actual head-generated draft. Never subtract it physically.
        assert_eq!(
            observed.verification_input_tokens,
            observed.draft_tokens + observed.verification_steps
        );
        assert_eq!(observed.predicted_tokens, actual.token_ids.len() as u64);
        assert_eq!(observed.incomplete_observations, 0, "{backend:?}");
        assert_eq!(observed.unclassified_forwards, 0, "{backend:?}");
        assert_eq!(actual.timings.unwrap().speculative, Some(stats));
    }
    Ok(())
}
