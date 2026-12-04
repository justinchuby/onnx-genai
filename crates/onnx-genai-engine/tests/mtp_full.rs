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

/// Reconcile proposal/acceptance bookkeeping independently of how many target
/// rows a verifier actually executed. A proposed tail need not be executed.
fn assert_mtp_metrics(
    actual: &onnx_genai_engine::GenerateResult,
    stats: onnx_genai_engine::SpeculativeStats,
    observed: &onnx_genai_engine::execution_metrics::ExecutionSnapshot,
) {
    assert!(
        stats.proposed_tokens > 0 && stats.verification_steps > 0,
        "{stats:?}"
    );
    assert_eq!(observed.draft_tokens, stats.proposed_tokens as u64);
    assert_eq!(observed.accepted_tokens, stats.accepted_tokens as u64);
    assert_eq!(
        observed.accepted_positions.iter().sum::<u64>(),
        observed.accepted_tokens
    );
    assert_eq!(observed.verification_steps, stats.verification_steps as u64);
    assert_eq!(observed.predicted_tokens, actual.token_ids.len() as u64);
    assert_eq!(
        observed.incomplete_observations, 0,
        "{stats:?}: {observed:?}"
    );
    assert_eq!(observed.unclassified_forwards, 0, "{stats:?}: {observed:?}");
    assert_eq!(
        actual
            .timings
            .as_ref()
            .expect("actual generation timings")
            .speculative,
        Some(stats)
    );
}

/// The reference verifier physically runs the entire seeded window. Keep the
/// exact seed-plus-draft conservation assertion for this actual batch path.
#[test]
fn actual_mtp_head_seed_metrics_reconcile_reference_batch_stats() -> anyhow::Result<()> {
    use onnx_genai_engine::execution_metrics::{ExecutionMetrics, ExecutionObservation};
    use std::sync::Arc;
    let fixture = fixture()?;
    let mut plain = engine(&fixture, SpeculativeMode::None)?;
    let expected = plain.generate(request())?;
    let mut engine = engine(&fixture, pre_phase1_mtp_mode(&fixture))?;
    let metrics = Arc::new(ExecutionMetrics::default());
    let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
    let owner = metrics.queued();
    let mut request = request();
    request.options.execution_ticket = Some(owner.ticket());
    let actual = engine.generate(request)?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.finish_reason, expected.finish_reason);
    let stats = engine.last_speculative_stats();
    let observed = metrics.snapshot();
    assert_mtp_metrics(&actual, stats, &observed);
    assert_eq!(
        observed.verification_input_tokens,
        observed.draft_tokens + observed.verification_steps,
        "reference batch verification physically consumes each proposal plus its guaranteed seed"
    );
    Ok(())
}

/// Native MTP owns an independent mutable head. Even an otherwise batch-capable
/// target cannot prefix-project that head, so its verifier stays sequential.
/// Construct one bounded round rather than assuming all proposed rows ran.
#[cfg(feature = "native-backend")]
#[test]
fn actual_mtp_head_seed_metrics_count_only_native_sequential_inputs() -> anyhow::Result<()> {
    use onnx_genai_engine::execution_metrics::{ExecutionMetrics, ExecutionObservation};
    use std::sync::Arc;
    let fixture = fixture()?;
    let metadata: serde_yaml::Value =
        serde_yaml::from_slice(&std::fs::read(fixture.join("inference_metadata.yaml"))?)?;
    assert!(
        metadata["model"].get("target_verification").is_none(),
        "this fixture must retain the default Sequential target policy"
    );
    let load = |mode| {
        Engine::from_dir_with_session_options(
            &fixture,
            EngineConfig {
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                native_device: Some(
                    onnx_genai_engine::native_decode_device::NativeDecodeDevice::Cpu,
                ),
                speculative_mode: mode,
                ..Default::default()
            },
            SessionOptions::default().with_intra_op_threads(1),
        )
    };
    let mut request = request();
    request.options.max_new_tokens = 2;
    let mut plain = load(SpeculativeMode::None)?;
    let expected = plain.generate(request.clone())?;
    assert_eq!(expected.token_ids.len(), 2);
    let mut engine = load(pre_phase1_mtp_mode(&fixture))?;
    let metrics = Arc::new(ExecutionMetrics::default());
    let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
    let owner = metrics.queued();
    request.options.execution_ticket = Some(owner.ticket());

    // The existing real provider-boundary span independently witnesses Native
    // execution, without a fake provider or a new production observation API.
    // Other tests in this binary use ORT, never native.session_run, so they
    // cannot contribute matching events even when the Rust harness runs them.
    struct TraceDestination(Option<PathBuf>);
    impl Drop for TraceDestination {
        fn drop(&mut self) {
            onnx_genai_ort::profile::set_trace_path(self.0.take());
        }
    }
    let trace_directory = tempfile::tempdir()?;
    let _trace_destination = TraceDestination(onnx_genai_ort::profile::trace_destination());
    onnx_genai_ort::profile::set_trace_path(Some(trace_directory.path().join("native-mtp.json")));
    let before = onnx_genai_ort::profile::trace_document()["traceEvents"]
        .as_array()
        .expect("real trace event array")
        .len();
    let actual = engine.generate(request)?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.finish_reason, expected.finish_reason);
    assert_eq!(actual.token_ids.len(), 2);
    let stats = engine.last_speculative_stats();
    let observed = metrics.snapshot();
    assert_mtp_metrics(&actual, stats, &observed);

    // Width is min(configured width, remaining output budget) == 2: the real
    // head produces one draft after the guaranteed seed. Feed the seed once
    // to select output token two, then stop; do not feed that final token just
    // to manufacture a physical count. This holds whether the draft matched.
    assert_eq!(
        stats.proposed_tokens, 1,
        "the actual MTP head must have produced a draft"
    );
    assert_eq!(stats.verification_steps, 1);
    assert_eq!(
        observed.verification_input_tokens, 1,
        "only the guaranteed seed was a target input"
    );
    assert_eq!(observed.draft_tokens, 1);
    assert_ne!(
        observed.verification_input_tokens,
        observed.draft_tokens + observed.verification_steps
    );
    let trace = onnx_genai_ort::profile::trace_document();
    let forwards = trace["traceEvents"]
        .as_array()
        .expect("trace event array")
        .iter()
        .skip(before)
        .filter(|event| event["name"] == "native.session_run" && event["ph"] == "X")
        .count();
    assert!(
        forwards >= 2,
        "the actual Native target must execute its base and seed forwards; got {forwards}"
    );
    // This count can also include historical target/head-alignment replay. It
    // proves execution, not an invented exact attribution of those extra rows.
    Ok(())
}
