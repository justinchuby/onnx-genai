use std::path::Path;

use onnx_genai_engine::{
    CompressedStatePathStats, NativeDecodeCudaOptions, NativeDecodeDevice, NativeDecodeSession,
    compressed_state_map_lookups, native_cuda_provider_construction_attempts,
};
use onnx_runtime_session::DeviceBindingTransferStats;

static CUDA_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires a CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
fn parked_named_cuda_checkpoint_restores_original_capture_bindings() -> anyhow::Result<()> {
    use onnx_genai_engine::{
        Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest,
        SessionPromptMode,
    };

    let _guard = CUDA_TEST_LOCK.lock().expect("CUDA test lock poisoned");
    let fixture = fixture_model();
    let mut engine = Engine::from_dir(
        fixture.parent().expect("fixture package directory"),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cuda { index: Some(0) }),
            native_decode_batch: Some(1),
            ..EngineConfig::default()
        },
    )?;
    let request = |tokens: Vec<u32>, count| {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(tokens));
        request.options.session_prompt_mode = SessionPromptMode::Full;
        request.options.max_new_tokens = count;
        request.options.temperature = 0.0;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        request
    };
    let a = engine.create_session()?;
    let b = engine.create_session()?;
    engine.generate_in_session(a, request(vec![0, 1], 8))?;
    let before = engine.native_cuda_debug_stats().expect("real CUDA decoder");
    assert!(!before.device_ptrs.is_empty());
    assert!(
        before.graph.captures > 0 && before.graph.replays > 0,
        "{before:?}"
    );
    let checkpoint = engine.checkpoint_native_session(a)?;
    let a_history_len = engine.session_token_count(a)?;
    engine.generate_in_session(b, request(vec![2, 3], 4))?;
    let b_history_len = engine.session_token_count(b)?;
    let peer = engine
        .native_cuda_debug_stats()
        .expect("independent CUDA owner");
    assert_ne!(peer.device_ptrs, before.device_ptrs);
    let error = engine
        .generate_in_session(a, request(vec![0, 1], 1))
        .err()
        .expect("generation must not implicitly resume a parked owner");
    assert!(format!("{error:#}").contains("parked decoder"), "{error:#}");
    let after_refusal = engine.native_cuda_debug_stats().expect("unchanged peer");
    assert_eq!(after_refusal.device_ptrs, peer.device_ptrs);
    assert_eq!(after_refusal.logical_len, peer.logical_len);
    assert_eq!(after_refusal.graph, peer.graph);
    assert_eq!(engine.session_token_count(a)?, a_history_len);
    assert_eq!(engine.session_token_count(b)?, b_history_len);

    engine.restore_native_session_checkpoint(&checkpoint)?;
    assert_eq!(engine.session_token_count(a)?, a_history_len);
    assert_eq!(engine.session_token_count(b)?, b_history_len);
    let restored = engine
        .native_cuda_debug_stats()
        .expect("resumed CUDA owner");
    assert_eq!(restored.device_ptrs, before.device_ptrs);
    assert_eq!(restored.graph.captures, before.graph.captures);
    assert_eq!(restored.graph.replays, before.graph.replays);
    assert_eq!(restored.graph.invalidations, before.graph.invalidations);
    // Supply enough tokens to leave decode steps after the appended prompt.
    let mut continuation = request(vec![2], 4);
    continuation.options.session_prompt_mode = SessionPromptMode::Append;
    let result = engine.generate_in_session(a, continuation)?;
    assert_eq!(result.token_ids.len(), 4);
    assert_eq!(engine.session_token_count(a)?, a_history_len + 5);
    let replayed = engine
        .native_cuda_debug_stats()
        .expect("continued CUDA owner");
    assert_eq!(replayed.device_ptrs, before.device_ptrs);
    assert_eq!(replayed.graph.captures, before.graph.captures);
    assert_eq!(replayed.graph.invalidations, before.graph.invalidations);
    assert!(
        replayed.graph.replays > restored.graph.replays,
        "{replayed:?}"
    );
    Ok(())
}

fn fixture_model() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-scalar-gqa/model.onnx.textproto")
}

#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires a CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
fn default_off_state_is_zero_work_during_real_cuda_capture_and_replay() -> anyhow::Result<()> {
    let _guard = CUDA_TEST_LOCK.lock().expect("CUDA test lock poisoned");
    const WARM_DECODE_REQUESTS: u64 = 1;
    const CAPTURE_REQUESTS: u64 = 1;
    const REPLAY_REQUESTS: u64 = 8;
    const TOTAL_REQUESTS: u64 = WARM_DECODE_REQUESTS + CAPTURE_REQUESTS + REPLAY_REQUESTS;

    let provider_before = native_cuda_provider_construction_attempts();
    let map_lookups_before = compressed_state_map_lookups();
    let mut session = NativeDecodeSession::load_with_cuda_options(
        fixture_model(),
        NativeDecodeDevice::Cuda { index: Some(0) },
        NativeDecodeCudaOptions {
            decode_batch: None,
            kv_max_len: Some(32),
            metadata_max_len: None,
            graph_capture: Some(true),
            weight_offload_enabled: None,
            weight_offload_stable_va: None,
        },
    )?;
    assert_eq!(
        native_cuda_provider_construction_attempts() - provider_before,
        1,
        "the governed fixture must construct exactly one production CUDA provider"
    );
    let before = session
        .cuda_kv_debug_stats()
        .expect("CUDA session must expose device execution stats");
    assert!(
        before.graph.enabled,
        "fixture must request CUDA graph capture"
    );
    assert_eq!(before.graph.captures, 0);
    assert_eq!(before.graph.replays, 0);
    assert_eq!(before.cuda_decode_submissions, 0);
    assert!(
        !before.device_ptrs.is_empty(),
        "real CUDA KV bindings required"
    );

    for request in 0..TOTAL_REQUESTS {
        session.decode(&[request as u32 % 4], session.current_len())?;
    }

    let after = session
        .cuda_kv_debug_stats()
        .expect("CUDA session must expose post-replay execution stats");
    assert_eq!(session.current_len(), TOTAL_REQUESTS as usize);
    assert_eq!(after.device_ptrs, before.device_ptrs);
    assert_eq!(after.graph.captures, CAPTURE_REQUESTS);
    assert_eq!(after.graph.replays, REPLAY_REQUESTS);
    assert_eq!(after.graph.fallbacks, 0);
    assert_eq!(after.graph.invalidations, 0);
    assert_eq!(after.cuda_decode_submissions, TOTAL_REQUESTS);
    assert!(
        after.graph.allocation_counts.allocations > 0,
        "a real CUDA provider must own device allocations"
    );
    assert_eq!(after.kv_transfers, DeviceBindingTransferStats::default());
    assert_eq!(
        session.compressed_state_path_stats(),
        CompressedStatePathStats::default(),
        "Absent/Disabled compressed state must perform zero lookup, allocation, copy, sync, \
         telemetry, metadata-clone, and environment-read work"
    );
    drop(session);
    assert_eq!(
        compressed_state_map_lookups(),
        map_lookups_before,
        "default-off load/prefill/warm/capture/replay/teardown must not probe state maps"
    );

    eprintln!(
        "default-off CUDA proof: requests={TOTAL_REQUESTS} warm={WARM_DECODE_REQUESTS} \
         captures={} replays={} cuda_submissions={} state={:?}",
        after.graph.captures,
        after.graph.replays,
        after.cuda_decode_submissions,
        CompressedStatePathStats::default()
    );
    Ok(())
}
