use std::path::PathBuf;

use onnx_genai_engine::{
    DecodePrecision, Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest,
    NativeDecodeDevice,
};

#[allow(dead_code)]
pub fn assert_native_matches_ort_greedy(
    model_dir_env: &str,
    prompt: &str,
    expected_tokens: &[u32],
) -> anyhow::Result<()> {
    let Some(model_dir) = cuda_model_dir(model_dir_env) else {
        return Ok(());
    };
    let ort = generate(
        &model_dir,
        EngineDecodeBackend::Ort,
        None,
        DecodePrecision::Model,
        prompt,
        expected_tokens.len(),
    )?;
    assert_eq!(
        ort, expected_tokens,
        "{model_dir_env} ORT CUDA greedy sequence drifted"
    );

    let native = generate(
        &model_dir,
        EngineDecodeBackend::Native,
        Some(NativeDecodeDevice::Cuda { index: Some(0) }),
        DecodePrecision::Model,
        prompt,
        expected_tokens.len(),
    )?;
    assert_eq!(
        native, expected_tokens,
        "{model_dir_env} native CUDA greedy sequence drifted"
    );
    assert_eq!(
        native, ort,
        "{model_dir_env} native and ORT CUDA greedy sequences diverged"
    );
    Ok(())
}

/// Assert that native CUDA decode with [`DecodePrecision::Fp16`] (the opt-in
/// fp32→fp16 decoder rewrite) reproduces the trusted ORT fp32 CUDA greedy stream
/// token-for-token. This locks the fp16-fused decode path for an fp32-activation
/// int4/block-32 (`accuracy_level=4`) model against its fp32 reference: any
/// divergence fails the test (no silent pass).
#[allow(dead_code)]
pub fn assert_native_fp16_matches_ort_greedy(
    model_dir_env: &str,
    prompt: &str,
    expected_tokens: &[u32],
) -> anyhow::Result<()> {
    let Some(model_dir) = cuda_model_dir(model_dir_env) else {
        return Ok(());
    };
    let ort = generate(
        &model_dir,
        EngineDecodeBackend::Ort,
        None,
        DecodePrecision::Model,
        prompt,
        expected_tokens.len(),
    )?;
    assert_eq!(
        ort, expected_tokens,
        "{model_dir_env} ORT CUDA fp32 greedy reference drifted"
    );

    let native_fp16 = generate(
        &model_dir,
        EngineDecodeBackend::Native,
        Some(NativeDecodeDevice::Cuda { index: Some(0) }),
        DecodePrecision::Fp16,
        prompt,
        expected_tokens.len(),
    )?;
    assert_eq!(
        native_fp16, expected_tokens,
        "{model_dir_env} native CUDA fp16-fused greedy sequence drifted from the locked stream"
    );
    assert_eq!(
        native_fp16, ort,
        "{model_dir_env} native CUDA fp16-fused decode diverged from the ORT fp32 reference"
    );
    Ok(())
}

#[allow(dead_code)]
pub fn assert_native_matches_golden(
    model_dir_env: &str,
    prompt: &str,
    expected_tokens: &[u32],
) -> anyhow::Result<()> {
    let Some(model_dir) = cuda_model_dir(model_dir_env) else {
        return Ok(());
    };
    let native = generate(
        &model_dir,
        EngineDecodeBackend::Native,
        Some(NativeDecodeDevice::Cuda { index: Some(0) }),
        DecodePrecision::Model,
        prompt,
        expected_tokens.len(),
    )?;
    assert_eq!(
        native, expected_tokens,
        "{model_dir_env} native CUDA greedy sequence drifted from its golden lock"
    );
    Ok(())
}

/// Like [`assert_native_matches_golden`], but pins CUDA-graph capture OFF
/// (`ONNX_GENAI_CUDA_GRAPH=0`) so the golden is captured/checked on the eager
/// native CUDA decode path. Used by exports whose graph shape cannot yet be
/// capture-planned (e.g. the composed Gemma-3n text export, whose merged
/// present-KV sequence axis is an opaque symbol the prefill workspace planner
/// cannot upper-bound), while the fused decode kernels themselves are exercised
/// identically in eager mode. The greedy stream is capture-independent (same
/// kernels, same reduction order), so this is a faithful lock of the decode
/// math including any wide (head_dim > 256) attention layers.
#[allow(dead_code)]
pub fn assert_native_matches_golden_eager(
    model_dir_env: &str,
    prompt: &str,
    expected_tokens: &[u32],
) -> anyhow::Result<()> {
    let Some(model_dir) = cuda_model_dir(model_dir_env) else {
        return Ok(());
    };
    unsafe {
        std::env::set_var("ONNX_GENAI_CUDA_GRAPH", "0");
    }
    let native = generate(
        &model_dir,
        EngineDecodeBackend::Native,
        Some(NativeDecodeDevice::Cuda { index: Some(0) }),
        DecodePrecision::Model,
        prompt,
        expected_tokens.len(),
    )?;
    assert_eq!(
        native, expected_tokens,
        "{model_dir_env} native CUDA (eager) greedy sequence drifted from its golden lock"
    );
    Ok(())
}

#[allow(dead_code)]
pub fn assert_native_long_context_eager_and_capture_match_prefix(
    model_dir_env: &str,
    prompt: &str,
    token_count: usize,
    expected_prefix: &[u32],
) -> anyhow::Result<()> {
    let Some(model_dir) = cuda_model_dir(model_dir_env) else {
        return Ok(());
    };
    unsafe {
        std::env::set_var("ONNX_GENAI_CUDA_GRAPH", "0");
    }
    let eager = generate(
        &model_dir,
        EngineDecodeBackend::Native,
        Some(NativeDecodeDevice::Cuda { index: Some(0) }),
        DecodePrecision::Model,
        prompt,
        token_count,
    )?;
    assert_eq!(
        eager.len(),
        token_count,
        "{model_dir_env} eager native CUDA long-context generation stopped early"
    );
    assert_eq!(
        &eager[..expected_prefix.len()],
        expected_prefix,
        "{model_dir_env} eager native CUDA long-context prefix drifted"
    );

    unsafe {
        std::env::set_var("ONNX_GENAI_CUDA_GRAPH", "1");
    }
    let captured = generate(
        &model_dir,
        EngineDecodeBackend::Native,
        Some(NativeDecodeDevice::Cuda { index: Some(0) }),
        DecodePrecision::Model,
        prompt,
        token_count,
    )?;
    assert_eq!(
        captured.len(),
        token_count,
        "{model_dir_env} captured native CUDA long-context generation stopped early"
    );
    assert_eq!(
        captured, eager,
        "{model_dir_env} native CUDA long-context capture diverged from eager"
    );
    Ok(())
}

/// Regression guard for the decode KV-bucket-growth workspace abort (Bug 1):
/// generate `token_count` tokens from a short (single-token-bucket) prompt with
/// the DEFAULT KV configuration and assert generation completes without the
/// governed-workspace invariant abort (`workspace invariant mismatch` /
/// `required > prepared`).
///
/// The KV capacity grows in powers of two (256, 512, 1024, …). Before the
/// rebucket re-prepare fix, the single-token decode step grew the KV bucket via
/// `ensure_capacity` but never re-sized the persistent `::Attention` fp32 score
/// scratch (`batch·q_heads·q_seq·total_seq·4`), so the first execute past a
/// power-of-two boundary needed exactly 2× the reserved workspace and hit the
/// strict prepared-workspace invariant. Generating past the first boundary
/// (256) from a short prompt is the minimal reproduction; a token_count of 320
/// crosses 256→512 with margin.
#[allow(dead_code)]
pub fn assert_generation_completes(
    model_dir_env: &str,
    prompt: &str,
    token_count: usize,
) -> anyhow::Result<()> {
    let Some(model_dir) = cuda_model_dir(model_dir_env) else {
        return Ok(());
    };
    let tokens = generate(
        &model_dir,
        EngineDecodeBackend::Native,
        Some(NativeDecodeDevice::Cuda { index: Some(0) }),
        DecodePrecision::Model,
        prompt,
        token_count,
    )?;
    assert_eq!(
        tokens.len(),
        token_count,
        "{model_dir_env} native CUDA generation returned {} of {token_count} tokens \
         (a short return means generation aborted mid-stream, e.g. the decode \
         KV-bucket-growth workspace invariant abort)",
        tokens.len(),
    );
    Ok(())
}

fn cuda_model_dir(model_dir_env: &str) -> Option<PathBuf> {
    let Some(model_dir) = std::env::var_os(model_dir_env).map(PathBuf::from) else {
        eprintln!("skipping decode lock: set {model_dir_env}");
        return None;
    };
    if !model_dir.is_dir() {
        eprintln!(
            "skipping decode lock for {model_dir_env}: model is not installed at {}",
            model_dir.display()
        );
        return None;
    }
    if let Err(error) = onnx_runtime_ep_cuda::CudaExecutionProvider::new(0) {
        eprintln!("skipping decode lock for {model_dir_env}: CUDA unavailable: {error}");
        return None;
    }
    unsafe {
        std::env::set_var("ONNX_GENAI_EP", "cuda");
    }
    Some(model_dir)
}

fn generate(
    model_dir: &std::path::Path,
    backend: EngineDecodeBackend,
    native_device: Option<NativeDecodeDevice>,
    decode_precision: DecodePrecision,
    prompt: &str,
    token_count: usize,
) -> anyhow::Result<onnx_genai_engine::TokenIds> {
    let mut engine = Engine::from_dir(
        model_dir,
        EngineConfig {
            decode_backend: backend,
            native_device,
            decode_precision,
            ..EngineConfig::default()
        },
    )?;
    let mut request = GenerateRequest::new(GeneratePrompt::Text(prompt.to_string()));
    request.options.max_new_tokens = token_count;
    request.options.temperature = 0.0;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    Ok(engine.generate(request)?.token_ids)
}
