//! Saved PEFT factors applied to a real immutable packed Native projection.
#![cfg(feature = "native-backend")]
use onnx_genai_engine::{
    AdapterActivation, AdapterSelection, Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt,
    GenerateRequest, NativeDecodeDevice,
};
use std::path::{Path, PathBuf};
#[path = "../../../tests/fixtures/build_packed_lora_decoder.rs"]
mod fixture;
fn source() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm")
}
fn config() -> EngineConfig {
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        ..Default::default()
    }
}
fn request(alias: Option<(&str, f32)>) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4]));
    request.options.max_new_tokens = 2;
    request.options.stop_on_eos = false;
    request.options.greedy = true;
    request.options.adapter_selection = Some(
        AdapterSelection::default()
            .with_row(alias.map(|(alias, scale)| AdapterActivation::new(alias, scale))),
    );
    request
}
#[test]
fn packed_native_saved_factors_change_real_tokens_and_reset_without_mutating_base()
-> anyhow::Result<()> {
    for bits in [2, 4, 8] {
        let root = tempfile::tempdir()?;
        let tokens = fixture::build(root.path(), &source(), bits)?;
        let original = std::fs::read(root.path().join("model.onnx"))?;
        let mut engine = Engine::from_dir(root.path(), config())?;
        let mut fresh = Engine::from_dir(root.path(), config())?;
        let baseline = fresh.generate(request(None))?.token_ids;
        let metrics =
            std::sync::Arc::new(onnx_genai_engine::execution_metrics::ExecutionMetrics::default());
        for (alias, scale, expected) in [
            ("red", 1., tokens.positive),
            ("red", -1., tokens.negative),
            ("blue", 1., tokens.negative),
            ("red", 0.5, tokens.positive),
            ("red", -0.5, tokens.negative),
        ] {
            let before = metrics.snapshot().ordinary_forwards;
            let result = observed(&mut engine, &metrics, request(Some((alias, scale))))?;
            assert_eq!(
                &*result.token_ids,
                &[expected, expected],
                "bits={bits} {alias}@{scale}"
            );
            assert!(
                metrics.snapshot().ordinary_forwards > before,
                "actual Native forward must execute"
            );
            assert_eq!(
                engine.generate(request(None))?.token_ids,
                baseline,
                "explicit empty selection must restore base after strength/identity changes"
            );
        }
        let mut cancel = request(None);
        cancel.options.adapter_selection = Some(AdapterSelection::default().with_row([
            AdapterActivation::new("red", 0.5),
            AdapterActivation::new("blue", 0.5),
        ]));
        assert_eq!(
            engine.generate(cancel)?.token_ids,
            baseline,
            "opposite saved factors cancel in the canonical low-rank path"
        );
        assert_eq!(std::fs::read(root.path().join("model.onnx"))?, original);
    }
    Ok(())
}

fn observed(
    engine: &mut Engine,
    metrics: &std::sync::Arc<onnx_genai_engine::execution_metrics::ExecutionMetrics>,
    mut request: GenerateRequest,
) -> anyhow::Result<onnx_genai_engine::GenerateResult> {
    let _worker =
        onnx_genai_engine::execution_metrics::ExecutionObservation::Enabled(metrics.clone())
            .enter_worker();
    let owner = metrics.queued();
    request.options.execution_ticket = Some(owner.ticket());
    engine.generate(request)
}
struct ProcessPolicy {
    manager: onnx_runtime_memory_governor::ProcessMemoryManager,
}
impl onnx_genai_engine::MemoryAuthorityProvider for ProcessPolicy {
    fn host_authority(
        &self,
        host: u64,
        disk: u64,
    ) -> anyhow::Result<onnx_genai_engine::HostMemoryAuthority> {
        Ok(onnx_genai_engine::HostMemoryAuthority::new(host, disk))
    }
    fn process_memory_manager(&self) -> onnx_runtime_memory_governor::ProcessMemoryManager {
        self.manager.clone()
    }
    fn validate_limit(
        &self,
        _: &onnx_genai_engine::DeviceCompatibilityDomain,
        _: onnx_genai_engine::ResourceLimit,
    ) -> anyhow::Result<()> {
        Ok(())
    }
    fn authority(
        &self,
        domain: &onnx_genai_engine::DeviceCompatibilityDomain,
        bytes: u64,
    ) -> anyhow::Result<onnx_genai_engine::DeviceMemoryAuthority> {
        Ok(onnx_genai_engine::DeviceMemoryAuthority::new(
            domain.clone(),
            bytes,
        ))
    }
}

#[test]
fn square_packed_axes_refuse_in_out_and_valid_reload_reuses_process_authority() -> anyhow::Result<()>
{
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{ProcessMemoryLimits, ProcessMemoryManager};
    let root = tempfile::tempdir()?;
    fixture::build(root.path(), &source(), 4)?;
    fixture::square(root.path(), "in_out")?;
    let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
        host_bytes: 64 * 1024 * 1024,
        ..ProcessMemoryLimits::UNLIMITED
    })?;
    let policy = std::sync::Arc::new(ProcessPolicy {
        manager: manager.clone(),
    });
    let error = match Engine::from_dir_with_memory_authority_provider(
        root.path(),
        config(),
        policy.clone(),
    ) {
        Ok(_) => anyhow::bail!("square packed coefficients must still require explicit OutIn axes"),
        Err(error) => error,
    };
    let text = format!("{error:#}");
    assert!(text.contains("axes") && text.contains("OutIn"), "{text}");
    assert_eq!(
        manager.process_used(Tier::Host),
        0,
        "failed factory releases source/session allocations"
    );
    fixture::square(root.path(), "out_in")?;
    let mut engine =
        Engine::from_dir_with_memory_authority_provider(root.path(), config(), policy)?;
    let metrics =
        std::sync::Arc::new(onnx_genai_engine::execution_metrics::ExecutionMetrics::default());
    observed(&mut engine, &metrics, request(None))?;
    assert!(metrics.snapshot().ordinary_forwards > 0);
    drop(engine);
    assert_eq!(manager.process_used(Tier::Host), 0);
    Ok(())
}
