//! Saved PEFT factors applied to a real immutable packed Native projection.
#![cfg(feature = "native-backend")]
use crate::{
    AdapterActivation, AdapterSelection, Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt,
    GenerateRequest, NativeDecodeDevice,
};
use std::path::{Path, PathBuf};
#[path = "../../../../../../tests/fixtures/build_packed_lora_decoder.rs"]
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
fn observed(
    engine: &mut Engine,
    metrics: &std::sync::Arc<crate::execution_metrics::ExecutionMetrics>,
    mut request: GenerateRequest,
) -> anyhow::Result<crate::GenerateResult> {
    let _worker =
        crate::execution_metrics::ExecutionObservation::Enabled(metrics.clone()).enter_worker();
    let owner = metrics.queued();
    request.options.execution_ticket = Some(owner.ticket());
    engine.generate(request)
}

#[test]
fn packed_saved_factors_admit_host_backing_before_forward_and_retry_same_engine()
-> anyhow::Result<()> {
    use onnx_runtime_memory_api::{MemoryRole, Tier};
    use onnx_runtime_memory_governor::{HolderId, MemoryGovernor};
    for bits in [2, 4, 8] {
        let root = tempfile::tempdir()?;
        let tokens = fixture::build(root.path(), &source(), bits)?;
        assert_ne!(
            tokens.positive, tokens.negative,
            "saved adapters have independent distinct token oracles"
        );
        let policy = std::sync::Arc::new(SharedHostPolicy {
            host: crate::HostMemoryAuthority::new(64 * 1024 * 1024, 0),
            manager: onnx_runtime_memory_governor::ProcessMemoryManager::new()?,
        });
        let mut configuration = config();
        configuration.limits.host_ram_limit = crate::ResourceLimit::Bytes(64 * 1024 * 1024);
        let mut engine = Engine::from_dir_with_memory_authority_provider(
            root.path(),
            configuration,
            policy.clone(),
        )?;
        let metrics = std::sync::Arc::new(crate::execution_metrics::ExecutionMetrics::default());
        observed(&mut engine, &metrics, request(None))?;
        let authority = engine
            .native_adapters
            .as_ref()
            .expect("actual Native participant must own saved factor runtime")
            .cache
            .authority
            .as_ref()
            .expect("factor runtime must retain actual Host authority")
            .clone();
        assert_eq!(
            authority.authority_id(Tier::Host),
            policy.host.host_authority_id(),
            "factor authority must be the exact shared book being pressured"
        );
        assert_eq!(
            engine.governor.memory().authority_id(Tier::Host),
            authority.authority_id(Tier::Host),
            "outer and factor books share the explicit serving provider"
        );
        // Admission may reclaim idle caches. Exhaust that bounded reclaim
        // opportunity before measuring a deliberately impossible factor budget.
        let before_reclaim = authority.used(Tier::Host);
        match authority.reserve(
            Tier::Host,
            policy.host.host_limit(),
            MemoryRole::Activation,
            HolderId::new(990),
        ) {
            Ok(lease) => drop(lease),
            Err(onnx_runtime_memory_api::MemoryError::TierExhausted { .. }) => {}
            Err(error) => return Err(error.into()),
        }
        eprintln!(
            "packed bits={bits} exact Host authority={:?} idle-pressure used {before_reclaim} -> {}",
            authority.authority_id(Tier::Host),
            authority.used(Tier::Host)
        );
        let pressure = authority.reserve(
            Tier::Host,
            authority.available(Tier::Host) - 16,
            MemoryRole::Activation,
            HolderId::new(991),
        )?;
        let used = authority.used(Tier::Host);
        assert_eq!(
            authority.available(Tier::Host),
            16,
            "fixed admitted pressure must leave exactly sixteen Host bytes"
        );
        let before = metrics.snapshot().ordinary_forwards;
        let error = observed(&mut engine, &metrics, request(Some(("red", 1.)))).expect_err(
            "saved factor preparation cannot fit sixteen bytes of actual Host ledger headroom",
        );
        let text = format!("{error:#}");
        assert!(
            text.contains("Host") || text.contains("host") || text.contains("budget"),
            "{text}"
        );
        assert_eq!(
            metrics.snapshot().ordinary_forwards,
            before,
            "factor admission refusal precedes target graph execution: {text}"
        );
        assert_eq!(
            authority.used(Tier::Host),
            used,
            "failed factor preparation refunds admitted backing: {text}"
        );
        drop(pressure);
        assert_eq!(
            &*observed(&mut engine, &metrics, request(Some(("red", 1.))))?.token_ids,
            &[tokens.positive, tokens.positive]
        );
        assert!(metrics.snapshot().ordinary_forwards > before);
        drop(engine);
        assert_eq!(
            authority.used(Tier::Host),
            0,
            "base/session/factor owners release actual Host ledger backing"
        );
    }
    Ok(())
}

struct SharedHostPolicy {
    host: crate::HostMemoryAuthority,
    manager: onnx_runtime_memory_governor::ProcessMemoryManager,
}
impl crate::MemoryAuthorityProvider for SharedHostPolicy {
    fn host_authority(&self, _: u64, _: u64) -> anyhow::Result<crate::HostMemoryAuthority> {
        Ok(self.host.clone())
    }
    fn process_memory_manager(&self) -> onnx_runtime_memory_governor::ProcessMemoryManager {
        self.manager.clone()
    }
    fn validate_limit(
        &self,
        _: &crate::DeviceCompatibilityDomain,
        _: crate::ResourceLimit,
    ) -> anyhow::Result<()> {
        Ok(())
    }
    fn authority(
        &self,
        domain: &crate::DeviceCompatibilityDomain,
        bytes: u64,
    ) -> anyhow::Result<crate::DeviceMemoryAuthority> {
        Ok(crate::DeviceMemoryAuthority::new(domain.clone(), bytes))
    }
}
