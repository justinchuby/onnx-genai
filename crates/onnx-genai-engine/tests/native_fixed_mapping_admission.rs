#![cfg(feature = "native-backend")]

use onnx_genai_engine::{
    DeviceCompatibilityDomain, DeviceMemoryAuthority, Engine, EngineConfig, EngineDecodeBackend,
    GeneratePrompt, GenerateRequest, MemoryAuthorityProvider, NativeDecodeDevice, ResourceLimit,
};
use onnx_runtime_loader::proto::onnx;
use onnx_runtime_memory_api::Tier;
use onnx_runtime_memory_governor::{ProcessMemoryLimits, ProcessMemoryManager};
use prost::Message;
use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

struct RealProcessPolicy {
    manager: ProcessMemoryManager,
    device_creations: AtomicUsize,
}
impl MemoryAuthorityProvider for RealProcessPolicy {
    fn host_authority(
        &self,
        host_bytes: u64,
        disk_bytes: u64,
    ) -> anyhow::Result<onnx_genai_engine::HostMemoryAuthority> {
        Ok(onnx_genai_engine::HostMemoryAuthority::new(
            host_bytes, disk_bytes,
        ))
    }

    fn process_memory_manager(&self) -> ProcessMemoryManager {
        self.manager.clone()
    }
    fn validate_limit(
        &self,
        _: &DeviceCompatibilityDomain,
        _: ResourceLimit,
    ) -> anyhow::Result<()> {
        Ok(())
    }
    fn authority(
        &self,
        domain: &DeviceCompatibilityDomain,
        bytes: u64,
    ) -> anyhow::Result<DeviceMemoryAuthority> {
        self.device_creations.fetch_add(1, Ordering::SeqCst);
        Ok(DeviceMemoryAuthority::new(domain.clone(), bytes))
    }
}

#[test]
fn native_external_weights_refuse_in_early_planning_and_retry_on_same_process_policy()
-> anyhow::Result<()> {
    const MAPPED_CAPACITY: usize = 64 * 1024;
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let root = tempfile::tempdir()?;
    std::fs::copy(
        fixture.join("tokenizer.json"),
        root.path().join("tokenizer.json"),
    )?;
    let metadata = std::fs::read_to_string(fixture.join("inference_metadata.yaml"))?;
    let binary_metadata =
        metadata.replace("artifact: model.onnx.textproto", "artifact: model.onnx");
    assert_ne!(
        binary_metadata, metadata,
        "fixture metadata must bind the decoder artifact"
    );
    std::fs::write(root.path().join("inference_metadata.yaml"), binary_metadata)?;
    let bytes = onnx_runtime_loader::read_model_binary(
        fixture.join("model.onnx.textproto"),
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )?;
    let mut model = onnx::ModelProto::decode(bytes.as_slice())?;
    let tensor = model
        .graph
        .as_mut()
        .unwrap()
        .initializer
        .iter_mut()
        .find(|tensor| tensor.name == "Unsqueeze_axes")
        .unwrap();
    let axes = std::mem::take(&mut tensor.raw_data);
    assert_eq!(axes.len(), 16, "fixture's authored i64 Unsqueeze axes");
    let mut payload = vec![0_u8; MAPPED_CAPACITY];
    payload[..axes.len()].copy_from_slice(&axes);
    std::fs::write(root.path().join("weights.bin"), payload)?;
    tensor.data_location = onnx::tensor_proto::DataLocation::External as i32;
    tensor.external_data = [
        ("location", "weights.bin".to_string()),
        ("offset", "0".to_string()),
        ("length", axes.len().to_string()),
    ]
    .into_iter()
    .map(|(key, value)| onnx::StringStringEntryProto {
        key: key.into(),
        value,
    })
    .collect();
    std::fs::write(root.path().join("model.onnx"), model.encode_to_vec())?;
    let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
        host_bytes: (MAPPED_CAPACITY - 1) as u64,
        ..ProcessMemoryLimits::UNLIMITED
    })?;
    let policy = Arc::new(RealProcessPolicy {
        manager: manager.clone(),
        device_creations: AtomicUsize::new(0),
    });
    let config = || EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        limits: onnx_genai_engine::ResourceLimits {
            host_ram_limit: ResourceLimit::Bytes(8 * 1024 * 1024),
            ..Default::default()
        },
        ..Default::default()
    };
    let error = match Engine::from_dir_with_memory_authority_provider(
        root.path(),
        config(),
        policy.clone(),
    ) {
        Ok(_) => anyhow::bail!(
            "early planning must refuse the full 64KiB mapping although only 16 bytes are referenced"
        ),
        Err(error) => error,
    };
    let chain = format!("{error:#}");
    assert!(
        chain.contains("load Native CPU planning graph with pre-admitted external Host backing"),
        "{chain}"
    );
    assert!(
        error.chain().any(|cause| matches!(
            cause.downcast_ref::<onnx_runtime_loader::LoaderError>(),
            Some(onnx_runtime_loader::LoaderError::ExternalMappingAdmission { .. })
        )),
        "{chain}"
    );
    assert_eq!(
        policy.device_creations.load(Ordering::SeqCst),
        0,
        "refusal precedes final device/governor construction"
    );
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert!(manager.snapshot()?.external_capacities.is_empty());
    manager.set_process_limit(Tier::Host, 8 * 1024 * 1024)?;
    let mut engine =
        Engine::from_dir_with_memory_authority_provider(root.path(), config(), policy.clone())?;
    let snapshot = manager.snapshot()?;
    assert_eq!(
        snapshot.external_capacities.len(),
        1,
        "planning backing must be released before the one final store"
    );
    assert_eq!(
        snapshot.external_capacities[0].bytes,
        MAPPED_CAPACITY as u64
    );
    assert!(
        engine
            .governor()
            .process_memory_manager()
            .is_same_instance(&manager)
    );
    assert!(engine.governor().memory_accounting().host_snapshot().used >= MAPPED_CAPACITY as u64);
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 2;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    assert_eq!(engine.generate(request)?.token_ids, vec![1, 1]);
    drop(engine);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert!(manager.snapshot()?.external_capacities.is_empty());
    Ok(())
}
