//! Startup registration reaches real ordinary Native factors, never model-name routing.
#![cfg(feature = "native-backend")]
use onnx_genai_engine::{
    AdapterSelection, Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest,
    NativeDecodeDevice, StartupLoraAdapter,
};
use prost::Message;
use std::path::{Path, PathBuf};
mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_automatic_lora_decoder.rs"
    ));
}
mod source_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_automatic_lora_sources.rs"
    ));
}
fn request(reset: bool) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4]));
    request.options.max_new_tokens = 2;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    if reset {
        request.options.adapter_selection = Some(AdapterSelection::default().with_row([]));
    }
    request
}
fn scored(mut request: GenerateRequest, vocabulary: usize) -> GenerateRequest {
    request.options.top_logprobs = Some(vocabulary);
    request.options.logprob_source = onnx_genai_engine::LogprobSource::Model;
    request
}
fn log_odds(result: &onnx_genai_engine::GenerateResult, tokens: &fixture::FixtureTokens) -> f32 {
    let top = result.logprobs.as_ref().unwrap().first().unwrap().top();
    let score = |id| top.iter().find(|(token, _)| *token == id).unwrap().1;
    score(tokens.positive) - score(tokens.negative)
}

fn config(path: PathBuf, scale: f32, without_apply: bool) -> EngineConfig {
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        startup_lora: vec![StartupLoraAdapter { path, scale }],
        startup_lora_init_without_apply: without_apply,
        limits: onnx_genai_engine::ResourceLimits {
            host_ram_limit: onnx_genai_engine::ResourceLimit::Bytes(128 * 1024 * 1024),
            ..Default::default()
        },
        ..Default::default()
    }
}
fn package(
    root: &Path,
    external: &Path,
    declared: bool,
    packed: bool,
) -> anyhow::Result<fixture::FixtureTokens> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let tokens = if packed {
        source_fixture::build_with_block_aligned_factor_input(root, &source)?
    } else {
        fixture::build(root, &source)?
    };
    source_fixture::convert_to_gguf(root, packed)?;
    std::fs::copy(root.join("adapters/red/adapter.gguf"), external)?;
    let path = root.join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    if !declared {
        metadata
            .as_mapping_mut()
            .unwrap()
            .remove(serde_yaml::Value::String("adapters".into()));
        let path = root.join("model.onnx");
        let mut model =
            onnx_runtime_loader::proto::onnx::ModelProto::decode(std::fs::read(&path)?.as_slice())?;
        let graph = model.graph.as_mut().unwrap();
        for initializer in &mut graph.initializer {
            if initializer.name == "exported.opaque.matrix" {
                initializer.name = "literal.projection.weight".into();
            }
        }
        for node in &mut graph.node {
            for input in &mut node.input {
                if input == "exported.opaque.matrix" {
                    *input = "literal.projection.weight".into();
                }
            }
        }
        std::fs::write(path, model.encode_to_vec())?;
    }
    std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
    if !declared {
        std::fs::remove_dir_all(root.join("adapters"))?;
    }
    Ok(tokens)
}
#[test]
fn startup_lora_real_native_signed_defaults_reset_and_without_apply_keep_base_immutable()
-> anyhow::Result<()> {
    use ProjectionLayout::*;
    for (declared, packed, layout) in [
        (false, false, RightStoredInOut),
        (false, true, RightStoredInOut),
        (false, false, LeftStoredOutIn),
        (false, true, LeftStoredOutIn),
        (false, false, RightViewOfOutIn),
        (false, true, RightViewOfOutIn),
        (false, false, LeftViewOfInOut),
        (false, true, LeftViewOfInOut),
        (true, false, RightStoredInOut),
        (true, true, RightStoredInOut),
    ] {
        let root = tempfile::tempdir()?;
        let external = tempfile::tempdir()?;
        let path = external.path().join("operator,adapter.gguf");
        let tokens = package(root.path(), &path, declared, packed)?;
        if !declared {
            projection_layout(root.path(), layout)?;
        }
        let base = std::fs::read(root.path().join("model.onnx"))?;
        let tokenizer: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.path().join("tokenizer.json"))?)?;
        let vocabulary = tokenizer["model"]["vocab"].as_object().unwrap().len();
        let mut fresh = Engine::from_dir(
            root.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        let fresh_base = fresh.generate(scored(request(false), vocabulary))?;
        let fresh_odds = log_odds(&fresh_base, &tokens);

        for (scale, without_apply) in [
            (1.0, false),
            (-1.0, false),
            (0.5, false),
            (0.0, false),
            (1.0, true),
        ] {
            let mut engine =
                Engine::from_dir(root.path(), config(path.clone(), scale, without_apply))?;
            let baseline_result = engine.generate(scored(request(true), vocabulary))?;
            let baseline_odds = log_odds(&baseline_result, &tokens);
            assert!(
                (baseline_odds - fresh_odds).abs() < 1e-6,
                "explicit reset must equal an independent Engine with no startup adapter"
            );
            assert_eq!(baseline_result.token_ids, fresh_base.token_ids);
            let baseline = baseline_result.token_ids;
            let expected: Vec<u32> = if without_apply || scale == 0.0 {
                baseline.to_vec()
            } else {
                vec![
                    if scale > 0.0 {
                        tokens.positive
                    } else {
                        tokens.negative
                    };
                    2
                ]
            };
            let adapted = engine.generate(scored(request(false), vocabulary))?;
            let expected_shift = if without_apply { 0.0 } else { 60.0 * scale };
            assert!(
                (log_odds(&adapted, &tokens) - baseline_odds - expected_shift).abs() < 1e-4,
                "the real model-output log-odds must change by the fixture's exact signed B@A coefficient, scale={scale}"
            );
            assert_eq!(
                adapted.token_ids, expected,
                "declared={declared}, scale={scale}, deferred={without_apply}"
            );
            let reset = engine.generate(scored(request(true), vocabulary))?;
            assert_eq!(reset.token_ids, baseline);
            assert!((log_odds(&reset, &tokens) - baseline_odds).abs() < 1e-6);
            assert_eq!(std::fs::read(root.path().join("model.onnx"))?, base);
        }
    }
    Ok(())
}
#[test]
fn startup_lora_invalid_source_does_not_publish_and_corrected_registration_retries()
-> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let external = tempfile::tempdir()?;
    let path = external.path().join("valid.gguf");
    let tokens = package(root.path(), &path, true, false)?;
    for invalid in [
        external.path().join("missing.gguf"),
        external.path().join("invalid.gguf"),
    ] {
        if invalid.file_name().unwrap() == "invalid.gguf" {
            std::fs::write(&invalid, b"not a GGUF adapter")?;
        }
        let mut candidate = config(path.clone(), 1.0, false);
        candidate.startup_lora.push(StartupLoraAdapter {
            path: invalid.clone(),
            scale: -1.0,
        });
        let error = Engine::from_dir(root.path(), candidate)
            .err()
            .expect("invalid second registration must reject the whole unpublished Engine");
        assert!(format!("{error:#}").contains("lora"), "{error:#}");
        let mut engine = Engine::from_dir(root.path(), config(path.clone(), 1.0, false))?;
        assert_eq!(
            engine.generate(request(false))?.token_ids,
            [tokens.positive; 2]
        );
    }
    Ok(())
}

struct ProcessPolicy {
    manager: onnx_runtime_memory_governor::ProcessMemoryManager,
    host: std::sync::Mutex<Option<onnx_genai_engine::HostMemoryAuthority>>,
    device: std::sync::Mutex<Option<onnx_genai_engine::DeviceMemoryAuthority>>,
}
impl onnx_genai_engine::MemoryAuthorityProvider for ProcessPolicy {
    fn host_authority(
        &self,
        host: u64,
        disk: u64,
    ) -> anyhow::Result<onnx_genai_engine::HostMemoryAuthority> {
        let mut shared = self.host.lock().unwrap();
        let authority =
            shared.get_or_insert_with(|| onnx_genai_engine::HostMemoryAuthority::new(host, disk));
        anyhow::ensure!(
            authority.host_limit() == host && authority.disk_limit() == disk,
            "test policy must keep one unchanged Host/Disk authority across retry"
        );
        Ok(authority.clone())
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
        let mut shared = self.device.lock().unwrap();
        let authority = shared.get_or_insert_with(|| {
            onnx_genai_engine::DeviceMemoryAuthority::new(domain.clone(), bytes)
        });
        anyhow::ensure!(
            authority.domain() == domain && authority.limit_bytes() == bytes,
            "test device authority must remain unchanged across retry"
        );
        Ok(authority.clone())
    }
}

#[test]
fn startup_lora_process_budget_refusal_releases_and_same_authority_retries() -> anyhow::Result<()> {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{ProcessMemoryLimits, ProcessMemoryManager};
    let root = tempfile::tempdir()?;
    let external = tempfile::tempdir()?;
    let path = external.path().join("budgeted.gguf");
    let tokens = package(root.path(), &path, true, false)?;
    let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
        host_bytes: 1,
        ..ProcessMemoryLimits::UNLIMITED
    })?;
    let policy = std::sync::Arc::new(ProcessPolicy {
        manager: manager.clone(),
        host: Default::default(),
        device: Default::default(),
    });
    let mut refused = Engine::from_dir_with_memory_authority_provider(
        root.path(),
        config(path.clone(), -1.0, false),
        policy.clone(),
    )?;
    let error = refused.generate(request(false)).expect_err("real Native generation admission must reject its process-governed Host backing under a one-byte process budget");
    drop(refused);
    eprintln!("actual startup request process-admission refusal: {error:#}");
    assert!(
        error.chain().any(|cause| cause
            .downcast_ref::<onnx_runtime_memory_api::MemoryError>()
            .is_some()),
        "{error:#}"
    );
    assert_eq!(
        manager.process_used(Tier::Host),
        0,
        "failed request and dropped Engine release every admitted owner after refusal"
    );
    manager.set_process_limit(Tier::Host, 64 * 1024 * 1024)?;
    let mut engine = Engine::from_dir_with_memory_authority_provider(
        root.path(),
        config(path, -1.0, false),
        policy,
    )?;
    assert_eq!(
        engine.generate(request(false))?.token_ids,
        [tokens.negative; 2]
    );
    assert!(manager.process_used(Tier::Host) > 0);
    drop(engine);
    assert_eq!(
        manager.process_used(Tier::Host),
        0,
        "loaded factors and their source/graph owners release before all funding"
    );
    Ok(())
}

#[test]
fn startup_lora_without_apply_loads_beyond_active_composition_capacity_and_enables_later()
-> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let external = tempfile::tempdir()?;
    let path = external.path().join("registered.gguf");
    let tokens = package(root.path(), &path, true, false)?;
    let metadata_path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata_path)?)?;
    metadata["adapters"]["selection"]["max_adapters"] = serde_yaml::to_value(1)?;
    std::fs::write(metadata_path, serde_yaml::to_string(&metadata)?)?;
    let mut candidate = config(path.clone(), 1.0, false);
    candidate
        .startup_lora
        .push(StartupLoraAdapter { path, scale: -1.0 });
    let error = Engine::from_dir(root.path(), candidate.clone())
        .err()
        .expect("two initially active registrations cannot exceed explicit capacity one");
    assert!(
        format!("{error:#}").contains("--lora-init-without-apply"),
        "{error:#}"
    );
    candidate.startup_lora_init_without_apply = true;
    let mut engine = Engine::from_dir(root.path(), candidate)?;
    assert_eq!(
        engine.adapter_lifecycle_diagnostic().loads,
        2,
        "without-apply still materializes both actual factor sources"
    );
    let baseline = engine.generate(request(true))?.token_ids;
    assert_eq!(engine.generate(request(false))?.token_ids, baseline);
    let alias = engine
        .adapter_service()
        .unwrap()
        .artifacts
        .iter()
        .find(|(_, artifact)| artifact.index == 3)
        .unwrap()
        .0
        .clone();
    let mut selected = request(false);
    selected.options.adapter_selection = Some(
        AdapterSelection::default()
            .with_row([onnx_genai_engine::AdapterActivation::new(alias, -1.0)]),
    );
    assert_eq!(engine.generate(selected)?.token_ids, [tokens.negative; 2]);
    assert_eq!(engine.generate(request(false))?.token_ids, baseline);
    Ok(())
}

#[derive(Clone, Copy)]
enum ProjectionLayout {
    RightStoredInOut,
    LeftStoredOutIn,
    RightViewOfOutIn,
    LeftViewOfInOut,
}
fn projection_layout(root: &Path, layout: ProjectionLayout) -> anyhow::Result<()> {
    use ProjectionLayout::*;
    use onnx_runtime_loader::proto::onnx;
    let left = matches!(layout, LeftStoredOutIn | LeftViewOfInOut);
    let view = matches!(layout, RightViewOfOutIn | LeftViewOfInOut);
    let path = root.join("model.onnx");
    let mut model = onnx::ModelProto::decode(std::fs::read(&path)?.as_slice())?;
    let graph = model.graph.as_mut().unwrap();
    if matches!(layout, LeftStoredOutIn | RightViewOfOutIn) {
        let target = graph
            .initializer
            .iter_mut()
            .find(|tensor| tensor.name == "literal.projection.weight")
            .unwrap();
        let [rows, columns]: [i64; 2] = target.dims.clone().try_into().unwrap();
        let rows = usize::try_from(rows)?;
        let columns = usize::try_from(columns)?;
        assert!(target.raw_data.is_empty());
        let mut transposed = vec![0.0; target.float_data.len()];
        for row in 0..rows {
            for column in 0..columns {
                transposed[column * rows + row] = target.float_data[row * columns + column];
            }
        }
        target.float_data = transposed;
        target.dims.reverse();
    }
    let position = graph
        .node
        .iter()
        .position(|node| {
            node.op_type == "MatMul"
                && node
                    .input
                    .iter()
                    .any(|name| name == "literal.projection.weight")
        })
        .unwrap();
    let activation = graph.node[position].input[0].clone();
    let output = graph.node[position].output[0].clone();
    let weight = if view {
        "fixture.weight.view"
    } else {
        "literal.projection.weight"
    };
    let transpose = |input: String, output: String, perm: Vec<i64>| onnx::NodeProto {
        op_type: "Transpose".into(),
        input: vec![input],
        output: vec![output],
        attribute: vec![onnx::AttributeProto {
            name: "perm".into(),
            r#type: 7,
            ints: perm,
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut inserted = 0;
    if view {
        graph.node.insert(
            position,
            transpose(
                "literal.projection.weight".into(),
                weight.into(),
                vec![1, 0],
            ),
        );
        inserted += 1;
    }
    if left {
        graph.node.insert(
            position + inserted,
            transpose(
                activation,
                "fixture.activation.transposed".into(),
                vec![0, 2, 1],
            ),
        );
        inserted += 1;
        graph.node[position + inserted].input =
            vec![weight.into(), "fixture.activation.transposed".into()];
        graph.node[position + inserted].output = vec!["fixture.projection.transposed".into()];
        graph.node.insert(
            position + inserted + 1,
            transpose(
                "fixture.projection.transposed".into(),
                output,
                vec![0, 2, 1],
            ),
        );
    } else {
        graph.node[position + inserted].input[1] = weight.into();
    }
    std::fs::write(path, model.encode_to_vec())?;
    Ok(())
}

#[test]
fn startup_lora_worker_factory_rejects_changed_external_payload_and_retries_same_proof()
-> anyhow::Result<()> {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{ProcessMemoryLimits, ProcessMemoryManager};
    let root = tempfile::tempdir()?;
    let external = tempfile::tempdir()?;
    let path = external.path().join("frozen.gguf");
    let tokens = package(root.path(), &path, true, false)?;
    let original = std::fs::read(&path)?;
    let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
        host_bytes: 128 * 1024 * 1024,
        ..ProcessMemoryLimits::UNLIMITED
    })?;
    let policy = std::sync::Arc::new(ProcessPolicy {
        manager: manager.clone(),
        host: Default::default(),
        device: Default::default(),
    });
    let config = config(path.clone(), 1.0, false);
    let primary = Engine::from_dir_with_memory_authority_provider(
        root.path(),
        config.clone(),
        policy.clone(),
    )?;
    let factory = primary.native_cpu_worker_factory(root.path().to_owned(), config, policy)?;
    let before_host = primary.resource_snapshot().host_ram.used;
    let before_process = manager.process_used(Tier::Host);
    std::fs::copy(root.path().join("adapters/blue/adapter.gguf"), &path)?;
    let error = factory
        .build_worker()
        .err()
        .expect("a secondary owner cannot publish factors from a changed same-path GGUF payload");
    let text = format!("{error:#}");
    assert!(
        text.contains("source identity changed") && text.contains("frozen.gguf"),
        "{text}"
    );
    assert_eq!(
        primary.resource_snapshot().host_ram.used,
        before_host,
        "unpublished changed worker releases source/graph/factor owners"
    );
    assert_eq!(manager.process_used(Tier::Host), before_process);
    std::fs::write(&path, original)?;
    let mut worker = factory.build_worker()?;
    assert_eq!(
        worker.generate(request(false))?.token_ids,
        [tokens.positive; 2]
    );
    drop(worker);
    assert_eq!(primary.resource_snapshot().host_ram.used, before_host);
    assert_eq!(manager.process_used(Tier::Host), before_process);
    drop(primary);
    drop(factory);
    assert_eq!(manager.process_used(Tier::Host), 0);
    Ok(())
}

#[test]
fn startup_lora_auto_uses_native_and_explicit_ort_or_device_requests_fail_without_fallback()
-> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let external = tempfile::tempdir()?;
    let path = external.path().join("backend.gguf");
    let tokens = package(root.path(), &path, false, false)?;
    let mut selected = config(path.clone(), 1.0, false);
    selected.decode_backend = EngineDecodeBackend::Auto;
    let mut engine = Engine::from_dir(root.path(), selected)?;
    assert_eq!(engine.decode_backend(), EngineDecodeBackend::Native);
    assert_eq!(
        engine.generate(request(false))?.token_ids,
        [tokens.positive; 2]
    );
    let mut rejected = config(path.clone(), 1.0, false);
    rejected.decode_backend = EngineDecodeBackend::Ort;
    let error = Engine::from_dir(root.path(), rejected)
        .err()
        .expect("explicit ORT cannot silently run base weights or switch its requested backend");
    let text = format!("{error:#}");
    assert!(
        text.contains("--lora") && text.contains("ORT") && text.contains("Native CPU"),
        "{text}"
    );
    let mut rejected = config(path, 1.0, false);
    rejected.native_device = Some(NativeDecodeDevice::Cuda { index: Some(0) });
    let error = Engine::from_dir(root.path(), rejected)
        .err()
        .expect("an unsupported device choice cannot silently switch to CPU or ORT");
    let text = format!("{error:#}");
    assert!(
        text.contains("Cuda") && text.contains("--device cpu"),
        "{text}"
    );
    Ok(())
}
