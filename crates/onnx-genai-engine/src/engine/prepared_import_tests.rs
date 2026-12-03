use super::*;
use crate::{GgufImportPolicy, ImportedKvStorage};
use onnx_genai_scheduler::{ResourceLimit, ResourceLimits};
use onnx_runtime_ir::DataType;
use serde_json::Value;
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_edge_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_q4_source.rs"
    ));
}

fn config(cache: &Path) -> EngineConfig {
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(crate::NativeDecodeDevice::Cpu),
        limits: ResourceLimits {
            vram_limit: ResourceLimit::Bytes(128 * 1024 * 1024),
            host_ram_limit: ResourceLimit::Bytes(256 * 1024 * 1024),
            disk_spill_limit: Some(ResourceLimit::Bytes(32 * 1024 * 1024)),
        },
        gguf_import: GgufImportPolicy {
            cache_root: cache.to_path_buf(),
            ..Default::default()
        },
        ..Default::default()
    }
}
fn near(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (a - b).abs() <= 0.0001 * (1.0 + b.abs()),
            "{label}[{i}] actual={a} scalar={b}"
        );
    }
}
fn cache_oracle(engine: &mut Engine, expected: &std::collections::BTreeMap<String, Vec<f32>>) {
    let memory = engine.governor.memory().clone();
    let session = engine.native_decode_session_mut().unwrap();
    let snapshot = session.snapshot_past().unwrap();
    let layout = snapshot
        .portable_layout(crate::NativeStateFileLimits::default(), &memory)
        .unwrap();
    let description = serde_json::to_value(&layout).unwrap();
    let mut payload = Vec::new();
    snapshot
        .write_portable_payload(&layout, &mut payload)
        .unwrap();
    let mut cursor = 0usize;
    let mut actual = std::collections::BTreeMap::new();
    let mut tensor = |name: &str, dtype: u64, shape: &Value| {
        let count: usize = shape
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_u64().unwrap() as usize)
            .product();
        let width = match dtype {
            1 => 4,
            10 | 16 => 2,
            _ => panic!("unexpected oracle dtype {dtype}"),
        };
        let raw = &payload[cursor..cursor + count * width];
        cursor += raw.len();
        let values = raw
            .chunks_exact(width)
            .map(|b| match dtype {
                1 => f32::from_le_bytes(b.try_into().unwrap()),
                10 => half::f16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32(),
                16 => half::bf16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32(),
                _ => unreachable!(),
            })
            .collect::<Vec<_>>();
        actual.insert(name.to_owned(), values);
    };
    for spec in description["past"].as_array().unwrap() {
        tensor(
            &spec["name"]
                .as_str()
                .unwrap()
                .replacen("past_key_values.", "present.", 1),
            spec["dtype"].as_u64().unwrap(),
            &spec["shape"],
        );
    }
    if let Some(cpu) = description["cpu"].as_array() {
        for spec in cpu {
            tensor(
                spec["pair"][0].as_str().unwrap(),
                spec["dtype"].as_u64().unwrap(),
                &spec["shape"],
            );
        }
    }
    let expected_count = expected
        .keys()
        .filter(|name| name.starts_with("present."))
        .count();
    assert_eq!(
        actual.len(),
        expected_count,
        "every actual cache must participate in the independent byte-value oracle"
    );
    for (name, values) in actual {
        near(&values, expected.get(&name).unwrap(), &name);
    }
}

#[test]
fn bare_gguf_engine_frontdoor_matches_scalar_logits_full_and_incremental_kv() {
    for (storage, dtype) in [
        (ImportedKvStorage::Float32, DataType::Float32),
        (ImportedKvStorage::Float16, DataType::Float16),
        (ImportedKvStorage::Bfloat16, DataType::BFloat16),
    ] {
        let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
        let root = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        let path = root.path().join("no-extension-model");
        let original = fixture.bare_container();
        std::fs::write(&path, &original).unwrap();
        let mut policy = config(cache.path());
        policy.gguf_import.kv_storage = storage;
        let mut engine = Engine::from_dir(&path, policy).unwrap();
        let tokenizer = engine
            ._prepared_model
            .as_ref()
            .unwrap()
            .tokenizer()
            .unwrap();
        assert_eq!(tokenizer.encode("a c b").unwrap(), [1, 3, 2]);
        assert_eq!(tokenizer.decode(&[1, 3, 2]).unwrap(), "a c b");
        let expected = fixture.reference(&[1, 3, 2], 1.0, dtype.to_onnx());
        let logits = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3, 2], 0)
            .unwrap();
        near(
            &logits.iter().flatten().copied().collect::<Vec<_>>(),
            &expected["logits"],
            "full logits",
        );
        drop(logits);
        cache_oracle(&mut engine, &expected);
        engine.native_decode_session_mut().unwrap().reset().unwrap();
        let prefix = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3], 0)
            .unwrap();
        drop(prefix);
        let next = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[2], 2)
            .unwrap();
        let width = fixture.vocab;
        near(
            next.get(0).unwrap(),
            &expected["logits"][2 * width..],
            "incremental logits",
        );
        drop(next);
        cache_oracle(&mut engine, &expected);
        assert_eq!(
            std::fs::read(&path).unwrap(),
            original,
            "source bytes are never copied over, rewritten or installed into cache"
        );
        drop(engine);
    }
}

#[test]
fn bare_gguf_disk_disabled_ort_header_and_host_refusals_allow_corrected_retry() {
    let root = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let path = root.path().join("model.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let good = config(cache.path());
    let mut bad = good.clone();
    bad.limits.disk_spill_limit = None;
    let error = Engine::from_dir(&path, bad).err().unwrap();
    assert!(
        format!("{error:#}").contains("--disk-spill-limit"),
        "{error:#}"
    );
    let mut bad = good.clone();
    bad.decode_backend = EngineDecodeBackend::Ort;
    let error = Engine::from_dir(&path, bad).err().unwrap();
    assert!(format!("{error:#}").contains("ORT"), "{error:#}");
    let mut bad = good.clone();
    bad.gguf_import.header_bytes = std::num::NonZeroUsize::new(16).unwrap();
    assert!(Engine::from_dir(&path, bad).is_err());
    let mut bad = good.clone();
    bad.limits.host_ram_limit = ResourceLimit::Bytes(1);
    assert!(Engine::from_dir(&path, bad).is_err());
    Engine::from_dir(&path, good).unwrap();
}

#[test]
fn bare_gguf_cancelled_hash_render_and_cache_publication_never_publish_and_retry() {
    for phase in [
        ModelLoadPhase::HashSource,
        ModelLoadPhase::RenderGraph,
        ModelLoadPhase::ParseMetadata,
        ModelLoadPhase::BeforeCacheRename,
        ModelLoadPhase::AfterCacheRename,
        ModelLoadPhase::LoadSession,
        ModelLoadPhase::PublishModel,
    ] {
        let root = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        let path = root.path().join("model.gguf");
        std::fs::write(
            &path,
            oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
        )
        .unwrap();
        let config = config(cache.path());
        let control = ModelLoadControl::uncancelled();
        let cancel = control.clone();
        let control = control.with_phase_observer(Arc::new(move |current| {
            if current == phase {
                cancel.cancel()
            }
        }));
        let attempted = Engine::prepare_model_source(&path, &config, None, control)
            .and_then(|prepared| Engine::from_prepared(prepared, config.clone()));
        let error = attempted.err().unwrap();
        assert!(
            error
                .chain()
                .any(|e| e.downcast_ref::<crate::ModelLoadCancelled>().is_some()),
            "{phase:?}: {error:#}"
        );
        Engine::from_dir(&path, config).unwrap();
    }
}

#[test]
fn bare_gguf_pinned_source_identity_changed_payload_and_poisoned_cache_are_distinct() {
    let source = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let path = source.path().join("source.gguf");
    let original = oracle::Fixture::new(12, vec![2, 4, 6]);
    std::fs::write(&path, original.bare_container()).unwrap();
    let policy = config(cache.path());
    let prepared =
        Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    let old_digest = prepared.import().unwrap().source.digest();
    let mut changed = oracle::Fixture::new(12, vec![2, 4, 6]);
    let values = changed.weights.get_mut("output.weight").unwrap();
    for value in &mut *values {
        *value += 0.125;
    }
    let payload = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    changed
        .wire
        .iter_mut()
        .find(|row| row.0 == "output.weight")
        .unwrap()
        .3 = payload;
    let replacement = source.path().join("replacement");
    std::fs::write(&replacement, changed.bare_container()).unwrap();
    std::fs::rename(&replacement, &path).unwrap();
    let mut old = Engine::from_prepared(prepared.clone(), policy.clone()).unwrap();
    let expected = original.reference(&[1, 3, 2], 1.0, 1);
    let rows = old
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &rows.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "pinned original source after replacement",
    );
    drop(rows);
    let fresh = Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())
        .unwrap();
    assert_ne!(old_digest, fresh.import().unwrap().source.digest());
    assert_ne!(
        prepared.import().unwrap().identity,
        fresh.import().unwrap().identity
    );
    let graph = fresh.model_directory().model_path.clone();
    std::fs::write(&graph, b"poison").unwrap();
    let error = Engine::from_prepared(fresh, policy).err().unwrap();
    assert!(format!("{error:#}").contains("cache member"), "{error:#}");
}

#[cfg(unix)]
#[test]
fn bare_gguf_readonly_source_needs_no_source_directory_writes() {
    use std::os::unix::fs::PermissionsExt;
    struct Restore(std::path::PathBuf);
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
        }
    }
    let source = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let path = source.path().join("physical-模型-container");
    let bytes = oracle::Fixture::new(12, vec![2, 4, 6]).bare_container();
    std::fs::write(&path, &bytes).unwrap();
    std::fs::set_permissions(source.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
    let _restore = Restore(source.path().to_path_buf());
    let engine = Engine::from_dir(&path, config(cache.path())).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(std::fs::read_dir(source.path()).unwrap().count(), 1);
    drop(engine);
}

struct SharedImportAuthority {
    host: crate::HostMemoryAuthority,
    device: crate::DeviceMemoryAuthority,
    manager: onnx_runtime_memory_governor::ProcessMemoryManager,
}
impl SharedImportAuthority {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            host: crate::HostMemoryAuthority::new(256 * 1024 * 1024, 32 * 1024 * 1024),
            device: crate::DeviceMemoryAuthority::new(
                crate::DeviceCompatibilityDomain::Host,
                128 * 1024 * 1024,
            ),
            manager: onnx_runtime_memory_governor::ProcessMemoryManager::new().unwrap(),
        })
    }
}
impl crate::MemoryAuthorityProvider for SharedImportAuthority {
    fn process_memory_manager(&self) -> onnx_runtime_memory_governor::ProcessMemoryManager {
        self.manager.clone()
    }
    fn host_authority(&self, host: u64, disk: u64) -> anyhow::Result<crate::HostMemoryAuthority> {
        assert_eq!(
            (host, disk),
            (self.host.host_limit(), self.host.disk_limit())
        );
        Ok(self.host.clone())
    }
    fn validate_limit(
        &self,
        domain: &crate::DeviceCompatibilityDomain,
        requested: ResourceLimit,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            domain == self.device.domain() && requested == ResourceLimit::Bytes(128 * 1024 * 1024),
            "requested load limit differs from shared operator authority; retry with its original declared limit"
        );
        Ok(())
    }
    fn authority(
        &self,
        domain: &crate::DeviceCompatibilityDomain,
        limit: u64,
    ) -> anyhow::Result<crate::DeviceMemoryAuthority> {
        assert_eq!(domain, self.device.domain());
        assert_eq!(limit, self.device.limit_bytes());
        Ok(self.device.clone())
    }
}
#[test]
fn bare_gguf_concurrent_identical_import_shares_cache_disk_owner_and_releases_last_owner() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let source = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let path = source.path().join("model.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let authority = SharedImportAuthority::new();
    let provider: Arc<dyn crate::MemoryAuthorityProvider> = authority.clone();
    let policy = config(cache.path());
    let mut threads = Vec::new();
    for _ in 0..2 {
        let path = path.clone();
        let policy = policy.clone();
        let provider = provider.clone();
        threads.push(std::thread::spawn(move || {
            Engine::prepare_model_source(
                &path,
                &policy,
                Some(provider),
                ModelLoadControl::uncancelled(),
            )
            .unwrap()
        }));
    }
    let mut models = threads
        .into_iter()
        .map(|thread| thread.join().unwrap())
        .collect::<Vec<_>>();
    assert!(Arc::ptr_eq(
        &models[0].import().unwrap()._cache,
        &models[1].import().unwrap()._cache
    ));
    let root = models[0].model_directory().root.clone();
    let bytes = std::fs::metadata(root.join("decoder.onnx")).unwrap().len()
        + std::fs::metadata(root.join("inference_metadata.json"))
            .unwrap()
            .len();
    assert_eq!(authority.host.governor().used(Tier::Disk), bytes);
    drop(models.pop());
    assert!(root.exists());
    assert_eq!(authority.host.governor().used(Tier::Disk), bytes);
    drop(models);
    assert!(!root.exists());
    assert_eq!(
        authority.manager.snapshot().unwrap().process_used,
        [0, 0, 0]
    );
}

#[cfg(unix)]
#[test]
fn bare_gguf_failed_cache_cleanup_retains_real_disk_owner_until_corrected_retry() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    use std::os::unix::fs::PermissionsExt;
    let source = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let path = source.path().join("model.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let authority = SharedImportAuthority::new();
    let provider: Arc<dyn crate::MemoryAuthorityProvider> = authority.clone();
    let policy = config(cache.path());
    let prepared = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider.clone()),
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    let root = prepared.model_directory().root.clone();
    let bytes = authority.host.governor().used(Tier::Disk);
    assert!(bytes > 0);
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o500)).unwrap();
    let mut refused = policy.clone();
    refused.limits.vram_limit = ResourceLimit::Bytes(1);
    let error =
        Engine::from_prepared_with_memory_authority_provider(prepared, refused, provider.clone())
            .err()
            .unwrap();
    assert!(
        format!("{error:#}").contains("quarantined"),
        "cleanup must report its retained actual Disk owner and preserve the original failure: {error:#}"
    );
    assert!(root.join("decoder.onnx").exists());
    assert_eq!(
        authority.host.governor().used(Tier::Disk),
        bytes,
        "a real failed filesystem cleanup cannot refund retained cache backing"
    );
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
    let retry = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider),
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    drop(retry);
    assert_eq!(
        authority.manager.snapshot().unwrap().process_used,
        [0, 0, 0]
    );
    assert_eq!(authority.host.governor().used(Tier::Disk), 0);
}

#[test]
fn bare_gguf_packed_q4_engine_frontdoor_matches_authored_scalar_levels_and_kv() {
    for (storage, dtype) in [
        (ImportedKvStorage::Float32, DataType::Float32),
        (ImportedKvStorage::Float16, DataType::Float16),
    ] {
        let mut fixture = oracle::Fixture::new(32, vec![2, 4, 8]);
        fixture.pack_q4_0_weights();
        let source = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        let path = source.path().join("packed.gguf");
        std::fs::write(&path, fixture.bare_container()).unwrap();
        let mut policy = config(cache.path());
        policy.gguf_import.kv_storage = storage;
        let mut engine = Engine::from_dir(&path, policy).unwrap();
        let expected = fixture.reference(&[1, 3, 2], 1.0, dtype.to_onnx());
        let logits = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3, 2], 0)
            .unwrap();
        near(
            &logits.iter().flatten().copied().collect::<Vec<_>>(),
            &expected["logits"],
            "packed Q4 logits",
        );
        drop(logits);
        cache_oracle(&mut engine, &expected);
        engine.native_decode_session_mut().unwrap().reset().unwrap();
        let prefix = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3], 0)
            .unwrap();
        drop(prefix);
        let next = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[2], 2)
            .unwrap();
        near(
            next.get(0).unwrap(),
            &expected["logits"][2 * fixture.vocab..],
            "packed Q4 incremental logits",
        );
        drop(next);
        cache_oracle(&mut engine, &expected);
    }
}

#[test]
fn bare_gguf_raw_scored_vocabulary_runs_same_source_native_decoder_and_token_events() {
    let fixture = oracle::Fixture::with_vocab(12, vec![2, 4, 6], 259);
    let source = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let path = source.path().join("raw-vocabulary-container");
    std::fs::write(&path, fixture.bare_raw_vocabulary_container()).unwrap();
    let mut engine = Engine::from_dir(&path, config(cache.path())).unwrap();
    let tokenizer = engine
        ._prepared_model
        .as_ref()
        .unwrap()
        .tokenizer()
        .unwrap();
    assert_eq!(tokenizer.encode("abc").unwrap(), [100, 101, 102]);
    assert_eq!(tokenizer.decode(&[100, 101, 102]).unwrap(), "abc");
    let expected = fixture.reference(&[100, 101, 102], 1.0, 1);
    let logits = engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[100, 101, 102], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "raw GGUF vocabulary logits",
    );
    drop(logits);
    cache_oracle(&mut engine, &expected);
}

#[test]
fn bare_gguf_input_only_token_id_uses_embedding_capacity_not_output_width() {
    let mut fixture = oracle::Fixture::with_vocab(12, vec![2, 4, 6], 259);
    fixture
        .weights
        .get_mut("output.weight")
        .unwrap()
        .truncate(258 * fixture.hidden);
    let values = &fixture.weights["output.weight"];
    let output = fixture
        .wire
        .iter_mut()
        .find(|row| row.0 == "output.weight")
        .unwrap();
    output.2[0] = 258;
    output.3 = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let source = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let path = source.path().join("input-only.gguf");
    std::fs::write(&path, fixture.bare_raw_vocabulary_container()).unwrap();
    let mut engine = Engine::from_dir(&path, config(cache.path())).unwrap();
    let tokenizer = engine
        ._prepared_model
        .as_ref()
        .unwrap()
        .tokenizer()
        .unwrap();
    assert_eq!(tokenizer.inner().get_vocab_size(true), 259);
    assert_eq!(tokenizer.decode(&[258]).unwrap(), "�");
    assert_eq!(
        engine.metadata.model.as_ref().unwrap().vocab_size,
        Some(258)
    );
    let expected = fixture.reference(&[258, 100, 101], 1.0, 1);
    let logits = engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[258, 100, 101], 0)
        .unwrap();
    assert_eq!(logits.get(0).unwrap().len(), 258);
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "input-only embedding row logits",
    );
    drop(logits);
    cache_oracle(&mut engine, &expected);
}

#[cfg(unix)]
#[test]
fn bare_gguf_cache_namespace_replacement_cannot_delete_unowned_files_or_refund_old_backing() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let source = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let path = source.path().join("model.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let authority = SharedImportAuthority::new();
    let provider: Arc<dyn crate::MemoryAuthorityProvider> = authority.clone();
    let policy = config(cache.path());
    let prepared = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider.clone()),
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    let root = prepared.model_directory().root.clone();
    let moved = root.with_file_name("moved-original-cache");
    let bytes = authority.host.governor().used(Tier::Disk);
    std::fs::rename(&root, &moved).unwrap();
    std::fs::create_dir(&root).unwrap();
    std::fs::write(root.join("unowned.txt"), b"keep this unrelated file").unwrap();
    drop(prepared);
    assert_eq!(
        std::fs::read(root.join("unowned.txt")).unwrap(),
        b"keep this unrelated file"
    );
    assert!(moved.join("decoder.onnx").exists());
    assert_eq!(authority.host.governor().used(Tier::Disk), bytes);
    std::fs::remove_file(root.join("unowned.txt")).unwrap();
    std::fs::remove_dir(&root).unwrap();
    std::fs::rename(&moved, &root).unwrap();
    let retry = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider),
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    drop(retry);
    assert_eq!(
        authority.manager.snapshot().unwrap().process_used,
        [0, 0, 0]
    );
}

#[test]
fn bare_gguf_geometry_rejects_boolean_and_floating_wire_facts_with_actual_field_context() {
    for (key, kind, value) in [
        ("llama.block_count", 7, vec![1]),
        ("llama.embedding_length", 7, vec![1]),
        ("llama.attention.head_count", 7, vec![1]),
        (
            "llama.attention.head_count",
            6,
            3.5f32.to_le_bytes().to_vec(),
        ),
        ("llama.attention.head_count_kv", 7, vec![1]),
        ("llama.rope.dimension_count", 7, vec![1]),
        ("llama.attention.layer_norm_rms_epsilon", 7, vec![1]),
    ] {
        let source = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        let path = source.path().join("wrong-wire-type.gguf");
        let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
        std::fs::write(
            &path,
            fixture.bare_container_overriding_fact(key, kind, value),
        )
        .unwrap();
        let error = Engine::from_dir(&path, config(cache.path())).err().unwrap();
        assert!(format!("{error:#}").contains(key), "{key}: {error:#}");
    }
}

#[test]
fn bare_gguf_sparse_input_only_id_is_valid_even_above_tokenizer_entry_count() {
    let mut fixture = oracle::Fixture::with_vocab(12, vec![2, 4, 6], 13);
    fixture
        .weights
        .get_mut("output.weight")
        .unwrap()
        .truncate(7 * fixture.hidden);
    let values = &fixture.weights["output.weight"];
    let output = fixture
        .wire
        .iter_mut()
        .find(|row| row.0 == "output.weight")
        .unwrap();
    output.2[0] = 7;
    output.3 = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tokenizer=serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":6,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4,"e":5,"[EOS]":6,"only":12},"unk_token":"[UNK]"}}).to_string();
    let mut encoded = (tokenizer.len() as u64).to_le_bytes().to_vec();
    encoded.extend(tokenizer.as_bytes());
    let source = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let path = source.path().join("sparse.gguf");
    std::fs::write(
        &path,
        fixture.bare_container_overriding_fact("tokenizer.huggingface.json", 8, encoded),
    )
    .unwrap();
    let mut engine = Engine::from_dir(&path, config(cache.path())).unwrap();
    let tokenizer = engine
        ._prepared_model
        .as_ref()
        .unwrap()
        .tokenizer()
        .unwrap();
    assert_eq!(tokenizer.inner().get_vocab_size(true), 8);
    assert_eq!(tokenizer.contiguous_token_id_prefix_len(), 7);
    assert_eq!(tokenizer.maximum_token_id(), Some(12));
    assert_eq!(tokenizer.encode("only").unwrap(), [12]);
    let expected = fixture.reference(&[12, 1, 3], 1.0, 1);
    let logits = engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[12, 1, 3], 0)
        .unwrap();
    assert_eq!(logits.get(0).unwrap().len(), 7);
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "sparse input-only row logits",
    );
    drop(logits);
    cache_oracle(&mut engine, &expected);
}

// APFS enforces UTF-8 filenames at the filesystem boundary (Darwin R2
// actually returned EILSEQ before entering the production API). Keep this
// physical-name test on Unix filesystems that expose arbitrary byte names.
#[cfg(all(unix, not(target_os = "macos")))]
#[test]
fn bare_gguf_non_utf8_physical_filename_does_not_become_logical_state_identity() {
    use std::os::unix::ffi::OsStringExt;
    let source = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let path = source.path().join(std::ffi::OsString::from_vec(
        b"physical-\xff-container".to_vec(),
    ));
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let policy = config(cache.path());
    let first = Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())
        .unwrap();
    let renamed = source.path().join("renamed-container");
    std::fs::rename(&path, &renamed).unwrap();
    let second =
        Engine::prepare_model_source(&renamed, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    assert_eq!(
        first.import().unwrap().identity,
        second.import().unwrap().identity
    );
    assert_eq!(
        first.import().unwrap().source.source().logical_label(),
        "source.gguf"
    );
}

#[cfg(not(feature = "native-cuda"))]
#[test]
fn bare_gguf_default_native_device_resolves_cpu_and_preserves_logits() {
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    let root = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let path = root.path().join("auto-placement.gguf");
    std::fs::write(&path, fixture.bare_container()).unwrap();
    let mut policy = config(cache.path());
    policy.decode_backend = EngineConfig::default().decode_backend;
    policy.native_device = None;
    assert_eq!(policy.decode_backend, EngineDecodeBackend::Native);
    let mut engine = Engine::from_dir_with_session_options(
        &path,
        policy,
        SessionOptions::with_execution_provider(onnx_genai_ort::ep_selection("cpu")),
    )
    .unwrap();
    assert_eq!(engine.decode_backend(), EngineDecodeBackend::Native);
    assert_eq!(
        engine
            ._prepared_model
            .as_ref()
            .unwrap()
            .import()
            .unwrap()
            .device,
        crate::NativeDecodeDevice::Cpu
    );
    let expected = fixture.reference(&[1, 3, 2], 1.0, DataType::Float32.to_onnx());
    let logits = engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "automatically resolved Native CPU logits",
    );
    drop(logits);
    cache_oracle(&mut engine, &expected);
}

#[cfg(not(feature = "native-cuda"))]
#[test]
fn bare_gguf_prepared_auto_placement_is_frozen_and_rejects_explicit_device_change() {
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    let root = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let path = root.path().join("frozen-placement.gguf");
    std::fs::write(&path, fixture.bare_container()).unwrap();
    let mut policy = config(cache.path());
    policy.native_device = None;
    let session_options =
        SessionOptions::with_execution_provider(onnx_genai_ort::ep_selection("cpu"));
    let selection = onnx_genai_ort::ModelPackageSelection {
        execution_provider: Some("CPUExecutionProvider".to_owned()),
        ..Default::default()
    };
    let prepared = PreparedModel::resolve(
        &path,
        &policy,
        &session_options,
        &selection,
        None,
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    let mut changed = policy.clone();
    changed.native_device = Some(crate::NativeDecodeDevice::Cuda { index: Some(0) });
    let error = match Engine::from_prepared(Arc::clone(&prepared), changed) {
        Ok(_) => panic!("a prepared source must reject an explicit placement change"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("original Native CPU placement"),
        "{error:#}"
    );
    let mut engine = Engine::from_prepared(prepared, policy).unwrap();
    assert_eq!(
        engine
            ._prepared_model
            .as_ref()
            .unwrap()
            .import()
            .unwrap()
            .device,
        crate::NativeDecodeDevice::Cpu
    );
    let expected = fixture.reference(&[1, 3, 2], 1.0, DataType::Float32.to_onnx());
    let logits = engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "frozen Native CPU placement retry logits",
    );
}

#[test]
fn bare_gguf_explicit_accelerator_refuses_before_cache_admission_without_cpu_fallback() {
    let root = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let path = root.path().join("explicit-device.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let mut policy = config(cache.path());
    policy.native_device = Some(crate::NativeDecodeDevice::Cuda { index: Some(0) });
    let error = match Engine::from_dir_with_session_options(
        &path,
        policy,
        SessionOptions::with_execution_provider(onnx_genai_ort::ep_selection("cpu")),
    ) {
        Ok(_) => panic!("an explicit accelerator cannot run through the CPU import recipe"),
        Err(error) => error,
    };
    let message = format!("{error:#}");
    assert!(
        message.contains("device") && (message.contains("Cuda") || message.contains("CUDA")),
        "{message}"
    );
    assert_eq!(
        std::fs::read_dir(cache.path()).unwrap().count(),
        0,
        "unsupported placement is refused before creating an import cache"
    );
}
