use super::*;
use crate::ImportedKvStorage;
use onnx_genai_scheduler::{ResourceLimit, ResourceLimits};
use onnx_runtime_ir::DataType;
use serde_json::Value;
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/gguf_decoder_oracle.rs"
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
        "/../onnx-genai-mobius/tests/support/gguf_decoder_q4_source.rs"
    ));
}

fn config() -> EngineConfig {
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(crate::NativeDecodeDevice::Cpu),
        limits: ResourceLimits {
            vram_limit: ResourceLimit::Bytes(128 * 1024 * 1024),
            host_ram_limit: ResourceLimit::Bytes(256 * 1024 * 1024),
            disk_spill_limit: None,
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

        let path = root.path().join("no-extension-model");
        let original = fixture.bare_container();
        std::fs::write(&path, &original).unwrap();
        let mut policy = config();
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
fn bare_gguf_without_disk_supports_real_loading_and_resource_refusals_allow_corrected_retry() {
    let root = tempfile::tempdir().unwrap();

    let path = root.path().join("model.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let good = config();
    assert!(good.limits.disk_spill_limit.is_none());
    Engine::from_dir(&path, good.clone()).unwrap();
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
fn bare_gguf_cancelled_hash_build_metadata_and_session_never_publish_and_retry() {
    for phase in [
        ModelLoadPhase::HashSource,
        ModelLoadPhase::BuildGraph,
        ModelLoadPhase::ParseMetadata,
        ModelLoadPhase::LoadSession,
        ModelLoadPhase::PublishModel,
    ] {
        let root = tempfile::tempdir().unwrap();

        let path = root.path().join("model.gguf");
        std::fs::write(
            &path,
            oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
        )
        .unwrap();
        let config = config();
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
fn bare_gguf_pinned_original_source_survives_path_replacement_and_changed_payload_has_new_identity()
{
    let source = tempfile::tempdir().unwrap();

    let path = source.path().join("source.gguf");
    let original = oracle::Fixture::new(12, vec![2, 4, 6]);
    std::fs::write(&path, original.bare_container()).unwrap();
    let policy = config();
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
    let mut fresh_engine = Engine::from_prepared(fresh, policy).unwrap();
    let expected = changed.reference(&[1, 3, 2], 1.0, 1);
    let logits = fresh_engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "fresh changed source executes its actual new payload",
    );
    assert_eq!(std::fs::read_dir(source.path()).unwrap().count(), 1);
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

    let path = source.path().join("physical-模型-container");
    let bytes = oracle::Fixture::new(12, vec![2, 4, 6]).bare_container();
    std::fs::write(&path, &bytes).unwrap();
    std::fs::set_permissions(source.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
    let _restore = Restore(source.path().to_path_buf());
    let engine = Engine::from_dir(&path, config()).unwrap();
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
            host: crate::HostMemoryAuthority::new(256 * 1024 * 1024, 0),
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
fn bare_gguf_concurrent_in_memory_preparation_uses_no_disk_and_keeps_real_sources() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let source = tempfile::tempdir().unwrap();
    let path = source.path().join("model.gguf");
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    let bytes = fixture.bare_container();
    std::fs::write(&path, &bytes).unwrap();
    let authority = SharedImportAuthority::new();
    let provider: Arc<dyn crate::MemoryAuthorityProvider> = authority.clone();
    let policy = config();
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
    let models = threads
        .into_iter()
        .map(|thread| thread.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        models[0].import().unwrap().identity,
        models[1].import().unwrap().identity
    );
    assert_eq!(
        models[0].import().unwrap().source.digest(),
        models[1].import().unwrap().source.digest()
    );
    assert_eq!(authority.host.governor().used(Tier::Disk), 0);
    for prepared in models {
        let mut engine = Engine::from_prepared_with_memory_authority_provider(
            prepared,
            policy.clone(),
            provider.clone(),
        )
        .unwrap();
        let logits = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3, 2], 0)
            .unwrap();
        near(
            &logits.iter().flatten().copied().collect::<Vec<_>>(),
            &fixture.reference(&[1, 3, 2], 1.0, 1)["logits"],
            "independent prepared source executes its real mapping",
        );
    }
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(std::fs::read_dir(source.path()).unwrap().count(), 1);
    assert_eq!(authority.host.governor().used(Tier::Disk), 0);
}

#[test]
fn bare_gguf_prepared_foreign_authority_refuses_then_original_authority_retries() {
    let source = tempfile::tempdir().unwrap();
    let path = source.path().join("model.gguf");
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    std::fs::write(&path, fixture.bare_container()).unwrap();
    let authority = SharedImportAuthority::new();
    let provider: Arc<dyn crate::MemoryAuthorityProvider> = authority;
    let foreign: Arc<dyn crate::MemoryAuthorityProvider> = SharedImportAuthority::new();
    let policy = config();
    let prepared = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider.clone()),
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    let error = Engine::from_prepared_with_memory_authority_provider(
        prepared.clone(),
        policy.clone(),
        foreign,
    )
    .err()
    .unwrap();
    assert!(
        format!("{error:#}").contains("different Host/process authority"),
        "{error:#}"
    );
    let mut engine =
        Engine::from_prepared_with_memory_authority_provider(prepared, policy, provider).unwrap();
    let logits = engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &fixture.reference(&[1, 3, 2], 1.0, 1)["logits"],
        "same real authority healthy retry",
    );
    assert_eq!(std::fs::read_dir(source.path()).unwrap().count(), 1);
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

        let path = source.path().join("packed.gguf");
        std::fs::write(&path, fixture.bare_container()).unwrap();
        let mut policy = config();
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

    let path = source.path().join("raw-vocabulary-container");
    std::fs::write(&path, fixture.bare_raw_vocabulary_container()).unwrap();
    let mut engine = Engine::from_dir(&path, config()).unwrap();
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

    let path = source.path().join("input-only.gguf");
    std::fs::write(&path, fixture.bare_raw_vocabulary_container()).unwrap();
    let mut engine = Engine::from_dir(&path, config()).unwrap();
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
fn bare_gguf_changed_source_is_refused_before_execution_and_fresh_retry_is_healthy() {
    use std::io::Write;
    let source = tempfile::tempdir().unwrap();
    let path = source.path().join("model.gguf");
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    let bytes = fixture.bare_container();
    std::fs::write(&path, &bytes).unwrap();
    let policy = config();
    let prepared =
        Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    // Appending keeps every original mapped byte readable while making the
    // actual opened-source extent witness invalid; no generated file is involved.
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(&[0])
        .unwrap();
    let error = Engine::from_prepared(prepared, policy.clone())
        .err()
        .unwrap();
    let message = format!("{error:#}");
    assert!(
        message.contains("source") && (message.contains("changed") || message.contains("length")),
        "{message}"
    );
    std::fs::write(&path, &bytes).unwrap();
    let mut retry = Engine::from_dir(&path, policy).unwrap();
    let logits = retry
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &fixture.reference(&[1, 3, 2], 1.0, 1)["logits"],
        "fresh source retry",
    );
    assert_eq!(std::fs::read_dir(source.path()).unwrap().count(), 1);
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

        let path = source.path().join("wrong-wire-type.gguf");
        let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
        std::fs::write(
            &path,
            fixture.bare_container_overriding_fact(key, kind, value),
        )
        .unwrap();
        let error = Engine::from_dir(&path, config()).err().unwrap();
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

    let path = source.path().join("sparse.gguf");
    std::fs::write(
        &path,
        fixture.bare_container_overriding_fact("tokenizer.huggingface.json", 8, encoded),
    )
    .unwrap();
    let mut engine = Engine::from_dir(&path, config()).unwrap();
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

    let path = source.path().join(std::ffi::OsString::from_vec(
        b"physical-\xff-container".to_vec(),
    ));
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let policy = config();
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

    let path = root.path().join("auto-placement.gguf");
    std::fs::write(&path, fixture.bare_container()).unwrap();
    let mut policy = config();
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

    let path = root.path().join("frozen-placement.gguf");
    std::fs::write(&path, fixture.bare_container()).unwrap();
    let mut policy = config();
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
fn bare_gguf_explicit_accelerator_refuses_before_source_admission_without_cpu_fallback() {
    let root = tempfile::tempdir().unwrap();

    let path = root.path().join("explicit-device.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let mut policy = config();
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
        std::fs::read_dir(root.path()).unwrap().count(),
        1,
        "unsupported placement leaves only the immutable original source"
    );
}

#[test]
fn bare_gguf_primary_and_factory_worker_share_original_mapping_until_last_backing_drops() {
    let source = tempfile::tempdir().unwrap();
    let path = source.path().join("model.gguf");
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    std::fs::write(&path, fixture.bare_container()).unwrap();
    let provider: Arc<dyn crate::MemoryAuthorityProvider> = SharedImportAuthority::new();
    let policy = config();
    let prepared = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider.clone()),
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    // This clone owns the actual admitted map, not an invented identity witness.
    let last_backing = prepared.import().unwrap().source.mapping().clone();
    let original_id = last_backing.identity();
    let original_ptr = last_backing.bytes().as_ptr();
    let original_len = last_backing.bytes().len();
    let admission = Arc::downgrade(last_backing.admission().unwrap());
    let mut primary = Engine::from_prepared_with_memory_authority_provider(
        prepared.clone(),
        policy.clone(),
        provider.clone(),
    )
    .unwrap();
    let factory = primary
        .native_cpu_worker_factory(path, policy, provider.clone())
        .unwrap();
    let mut worker = factory.build_worker().unwrap();
    for engine in [&mut primary, &mut worker] {
        let session = engine
            .native_decode_session_mut()
            .unwrap()
            .inference_session();
        let store = session.initializer_store();
        let mappings: Vec<_> = store.retained_external_mappings().collect();
        assert_eq!(mappings.len(), 1, "no independently mapped worker source");
        assert_eq!(mappings[0].identity(), original_id);
        assert_eq!(mappings[0].bytes().as_ptr(), original_ptr);
        assert_eq!(mappings[0].bytes().len(), original_len);
        let mut external_weights = 0;
        for weight in store.weights.values() {
            if let Some((mapping_id, offset, len)) = store.external_mmap_provenance(weight) {
                external_weights += 1;
                assert_eq!(mapping_id, original_id);
                assert!(offset.checked_add(len).unwrap() <= original_len);
            }
        }
        assert!(
            external_weights > 0,
            "actual initializers must bind the admitted map"
        );
    }
    // The actual worker must remain executable after all front-door/factory and
    // primary owners are gone; its own graph/store keep the original map alive.
    drop(prepared);
    drop(factory);
    drop(primary);
    let logits = worker
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &fixture.reference(&[1, 3, 2], 1.0, 1)["logits"],
        "real factory worker after primary/prepared drop",
    );
    drop(logits);
    drop(worker);
    drop(provider);
    assert!(
        admission.upgrade().is_some(),
        "last actual mapping retains its original admission owner"
    );
    assert_eq!(last_backing.bytes().as_ptr(), original_ptr);
    drop(last_backing);
    assert!(
        admission.upgrade().is_none(),
        "last backing drop releases its actual admission owner without a cycle"
    );
}

#[test]
fn bare_gguf_compiler_identity_normalizes_only_source_line_endings() {
    use sha2::{Digest, Sha256};
    let digest = |source: &[u8]| {
        let mut hash = Sha256::new();
        super::hash_compiler_source(&mut hash, "builder.rs", source);
        <[u8; 32]>::from(hash.finalize())
    };
    assert_eq!(digest(b"one\ntwo\n"), digest(b"one\r\ntwo\r\n"));
    assert_eq!(digest(b"\n\n"), digest(b"\r\n\r\n"));
    assert_ne!(digest(b"one\rtwo"), digest(b"one\ntwo"));
    assert_ne!(digest(b"one\ntwo"), digest(b"one\nthree"));
}
