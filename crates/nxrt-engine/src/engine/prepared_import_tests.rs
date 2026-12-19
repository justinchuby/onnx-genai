use super::*;
use crate::ImportedKvStorage;
use nxrt_ir::DataType;
use nxrt_model_io::gguf_source::GgufSourceSelection;
use nxrt_scheduler::{ResourceLimit, ResourceLimits};
use serde_json::Value;
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/gemma2_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/gguf_decoder_oracle.rs"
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
        "/../nxrt-mobius/tests/support/gguf_decoder_q4_source.rs"
    ));
    #[allow(dead_code)]
    mod encoding_wire {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../nxrt-loader/tests/support/gguf_split_encoding.rs"
        ));
    }
    impl Fixture {
        pub fn bare_gemma2(&self, include_scale: bool) -> Vec<u8> {
            let mut facts = self.gemma2_facts(false);
            if !include_scale {
                facts.retain(|fact| {
                    !matches!(
                        fact.0.as_str(),
                        "gemma2.attention.scale" | "gemma2.attention.query_pre_attn_scalar"
                    )
                });
            }
            facts.extend(
                self.bare_facts(64)
                    .into_iter()
                    .filter(|fact| fact.0.starts_with("tokenizer.")),
            );
            wire::container(&facts, &self.wire)
        }
    }
    impl Fixture {
        pub fn bare_quantized_split_with_alignment(&self, alignment: u32) -> [Vec<u8>; 3] {
            let split = |no| encoding_wire::split(no, 3, self.wire.len() as i32);
            let mut facts = self.bare_facts(128);
            facts.push((
                "general.alignment".into(),
                4,
                alignment.to_le_bytes().to_vec(),
            ));
            facts.extend(split(0));
            let middle = self.wire.len() / 2;
            [
                encoding_wire::container(&facts, &[], alignment as usize),
                encoding_wire::container(&split(1), &self.wire[..middle], alignment as usize),
                encoding_wire::container(&split(2), &self.wire[middle..], alignment as usize),
            ]
        }
        pub fn bare_split_containers(&self) -> [Vec<u8>; 3] {
            let split = |number: u16| {
                vec![
                    ("split.no".into(), 2, number.to_le_bytes().to_vec()),
                    ("split.count".into(), 2, 3u16.to_le_bytes().to_vec()),
                    (
                        "split.tensors.count".into(),
                        5,
                        (self.wire.len() as i32).to_le_bytes().to_vec(),
                    ),
                ]
            };
            let mut facts = self.bare_facts(128);
            facts.extend(split(0));
            let middle = self.wire.len() / 2;
            [
                wire::container(&facts, &[]),
                wire::container(&split(1), &self.wire[..middle]),
                wire::container(&split(2), &self.wire[middle..]),
            ]
        }
    }
}

fn config() -> EngineConfig {
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(crate::NativeDecodeDevice::Cpu),
        limits: ResourceLimits {
            vram_limit: ResourceLimit::Bytes(128 * 1024 * 1024),
            host_ram_limit: ResourceLimit::Bytes(256 * 1024 * 1024),
            disk_spill_limit: None,
            os_memory_reserve: None,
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

fn assert_prepared_tokenizer_is_owned_not_a_fake_artifact(
    engine: &Engine,
    path: &std::path::Path,
    format: nxrt_metadata::TokenizerArtifactFormat,
) {
    let prepared = engine._prepared_model.as_ref().unwrap();
    let facts = prepared
        .inference_metadata()
        .unwrap()
        .package
        .as_ref()
        .unwrap()
        .tokenizer
        .as_ref()
        .unwrap();
    assert!(
        facts.artifacts.is_empty(),
        "sealed tokenizer has no external package artifact"
    );
    assert!(
        serde_json::to_value(facts)
            .unwrap()
            .get("artifacts")
            .is_none(),
        "omit the field rather than emitting [] under schema minItems=1"
    );
    assert!(facts.vocab_size.is_some());
    assert!(
        !facts
            .special_tokens
            .as_ref()
            .unwrap()
            .eos_token_id
            .is_empty()
    );
    assert_eq!(
        prepared.model_directory().tokenizer_asset.path,
        path.canonicalize().unwrap(),
        "the retained asset identifies the actual canonical source, including filesystem aliases"
    );
    assert_eq!(
        prepared.model_directory().tokenizer_asset.format,
        format,
        "the actual asset's explicit representation must not be erased"
    );
    if path.file_name().is_some_and(|name| name != "source.gguf") {
        assert!(
            !path.parent().unwrap().join("source.gguf").exists(),
            "no phantom relative tokenizer file"
        );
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
        assert_prepared_tokenizer_is_owned_not_a_fake_artifact(
            &engine,
            &path,
            nxrt_metadata::TokenizerArtifactFormat::GgufHuggingFaceJson,
        );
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
    let old_digest = prepared.import().unwrap().sources[0].digest();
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
    assert_prepared_tokenizer_is_owned_not_a_fake_artifact(
        &old,
        &path,
        nxrt_metadata::TokenizerArtifactFormat::GgufHuggingFaceJson,
    );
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
    assert_ne!(old_digest, fresh.import().unwrap().sources[0].digest());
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
    manager: nxrt_memory_governor::ProcessMemoryManager,
}
impl SharedImportAuthority {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            host: crate::HostMemoryAuthority::new(256 * 1024 * 1024, 0),
            device: crate::DeviceMemoryAuthority::new(
                crate::DeviceCompatibilityDomain::Host,
                128 * 1024 * 1024,
            ),
            manager: nxrt_memory_governor::ProcessMemoryManager::new().unwrap(),
        })
    }
}
impl crate::MemoryAuthorityProvider for SharedImportAuthority {
    fn process_memory_manager(&self) -> nxrt_memory_governor::ProcessMemoryManager {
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
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryGovernor;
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
        models[0].import().unwrap().sources[0].digest(),
        models[1].import().unwrap().sources[0].digest()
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
    assert_prepared_tokenizer_is_owned_not_a_fake_artifact(
        &engine,
        &path,
        nxrt_metadata::TokenizerArtifactFormat::GgufHuggingFaceJson,
    );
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
    assert_eq!(tokenizer.decode(&[12]).unwrap(), "only");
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
        first.import().unwrap().sources[0].source().logical_label(),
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
        SessionOptions::with_execution_provider(nxrt_ort::ep_selection("cpu")),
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
    let session_options = SessionOptions::with_execution_provider(nxrt_ort::ep_selection("cpu"));
    let selection = nxrt_ort::ModelPackageSelection {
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
        format!("{error:#}").contains("admitted Native placement Cpu"),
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
fn bare_gguf_plugin_preparation_preserves_exact_placement_authority() {
    let source = tempfile::tempdir().unwrap();
    let path = source.path().join("plugin.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    // Preparation proves the original source and placement without loading an
    // execution image. The actual selected plugin is validated at load time.
    let library = source.path().join("plugin-image.dylib");
    std::fs::write(&library, []).unwrap();
    let mut policy = config();
    policy.native_device = Some(crate::NativeDecodeDevice::Plugin {
        library,
        registration_name: None,
        session_options: Default::default(),
        provider_name: "test-plugin".into(),
        require_full_graph: false,
        dimension_overrides: vec![],
        plugin_host_resources: Some(crate::NativePluginHostResources::Arenas(
            crate::NativePluginHostArenaCapacities {
                weights: nxrt_ep_api::CapacityRange::exact(1 << 20),
                session_workspace: nxrt_ep_api::CapacityRange::exact(1 << 20),
                step_workspace: nxrt_ep_api::CapacityRange::exact(1 << 20),
            },
        )),
    });
    let options = SessionOptions::with_execution_provider(nxrt_ort::ep_selection("cpu"));
    let selection = nxrt_ort::ModelPackageSelection {
        execution_provider: Some("CPUExecutionProvider".into()),
        ..Default::default()
    };
    let prepared = PreparedModel::resolve(
        &path,
        &policy,
        &options,
        &selection,
        None,
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    assert_eq!(
        Some(prepared.import().unwrap().device.clone()),
        policy.native_device
    );
    prepared.validate_authority(&policy, None).unwrap();
    for change in 0..3 {
        let mut changed = policy.clone();
        let Some(crate::NativeDecodeDevice::Plugin {
            plugin_host_resources,
            dimension_overrides,
            require_full_graph,
            ..
        }) = &mut changed.native_device
        else {
            unreachable!()
        };
        match change {
            0 => *plugin_host_resources = None,
            1 => dimension_overrides.push(("input_ids".into(), 0, 1)),
            _ => *require_full_graph = true,
        }
        let error = prepared.validate_authority(&changed, None).unwrap_err();
        assert!(
            format!("{error:#}").contains("admitted Native placement"),
            "{error:#}"
        );
    }
    let mut unscoped = policy;
    let Some(crate::NativeDecodeDevice::Plugin {
        plugin_host_resources,
        ..
    }) = &mut unscoped.native_device
    else {
        unreachable!()
    };
    *plugin_host_resources = None;
    let prepared_unscoped = PreparedModel::resolve(
        &path,
        &unscoped,
        &options,
        &selection,
        None,
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    assert_eq!(
        Some(prepared_unscoped.import().unwrap().device.clone()),
        unscoped.native_device,
    );
    assert!(
        prepared_unscoped.import().unwrap().sources[0]
            .mapping()
            .admission()
            .is_some()
    );
    prepared_unscoped
        .validate_authority(&unscoped, None)
        .unwrap();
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
    // Without `native-cuda`, CUDA:0 is unsupported; with `native-cuda`, an
    // out-of-range ordinal is unavailable and must still refuse before source
    // admission without silently falling back to CPU.
    policy.native_device = Some(crate::NativeDecodeDevice::Cuda {
        index: Some(if cfg!(feature = "native-cuda") {
            u32::MAX
        } else {
            0
        }),
    });
    let error = match Engine::from_dir_with_session_options(
        &path,
        policy,
        SessionOptions::with_execution_provider(nxrt_ort::ep_selection("cpu")),
    ) {
        Ok(_) => panic!("an unavailable accelerator must not fall back to CPU"),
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

#[cfg(feature = "native-cuda")]
#[cfg_attr(not(feature = "gpu-tests"), ignore)]
#[test]
fn bare_gguf_loads_and_generates_repeatedly_on_native_cuda() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("cuda-bare.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();

    let cpu_policy = config();
    let mut cpu_engine = Engine::from_dir(&path, cpu_policy).unwrap();
    let mut cuda_policy = config();
    cuda_policy.native_device = Some(crate::NativeDecodeDevice::Cuda { index: Some(0) });
    let mut cuda_engine = Engine::from_dir(&path, cuda_policy).unwrap();

    let make_req = || crate::GenerateRequest {
        prompt: crate::GeneratePrompt::TokenIds(vec![0, 1, 3]),
        options: GenerateOptions {
            max_new_tokens: 4,
            ..Default::default()
        },
    };
    let cpu_tokens = cpu_engine.generate(make_req()).unwrap().token_ids;
    assert!(!cpu_tokens.is_empty());

    // Two consecutive callback-driven generations exercise maskless CUDA decode
    // and `generate_bound_with_callback_and_staged_observer` preserving the
    // bound logical owner across requests without losing the device binding.
    for run in 0..2 {
        let mut streamed = Vec::new();
        let mut callback = |tok: crate::GenerateToken| {
            streamed.push(tok.token_id);
            Ok(())
        };
        let res = cuda_engine
            .generate_with_callback(make_req(), Some(&mut callback))
            .unwrap();
        assert_eq!(
            res.token_ids, cpu_tokens,
            "run {run}: CUDA bare-GGUF tokens diverged from CPU reference"
        );
        assert_eq!(streamed, cpu_tokens);
    }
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
    let last_backing = prepared.import().unwrap().sources[0].mapping().clone();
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
fn bare_gguf_identity_binds_graph_and_tokenizer_without_source_paths() -> anyhow::Result<()> {
    use sha2::{Digest, Sha256};
    let root = tempfile::tempdir()?;
    let bytes = oracle::Fixture::new(4, vec![4, 4]).bare_container();
    let prepare = |name: &str| {
        let path = root.path().join(name);
        std::fs::write(&path, &bytes)?;
        Engine::prepare_model_source(&path, &config(), None, ModelLoadControl::uncancelled())
    };
    let first = prepare("first")?;
    let second = prepare("second")?;
    let imported = first.import().unwrap();
    assert_eq!(imported.identity, second.import().unwrap().identity);

    let digest = |graph: &nxrt_ir::Graph, tokenizer: &Tokenizer| -> anyhow::Result<[u8; 32]> {
        let mut hash = Sha256::new();
        super::hash_gguf_program(&mut hash, graph, tokenizer)?;
        Ok(hash.finalize().into())
    };
    let original = digest(&imported.graph, &imported.tokenizer)?;
    let mut changed = imported.graph.clone();
    let node = changed.topological_order()?[0];
    changed
        .node_mut(node)
        .attributes_mut()
        .insert("axis".into(), nxrt_ir::Attribute::Int(123));
    assert_ne!(original, digest(&changed, &imported.tokenizer)?);
    let other = Tokenizer::from_json_bytes(
        br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"?":0},"unk_token":"?"}}"#,
        "alternate vocabulary",
    )?;
    assert_ne!(original, digest(&imported.graph, &other)?);
    Ok(())
}

#[test]
fn bare_gguf_portable_state_survives_relocation_and_rejects_changed_kv() -> anyhow::Result<()> {
    use crate::{GeneratePrompt, GenerateRequest, NativeStateFileLimits, NativeStateFilePolicy};
    let root = tempfile::tempdir()?;
    let path = root.path().join("decoder.gguf");
    let moved = root.path().join("moved.gguf");
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    std::fs::write(&path, fixture.bare_container())?;
    let mut policy = config();
    policy.native_state_files = NativeStateFilePolicy::Required;
    policy.gguf_import.kv_storage = ImportedKvStorage::Float32;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 3]));
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.max_new_tokens = 1;
    let mut saved = Vec::new();
    let expected = {
        let mut source = Engine::from_dir(&path, policy.clone())?;
        let session = source.create_session()?;
        source.generate_in_session(session, request.clone())?;
        source.write_native_session_state(session, &mut saved, NativeStateFileLimits::default())?;
        source
            .generate_in_session(session, request.clone())?
            .token_ids
    };
    std::fs::rename(path, &moved)?;
    let restore = |source: &std::path::Path, policy| -> anyhow::Result<_> {
        let mut engine = Engine::from_dir(source, policy)?;
        let session = engine.create_session()?;
        let result = engine.restore_native_session_state(
            session,
            &mut std::io::Cursor::new(&saved),
            NativeStateFileLimits::default(),
        );
        Ok((engine, session, result))
    };
    let (mut engine, session, result) = restore(&moved, policy.clone())?;
    result?;
    assert_eq!(
        engine.generate_in_session(session, request)?.token_ids,
        expected
    );
    // Keep weights, graph, model geometry and token IDs unchanged. Only
    // the spelling of a vocabulary entry differs from the saved session.
    let key = "tokenizer.huggingface.json";
    let (_, _, encoded) = fixture
        .bare_facts(128)
        .into_iter()
        .find(|row| row.0 == key)
        .unwrap();
    let mut doc: Value = serde_json::from_slice(&encoded[8..])?;
    let vocab = doc["model"]["vocab"].as_object_mut().unwrap();
    let id = vocab.remove("a").unwrap();
    vocab.insert("A".into(), id);
    let changed = serde_json::to_vec(&doc)?;
    let mut encoded = (changed.len() as u64).to_le_bytes().to_vec();
    encoded.extend(changed);
    let alternate = root.path().join("alternate.gguf");
    std::fs::write(
        &alternate,
        fixture.bare_container_overriding_fact(key, 8, encoded),
    )?;
    let (_, _, result) = restore(&alternate, policy.clone())?;
    let reason = format!(
        "{:#}",
        result.expect_err("changed tokenizer must reject saved state")
    );
    assert!(reason.contains("model identity differs"), "{reason}");
    policy.gguf_import.kv_storage = ImportedKvStorage::Float16;
    let (_, _, result) = restore(&moved, policy)?;
    assert!(
        result.is_err(),
        "changed KV storage must refuse the saved state"
    );
    Ok(())
}

#[test]
fn paired_gguf_identity_binds_each_components_admitted_weights() -> anyhow::Result<()> {
    use crate::pipeline::NativeComponentGraph;
    use sha2::{Digest, Sha256};

    let root = tempfile::tempdir()?;
    let path = root.path().join("decoder");
    let clip = root.path().join("vision");
    std::fs::write(&path, oracle::Fixture::new(4, vec![4, 4]).bare_container())?;
    std::fs::write(
        &clip,
        include_bytes!("../../../nxrt-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf"),
    )?;
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::Discover(clip));
    let prepared =
        Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())?;
    let graphs = &prepared
        .import()
        .unwrap()
        .paired_workflow
        .as_ref()
        .unwrap()
        .graphs;
    let digest = |weights| -> anyhow::Result<[u8; 32]> {
        let component = NativeComponentGraph {
            graph: graphs["vision"].graph.clone(),
            weights,
        };
        let mut hash = Sha256::new();
        super::hash_gguf_components(
            &mut hash,
            &std::collections::BTreeMap::from([("vision".into(), component)]),
        )?;
        Ok(hash.finalize().into())
    };
    assert_ne!(
        digest(graphs["vision"].weights.clone())?,
        digest(graphs["decoder"].weights.clone())?
    );
    let error = digest(vec![nxrt_session::KeyedWeightFile::gguf(path)]).unwrap_err();
    assert!(error.to_string().contains("path-only weight binding"));
    Ok(())
}

#[test]
fn paired_gguf_interpreted_worker_admits_without_portable_files() -> anyhow::Result<()> {
    use nxrt_metadata::{OutputStage, WorkflowOutput, WorkflowOutputFamily, WorkflowOutputRole};
    use sha2::Digest;
    use std::collections::BTreeMap;

    let root = tempfile::tempdir()?;
    let path = root.path().join("decoder");
    let clip = root.path().join("vision");
    std::fs::write(&path, oracle::Fixture::new(4, vec![4, 4]).bare_container())?;
    std::fs::write(
        &clip,
        include_bytes!("../../../nxrt-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf"),
    )?;
    let provider: Arc<dyn crate::MemoryAuthorityProvider> = SharedImportAuthority::new();
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::Discover(clip));
    policy.native_state_files = crate::NativeStateFilePolicy::Disabled;
    let mut prepared = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider.clone()),
        ModelLoadControl::uncancelled(),
    )?;
    let metadata_path = root.path().join("inference_metadata.json");
    {
        let imported = Arc::get_mut(
            Arc::get_mut(&mut prepared)
                .unwrap()
                .imported
                .as_mut()
                .unwrap(),
        )
        .unwrap();
        let product = Arc::get_mut(imported.paired_workflow.as_mut().unwrap()).unwrap();
        let graph = product.graphs.remove("decoder").unwrap();
        let component = super::super::prepared_image::graph_component(&graph.graph, None, &[])?;
        let mut workflow = product.directory.spec.workflow.clone();
        workflow.manifest = serde_json::from_value(serde_json::json!({}))?;
        workflow.inputs = component
            .ports
            .inputs
            .iter()
            .map(|(name, contract)| {
                (
                    name.clone(),
                    super::super::prepared_image::application(name, contract.clone(), false),
                )
            })
            .collect();
        workflow.outputs = component
            .ports
            .outputs
            .iter()
            .map(|(name, contract)| {
                (
                    name.clone(),
                    WorkflowOutput {
                        contract: contract.clone(),
                        role: WorkflowOutputRole::Tensor,
                        family: WorkflowOutputFamily::Materialized,
                        value_range: None,
                        stage: OutputStage::PreAdapter,
                        media: None,
                    },
                )
            })
            .collect();
        workflow.steps = vec![nxrt_metadata::WorkflowStep::Invoke {
            component: "decoder".into(),
            inputs: workflow
                .inputs
                .keys()
                .map(|name| (name.clone(), name.clone()))
                .collect(),
            outputs: workflow
                .outputs
                .keys()
                .map(|name| (name.clone(), name.clone()))
                .collect(),
            state_groups: Default::default(),
        }];
        workflow.components = BTreeMap::from([("decoder".into(), component)]).into();
        workflow.state.clear();
        workflow.effects.clear();
        workflow.serving = None;
        product.directory.spec.workflow = workflow;
        product.directory.spec.additional_workflows.clear();
        product.directory.preprocessing = None;
        let document = serde_json::json!({
            "schema_version": imported.metadata.schema_version,
            "pipeline": {
                "workflow": &product.directory.spec.workflow,
            },
        });
        std::fs::write(&metadata_path, serde_json::to_vec(&document)?)?;
        let metadata = nxrt_metadata::load_metadata(&metadata_path)?;
        product.directory.metadata = Some(metadata.clone());
        product.directory.metadata_path = Some(metadata_path.clone());
        imported.metadata = metadata;
        product.graphs = BTreeMap::from([("decoder".into(), graph)]);
        assert!(!product.uses_hosted_decoder());
        let mut identity = sha2::Sha256::new();
        crate::state_identity::part(&mut identity, &imported.identity);
        crate::state_identity::canonical(&mut identity, &document)?;
        imported.identity = identity.finalize().into();
    }
    let directory = nxrt_model_io::ModelDirectory {
        metadata_path: Some(metadata_path),
        ..prepared.directory.clone()
    };
    Arc::get_mut(&mut prepared).unwrap().directory = directory;
    let primary = Engine::from_prepared_with_memory_authority_provider(
        prepared.clone(),
        policy.clone(),
        provider.clone(),
    )?;
    assert!(!primary.holds_decode_core());
    assert!(primary.workflow.portable_identity().is_err());
    assert!(primary.workflow.native_component_run_count().is_some());
    let factory =
        primary.native_cpu_worker_factory(path.clone(), policy.clone(), provider.clone())?;
    let mut worker = factory.build_worker()?;
    assert!(!worker.holds_decode_core());
    assert!(Arc::ptr_eq(
        worker._prepared_model.as_ref().unwrap(),
        &prepared
    ));
    assert!(worker.workflow.portable_identity().is_err());
    worker._prepared_model = None;
    let error = match worker.native_cpu_worker_factory(path, policy, provider) {
        Ok(_) => panic!("a live component alone cannot replace its original paired-source proof"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("portable Native CPU workflow"),
        "{error:#}"
    );
    Ok(())
}

#[test]
fn ordinary_native_workflow_worker_still_requires_portable_identity() -> anyhow::Result<()> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/decoder");
    let provider: Arc<dyn crate::MemoryAuthorityProvider> = SharedImportAuthority::new();
    let mut policy = config();
    policy.native_state_files = crate::NativeStateFilePolicy::Disabled;
    let engine =
        Engine::from_dir_with_memory_authority_provider(&path, policy.clone(), provider.clone())?;
    assert!(!engine.holds_decode_core());
    assert!(
        engine
            .native_cpu_worker_factory(path.clone(), policy.clone(), provider.clone())
            .is_err()
    );
    policy.native_state_files = crate::NativeStateFilePolicy::Required;
    let engine =
        Engine::from_dir_with_memory_authority_provider(&path, policy.clone(), provider.clone())?;
    let identity = engine.workflow.portable_identity()?;
    let worker = engine
        .native_cpu_worker_factory(path, policy, provider)?
        .build_worker()?;
    assert_eq!(worker.workflow.portable_identity()?, identity);
    Ok(())
}

#[test]
fn paired_gguf_factory_components_retain_both_original_mappings_until_last_backing_drop() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("decoder");
    let clip = root.path().join("vision");
    std::fs::write(&path, oracle::Fixture::new(4, vec![4, 4]).bare_container()).unwrap();
    std::fs::write(
        &clip,
        include_bytes!("../../../nxrt-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf"),
    )
    .unwrap();
    let provider: Arc<dyn crate::MemoryAuthorityProvider> = SharedImportAuthority::new();
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::Discover(clip.clone()));
    let prepared = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider.clone()),
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    let original = prepared.import().unwrap();
    let workflow = original
        .paired_workflow
        .as_ref()
        .expect("paired workflow must be sealed at prepare completion");
    assert_eq!(workflow.hosted_decoder().unwrap(), "decoder");
    assert!(
        nxrt_metadata::classify_workflow(&workflow.directory.spec.workflow)
            .contracted_single_decoder()
            .is_none(),
        "a real auxiliary graph does not become a single-decoder shortcut"
    );
    assert!(
        workflow.directory.model_paths.is_empty(),
        "actual Graph declarations must not invent ONNX paths"
    );
    assert!(matches!(
        workflow.directory.spec.workflow.components["decoder"].implementation,
        nxrt_metadata::ComponentImplementation::Graph
    ));
    let decoder_inputs = original
        .graph
        .inputs()
        .iter()
        .map(|&id| original.graph.value(id).name.as_deref().unwrap())
        .collect::<Vec<_>>();
    assert!(decoder_inputs.contains(&"inputs_embeds"));
    assert!(!decoder_inputs.contains(&"input_ids"));
    let embedding = &workflow.graphs["embedding"].graph;
    assert!(
        embedding
            .inputs()
            .iter()
            .any(|&id| embedding.value(id).name.as_deref() == Some("token_ids"))
    );
    let decoder = original.sources[0].mapping().clone();
    let vision = original
        .companion_sources
        .first()
        .unwrap()
        .mapping()
        .clone();
    assert_ne!(decoder.identity(), vision.identity());
    assert!(Arc::ptr_eq(
        decoder.admission().unwrap(),
        vision.admission().unwrap()
    ));
    let admission = Arc::downgrade(decoder.admission().unwrap());
    std::fs::remove_file(&clip).unwrap();
    assert!(
        !clip.exists(),
        "workers must use the already admitted vision mapping"
    );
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
        let core = engine
            .native_session
            .as_ref()
            .expect("prepared composite owns its actual Native decoder core");
        let mappings = core
            .inference_session()
            .initializer_store()
            .retained_external_mappings()
            .collect::<Vec<_>>();
        assert_eq!(mappings.len(), 1);
        assert_eq!(mappings[0].identity(), decoder.identity());
        assert_eq!(mappings[0].bytes().as_ptr(), decoder.bytes().as_ptr());
        let mut seen = std::collections::BTreeSet::new();
        engine
            .workflow
            .inspect_native_component_sessions(&mut |name, session| {
                seen.insert(name.to_owned());
                let mappings = session
                    .initializer_store()
                    .retained_external_mappings()
                    .collect::<Vec<_>>();
                if name == "empty_features" {
                    assert!(mappings.is_empty());
                    return;
                }
                let expected = if name == "vision" {
                    &vision
                } else {
                    assert_eq!(name, "embedding");
                    &decoder
                };
                assert_eq!(
                    mappings.len(),
                    1,
                    "no source was independently mapped for component {name}"
                );
                assert_eq!(mappings[0].identity(), expected.identity());
                assert_eq!(mappings[0].bytes().as_ptr(), expected.bytes().as_ptr());
                let mut actual_external = 0;
                for value in session.initializer_store().weights.values() {
                    if let Some((identity, offset, len)) =
                        session.initializer_store().external_mmap_provenance(value)
                    {
                        actual_external += 1;
                        assert_eq!(identity, expected.identity());
                        assert!(offset.checked_add(len).unwrap() <= expected.bytes().len());
                    }
                }
                assert!(
                    actual_external > 0,
                    "actual original initializers must bind the component's admitted backing"
                );
            });
        assert_eq!(
            seen,
            std::collections::BTreeSet::from([
                "embedding".into(),
                "vision".into(),
                "empty_features".into()
            ])
        );
    }
    drop(prepared);
    drop(factory);
    let image = include_bytes!("../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let options = crate::GenerateOptions {
        max_new_tokens: 2,
        greedy: true,
        stop_on_eos: false,
        top_logprobs: Some(7),
        ..Default::default()
    };
    let other_image =
        include_bytes!("../../../nxrt-preprocess/tests/fixtures/clip_pillow/tall_odd.png");
    let mut expected = None;
    for engine in [&mut primary, &mut worker] {
        let before = engine.native_session.as_ref().unwrap().current_len();
        let forwards = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed = Arc::clone(&forwards);
        let control = crate::pipeline::GenerationControl::new().with_checkpoint(move |boundary| {
            if boundary == crate::pipeline::GenerationBoundary::AfterDecoderForward {
                observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                anyhow::bail!("injected paired failure after actual Native forward");
            }
            Ok(())
        });
        let request = engine
            .image_request("a ", " b", image, options.clone())
            .unwrap()
            .with_generation_control(control);
        let error = engine
            .generate_with_pipeline_request(request)
            .expect_err("real decoder failure must abort the paired request");
        assert!(
            format!("{error:#}").contains("injected paired failure after actual Native forward")
        );
        assert_eq!(forwards.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            before,
            "failed paired generation must restore original decoder cursor"
        );
        let request = engine
            .image_request("a ", " b", image, options.clone())
            .unwrap();
        let text_positions = match &request.request.prompt {
            crate::GeneratePrompt::TokenIds(ids) => ids.len(),
            _ => panic!("image_request retains actual text token IDs"),
        };
        let feature_positions = engine
            ._prepared_model
            .as_ref()
            .unwrap()
            .image_input_contract()
            .unwrap()
            .fixed_feature_positions()
            .unwrap();
        let result = engine.generate_with_pipeline_request(request).unwrap();
        assert_eq!(result.token_ids.len(), 2);
        let physical = engine.native_session.as_ref().unwrap().current_len();
        assert_eq!(
            physical,
            text_positions + feature_positions + 1,
            "prefill includes real media positions and cached decode advances once; the final selected token is not evaluated yet"
        );
        assert!(physical > text_positions + 1);
        let control = crate::pipeline::GenerationControl::new().with_checkpoint(|boundary| {
            if boundary == crate::pipeline::GenerationBoundary::AfterDecoderForward {
                anyhow::bail!("injected replacement-image forward failure");
            }
            Ok(())
        });
        let request = engine
            .image_request("a ", " b", other_image, options.clone())
            .unwrap()
            .with_generation_control(control);
        let error = engine
            .generate_with_pipeline_request(request)
            .expect_err("replacement image must roll back its actual expanded baseline");
        assert!(format!("{error:#}").contains("injected replacement-image forward failure"));
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            physical,
            "cold replacement restores actual expanded cursor without pretending media are token IDs"
        );
        let retry = engine
            .image_request("a ", " b", image, options.clone())
            .unwrap();
        assert_eq!(
            engine
                .generate_with_pipeline_request(retry)
                .unwrap()
                .token_ids,
            result.token_ids
        );
        let first_probabilities = result
            .logprobs
            .as_ref()
            .unwrap()
            .first()
            .unwrap()
            .top()
            .iter()
            .collect::<Vec<_>>();
        assert!(
            first_probabilities
                .iter()
                .all(|(_, probability)| probability.is_finite())
        );
        let second = engine
            .image_request("a ", " b", other_image, options.clone())
            .unwrap();
        let second = engine.generate_with_pipeline_request(second).unwrap();
        let second_probabilities = second
            .logprobs
            .as_ref()
            .unwrap()
            .first()
            .unwrap()
            .top()
            .iter()
            .collect::<Vec<_>>();
        assert!(
            second_probabilities
                .iter()
                .all(|(_, probability)| probability.is_finite())
        );
        assert_ne!(
            first_probabilities, second_probabilities,
            "same text with different actual images must evaluate fresh producer inputs, never reuse a text-ID KV prefix"
        );
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            physical
        );
        assert_eq!(
            second.timings.as_ref().unwrap().prompt_tokens,
            text_positions + feature_positions,
            "execution prompt usage counts real physical positions without fabricating text IDs"
        );
        if let Some(tokens) = &expected {
            assert_eq!(&result.token_ids, tokens);
        } else {
            expected = Some(result.token_ids);
        }
        assert!(
            engine.workflow.native_component_run_count().unwrap() > 0,
            "the image request must run real auxiliary graphs beside its decoder core"
        );
    }
    drop(primary);
    drop(worker);
    drop(provider);
    assert!(admission.upgrade().is_some());
    drop(decoder);
    assert!(
        admission.upgrade().is_some(),
        "vision's actual backing still owns the common admission domain"
    );
    drop(vision);
    assert!(
        admission.upgrade().is_none(),
        "final original mapping releases the admission owner, without a source/store cycle"
    );
}

#[test]
fn bare_gguf_prepared_metadata_declares_real_graph_without_fake_file_weights() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original-no-extension");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let prepared =
        Engine::prepare_model_source(&path, &config(), None, ModelLoadControl::uncancelled())
            .unwrap();
    let metadata = prepared.inference_metadata().unwrap();
    let expected_schema = nxrt_metadata::SUPPORTED_SCHEMA_VERSION.to_string();
    assert_eq!(
        metadata.schema_version.as_deref(),
        Some(expected_schema.as_str())
    );
    let workflow = &metadata.pipeline.as_ref().unwrap().workflow;
    assert_eq!(
        workflow.components[nxrt_metadata::decoder_workflow::DECODER_COMPONENT].implementation,
        nxrt_metadata::ComponentImplementation::Graph
    );
    assert!(workflow.components.values().all(|component| !matches!(
        component.implementation,
        nxrt_metadata::ComponentImplementation::Onnx { .. }
    )));
    assert!(
        metadata.graph_weights.is_empty(),
        "actual admitted source is not a relative graph_weights artifact"
    );
    let engine = Engine::from_prepared(prepared, config()).unwrap();
    assert!(engine.metadata().graph_weights.is_empty());
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        1,
        "metadata construction must not materialize the fake artifact"
    );
}

#[test]
fn unpadded_image_admission_counts_only_real_features_and_row_separators() {
    let contract = super::prepared_import::ImageInputContract::paired(
        19,
        64,
        Some(nxrt_mobius::gguf::clip::UnpaddedImageContract {
            max_edge: 8,
            patch_size: 2,
            merge_size: 1,
            row_break: true,
            end_marker: Some("[IMG_END]"),
        }),
    );
    let wide = include_bytes!("../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let tall = include_bytes!("../../../nxrt-preprocess/tests/fixtures/clip_pillow/tall_odd.png");
    assert_eq!(contract.fixed_feature_positions(), None);
    assert_eq!(contract.feature_positions_for(wide).unwrap(), 9);
    assert_eq!(contract.feature_positions_for(tall).unwrap(), 11);
    assert!(contract.feature_positions_for(b"not an image").is_err());
    assert_eq!(
        contract.suffix_with_end_marker("caption"),
        "[IMG_END]caption"
    );
    assert_eq!(
        contract.suffix_with_end_marker("[IMG_END]caption"),
        "[IMG_END]caption"
    );
}

#[allow(
    dead_code,
    reason = "The shared oracle fixture also covers other decoders."
)]
mod windowed_source {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_windowed_image.rs"
    ));
}

#[test]
fn prepared_windowed_cpu_worker_bounds_and_restores_prior_text_owner() -> anyhow::Result<()> {
    use crate::multimodal::windowed_image::{WindowedImageInput, WindowedImageKvLimitExceeded};
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryGovernor;
    use nxrt_scheduler::{ByteBudget, Scheduler, SchedulerConfig};
    use std::{
        num::NonZeroUsize,
        sync::atomic::{AtomicUsize, Ordering},
    };
    let root = tempfile::tempdir()?;
    let decoder = root.path().join("decoder.gguf");
    let projector = root.path().join("mmproj.gguf");
    let mut fixture = windowed_source::Fixture::with_vocab(24, vec![12, 12], 8);
    fixture.rotary_split_half = true;
    std::fs::write(&decoder, fixture.qwen2vl_container(Some(&[2, 1, 3, 0])))?;
    std::fs::write(
        &projector,
        windowed_source::windowed_combined_projector(fixture.hidden),
    )?;
    let mut policy = config();
    policy.native_device = Some(crate::NativeDecodeDevice::Cpu);
    policy.mmproj = Some(GgufSourceSelection::Discover(projector));
    policy.context_limit = NonZeroUsize::new(32);
    let prepare = |policy: &EngineConfig| {
        Engine::prepare_model_source(&decoder, policy, None, ModelLoadControl::uncancelled())
    };
    let Err(error) = prepare(&policy) else {
        panic!("ordinary companion selection must not enable the Qwen2A audio role");
    };
    assert!(format!("{error:#}").contains("automatic companion admission does not yet bind"));
    policy.gguf_import.windowed_image_max_peak_kv_bytes = NonZeroUsize::new(65536);
    let image =
        include_bytes!("../../../nxrt-preprocess/tests/fixtures/clip_pillow/downsample.png");
    let image_input = || WindowedImageInput {
        encoded: image,
        insert_at: 3,
    };
    let request = |media, max_new_tokens| crate::GenerateRequest {
        prompt: crate::GeneratePrompt::TokenIds(if media {
            vec![1, 2, 3, 4, 5]
        } else {
            vec![1, 2, 5]
        }),
        options: crate::GenerateOptions {
            max_new_tokens,
            greedy: true,
            stop_on_eos: false,
            ..Default::default()
        },
    };
    let prepared = prepare(&policy)?;
    assert!(
        prepared.image_input_contract().is_none(),
        "HTTP structured media must remain unadvertised"
    );
    let mut engine = Engine::from_prepared(Arc::clone(&prepared), policy.clone())?;
    let spoof = crate::PipelineGenerateRequest::new(request(true, 3)).with_input(
        "image.initial_rotary",
        nxrt_model_io::Value::from_slice_i64(&[i64::MAX], &[1])?,
    );
    let error = engine.generate_with_pipeline_request(spoof).unwrap_err();
    assert!(format!("{error:#}").contains("does not accept application workflow inputs"));
    let spoof = crate::PipelineGenerateRequest::new(request(true, 3)).with_input(
        "image.positions",
        nxrt_model_io::Value::from_slice_i64(&[0; 33], &[3, 1, 11])?,
    );
    let Err(error) = engine.run_pipeline_outputs(spoof) else {
        panic!("raw workflow execution cannot supply a shape-correct false image tape");
    };
    assert!(format!("{error:#}").contains("does not accept application workflow inputs"));
    let prior = engine.generate_windowed_cpu(request(false, 2), None, None)?;
    assert_eq!(prior.timings.as_ref().unwrap().prompt_tokens, 3);
    let owner = engine.native_active_session;
    let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let assert_restored = |engine: &mut Engine| -> anyhow::Result<()> {
        assert_eq!(engine.native_active_session, owner);
        let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(restored.len(), baseline.len());
        assert_eq!(restored.host_contents(), baseline.host_contents());
        assert_eq!(restored.cpu_kv_snapshot(), baseline.cpu_kv_snapshot());
        assert_eq!(restored.semantic_contents(), baseline.semantic_contents());
        Ok(())
    };
    let truncated = || WindowedImageInput {
        encoded: &image[..image.len() / 2],
        ..image_input()
    };
    let budget = ByteBudget::new(16);
    let scheduler = std::mem::replace(
        &mut engine.scheduler,
        Scheduler::with_byte_budget(
            SchedulerConfig {
                bytes_per_token: Some(2),
                ..Default::default()
            },
            budget.clone(),
        ),
    );
    let error = engine
        .generate_windowed_cpu(request(true, 3), Some(truncated()), None)
        .unwrap_err();
    assert!(
        error.chain().any(|cause| matches!(
            cause.downcast_ref::<nxrt_scheduler::SchedulerAdmissionError>(),
            Some(nxrt_scheduler::SchedulerAdmissionError::ByteBudget { .. })
        )),
        "{error:#}"
    );
    assert_eq!(budget.used(), 0);
    engine.scheduler = scheduler;

    let capture_bytes = engine
        .native_session
        .as_mut()
        .unwrap()
        .snapshot_reservation_bytes()?;
    let memory = engine.governor.memory().clone();
    let registry = memory
        .pressure_registry(Tier::Host)
        .context("windowed worker Host pressure registry")?;
    registry.reclaim(u64::MAX)?;
    let available = memory.available(Tier::Host);
    assert!(available >= capture_bytes && capture_bytes > 0);
    let pressure =
        super::super::native_session_snapshot::reserve(&memory, available - capture_bytes / 2)?;
    let error = engine
        .generate_windowed_cpu(request(true, 3), Some(truncated()), None)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("reserve host memory for atomic decoder prompt replacement"),
        "{error:#}"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    drop(pressure);
    assert_restored(&mut engine)?;

    let error = engine
        .generate_windowed_cpu(request(true, 3), Some(truncated()), None)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("decode admitted image 0"),
        "{error:#}"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    assert_restored(&mut engine)?;

    // The same header is admissible, but a disconnected caller must not
    // reach the pixel decode that failed above.
    let chat_prompt = || prepared.prepare_windowed_chat_prompt("a b c<image>d e", "a b e", 29);
    let chat_image = |bytes: &[u8]| chat_prompt()?.bind_image(bytes.to_vec());
    assert_eq!(chat_prompt()?.token_ids(), &[1, 2, 3, 4, 5]);
    let pending = chat_image(truncated().encoded)?;
    assert_eq!(pending.prompt_rows(), 11);
    let disconnected = crate::GenerationControl::from_cancellation_probe(|| true);
    let error = engine
        .generate_prepared_windowed_cpu(
            pending,
            request(true, 3).options,
            Some(disconnected),
            None,
            None,
        )
        .unwrap_err();
    assert!(
        error
            .downcast_ref::<crate::GenerationCancelled>()
            .is_some_and(|cancelled| {
                cancelled.boundary == crate::GenerationBoundary::BeforeImageProjection
            }),
        "{error:#}"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    assert_restored(&mut engine)?;
    let retry = engine.generate_prepared_windowed_cpu(
        chat_image(image)?,
        request(true, 3).options,
        None,
        None,
        None,
    )?;
    assert_eq!(retry.timings.as_ref().unwrap().prompt_tokens, 11);
    assert!(engine.native_active_session.is_none());
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
    assert_eq!(
        engine
            .generate_windowed_cpu(request(false, 2), None, None)?
            .token_ids,
        prior.token_ids
    );
    let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&forwards);
    let abort = crate::GenerationControl::new().with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::AfterDecoderForward
            && count.fetch_add(1, Ordering::SeqCst) == 2
        {
            anyhow::bail!("abort after the first advanced image rotary carry");
        }
        Ok(())
    });
    let mut delivered = 0;
    let error = engine
        .generate_prepared_windowed_cpu(
            chat_image(image)?,
            request(true, 3).options,
            Some(abort),
            None,
            Some(&mut |_| {
                delivered += 1;
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("abort after the first advanced image rotary carry"));
    assert_eq!(forwards.load(Ordering::SeqCst), 3);
    assert_eq!(delivered, 0);
    assert_eq!(engine.native_active_session, owner);
    let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(restored.len(), baseline.len());
    assert_eq!(restored.host_contents(), baseline.host_contents());
    assert_eq!(restored.cpu_kv_snapshot(), baseline.cpu_kv_snapshot());
    assert_eq!(restored.semantic_contents(), baseline.semantic_contents());
    let retry = engine.generate_windowed_cpu(request(true, 3), Some(image_input()), None)?;
    let foreign_image = chat_image(image)?;
    let mut fresh = Engine::from_prepared(prepared, policy.clone())?;
    let baseline_image =
        fresh.generate_windowed_cpu(request(true, 3), Some(image_input()), None)?;
    assert_eq!(retry.timings.as_ref().unwrap().prompt_tokens, 11);
    assert_eq!(retry.token_ids, baseline_image.token_ids);
    assert_eq!(retry.retained_cache_tokens, 0);
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 13);
    let text = engine.generate_windowed_cpu(request(false, 2), None, None)?;
    assert_eq!(text.token_ids, prior.token_ids);

    // This ceiling covers one 11-row replacement but not that replacement
    // while the prior text owner's actual Host rollback payload is still live.
    policy.gguf_import.windowed_image_max_peak_kv_bytes = NonZeroUsize::new(11 * 192);
    let prepared = prepare(&policy)?;
    let mut tight = Engine::from_prepared(Arc::clone(&prepared), policy.clone())?;
    let mut no_prior = Engine::from_prepared(prepared, policy)?;
    let error = tight
        .generate_prepared_windowed_cpu(foreign_image, request(true, 1).options, None, None, None)
        .unwrap_err();
    assert!(
        error.to_string().contains("different loaded model"),
        "{error:#}"
    );
    assert_eq!(
        no_prior
            .generate_windowed_cpu(request(true, 1), Some(image_input()), None)?
            .timings
            .as_ref()
            .unwrap()
            .prompt_tokens,
        11
    );
    tight.generate_windowed_cpu(request(false, 2), None, None)?;
    let before = tight.workflow.native_component_run_count().unwrap();
    // The truncated PNG still has a readable header. A pixel decode would
    // fail with a different error, so the byte cap must precede projection.
    let error = tight
        .generate_windowed_cpu(request(true, 1), Some(truncated()), None)
        .unwrap_err();
    assert!(error.is::<WindowedImageKvLimitExceeded>(), "{error:#}");
    let error = format!("{error:#}");
    assert!(
        error.contains("retained Host rollback bytes") && error.contains("2112-byte Host KV limit"),
        "{error}"
    );
    assert_eq!(tight.workflow.native_component_run_count().unwrap(), before);
    assert_eq!(
        tight
            .generate_windowed_cpu(request(false, 1), None, None)?
            .token_ids,
        prior.token_ids[..1]
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn original_windowed_cuda_fixture() -> anyhow::Result<(EngineConfig, std::path::PathBuf, Vec<u8>)> {
    use std::{num::NonZeroUsize, path::PathBuf};

    let root = PathBuf::from(
        std::env::var_os("OMNI_CONTROL_ROOT")
            .context("provide hash-verified original Omni assets")?,
    );
    let decoder = root.join("model.gguf");
    let image = std::fs::read(root.join("red.png"))?;
    let mut policy = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
        context_limit: NonZeroUsize::new(2048),
        mmproj: Some(GgufSourceSelection::Discover(root.join("projector.gguf"))),
        ..Default::default()
    };
    policy.gguf_import.windowed_cuda_image_max_peak_kv_bytes = NonZeroUsize::new(96 << 20);
    policy.limits.vram_limit = ResourceLimit::Bytes(12 << 30);
    Ok((policy, decoder, image))
}

#[cfg(feature = "native-cuda")]
fn original_windowed_image_frame(
    prepared: &Arc<PreparedModel>,
    bytes: &[u8],
) -> anyhow::Result<crate::multimodal::windowed_image::PreparedWindowedChatImage> {
    use nxrt_model_io::{ChatMessage, TemplateContent, TemplateContentPart};

    let render = |image| {
        let mut message = ChatMessage::new("user", "");
        message.content = TemplateContent::Parts(vec![
            if image {
                TemplateContentPart::Image
            } else {
                TemplateContentPart::Text {
                    text: String::new(),
                }
            },
            TemplateContentPart::Text {
                text: "What is the main color of this image? Answer with the color name only."
                    .into(),
            },
        ]);
        prepared
            .chat_template()
            .context("missing original decoder template")?
            .render(&[message], None, true)
            .map_err(anyhow::Error::from)
    };
    let prompt = prepared.prepare_windowed_chat_prompt(&render(true)?, &render(false)?, 2046)?;
    assert_eq!(prompt.token_ids().len(), 37);
    assert_eq!(&prompt.token_ids()[14..16], &[151652, 151653]);
    prompt.bind_image(bytes.to_vec())
}

#[cfg(feature = "native-cuda")]
#[test]
#[ignore = "requires pinned Omni originals, an isolated Native CUDA device, and ONNX_GENAI_KV_MIN_BUCKET=32"]
fn original_windowed_cuda_uses_governed_eager_device_and_retires_each_turn() -> anyhow::Result<()> {
    use crate::multimodal::windowed_image::WindowedImageKvLimitExceeded;
    use std::num::NonZeroUsize;

    assert_eq!(
        std::env::var("ONNX_GENAI_KV_MIN_BUCKET").ok().as_deref(),
        Some("32"),
        "set ONNX_GENAI_KV_MIN_BUCKET=32 for this ignored growth test; the normal initial bucket can already hold the image"
    );
    let (policy, decoder, image) = original_windowed_cuda_fixture()?;
    let options = GenerateOptions {
        max_new_tokens: 2,
        greedy: true,
        stop_on_eos: false,
        ..Default::default()
    };
    let prepare = |policy: &EngineConfig| {
        Engine::prepare_model_source(&decoder, policy, None, ModelLoadControl::uncancelled())
    };
    let frame = |prepared: &Arc<PreparedModel>, bytes: &[u8]| {
        let image = original_windowed_image_frame(prepared, bytes)?;
        assert_eq!(image.prompt_rows(), 118);
        Ok::<_, anyhow::Error>(image)
    };

    let reference = {
        let mut cpu_policy = policy.clone();
        cpu_policy.native_device = Some(crate::NativeDecodeDevice::Cpu);
        cpu_policy.limits = ResourceLimits::default();
        cpu_policy.gguf_import.windowed_image_max_peak_kv_bytes = NonZeroUsize::new(96 << 20);
        cpu_policy.gguf_import.windowed_cuda_image_max_peak_kv_bytes = None;
        let prepared = prepare(&cpu_policy)?;
        let mut engine = Engine::from_prepared(Arc::clone(&prepared), cpu_policy)?;
        let output = engine.generate_prepared_windowed_cpu(
            frame(&prepared, &image)?,
            options.clone(),
            None,
            None,
            None,
        )?;
        assert_eq!(output.token_ids, [6033, 151645]);
        output.token_ids
    };
    let prepared = prepare(&policy)?;
    assert!(
        !prepared.has_windowed_image_worker(),
        "the public CPU image route must stay closed"
    );
    let mut engine = Engine::from_prepared(Arc::clone(&prepared), policy)?;
    let native = engine
        .native_session
        .as_ref()
        .context("missing governed CUDA decoder")?;
    assert!(native.commits_on_demand());
    assert!(!native.supports_past_snapshots());
    assert_eq!(
        native.inference_session().device_id(),
        nxrt_ir::DeviceId::cuda(0)
    );
    assert!(
        native
            .inference_session()
            .heterogeneous_placement_report()
            .is_none()
    );
    let before = engine
        .native_cuda_debug_stats()
        .context("missing Device allocation witness")?;
    assert!(!before.graph.enabled);
    let assert_empty = |engine: &Engine| {
        assert!(engine.native_sessions.is_empty());
        assert!(engine.native_active_session.is_none());
        assert!(engine.native_default_session.is_none());
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
    };

    let owner = engine.create_session()?;
    let error = engine
        .generate_prepared_windowed_cuda(frame(&prepared, &image)?, options.clone(), None)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("cannot replace an existing decoder owner"),
        "{error:#}"
    );
    assert!(engine.native_sessions.contains_key(&owner));
    engine.close_session(owner)?;
    assert_empty(&engine);

    let truncated = &image[..image.len() / 2];
    let error = engine
        .generate_prepared_windowed_cuda(
            frame(&prepared, truncated)?,
            GenerateOptions {
                max_new_tokens: 2048,
                ..options.clone()
            },
            None,
        )
        .unwrap_err();
    assert!(error.is::<WindowedImageKvLimitExceeded>(), "{error:#}");
    assert!(error.to_string().contains("Device KV limit"));
    assert_empty(&engine);
    let error = engine
        .generate_prepared_windowed_cuda(frame(&prepared, truncated)?, options.clone(), None)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("decode admitted image"),
        "{error:#}"
    );
    assert_empty(&engine);
    assert_eq!(
        engine.native_cuda_debug_stats().unwrap().kv_growth_events,
        before.kv_growth_events
    );

    let fault = crate::GenerationControl::new().with_checkpoint(|boundary| {
        anyhow::ensure!(
            boundary != crate::GenerationBoundary::AfterDecoderForward,
            "abort after actual governed CUDA prefill"
        );
        Ok(())
    });
    let error = engine
        .generate_prepared_windowed_cuda(frame(&prepared, &image)?, options.clone(), Some(fault))
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("abort after actual governed CUDA prefill"),
        "{error:#}"
    );
    assert_empty(&engine);

    let output =
        engine.generate_prepared_windowed_cuda(frame(&prepared, &image)?, options, None)?;
    assert_eq!(output.timings.as_ref().unwrap().prompt_tokens, 118);
    assert_eq!(output.token_ids, reference);
    assert_eq!(output.retained_cache_tokens, 0);
    assert_empty(&engine);
    let after = engine.native_cuda_debug_stats().unwrap();
    assert_eq!(after.graph.captures, 0);
    assert_eq!(after.graph.replays, 0);
    assert_eq!(after.graph.fallbacks, 0);
    assert_eq!(after.kv_transfers.host_download_bytes, 0);
    assert!(before.max_len < before.hard_max_len, "{before:?}");
    assert!(
        after.kv_growth_events > before.kv_growth_events,
        "{before:?} -> {after:?}"
    );
    eprintln!(
        "governed Omni: physical prefill=118, tokens={:?}, KV capacity {}->{}, growth {}->{}, retained logical rows={}",
        output.token_ids,
        before.max_len,
        after.max_len,
        before.kv_growth_events,
        after.kv_growth_events,
        after.logical_len
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
#[ignore = "requires pinned Omni originals, an isolated Native CUDA device, and ONNX_GENAI_CUDA_KV_MAX_LEN=117"]
fn original_windowed_cuda_checks_loaded_capacity_before_projection() -> anyhow::Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};

    let (policy, decoder, image) = original_windowed_cuda_fixture()?;
    let prepared =
        Engine::prepare_model_source(&decoder, &policy, None, ModelLoadControl::uncancelled())?;
    let mut engine = Engine::from_prepared(Arc::clone(&prepared), policy)?;
    let before = engine
        .native_cuda_debug_stats()
        .context("missing loaded CUDA capacity")?;
    assert_eq!(
        before.hard_max_len, 117,
        "run with ONNX_GENAI_CUDA_KV_MAX_LEN=117"
    );
    let reached_projection = Arc::new(AtomicBool::new(false));
    let control = || {
        let reached = Arc::clone(&reached_projection);
        Some(
            crate::GenerationControl::new().with_checkpoint(move |boundary| {
                if boundary == crate::GenerationBoundary::BeforeImageProjection {
                    reached.store(true, Ordering::SeqCst);
                }
                Ok(())
            }),
        )
    };
    let options = GenerateOptions {
        max_new_tokens: 2,
        greedy: true,
        stop_on_eos: false,
        ..Default::default()
    };
    let frame = original_windowed_image_frame(&prepared, &image)?;
    assert_eq!(frame.prompt_rows(), 118);
    let error = engine
        .generate_prepared_windowed_cuda(frame, options.clone(), control())
        .unwrap_err();
    assert!(
        matches!(
            error.downcast_ref::<crate::ContextLimitError>(),
            Some(crate::ContextLimitError::ExceededPrompt {
                maximum: 117,
                prompt_tokens: 118
            })
        ),
        "{error:#}"
    );
    assert!(engine.native_sessions.is_empty());
    assert_eq!(engine.native_cuda_debug_stats().as_ref(), Some(&before));

    let small_png =
        include_bytes!("../../../nxrt-preprocess/tests/fixtures/clip_pillow/downsample.png");
    let small = || original_windowed_image_frame(&prepared, small_png);
    let owner = engine.create_session()?;
    let error = engine
        .generate_prepared_windowed_cuda(small()?, options.clone(), control())
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("cannot replace an existing decoder owner"),
        "{error:#}"
    );
    assert_eq!(engine.native_sessions.len(), 1);
    assert!(engine.native_sessions.contains_key(&owner));
    assert_eq!(engine.native_cuda_debug_stats().as_ref(), Some(&before));
    engine.close_session(owner)?;

    let draft = GenerateOptions {
        speculative_mode: Some(crate::SpeculativeMode::DraftModel),
        temperature: 0.7,
        greedy: false,
        ..options.clone()
    };
    assert!(!draft.selects_greedily());
    let error = engine
        .generate_prepared_windowed_cuda(small()?, draft, control())
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("does not support speculation"),
        "{error:#}"
    );
    assert!(engine.native_sessions.is_empty());
    assert_eq!(engine.native_cuda_debug_stats().as_ref(), Some(&before));
    assert!(!reached_projection.load(Ordering::SeqCst));

    let frame = small()?;
    let rows = frame.prompt_rows();
    assert_eq!(rows, 49);
    let result = engine.generate_prepared_windowed_cuda(
        frame,
        GenerateOptions {
            max_context: Some(rows + 1),
            ..options
        },
        control(),
    )?;
    assert!(reached_projection.load(Ordering::SeqCst));
    assert_eq!(result.timings.as_ref().unwrap().prompt_tokens, rows);
    assert_eq!(result.token_ids.len(), 1);
    assert_eq!(result.retained_cache_tokens, 0);
    assert!(engine.native_sessions.is_empty());
    assert_eq!(engine.native_cuda_debug_stats().unwrap().logical_len, 0);
    eprintln!(
        "hard CUDA limit 117 refused 118 before projection; healthy {rows}-row retry on same Engine"
    );
    Ok(())
}

#[test]
#[cfg(feature = "native-cuda")]
#[ignore = "requires pinned Omni originals, an isolated Native CUDA device, and ONNX_GENAI_CUDA_KV_MAX_LEN=50"]
fn original_windowed_cuda_loaded_limit_caps_generation() -> anyhow::Result<()> {
    let (policy, decoder, _) = original_windowed_cuda_fixture()?;
    assert!(policy.context_limit.is_some_and(|limit| limit.get() > 51));
    let prepared =
        Engine::prepare_model_source(&decoder, &policy, None, ModelLoadControl::uncancelled())?;
    let mut engine = Engine::from_prepared(Arc::clone(&prepared), policy)?;
    let native = engine
        .native_session
        .as_ref()
        .context("missing governed CUDA decoder")?;
    assert!(native.commits_on_demand());
    assert!(!native.supports_past_snapshots());
    assert_eq!(
        native.inference_session().device_id(),
        nxrt_ir::DeviceId::cuda(0)
    );
    assert!(
        native
            .inference_session()
            .heterogeneous_placement_report()
            .is_none()
    );
    let before = engine
        .native_cuda_debug_stats()
        .context("missing loaded CUDA capacity")?;
    assert_eq!(
        before.hard_max_len, 50,
        "run with ONNX_GENAI_CUDA_KV_MAX_LEN=50"
    );
    assert!(!before.graph.enabled);

    let image =
        include_bytes!("../../../nxrt-preprocess/tests/fixtures/clip_pillow/downsample.png");
    let frame = original_windowed_image_frame(&prepared, image)?;
    assert_eq!(frame.prompt_rows(), 49);
    let result = engine.generate_prepared_windowed_cuda(
        frame,
        GenerateOptions {
            max_context: None,
            max_new_tokens: 2,
            greedy: true,
            stop_on_eos: false,
            ..Default::default()
        },
        None,
    )?;
    let prompt_rows = result
        .timings
        .as_ref()
        .context("missing native generation timings")?
        .prompt_tokens;
    let after = engine
        .native_cuda_debug_stats()
        .context("missing final CUDA state")?;
    eprintln!(
        "Omni loaded generation limit: hard_rows={} prompt_rows={prompt_rows} requested_new=2 tokens={:?} finish={:?} scheduler_cap={:?} prefix_hit={} retained={} logical_rows={} owners={}",
        before.hard_max_len,
        result.token_ids,
        result.finish_reason,
        result.budget_cap,
        result.prefix_cache_hit_len,
        result.retained_cache_tokens,
        after.logical_len,
        engine.native_sessions.len(),
    );
    assert_eq!(prompt_rows, 49);
    assert_eq!(result.token_ids.len(), 1);
    assert!(
        result.budget_cap.is_none(),
        "scheduler byte pressure must not cap the request"
    );
    assert_eq!(result.prefix_cache_hit_len, 0);
    assert_eq!(result.retained_cache_tokens, 0);
    assert!(engine.native_sessions.is_empty());
    assert!(engine.native_active_session.is_none());
    assert!(engine.native_default_session.is_none());
    assert_eq!(after.logical_len, 0);
    assert_eq!(after.graph.captures, 0);
    assert_eq!(after.graph.replays, 0);
    assert_eq!(after.graph.fallbacks, 0);
    assert_eq!(after.kv_transfers.host_download_bytes, 0);
    assert_eq!(result.finish_reason, crate::FinishReason::Length);
    Ok(())
}

#[test]
fn paired_native_context_uses_model_authority_and_real_media_positions_at_length_boundary()
-> anyhow::Result<()> {
    let image = include_bytes!("../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let other_image =
        include_bytes!("../../../nxrt-preprocess/tests/fixtures/clip_pillow/tall_odd.png");
    for model_max in [7_u32, 32] {
        let root = tempfile::tempdir()?;
        let path = root.path().join("decoder");
        let clip = root.path().join("vision");
        std::fs::write(
            &path,
            oracle::Fixture::new(4, vec![4, 4]).bare_container_with_context(model_max),
        )?;
        std::fs::write(
            &clip,
            include_bytes!("../../../nxrt-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf"),
        )?;
        let mut policy = config();
        policy.mmproj = Some(GgufSourceSelection::Discover(clip));
        let prepared =
            Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())?;
        assert_eq!(
            prepared
                .image_input_contract()
                .unwrap()
                .fixed_feature_positions()
                .unwrap(),
            4
        );
        let mut engine = Engine::from_prepared(prepared, policy)?;
        let options = crate::GenerateOptions {
            max_context: Some(8),
            max_new_tokens: 3,
            greedy: true,
            stop_on_eos: false,
            ..Default::default()
        };
        assert_eq!(
            engine.effective_max_context(&options),
            Some(usize::try_from(model_max)?)
        );
        if model_max == 7 {
            let before = engine.workflow.native_component_run_count();
            let error = match engine.image_request("a c ", " b", image, options.clone()) {
                Ok(_) => anyhow::bail!(
                    "physical prompt filling model context must reject before execution"
                ),
                Err(error) => error,
            };
            assert!(format!("{error:#}").contains("leaving no generation room"));
            assert_eq!(engine.workflow.native_component_run_count(), before);
            assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
            let first = engine.image_request("a ", " b", image, options.clone())?;
            let first = engine.generate_with_pipeline_request(first)?;
            assert_eq!(first.token_ids.len(), 1);
            assert_eq!(first.finish_reason, crate::FinishReason::Length);
            assert_eq!(first.timings.as_ref().unwrap().prompt_tokens, 6);
            assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 6);
            let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
            let control = crate::pipeline::GenerationControl::new().with_checkpoint(|boundary| {
                if boundary == crate::pipeline::GenerationBoundary::AfterDecoderForward {
                    anyhow::bail!("cancel bounded replacement image after real forward");
                }
                Ok(())
            });
            let request = engine
                .image_request("a ", " b", other_image, options.clone())?
                .with_generation_control(control);
            let error = engine
                .generate_with_pipeline_request(request)
                .expect_err("cancel must abort the new image turn");
            assert!(format!("{error:#}").contains("cancel bounded replacement image"));
            let actual = engine.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(actual.len(), baseline.len());
            assert_eq!(actual.host_contents(), baseline.host_contents());
            assert_eq!(actual.cpu_kv_snapshot(), baseline.cpu_kv_snapshot());
            assert_eq!(actual.semantic_contents(), baseline.semantic_contents());
            let retry = engine.image_request("a ", " b", image, options.clone())?;
            let retry = engine.generate_with_pipeline_request(retry)?;
            assert_eq!(retry.token_ids, first.token_ids);
            assert_eq!(retry.finish_reason, crate::FinishReason::Length);
            assert_eq!(retry.prefix_cache_hit_len, 0);
        } else {
            // Ten physical positions exceed fallback8, but metadata32 is the
            // authoritative context exactly as it is for ordinary text requests.
            let request = engine.image_request("a a a a a ", " b", image, options)?;
            let result = engine.generate_with_pipeline_request(request)?;
            assert_eq!(result.token_ids.len(), 3);
            assert_eq!(result.timings.as_ref().unwrap().prompt_tokens, 10);
            assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 12);
            assert_eq!(result.prefix_cache_hit_len, 0);
        }
        assert_eq!(
            std::fs::read_dir(root.path())?.count(),
            2,
            "direct graph load must not materialize ONNX/cache artifacts"
        );
    }
    Ok(())
}

#[test]
fn paired_host_admits_full_preprocessing_but_bare_core_still_refuses_its_extension() {
    let root = tempfile::tempdir().unwrap();
    let decoder = root.path().join("decoder");
    let vision = root.path().join("vision");
    std::fs::write(
        &decoder,
        oracle::Fixture::new(4, vec![4, 4]).bare_container(),
    )
    .unwrap();
    std::fs::write(
        &vision,
        include_bytes!("../../../nxrt-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf"),
    )
    .unwrap();
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::Discover(vision));
    let prepared =
        Engine::prepare_model_source(&decoder, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    let imported = prepared.import().unwrap();
    let product = imported.paired_workflow.as_ref().unwrap();
    let public_facts = || {
        let pipeline = imported.metadata.pipeline.as_ref().unwrap();
        (
            pipeline.workflow.clone(),
            pipeline.additional_workflows.clone(),
            imported.metadata.preprocessing.clone(),
            imported.metadata.schema_version.clone(),
        )
    };
    let before = public_facts();
    let bare = super::super::load::admit_inference_metadata(&imported.metadata).unwrap_err();
    assert!(format!("{bare:#}").contains("onnx-genai.image-preprocess@2"));
    let projected = product.admit_hosted_decoder_io().unwrap();
    assert_eq!(&projected, imported.metadata.decoder_io().unwrap());
    assert_eq!(
        public_facts(),
        before,
        "projection must not erase declared workflow, named programs, preprocessing or schema facts"
    );
    fn candidate(
        original: &crate::pipeline::PreparedWorkflow,
        directory: nxrt_model_io::PipelineModelDirectory,
    ) -> crate::pipeline::PreparedWorkflow {
        crate::pipeline::PreparedWorkflow {
            directory,
            graphs: original
                .graphs
                .iter()
                .map(|(key, model)| {
                    (
                        key.clone(),
                        crate::pipeline::NativeComponentGraph {
                            graph: model.graph.clone(),
                            weights: model.weights.clone(),
                        },
                    )
                })
                .collect(),
            tokenizer: original.tokenizer.clone(),
            mapping: original.mapping.clone(),
            source_bytes: original.source_bytes,
        }
    }
    let mut unsupported = product.directory.clone();
    let declaration = unsupported
        .spec
        .workflow
        .components
        .get_mut("image_preprocess")
        .unwrap();
    let nxrt_metadata::ComponentImplementation::Adapter { version, .. } =
        &mut declaration.implementation
    else {
        panic!("actual preprocessing adapter")
    };
    *version = "999".into();
    assert!(
        declaration.contract.is_none(),
        "image adapter ABI/version is declared by its implementation"
    );
    unsupported.metadata.as_mut().unwrap().pipeline = Some(unsupported.spec.clone());
    let Err(error) = candidate(product, unsupported).admit_hosted_decoder_io() else {
        panic!("unregistered auxiliary semantic extension cannot be skipped by core projection");
    };
    assert!(format!("{error:#}").contains("999"), "{error:#}");
    let mut missing = product.directory.clone();
    missing.preprocessing = None;
    missing.metadata.as_mut().unwrap().preprocessing = None;
    assert!(
        candidate(product, missing)
            .admit_hosted_decoder_io()
            .is_err(),
        "required image program must be really admitted"
    );
    assert!(
        product.admit_hosted_decoder_io().is_ok(),
        "bad candidate must not poison original prepared source"
    );
}

#[test]
fn paired_native_auxiliary_graphs_execute_generically_without_extra_logical_decoder_steps() {
    let root = tempfile::tempdir().unwrap();
    let decoder = root.path().join("decoder");
    let vision = root.path().join("vision");
    std::fs::write(
        &decoder,
        oracle::Fixture::new(4, vec![4, 4]).bare_container(),
    )
    .unwrap();
    std::fs::write(
        &vision,
        include_bytes!("../../../nxrt-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf"),
    )
    .unwrap();
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::Discover(vision));
    let mut engine = Engine::from_dir(&decoder, policy).unwrap();
    let before = engine.workflow.native_component_run_count().unwrap();
    let image = include_bytes!("../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let request = engine
        .image_request(
            "a ",
            " b",
            image,
            crate::GenerateOptions {
                max_new_tokens: 2,
                greedy: true,
                stop_on_eos: false,
                ..Default::default()
            },
        )
        .unwrap();
    let result = engine.generate_with_pipeline_request(request).unwrap();
    assert_eq!(result.token_ids.len(), 2);
    let contracts = engine.workflow.contract_executions();
    assert_eq!(
        contracts[nxrt_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT],
        2
    );
    assert_eq!(
        contracts[nxrt_metadata::decoder_workflow::TOKEN_POLICY_CONTRACT],
        2
    );
    assert!(
        engine.workflow.native_component_run_count().unwrap() > before + 2,
        "vision/embedding are real Native component forwards in addition to the core"
    );
}

#[allow(dead_code)] // Shared canonical fixture also includes split/wire controls.
mod qwen4_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/qwen4exp_fixture.rs"
    ));
}

#[test]
fn qwen4_prepared_native_original_mapping_survives_front_doors_until_last_backing_drop() {
    let source = tempfile::tempdir().unwrap();
    let path = source.path().join("synthetic-qwen4-original.gguf");
    std::fs::write(
        &path,
        qwen4_fixture::SyntheticQwen4Fixture::new().single_file(),
    )
    .unwrap();
    let provider: Arc<dyn crate::MemoryAuthorityProvider> = SharedImportAuthority::new();
    let mut policy = config();
    policy.limits.disk_spill_limit = Some(ResourceLimit::Bytes(0));
    let prepared = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider.clone()),
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    let backing = prepared.import().unwrap().sources[0].mapping().clone();
    let id = backing.identity();
    let pointer = backing.bytes().as_ptr();
    let length = backing.bytes().len();
    let admission = Arc::downgrade(backing.admission().unwrap());
    let mut first = Engine::from_prepared_with_memory_authority_provider(
        prepared.clone(),
        policy.clone(),
        provider.clone(),
    )
    .unwrap();
    let mut second = Engine::from_prepared_with_memory_authority_provider(
        prepared.clone(),
        policy,
        provider.clone(),
    )
    .unwrap();
    for engine in [&mut first, &mut second] {
        let store = engine
            .native_decode_session_mut()
            .unwrap()
            .inference_session()
            .initializer_store();
        let mappings = store.retained_external_mappings().collect::<Vec<_>>();
        assert_eq!(mappings.len(), 1);
        assert_eq!(mappings[0].identity(), id);
        assert_eq!(mappings[0].bytes().as_ptr(), pointer);
        assert_eq!(mappings[0].bytes().len(), length);
        let mut original_weights = 0;
        for weight in store.weights.values() {
            if let Some((origin, offset, len)) = store.external_mmap_provenance(weight) {
                original_weights += 1;
                assert_eq!(origin, id);
                assert!(offset.checked_add(len).unwrap() <= length);
            }
        }
        assert!(original_weights > 0);
    }
    let expected = {
        let rows = first
            .native_decode_session_mut()
            .unwrap()
            .decode(&[0, 1, 3], 0)
            .unwrap();
        rows.iter().flatten().copied().collect::<Vec<_>>()
    };
    drop(prepared);
    drop(first);
    // No front-door source capability remains; actual bound initializers keep
    // the original admitted map alive, including after the file is unlinked.
    std::fs::remove_file(&path).unwrap();
    let actual = {
        let rows = second
            .native_decode_session_mut()
            .unwrap()
            .decode(&[0, 1, 3], 0)
            .unwrap();
        rows.iter().flatten().copied().collect::<Vec<_>>()
    };
    near(
        &actual,
        &expected,
        "remaining original-source owner executes hybrid decoder",
    );
    drop(second);
    drop(provider);
    assert!(admission.upgrade().is_some());
    assert_eq!(backing.bytes().as_ptr(), pointer);
    drop(backing);
    assert!(
        admission.upgrade().is_none(),
        "actual last backing releases its admission owner"
    );
}

#[test]
fn split_gguf_metadata_only_zero_exact_and_discovered_engine_worker_use_original_maps() {
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    let bytes = fixture.bare_split_containers();
    let root = tempfile::tempdir().unwrap();
    let paths = (0..3)
        .map(|i| {
            root.path()
                .join(format!("decoder-{:05}-of-00003.gguf", i + 1))
        })
        .collect::<Vec<_>>();
    for (path, bytes) in paths.iter().zip(&bytes) {
        std::fs::write(path, bytes).unwrap()
    }
    let expected = fixture.reference(&[1, 3, 2], 1., 1);
    let policy = config();
    let exact =
        GgufSourceSelection::exact(vec![paths[2].clone(), paths[0].clone(), paths[1].clone()])
            .unwrap();
    let prepared =
        Engine::prepare_gguf_source(&exact, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    assert_eq!(prepared.import().unwrap().sources.len(), 3);
    assert!(
        prepared.import().unwrap().sources[0]
            .gguf_index()
            .unwrap()
            .tensors
            .is_empty()
    );
    assert_eq!(
        prepared.tokenizer().unwrap().encode("a c b").unwrap(),
        [1, 3, 2]
    );
    let identities = prepared
        .import()
        .unwrap()
        .sources
        .iter()
        .map(|s| s.mapping().identity())
        .collect::<Vec<_>>();
    // Canonical entry discovery can start at a weight shard; metadata remains no0.
    let discovered =
        Engine::prepare_model_source(&paths[1], &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    assert_eq!(
        prepared.import().unwrap().identity,
        discovered.import().unwrap().identity
    );
    drop(discovered);
    for path in &paths {
        std::fs::remove_file(path).unwrap()
    }
    let mut primary = Engine::from_prepared(prepared.clone(), policy.clone()).unwrap();
    let mut worker = Engine::from_prepared(prepared.clone(), policy).unwrap();
    drop(prepared);
    for engine in [&mut primary, &mut worker] {
        let actual = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3, 2], 0)
            .unwrap();
        near(
            &actual.iter().flatten().copied().collect::<Vec<_>>(),
            &expected["logits"],
            "split original logits",
        );
        drop(actual);
        cache_oracle(engine, &expected);
        let mapped = engine
            .native_session
            .as_ref()
            .unwrap()
            .inference_session()
            .initializer_store()
            .retained_external_mappings()
            .map(|m| m.identity())
            .collect::<Vec<_>>();
        assert_eq!(mapped.len(), 3);
        for identity in &identities {
            assert!(mapped.contains(identity))
        }
    }
}
#[test]
fn quantized_split_nonzero_discovery_native_workers_bind_original_64byte_payloads_and_retry() {
    let mut fixture = oracle::Fixture::new(32, vec![8, 8]);
    fixture.pack_q4_0_weights();
    let bytes = fixture.bare_quantized_split_with_alignment(64);
    for member in &bytes[1..] {
        assert!(nxrt_loader::gguf_index(member, member.len() as u64).is_err());
        assert!(nxrt_loader::gguf_views(member).is_err());
    }
    let root = tempfile::tempdir().unwrap();
    let paths = (0..3)
        .map(|i| {
            root.path()
                .join(format!("decoder-{:05}-of-00003.gguf", i + 1))
        })
        .collect::<Vec<_>>();
    for (path, bytes) in paths.iter().zip(&bytes) {
        std::fs::write(path, bytes).unwrap()
    }
    let expected = fixture.reference(&[1, 3, 2], 1., 1);
    let mut policy = config();
    policy.limits.disk_spill_limit = Some(ResourceLimit::Bytes(0));
    let exact =
        GgufSourceSelection::exact(vec![paths[2].clone(), paths[0].clone(), paths[1].clone()])
            .unwrap();
    let prepared =
        Engine::prepare_gguf_source(&exact, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    assert_eq!(prepared.import().unwrap().sources.len(), 3);
    assert!(
        prepared.import().unwrap().sources[0]
            .gguf_index()
            .unwrap()
            .tensors
            .is_empty()
    );
    assert_eq!(
        prepared.tokenizer().unwrap().encode("a c b").unwrap(),
        [1, 3, 2]
    );
    let identities = prepared
        .import()
        .unwrap()
        .sources
        .iter()
        .map(|s| s.mapping().identity())
        .collect::<Vec<_>>();
    // Canonical entry discovery can start at a weight shard; metadata remains no0.
    let discovered =
        Engine::prepare_model_source(&paths[1], &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    assert_eq!(
        prepared.import().unwrap().identity,
        discovered.import().unwrap().identity
    );
    drop(discovered);
    for path in &paths {
        std::fs::remove_file(path).unwrap()
    }
    let mut primary = Engine::from_prepared(prepared.clone(), policy.clone()).unwrap();
    let mut worker = Engine::from_prepared(prepared.clone(), policy).unwrap();
    drop(prepared);
    for engine in [&mut primary, &mut worker] {
        let actual = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3, 2], 0)
            .unwrap();
        near(
            &actual.iter().flatten().copied().collect::<Vec<_>>(),
            &expected["logits"],
            "split original logits",
        );
        drop(actual);
        cache_oracle(engine, &expected);
        let mapped = engine
            .native_session
            .as_ref()
            .unwrap()
            .inference_session()
            .initializer_store()
            .retained_external_mappings()
            .map(|m| m.identity())
            .collect::<Vec<_>>();
        assert_eq!(mapped.len(), 3);
        for identity in &identities {
            assert!(mapped.contains(identity))
        }
    }
}
#[test]
fn split_gguf_discovery_missing_mismatch_cancel_and_exact_renamed_healthy_retry() {
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    let bytes = fixture.bare_split_containers();
    let root = tempfile::tempdir().unwrap();
    let paths = (0..3)
        .map(|i| {
            root.path()
                .join(format!("model-{:05}-of-00003.gguf", i + 1))
        })
        .collect::<Vec<_>>();
    std::fs::write(&paths[0], &bytes[0]).unwrap();
    assert!(
        Engine::prepare_model_source(&paths[0], &config(), None, ModelLoadControl::uncancelled())
            .is_err()
    );
    for i in 1..3 {
        std::fs::write(&paths[i], &bytes[i]).unwrap()
    }
    std::fs::write(&paths[1], &bytes[2]).unwrap();
    std::fs::write(&paths[2], &bytes[1]).unwrap();
    let error =
        Engine::prepare_model_source(&paths[0], &config(), None, ModelLoadControl::uncancelled())
            .err()
            .unwrap();
    assert!(format!("{error:#}").contains("canonical filename"));
    std::fs::write(&paths[1], &bytes[1]).unwrap();
    std::fs::write(&paths[2], &bytes[2]).unwrap();
    let control = ModelLoadControl::uncancelled();
    control.cancel();
    assert!(Engine::prepare_model_source(&paths[0], &config(), None, control).is_err());
    let mut renamed = Vec::new();
    for (i, path) in paths.iter().enumerate() {
        let next = root.path().join(format!("member{i}"));
        std::fs::rename(path, &next).unwrap();
        renamed.push(next)
    }
    assert!(
        Engine::prepare_model_source(
            &renamed[0],
            &config(),
            None,
            ModelLoadControl::uncancelled()
        )
        .is_err()
    );
    let selection = GgufSourceSelection::exact(renamed).unwrap();
    let prepared =
        Engine::prepare_gguf_source(&selection, &config(), None, ModelLoadControl::uncancelled())
            .unwrap();
    Engine::from_prepared(prepared, config()).unwrap();
}

// Test-only physical split writer: preserve original wire types, dimensions,
// payload bytes and metadata. No decode, cast or numeric reference.
fn split_existing_fixture(original: &[u8]) -> [Vec<u8>; 3] {
    use nxrt_loader::GgufMetadataValue as V;
    fn value(v: V<'_>) -> Vec<u8> {
        match v {
            V::Uint8(n) => n.to_le_bytes().to_vec(),
            V::Int8(n) => n.to_le_bytes().to_vec(),
            V::Uint16(n) => n.to_le_bytes().to_vec(),
            V::Int16(n) => n.to_le_bytes().to_vec(),
            V::Uint32(n) => n.to_le_bytes().to_vec(),
            V::Int32(n) => n.to_le_bytes().to_vec(),
            V::Uint64(n) => n.to_le_bytes().to_vec(),
            V::Int64(n) => n.to_le_bytes().to_vec(),
            V::Float32(n) => n.to_le_bytes().to_vec(),
            V::Float64(n) => n.to_le_bytes().to_vec(),
            V::Bool(n) => vec![u8::from(n)],
            V::String(s) => split_wire::string(s),
            V::Array(a) => {
                let mut bytes = a.element_type().wire_type().to_le_bytes().to_vec();
                bytes.extend((a.len() as u64).to_le_bytes());
                for item in a.iter() {
                    bytes.extend(value(item.unwrap()))
                }
                bytes
            }
        }
    }
    let views = nxrt_loader::gguf_views(original).unwrap();
    let index = nxrt_loader::gguf_index(original, original.len() as u64).unwrap();
    // Canonical metadata parsing supplies validated exact scalar/array lengths.
    // Only tensor descriptor wire codes must be retained separately: dtype or
    // packed-format inference must not replace the actual original GGML code.
    assert_eq!(
        u64::from_le_bytes(original[16..24].try_into().unwrap()) as usize,
        views.metadata.len()
    );
    let mut cursor = 24
        + views
            .metadata
            .iter()
            .map(|(key, fact)| 8 + key.len() + 4 + value(*fact).len())
            .sum::<usize>();
    fn read<const N: usize>(bytes: &[u8], cursor: &mut usize) -> [u8; N] {
        let end = cursor.checked_add(N).unwrap();
        let data = bytes.get(*cursor..end).unwrap().try_into().unwrap();
        *cursor = end;
        data
    }
    let mut tensors = Vec::with_capacity(index.tensors.len());
    for _ in 0..index.tensors.len() {
        let length = usize::try_from(u64::from_le_bytes(read(original, &mut cursor))).unwrap();
        let end = cursor.checked_add(length).unwrap();
        let name = std::str::from_utf8(&original[cursor..end])
            .unwrap()
            .to_owned();
        cursor = end;
        let rank = u32::from_le_bytes(read(original, &mut cursor));
        let mut shape = (0..rank)
            .map(|_| u64::from_le_bytes(read(original, &mut cursor)))
            .collect::<Vec<_>>();
        shape.reverse(); // Canonical fixture writer accepts row-major dimensions.
        let code = u32::from_le_bytes(read(original, &mut cursor));
        let _original_relative_offset = u64::from_le_bytes(read(original, &mut cursor));
        let descriptor = &index.tensors[&name];
        let storage = &descriptor.storage;
        let bytes = original[storage.offset..storage.offset + storage.bytes].to_vec();
        assert_eq!(
            bytes, views.tensors[&name].data,
            "original payload byte authority"
        );
        tensors.push((name, code, shape, bytes));
    }
    let split = |n: u16| {
        vec![
            ("split.no".into(), 2, n.to_le_bytes().to_vec()),
            ("split.count".into(), 2, 3u16.to_le_bytes().to_vec()),
            (
                "split.tensors.count".into(),
                5,
                (tensors.len() as i32).to_le_bytes().to_vec(),
            ),
        ]
    };
    let mut facts = views
        .metadata
        .into_iter()
        .map(|(key, v)| (key.into(), v.wire_type(), value(v)))
        .collect::<Vec<_>>();
    facts.extend(split(0));
    let middle = tensors.len() / 2;
    let members = [
        split_wire::container(&facts, &[]),
        split_wire::container(&split(1), &tensors[..middle]),
        split_wire::container(&split(2), &tensors[middle..]),
    ];
    let mut seen = std::collections::BTreeSet::new();
    for bytes in &members {
        let split_views = nxrt_loader::gguf_views(bytes).unwrap();
        let split_index = nxrt_loader::gguf_index(bytes, bytes.len() as u64).unwrap();
        for (name, tensor) in split_views.tensors {
            assert!(
                seen.insert(name.clone()),
                "one original tensor belongs to one shard"
            );
            let source = &views.tensors[&name];
            assert_eq!(tensor.dtype, source.dtype, "original dtype {name}");
            assert_eq!(tensor.shape, source.shape, "original physical shape {name}");
            assert_eq!(
                tensor.packed_format, source.packed_format,
                "original packed encoding {name}"
            );
            assert_eq!(tensor.data, source.data, "original raw payload {name}");
            assert_eq!(
                split_index.tensors[&name].decoded_shape, index.tensors[&name].decoded_shape,
                "original logical shape {name}"
            );
        }
    }
    assert_eq!(seen.len(), index.tensors.len());
    members
}
#[test]
fn paired_split_decoder_and_companion_are_separate_original_groups_and_image_path_matches_unsplit()
{
    let root = tempfile::tempdir().unwrap();
    let decoder = oracle::Fixture::new(4, vec![4, 4]).bare_container();
    let vision = include_bytes!("../../../nxrt-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf");
    let decoder_file = root.path().join("decoder");
    let vision_file = root.path().join("vision");
    std::fs::write(&decoder_file, &decoder).unwrap();
    std::fs::write(&vision_file, vision).unwrap();
    let mut plain_config = config();
    plain_config.mmproj = Some(GgufSourceSelection::Discover(vision_file));
    let mut plain = Engine::from_dir(&decoder_file, plain_config).unwrap();
    let mut roles = Vec::new();
    for (label, original) in [
        ("decoder", decoder.as_slice()),
        ("vision", vision.as_slice()),
    ] {
        let bytes = split_existing_fixture(original);
        let paths = (0..3)
            .map(|i| {
                root.path()
                    .join(format!("{label}-{:05}-of-00003.gguf", i + 1))
            })
            .collect::<Vec<_>>();
        for (path, bytes) in paths.iter().zip(bytes) {
            std::fs::write(path, bytes).unwrap()
        }
        roles.push(paths)
    }
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::exact(roles[1].clone()).unwrap());
    let selected = GgufSourceSelection::exact(roles[0].clone()).unwrap();
    let prepared =
        Engine::prepare_gguf_source(&selected, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    assert_eq!(prepared.import().unwrap().sources.len(), 3);
    assert_eq!(prepared.import().unwrap().companion_sources.len(), 3);
    let ids = prepared
        .import()
        .unwrap()
        .sources
        .iter()
        .chain(prepared.import().unwrap().companion_sources.iter())
        .map(|s| s.mapping().identity())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(ids.len(), 6);
    for path in roles.iter().flatten() {
        std::fs::remove_file(path).unwrap()
    }
    let decoder_ids = prepared
        .import()
        .unwrap()
        .sources
        .iter()
        .map(|source| source.mapping().identity())
        .collect::<std::collections::BTreeSet<_>>();
    let companion_ids = prepared
        .import()
        .unwrap()
        .companion_sources
        .iter()
        .map(|source| source.mapping().identity())
        .collect::<std::collections::BTreeSet<_>>();
    let mut split = Engine::from_prepared(prepared, policy).unwrap();
    let core_ids = split
        .native_session
        .as_ref()
        .unwrap()
        .inference_session()
        .initializer_store()
        .retained_external_mappings()
        .map(|mapping| mapping.identity())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(core_ids, decoder_ids);
    split
        .workflow
        .inspect_native_component_sessions(&mut |name, session| {
            let actual = session
                .initializer_store()
                .retained_external_mappings()
                .map(|mapping| mapping.identity())
                .collect::<std::collections::BTreeSet<_>>();
            match name {
                "vision" => assert_eq!(actual, companion_ids),
                "embedding" => assert_eq!(actual, decoder_ids),
                "empty_features" => assert!(actual.is_empty()),
                _ => panic!("unexpected component {name}"),
            }
        });
    let image = include_bytes!("../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let options = crate::GenerateOptions {
        max_new_tokens: 2,
        greedy: true,
        stop_on_eos: false,
        ..Default::default()
    };
    let plain_request = plain
        .image_request("a ", " b", image, options.clone())
        .unwrap();
    let expected = plain.generate_with_pipeline_request(plain_request).unwrap();
    let split_request = split.image_request("a ", " b", image, options).unwrap();
    let actual = split.generate_with_pipeline_request(split_request).unwrap();
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.finish_reason, expected.finish_reason);
    assert_eq!(
        split.native_session.as_ref().unwrap().current_len(),
        plain.native_session.as_ref().unwrap().current_len()
    );
}

mod split_wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/build_gguf_lora.rs"
    ));
}

#[allow(dead_code)]
mod context_mixed_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/qwen4exp_mixed_fixture.rs"
    ));
}

#[test]
fn gguf_load_context_cap_changes_identity_and_real_bounds_with_small_host_retry() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("large-context-original.gguf");
    let original = context_mixed_fixture::MixedQwen4Fixture::with_context(1_048_576).single_file();
    std::fs::write(&path, &original).unwrap();
    let mut policy = config();
    use nxrt_mobius::gguf::qwen4exp_facts::{FactLimits, MixerRoles, Qwen4ExpDefinition};
    let index = nxrt_loader::gguf_index(&original, original.len() as u64).unwrap();
    let facts = Qwen4ExpDefinition::from_index(
        &index,
        FactLimits {
            max_layers: policy.onnx_load_limits.expanded_nodes.get(),
            max_tensors: policy.gguf_import.max_fact_values.get(),
            max_array_values: policy.gguf_import.max_fact_values.get(),
        },
    )
    .unwrap();
    let geometry = facts.geometry();
    let qsa_layers = facts
        .layers()
        .iter()
        .filter(|layer| !layer.mtp && matches!(&layer.mixer, MixerRoles::Qsa { .. }))
        .count();
    assert!(
        qsa_layers > 0,
        "reservation assertions require actual QSA state"
    );

    let prepare = |policy: &EngineConfig| {
        Engine::prepare_model_source(&path, policy, None, ModelLoadControl::uncancelled()).unwrap()
    };
    let uncapped = prepare(&policy);
    let uncapped_id = uncapped.import().unwrap().identity;
    let error = match Engine::from_prepared(uncapped, policy.clone()) {
        Ok(_) => panic!("full source context must exceed explicit Host allowance"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("KV"), "{error:#}");
    policy.context_limit = std::num::NonZeroUsize::new(16);
    let capped = prepare(&policy);
    let imported = capped.import().unwrap();
    assert_eq!(imported.sources[0].mapping().bytes(), original.as_slice());
    assert_eq!(imported.effective_context, 16);
    assert_eq!(imported.source_context, 1_048_576);
    assert_ne!(imported.identity, uncapped_id);
    let capped_id = imported.identity;
    let mut incompatible = policy.clone();
    incompatible.context_limit = std::num::NonZeroUsize::new(17);
    let error = match Engine::from_prepared(capped.clone(), incompatible.clone()) {
        Ok(_) => panic!("changed effective context must require re-preparation"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("effective context"));
    assert_ne!(prepare(&incompatible).import().unwrap().identity, capped_id);
    let mut engine = Engine::from_prepared(capped, policy).unwrap();
    assert_eq!(
        engine.effective_max_context(&GenerateOptions::default()),
        Some(16)
    );
    let native = engine.native_decode_session_mut().unwrap();
    let (kv, _) = native.kv_reservation(16).unwrap();
    assert_eq!(
        kv,
        u64::try_from(
            qsa_layers
                * geometry.kv_heads
                * (geometry.key_width + geometry.value_width)
                * 16
                * std::mem::size_of::<f32>()
        )
        .unwrap(),
        "actual QSA layers/heads/KV widths determine the F32 reservation at context16"
    );
    let logits = native.decode(&[0, 1, 3], 0).unwrap();
    assert!(!logits.is_empty() && logits.iter().flatten().all(|v| v.is_finite()));
    let capped_logits = logits.iter().flatten().copied().collect::<Vec<_>>();
    let state16 = native.recurrent_state_reservation().unwrap().0;
    let prepared17 = prepare(&incompatible);
    let mut other = Engine::from_prepared(prepared17, incompatible).unwrap();
    let native17 = other.native_decode_session_mut().unwrap();
    assert_eq!(
        native17.recurrent_state_reservation().unwrap().0,
        state16
            + u64::try_from(
                qsa_layers
                    * (17_usize.div_ceil(geometry.compression)
                        - 16_usize.div_ceil(geometry.compression))
                    * geometry.index_width
                    * std::mem::size_of::<f32>()
            )
            .unwrap(),
        "pooled ceil(context/declared compression) grows by actual F32 index rows; fixed GDN/tail state stays identical"
    );
    let reference = native17.decode(&[0, 1, 3], 0).unwrap();
    near(
        &capped_logits,
        &reference.iter().flatten().copied().collect::<Vec<_>>(),
        "context cap changes capacity, not effective original coefficients",
    );
    let result = engine
        .generate(crate::GenerateRequest {
            prompt: crate::GeneratePrompt::TokenIds(vec![0, 1, 3]),
            options: GenerateOptions {
                max_new_tokens: 1,
                ..Default::default()
            },
        })
        .unwrap();
    assert!(result.token_ids.len() <= 1);
    let mut above = config();
    above.context_limit = std::num::NonZeroUsize::new(2_097_152);
    let clamped = prepare(&above);
    assert_eq!(clamped.import().unwrap().effective_context, 1_048_576);
    assert_eq!(clamped.import().unwrap().identity, uncapped_id);
}

#[test]
fn explicit_context_ceiling_counts_actual_image_features_before_native_forward_and_retries()
-> anyhow::Result<()> {
    let image = include_bytes!("../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let root = tempfile::tempdir()?;
    let path = root.path().join("decoder");
    let clip = root.path().join("vision");
    std::fs::write(
        &path,
        oracle::Fixture::new(4, vec![4, 4]).bare_container_with_context(32),
    )?;
    std::fs::write(
        &clip,
        include_bytes!("../../../nxrt-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf"),
    )?;
    let mut policy = config();
    policy.context_limit = std::num::NonZeroUsize::new(7);
    policy.mmproj = Some(GgufSourceSelection::Discover(clip));
    let prepared =
        Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())?;
    assert_eq!(
        prepared
            .image_input_contract()
            .unwrap()
            .fixed_feature_positions()
            .unwrap(),
        4
    );
    let mut engine = Engine::from_prepared(prepared, policy)?;
    let options = crate::GenerateOptions {
        max_context: Some(64),
        max_new_tokens: 1,
        greedy: true,
        stop_on_eos: false,
        ..Default::default()
    };
    let before = engine.workflow.native_component_run_count();
    let error = match engine.image_request("a c ", " b", image, options.clone()) {
        Ok(_) => anyhow::bail!(
            "3 actual text +4 actual image positions fill cap7; generation must refuse"
        ),
        Err(error) => error,
    };
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<crate::ContextLimitError>()),
        "{error:#}"
    );
    assert_eq!(engine.workflow.native_component_run_count(), before);
    let retry = engine.image_request("a ", " b", image, options)?;
    engine.generate_with_pipeline_request(retry)?;
    assert!(engine.workflow.native_component_run_count().unwrap() > before.unwrap());
    Ok(())
}

include!("prepared_gguf_lora_tests.rs");

include!("prepared_gguf_packed_lora_tests.rs");

#[test]
fn gguf_companion_config_binds_raw_identity_cold_selection_original_context_and_healthy_native_retry()
 {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("original.gguf");
    let config_path = root.path().join("config.json");
    let fixture = oracle::Fixture::gemma2(64);
    let config_value = fixture.gemma2_derived_config();
    let raw = serde_json::to_vec(&config_value).unwrap();
    std::fs::write(&path, fixture.bare_gemma2(false)).unwrap();
    std::fs::write(&config_path, &raw).unwrap();
    let mut policy = config();
    policy.context_limit = std::num::NonZeroUsize::new(4);
    let prepare = |policy: &EngineConfig| {
        Engine::prepare_model_source(&path, policy, None, ModelLoadControl::uncancelled())
    };
    let error = prepare(&policy)
        .err()
        .expect("missing original scalar must not be guessed from geometry");
    assert!(format!("{error:#}").contains("missing authoritative attention scale"));
    policy.gguf_import.hf_config = Some(config_path.clone());
    let original = prepare(&policy).unwrap();
    let imported = original.import().unwrap();
    assert_eq!(imported.source_context, 64);
    assert_eq!(imported.effective_context, 4);
    assert_eq!(imported.sources.len(), 1);
    assert!(imported.companion_sources.is_empty());
    assert_eq!(
        imported.config_sources[HF_CONFIG].source.bytes(),
        raw.as_slice()
    );
    let error = original
        .open_fixed_capacity_host_decoder(
            std::num::NonZeroUsize::new(1).unwrap(),
            std::num::NonZeroUsize::new(2).unwrap(),
        )
        .err()
        .expect("fixed-capacity Host growth must reject admitted custom configuration");
    assert!(error.to_string().contains("custom model configuration"));
    let original_identity = imported.identity;
    let original_cache_key = crate::keyed_weights::GraphWeightFiles::from_prepared(imported)
        .unwrap()
        .prepared_identity()
        .unwrap();
    assert_eq!(
        original_cache_key.0, original_identity,
        "existing prepared graph/state cache consumes this product identity"
    );
    let assert_native = |prepared, policy: EngineConfig| {
        let mut engine = Engine::from_prepared(prepared, policy).unwrap();
        let actual = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3, 2], 0)
            .unwrap();
        near(
            &actual.iter().flatten().copied().collect::<Vec<_>>(),
            &fixture.reference(&[1, 3, 2], 1., 1)["logits"],
            "original GGUF with explicitly selected companion",
        );
    };
    assert_native(original.clone(), policy.clone());
    let mut absent = policy.clone();
    absent.gguf_import.hf_config = None;
    assert!(
        Engine::from_prepared(original.clone(), absent.clone())
            .err()
            .unwrap()
            .to_string()
            .contains("configuration role set changed")
    );
    let other_path = root.path().join("other.json");
    std::fs::write(&other_path, &raw).unwrap();
    let mut other = policy.clone();
    other.gguf_import.hf_config = Some(other_path);
    assert!(
        Engine::from_prepared(original.clone(), other)
            .err()
            .unwrap()
            .to_string()
            .contains("configuration selection for role \"hf_config\" changed")
    );
    let replacement = root.path().join("replacement.json");
    let mut spaced = raw.clone();
    spaced.extend_from_slice(b"\n ");
    std::fs::write(&replacement, &spaced).unwrap();
    std::fs::rename(&replacement, &config_path).unwrap();
    original.checkpoint(ModelLoadPhase::ResolveModel).unwrap();
    let reformatted = prepare(&policy).unwrap();
    let changed_cache_key =
        crate::keyed_weights::GraphWeightFiles::from_prepared(reformatted.import().unwrap())
            .unwrap()
            .prepared_identity()
            .unwrap();
    assert_ne!(changed_cache_key.0, original_cache_key.0);
    assert_eq!(
        (changed_cache_key.1, changed_cache_key.2),
        (original_cache_key.1, original_cache_key.2),
        "original weight bytes/length stay the same; only config product identity changes"
    );
    assert_ne!(
        reformatted.import().unwrap().identity,
        original_identity,
        "exact raw config bytes, not only parsed semantic fields, bind prepared/cache identity"
    );
    assert_native(original, policy.clone());
    assert_native(reformatted.clone(), policy.clone());
    let malformed = vec![b' '; spaced.len()];
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .open(&config_path)
        .unwrap();
    std::io::Write::write_all(&mut file, &malformed).unwrap();
    drop(file);
    assert!(
        reformatted
            .checkpoint(ModelLoadPhase::ResolveModel)
            .is_err(),
        "in-place original config mutation must invalidate the pinned source"
    );
    assert!(
        prepare(&policy).is_err(),
        "malformed JSON cannot publish a prepared capability"
    );
    std::fs::write(&replacement, &raw).unwrap();
    std::fs::rename(&replacement, &config_path).unwrap();
    let healthy = prepare(&policy).unwrap();
    assert_eq!(healthy.import().unwrap().identity, original_identity);
    assert_native(healthy, policy.clone());
    // Release the last prepared mapping before truncating its original file.
    // Windows rejects truncation while a user-mapped section remains open.
    drop(reformatted);
    // Same original explicit-scale GGUF, same graph semantics: presence still
    // binds the supplied original config as a distinct semantic source role.
    std::fs::write(&path, fixture.bare_gemma2(true)).unwrap();
    let without = prepare(&absent).unwrap();
    let with = prepare(&policy).unwrap();
    assert_ne!(
        without.import().unwrap().identity,
        with.import().unwrap().identity
    );
    assert_native(without, absent);
    assert_native(with, policy);
}

mod hybrid_engine_source {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/qwen35_fixture.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/qwen3next_source.rs"
    ));
}

fn check_prepared_hybrid_native_engine(fixture: hybrid_engine_source::Fixture) {
    let kernel = fixture.kernel;
    let original = fixture.bytes();
    let wrapped = fixture.bytes_with_tokenizer();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("original.gguf");
    std::fs::write(&path, &wrapped).unwrap();
    let mut policy = config();
    policy.context_limit = std::num::NonZeroUsize::new(6);
    let prepared =
        Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    nxrt_metadata::validate(prepared.inference_metadata().unwrap()).unwrap();
    let imported = prepared.import().unwrap();
    assert_eq!(imported.source_context, 19);
    assert_eq!(imported.effective_context, 6);
    assert_eq!(imported.sources[0].mapping().bytes(), wrapped.as_slice());
    let mut mismatch = policy.clone();
    mismatch.context_limit = std::num::NonZeroUsize::new(7);
    let error = match Engine::from_prepared(prepared.clone(), mismatch) {
        Ok(_) => panic!("changed effective context must refuse stale capability"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("effective context"));
    let ids = [1u32, 3, 2, 5, 4, 2];
    let scalar_ids = ids.map(i64::from);
    let positions = [0i64, 1, 2, 3, 4, 5];
    for chunks in [vec![6usize], vec![2, 1, 2, 1]] {
        let mut engine = Engine::from_prepared(prepared.clone(), policy.clone()).unwrap();
        let mut end = 0;
        for count in chunks {
            let start = end;
            end += count;
            let native = engine.native_decode_session_mut().unwrap();
            assert!(native.has_recurrent_state_public());
            assert_eq!(native.current_len(), start);
            let actual = native.decode(&ids[start..end], start).unwrap();
            assert_eq!(native.current_len(), end);
            let expected = fixture.expected(&scalar_ids[..end], &positions[..end], false);
            near(
                &actual.iter().flatten().copied().collect::<Vec<_>>(),
                &expected["logits"][start * 7..],
                "real Native Engine whole/cached original hybrid logits",
            );
            let memory = engine.governor.memory().clone();
            let snapshot = engine
                .native_decode_session_mut()
                .unwrap()
                .snapshot_past()
                .unwrap();
            let layout = snapshot
                .portable_layout(crate::NativeStateFileLimits::default(), &memory)
                .unwrap();
            let description = serde_json::to_value(&layout).unwrap();
            let conv = description["past"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|entry| entry["name"].as_str().unwrap().ends_with("gdn_conv"))
                .collect::<Vec<_>>();
            assert_eq!(
                conv.len(),
                3,
                "every original GDN layer has explicit conv carry even for zero history"
            );
            for entry in conv {
                assert_eq!(entry["shape"], serde_json::json!([1, 40, kernel - 1]));
                assert_eq!(entry["dtype"], serde_json::json!(1));
            }
        }
        let native = engine.native_decode_session_mut().unwrap();
        native.reset().unwrap();
        assert_eq!(native.current_len(), 0);
        let actual = native.decode(&ids, 0).unwrap();
        assert_eq!(native.current_len(), 6);
        near(
            &actual.iter().flatten().copied().collect::<Vec<_>>(),
            &fixture.expected(&scalar_ids, &positions, false)["logits"],
            "Native Engine reset reinitializes empty/fixed mixed carries",
        );
    }
    assert_eq!(std::fs::read(&path).unwrap(), wrapped);
    assert_eq!(fixture.bytes(), original);
}

#[test]
fn qwen35_prepared_native_engine_zero_conv_and_mixed_state_commit_reset_retry() {
    use sha2::{Digest, Sha256};
    for (moe, merged, fused_experts, kernel, producer_sha) in [
        (
            false,
            true,
            false,
            3,
            "a81de5fbd706411996bbf75efd84e1bba7547e64757d9c09a6822a2a2e9e7a27",
        ),
        (
            false,
            false,
            false,
            3,
            "1617edc91c7f1d962bb448cd209f24f9bf4f35b4449f80143e581805d73957f4",
        ),
        (
            true,
            true,
            true,
            3,
            "7ffd68d54d8af4c98b910b3d2bd0fa101f5a42f955d8477445f7c6c57dc94753",
        ),
        (
            true,
            false,
            false,
            3,
            "b0e8826f721f5670b6aa91c902ebe045c2f347bf7ada060d571e094715bd2214",
        ),
        (
            false,
            true,
            false,
            1,
            "c5363e24263a02cec304ec86c16a41278b4f949a2398fac0f4942ebb8bf4f46d",
        ),
    ] {
        let fixture =
            hybrid_engine_source::Fixture::with_kernel(moe, merged, fused_experts, kernel);
        let original = fixture.bytes();
        let actual_sha = Sha256::digest(&original)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(
            actual_sha, producer_sha,
            "default producer bytes must preserve actual R96 original-source evidence"
        );
        check_prepared_hybrid_native_engine(fixture);
    }
}

#[test]
fn qwen3next_prepared_native_engine_grouped_source_zero_conv_commit_reset_retry() {
    for (legacy, fused_experts, kernel) in [(true, false, 3), (false, true, 3), (true, true, 1)] {
        let fixture = hybrid_engine_source::Fixture::qwen3next(legacy, fused_experts, kernel);
        check_prepared_hybrid_native_engine(fixture);
    }
}

include!("prepared_dense_frontends_tests.rs");
include!("prepared_position_history_tests.rs");

#[test]
fn paired_omni_vision_and_audio_mmproj_orchestrates_all_four_modality_combinations()
-> anyhow::Result<()> {
    fn gguf_str(s: &str) -> Vec<u8> {
        let mut out = (s.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(s.as_bytes());
        out
    }
    fn gguf_f32_arr(vals: &[f32]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(12 + vals.len() * 4);
        raw.extend(6u32.to_le_bytes());
        raw.extend((vals.len() as u64).to_le_bytes());
        for v in vals {
            raw.extend(v.to_le_bytes());
        }
        raw
    }
    fn make_f32(count: usize, seed: u32, scale: f32) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(count * 4);
        let mut state = seed.wrapping_mul(0x9E37_79B9).wrapping_add(13);
        for _ in 0..count {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((state >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * scale;
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    }
    fn make_ones(count: usize) -> Vec<u8> {
        (0..count).flat_map(|_| 1.0f32.to_le_bytes()).collect()
    }
    fn make_zeros(count: usize) -> Vec<u8> {
        vec![0u8; count * 4]
    }
    fn pack_gguf(
        facts: &[(String, u32, Vec<u8>)],
        tensors: &[(String, Vec<u64>, Vec<u8>)],
    ) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend((facts.len() as u64).to_le_bytes());
        for (k, ty, v) in facts {
            out.extend(gguf_str(k));
            out.extend(ty.to_le_bytes());
            out.extend(v);
        }
        let mut payload = Vec::new();
        for (name, dims, data) in tensors {
            payload.resize(payload.len().next_multiple_of(32), 0);
            out.extend(gguf_str(name));
            out.extend((dims.len() as u32).to_le_bytes());
            for d in dims.iter().rev() {
                out.extend(d.to_le_bytes());
            }
            out.extend(0u32.to_le_bytes()); // F32
            out.extend((payload.len() as u64).to_le_bytes());
            payload.extend_from_slice(data);
        }
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend(payload);
        out
    }

    let build_mmproj = |with_vision: bool, with_audio: bool| -> Vec<u8> {
        let (h, ff, proj, n_mel) = (4usize, 8usize, 4usize, 16usize);
        let mut facts: Vec<(String, u32, Vec<u8>)> = vec![
            ("general.architecture".into(), 8, gguf_str("clip")),
            ("general.name".into(), 8, gguf_str("tiny-omni-mmproj")),
            (
                "clip.has_vision_encoder".into(),
                7,
                vec![u8::from(with_vision)],
            ),
            (
                "clip.has_audio_encoder".into(),
                7,
                vec![u8::from(with_audio)],
            ),
        ];
        let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        if with_vision {
            facts.extend([
                ("clip.vision.projector_type".into(), 8, gguf_str("gemma3")),
                (
                    "clip.vision.image_size".into(),
                    4,
                    4u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.patch_size".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.embedding_length".into(),
                    4,
                    (h as u32).to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.feed_forward_length".into(),
                    4,
                    (ff as u32).to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.projection_dim".into(),
                    4,
                    (proj as u32).to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.attention.head_count".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.block_count".into(),
                    4,
                    1u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.spatial_merge_size".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.attention.layer_norm_epsilon".into(),
                    6,
                    1e-6f32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.image_mean".into(),
                    9,
                    gguf_f32_arr(&[0.5, 0.5, 0.5]),
                ),
                (
                    "clip.vision.image_std".into(),
                    9,
                    gguf_f32_arr(&[0.5, 0.5, 0.5]),
                ),
            ]);
            tensors.extend([
                (
                    "v.patch_embd.weight".into(),
                    vec![h as u64, 3, 2, 2],
                    make_f32(h * 12, 1, 0.1),
                ),
                (
                    "v.position_embd.weight".into(),
                    vec![4, h as u64],
                    make_f32(4 * h, 2, 0.02),
                ),
                ("v.blk.0.ln1.weight".into(), vec![h as u64], make_ones(h)),
                ("v.blk.0.ln1.bias".into(), vec![h as u64], make_zeros(h)),
                (
                    "v.blk.0.attn_q.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 3, 0.1),
                ),
                (
                    "v.blk.0.attn_k.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 4, 0.1),
                ),
                (
                    "v.blk.0.attn_v.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 5, 0.1),
                ),
                (
                    "v.blk.0.attn_out.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 6, 0.1),
                ),
                ("v.blk.0.ln2.weight".into(), vec![h as u64], make_ones(h)),
                ("v.blk.0.ln2.bias".into(), vec![h as u64], make_zeros(h)),
                (
                    "v.blk.0.ffn_up.weight".into(),
                    vec![ff as u64, h as u64],
                    make_f32(ff * h, 7, 0.1),
                ),
                (
                    "v.blk.0.ffn_down.weight".into(),
                    vec![h as u64, ff as u64],
                    make_f32(h * ff, 8, 0.1),
                ),
                (
                    "mm.soft_emb_norm.weight".into(),
                    vec![h as u64],
                    make_ones(h),
                ),
                (
                    "mm.input_projection.weight".into(),
                    vec![proj as u64, h as u64],
                    make_f32(proj * h, 9, 0.1),
                ),
            ]);
        }
        if with_audio {
            facts.extend([
                // This fixture uses the Whisper conv1d.0/1 stem without Qwen2A pooling.
                ("clip.audio.projector_type".into(), 8, gguf_str("whisper")),
                (
                    "clip.audio.num_mel_bins".into(),
                    4,
                    (n_mel as u32).to_le_bytes().to_vec(),
                ),
                (
                    "clip.audio.sample_rate".into(),
                    4,
                    16000u32.to_le_bytes().to_vec(),
                ),
                ("clip.audio.n_fft".into(), 4, 400u32.to_le_bytes().to_vec()),
                (
                    "clip.audio.hop_length".into(),
                    4,
                    160u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.audio.embedding_length".into(),
                    4,
                    (h as u32).to_le_bytes().to_vec(),
                ),
                (
                    "clip.audio.attention.head_count".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.audio.block_count".into(),
                    4,
                    1u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.audio.projection_dim".into(),
                    4,
                    (proj as u32).to_le_bytes().to_vec(),
                ),
            ]);
            tensors.extend([
                (
                    "a.conv1d.0.weight".into(),
                    vec![h as u64, n_mel as u64, 3],
                    make_f32(h * n_mel * 3, 11, 0.1),
                ),
                ("a.conv1d.0.bias".into(), vec![h as u64], make_zeros(h)),
                (
                    "a.conv1d.1.weight".into(),
                    vec![h as u64, h as u64, 3],
                    make_f32(h * h * 3, 12, 0.1),
                ),
                ("a.conv1d.1.bias".into(), vec![h as u64], make_zeros(h)),
                (
                    "a.position_embd.weight".into(),
                    vec![128, h as u64],
                    make_f32(128 * h, 13, 0.02),
                ),
                ("a.blk.0.ln1.weight".into(), vec![h as u64], make_ones(h)),
                ("a.blk.0.ln1.bias".into(), vec![h as u64], make_zeros(h)),
                (
                    "a.blk.0.attn_q.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 14, 0.1),
                ),
                (
                    "a.blk.0.attn_k.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 15, 0.1),
                ),
                (
                    "a.blk.0.attn_v.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 16, 0.1),
                ),
                (
                    "a.blk.0.attn_out.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 17, 0.1),
                ),
                ("a.blk.0.ln2.weight".into(), vec![h as u64], make_ones(h)),
                ("a.blk.0.ln2.bias".into(), vec![h as u64], make_zeros(h)),
                (
                    "a.blk.0.ffn_up.weight".into(),
                    vec![ff as u64, h as u64],
                    make_f32(ff * h, 18, 0.1),
                ),
                (
                    "a.blk.0.ffn_down.weight".into(),
                    vec![h as u64, ff as u64],
                    make_f32(h * ff, 19, 0.1),
                ),
                (
                    "mm.a.fc.weight".into(),
                    vec![proj as u64, h as u64],
                    make_f32(proj * h, 20, 0.1),
                ),
                ("mm.a.fc.bias".into(), vec![proj as u64], make_zeros(proj)),
            ]);
        }
        pack_gguf(&facts, &tensors)
    };

    let image = include_bytes!("../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let samples: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.05).sin() * 0.25).collect();
    let wav = nxrt_preprocess::audio::encode_wav_f32(&samples, 16_000, 1)?;
    let gen_opts = crate::GenerateOptions {
        max_new_tokens: 2,
        greedy: true,
        stop_on_eos: false,
        ..Default::default()
    };

    // 1. Combined Vision+Audio (`MmprojFrontend::VisionAndAudio`) orchestrating ALL 4 combinations!
    let root = tempfile::tempdir()?;
    let dec_path = root.path().join("decoder.gguf");
    let omni_path = root.path().join("omni_mmproj.gguf");
    std::fs::write(
        &dec_path,
        oracle::Fixture::new(4, vec![4, 4]).bare_container_with_context(64),
    )?;
    std::fs::write(&omni_path, build_mmproj(true, true))?;
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::Discover(omni_path));
    let prepared =
        Engine::prepare_model_source(&dec_path, &policy, None, ModelLoadControl::uncancelled())?;
    let mut engine = Engine::from_prepared(prepared, policy)?;

    // (a) Text-only turn: skips both vision and audio branches cleanly
    let text_req = crate::PipelineGenerateRequest::new(crate::GenerateRequest {
        prompt: crate::GeneratePrompt::Text("a b".into()),
        options: gen_opts.clone(),
    });
    let r_text = engine.generate_with_pipeline_request(text_req)?;
    assert_eq!(r_text.token_ids.len(), 2);

    // (b) Image-only turn: runs vision, skips audio
    let img_req = engine.image_request("a ", " b", image, gen_opts.clone())?;
    let r_img = engine.generate_with_pipeline_request(img_req)?;
    assert_eq!(r_img.token_ids.len(), 2);

    // (c) Audio-only turn: runs audio, skips vision
    let aud_req = engine.audio_request("a ", " b", &wav, gen_opts.clone())?;
    let r_aud = engine.generate_with_pipeline_request(aud_req)?;
    assert_eq!(r_aud.token_ids.len(), 2);

    // (d) Combined Vision + Audio turn: runs BOTH vision and audio once in setup and splices both!
    let both_req = engine.multimodal_request("a ", " ", " b", image, &wav, gen_opts.clone())?;
    let r_both = engine.generate_with_pipeline_request(both_req)?;
    assert_eq!(r_both.token_ids.len(), 2);

    // 2. Standalone Audio-only (`MmprojFrontend::Audio`) companion without vision!
    let aud_only_path = root.path().join("audio_mmproj.gguf");
    std::fs::write(&aud_only_path, build_mmproj(false, true))?;
    let mut aud_policy = config();
    aud_policy.mmproj = Some(GgufSourceSelection::Discover(aud_only_path));
    let aud_prepared = Engine::prepare_model_source(
        &dec_path,
        &aud_policy,
        None,
        ModelLoadControl::uncancelled(),
    )?;
    let mut aud_engine = Engine::from_prepared(aud_prepared, aud_policy)?;
    let r_aud_only = aud_engine
        .generate_with_pipeline_request(aud_engine.audio_request("a ", " b", &wav, gen_opts)?)?;
    assert_eq!(r_aud_only.token_ids.len(), 2);
    Ok(())
}
