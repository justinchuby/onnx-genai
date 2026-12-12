use super::*;
use crate::config::MtpHiddenLayout;
use crate::engine::*;
use crate::pipeline::StreamingGenerationControl;
use crate::{GenerateOptions, GeneratePrompt, GenerateRequest, ToolCallPolicy};
use std::path::Path;
use std::sync::{Arc, Mutex};

fn copy_tree(from: &Path, to: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &to.join(entry.file_name()))?;
        } else {
            std::fs::copy(entry.path(), to.join(entry.file_name()))?;
        }
    }
    Ok(())
}

fn declared_fixture() -> anyhow::Result<tempfile::TempDir> {
    let root = tempfile::tempdir()?;
    copy_tree(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full"),
        root.path(),
    )?;
    let metadata_path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&metadata_path)?)?;
    metadata["speculative"]["distribution_preserving"] = serde_yaml::Value::Bool(true);
    std::fs::write(metadata_path, serde_yaml::to_string(&metadata)?)?;
    Ok(root)
}

pub(super) fn fixture() -> anyhow::Result<tempfile::TempDir> {
    let root = declared_fixture()?;
    let path = root.path().join("mtp/model.onnx.textproto");
    let source = std::fs::read_to_string(&path)?;
    anyhow::ensure!(
        source.matches("output: \"mtp_hidden\"").count() == 1,
        "synthetic fixture must have one declared hidden producer"
    );
    let source = source.replacen(
        "output: \"mtp_hidden\"",
        "output: \"mtp_hidden_before_seeded_probe\"",
        1,
    );
    let extra = r#"
  node {
    name: "independent_mtp_seeded_probe"
    op_type: "RandomUniformLike"
    input: "mtp_hidden_before_seeded_probe"
    output: "mtp_seeded_noise"
    attribute { name: "seed" type: FLOAT f: 7 }
    attribute { name: "low" type: FLOAT f: 0 }
    attribute { name: "high" type: FLOAT f: 0.01 }
  }
  node {
    name: "independent_mtp_state_observer"
    op_type: "Add"
    input: "mtp_hidden_before_seeded_probe"
    input: "mtp_seeded_noise"
    output: "mtp_hidden"
  }
"#;
    anyhow::ensure!(
        source.contains("  name: \"main_graph\""),
        "synthetic MTP graph marker must exist"
    );
    std::fs::write(
        path,
        source.replacen(
            "  name: \"main_graph\"",
            &format!("{extra}\n  name: \"main_graph\""),
            1,
        ),
    )?;
    Ok(root)
}

fn session_fixture() -> anyhow::Result<tempfile::TempDir> {
    let root = fixture()?;
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&path)?)?;
    metadata["speculative"]["proposal_execution"]["kernel_state_lifetime"] =
        serde_yaml::Value::String("session_retained".into());
    std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
    Ok(root)
}

pub(super) fn engine(root: &Path) -> anyhow::Result<Engine> {
    let engine = Engine::from_dir(
        root,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_state_files: crate::NativeStateFilePolicy::Required,
            ..Default::default()
        },
    )?;
    anyhow::ensure!(
        engine.native_proposer.is_some()
            && matches!(engine.speculative_mode, SpeculativeMode::Mtp(_)),
        "fixture must admit the actual Native MTP head"
    );
    anyhow::ensure!(
        mtp_head(
            engine
                .native_proposer
                .as_ref()
                .and_then(NativeProposerModel::as_mtp)
                .context("fixture requires its actual Native MTP variant")?
        )?
        .has_semantic_execution_state()?,
        "fixture must have a real independently mutable semantic kernel"
    );
    Ok(engine)
}
fn request(tokens: impl AsRef<[crate::TokenId]>, count: usize) -> GenerateRequest {
    GenerateRequest {
        prompt: GeneratePrompt::TokenIds(tokens.as_ref().to_vec()),
        options: GenerateOptions {
            session_prompt_mode: crate::SessionPromptMode::Full,
            max_new_tokens: count,
            stop_on_eos: false,
            temperature: 0.0,
            ..Default::default()
        },
    }
}

// This is a physical next-draw oracle: execute a fresh proposal-local decoder
// against the head's actual current kernels, then restore the actual saved
// kernel capsule. Equal target tokens alone would not reveal a lost head RNG.
fn peek_head(engine: &Engine) -> anyhow::Result<Vec<u32>> {
    let owner = engine
        .native_proposer
        .as_ref()
        .context("test requires its admitted MTP")?;
    let model = owner
        .as_mtp()
        .context("test requires its actual Native MTP variant")?;
    let saved = NativeProposerState::capture(Some(owner))?;
    let result = (|| -> anyhow::Result<_> {
        let mut decoder = model.session.decode(onnx_genai_ort::MtpDecodeOptions {
            kv_mode: model.kv_mode,
            batch_size: 1,
            hc_mult: model.runtime_config.hc_mult,
            hidden_state_rank4: model.runtime_config.target_hidden_layout == MtpHiddenLayout::Bshc,
            embedding_input: model.runtime_config.mtp_embedding_input.clone(),
            hidden_input: model.runtime_config.mtp_hidden_input.clone(),
            hidden_output: model.runtime_config.mtp_hidden_output.clone(),
            state_output: model.runtime_config.mtp_state_output.clone(),
        })?;
        let embeddings = vec![1.0; model.config.hidden_size];
        let hidden = vec![1.0; model.hidden_width()?];
        Ok(decoder
            .step(&embeddings, &hidden, 0)?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    })();
    saved.restore(Some(owner))?;
    result
}

#[test]
fn native_mtp_fork_copies_real_head_rng_for_active_dormant_and_empty_owners() -> anyhow::Result<()>
{
    let root = session_fixture()?;
    for dormant in [false, true] {
        let mut engine = engine(root.path())?;
        let mut fresh = self::engine(root.path())?;
        let initial = peek_head(&fresh)?;
        assert_eq!(
            peek_head(&fresh)?,
            initial,
            "the physical oracle must restore its own probe"
        );
        let source = engine.create_session()?;
        engine.generate_in_session(source, request([0, 1], 3))?;
        assert!(engine.last_speculative_stats.verification_steps > 0);
        assert_ne!(
            peek_head(&engine)?,
            initial,
            "real proposal execution must advance the independent seeded kernel"
        );
        let history = engine.native_sessions[&source].tokens.clone();
        if dormant {
            let other = engine.create_session()?;
            engine.generate_in_session(other, request([1, 0], 2))?;
        }
        let live_before = peek_head(&engine)?;
        let plan = engine.prepare_session_fork(source, SessionPosition::new(history.len()))?;
        assert!(
            plan.participants()
                .iter()
                .any(|p| p.name == "native.mtp_head")
        );
        let child = engine.fork_session(plan)?;
        assert_eq!(
            peek_head(&engine)?,
            live_before,
            "preparation/publication must execute no head tokens"
        );
        let expected = engine.generate_in_session(source, request(&history, 3))?;
        let expected_head = peek_head(&engine)?;
        let expected_past = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let actual = engine.generate_in_session(child, request(&history, 3))?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(
            peek_head(&engine)?,
            expected_head,
            "actual next head draw, not only target greedy tokens, must match"
        );
        let actual_past = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(actual_past.host_contents(), expected_past.host_contents());
        assert_eq!(
            actual_past.cpu_kv_snapshot(),
            expected_past.cpu_kv_snapshot()
        );
        let empty = engine.create_session()?;
        let empty_plan = engine.prepare_session_fork(empty, SessionPosition::new(0))?;
        let empty_child = engine.fork_session(empty_plan)?;
        let reference = fresh.create_session()?;
        let expected = fresh.generate_in_session(reference, request([0, 1], 3))?;
        let actual = engine.generate_in_session(empty_child, request([0, 1], 3))?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(
            peek_head(&engine)?,
            peek_head(&fresh)?,
            "never-materialized children use the declared initial head, not another owner's live RNG"
        );
    }
    Ok(())
}

#[test]
fn native_mtp_local_capture_restores_head_and_retains_the_displaced_owner() -> anyhow::Result<()> {
    let root = session_fixture()?;
    let mut engine = engine(root.path())?;
    let mut reference = self::engine(root.path())?;
    let source = engine.create_session()?;
    let reference_source = reference.create_session()?;
    engine.generate_in_session(source, request([0, 1], 3))?;
    reference.generate_in_session(reference_source, request([0, 1], 3))?;
    let history = engine.native_sessions[&source].tokens.clone();
    let capture = engine.capture_native_session(source)?;
    let target = engine.create_session()?;
    engine.generate_in_session(target, request([1, 0], 2))?;
    let displaced_history = engine.native_sessions[&target].tokens.clone();
    let displaced_head = peek_head(&engine)?;
    engine.restore_native_session(source, capture)?;
    let expected = reference.generate_in_session(reference_source, request(&history, 2))?;
    let actual = engine.generate_in_session(source, request(&history, 2))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(peek_head(&engine)?, peek_head(&reference)?);
    let plan =
        engine.prepare_session_fork(target, SessionPosition::new(displaced_history.len()))?;
    let displaced = engine.fork_session(plan)?;
    let mut plain = request(&displaced_history, 1);
    plain.options.speculative_mode = Some(SpeculativeMode::None);
    engine.generate_in_session(displaced, plain)?;
    assert_eq!(
        peek_head(&engine)?,
        displaced_head,
        "install undo must retain the displaced proposer's actual state too"
    );
    Ok(())
}

#[test]
fn native_mtp_state_file_roundtrip_preserves_complete_head_target_and_warm_none()
-> anyhow::Result<()> {
    for retained in [false, true] {
        let root = if retained {
            session_fixture()?
        } else {
            fixture()?
        };
        let mut source = engine(root.path())?;
        let source_id = source.create_session()?;
        source.generate_in_session(source_id, request([0, 1], 7))?;
        let before = peek_head(&source)?;
        let mut none = request(&source.native_sessions[&source_id].tokens, 2);
        none.options.speculative_mode = Some(SpeculativeMode::None);
        let ordinary = source.generate_in_session(source_id, none)?;
        assert!(ordinary.prefix_cache_hit_len > 0);
        assert_eq!(peek_head(&source)?, before);
        let history = source.native_sessions[&source_id].tokens.clone();
        let mut file = Vec::new();
        let report = source.write_native_session_state(source_id, &mut file, Default::default())?;
        assert_eq!(report.bytes, file.len() as u64);
        assert_eq!(&file[..8], b"NXRTNC01");
        assert_eq!(
            peek_head(&source)?,
            before,
            "export must not advance its loaded head"
        );
        let expected = source.generate_in_session(source_id, request(&history, 4))?;
        let expected_head = peek_head(&source)?;
        let expected_state = source
            .native_session
            .as_mut()
            .context("source target")?
            .snapshot_past()?;
        drop(source);
        let mut restored = engine(root.path())?;
        let target = restored.create_session()?;
        restored.restore_native_session_state(target, &mut file.as_slice(), Default::default())?;
        drop(file);
        assert_eq!(
            peek_head(&restored)?,
            before,
            "import must restore the independent complete kernel boundary"
        );
        let actual = restored.generate_in_session(target, request(&history, 4))?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.text, expected.text);
        assert_eq!(peek_head(&restored)?, expected_head);
        let actual_state = restored
            .native_session
            .as_mut()
            .context("imported target")?
            .snapshot_past()?;
        assert_eq!(actual_state.host_contents(), expected_state.host_contents());
        assert_eq!(
            actual_state.cpu_kv_snapshot(),
            expected_state.cpu_kv_snapshot()
        );
    }
    Ok(())
}

#[test]
fn native_mtp_reference_model_does_not_create_native_owner_on_state_requests() -> anyhow::Result<()>
{
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    // This tests ReferenceBackend ownership refusal, not Native RNG support.
    // Keep the same authored lifetime while loading the real original head.
    let root = declared_fixture()?;
    let metadata_path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&metadata_path)?)?;
    metadata["speculative"]["proposal_execution"]["kernel_state_lifetime"] =
        serde_yaml::Value::String("session_retained".into());
    std::fs::write(metadata_path, serde_yaml::to_string(&metadata)?)?;
    assert!(
        !std::fs::read_to_string(root.path().join("mtp/model.onnx.textproto"))?
            .contains("independent_mtp_seeded_probe")
    );
    let reference = Engine::from_dir(
        root.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            auto_enable_mtp: true,
            ..Default::default()
        },
    )?;
    let model = reference
        .ort_mtp
        .as_ref()
        .context("the ORT reference fixture must load its declared MTP head")?;
    assert!(matches!(
        &model.native_owner,
        NativeMtpModelOwner::ReferenceBackend
    ));
    let memory = reference.governor.memory();
    let process = reference.governor.process_memory_manager();
    let before = (memory.used(Tier::Host), process.process_used(Tier::Host));
    assert!(model.native_physical_owner().is_err());
    assert!(model.capture_native_state().is_err());
    assert!(model.require_native_execution_state().is_err());
    assert!(matches!(
        &model.native_owner,
        NativeMtpModelOwner::ReferenceBackend
    ));
    assert_eq!(
        (memory.used(Tier::Host), process.process_used(Tier::Host)),
        before,
        "ReferenceBackend rejection must not allocate a Native owner or scope"
    );
    Ok(())
}

// Uses the supported Local profile to pin the common Model-publication
// boundary through the real Engine file API. The shared oracle also runs for
// public AcceptedPrefix profiles below, against their actual load footprints.
#[test]
fn native_mtp_fresh_engine_file_failures_preserve_prepared_owner_and_actual_load_ledger()
-> anyhow::Result<()> {
    let root = session_fixture()?;
    assert_fresh_mtp_engine_import_failures(root.path())
}

fn assert_fresh_mtp_engine_import_failures(root: &Path) -> anyhow::Result<()> {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    fn model(engine: &Engine) -> anyhow::Result<&MtpModel> {
        engine
            .native_proposer
            .as_ref()
            .and_then(NativeProposerModel::as_mtp)
            .context("fresh file fixture needs its actual Native MTP Model")
    }
    let mut source = engine(root)?;
    let source_id = source.create_session()?;
    source.generate_in_session(source_id, request([0, 1], 7))?;
    let history = source.native_sessions[&source_id].tokens.clone();
    let mut bytes = Vec::new();
    source.write_native_session_state(source_id, &mut bytes, Default::default())?;

    // No generate, capture/probe forward, import or warm-up on this receiver.
    let mut destination = engine(root)?;
    let original = model(&destination)?.native_physical_owner()?;
    assert_eq!(
        mtp_head(model(&destination)?)?.completed_executions()?,
        0,
        "prepublication owner preparation must not execute the MTP head or a target conditioning seed"
    );
    mtp_head(model(&destination)?)?
        .assert_semantic_host_authority(destination.governor.memory())?;
    let id = destination.create_session()?;
    let target_before = destination
        .native_session
        .as_mut()
        .context("fresh target")?
        .snapshot_past()?;
    let head_before = mtp_head(model(&destination)?)?
        .capture_execution_state()?
        .semantic_contents()?;
    let memory = destination.governor.memory().clone();
    let process = destination.governor.process_memory_manager();
    if let Some(registry) = memory.pressure_registry(Tier::Host) {
        registry.reclaim(u64::MAX)?;
    }
    // Pin the actual newly loaded footprint after funding the original owner;
    // this is not the pre-eager load budget or a relaxed rollback allowance.
    let load_governed = memory.used(Tier::Host);
    let load_process = process.process_used(Tier::Host);
    {
        let assert_unchanged = |destination: &mut Engine| -> anyhow::Result<()> {
            assert!(
                original.shares_physical_owner(&model(destination)?.native_physical_owner()?),
                "failed import must retain the same funded original participant, not initialize or replace a runner"
            );
            assert_eq!(mtp_head(model(destination)?)?.completed_executions()?, 0);
            assert_eq!(
                mtp_head(model(destination)?)?
                    .capture_execution_state()?
                    .semantic_contents()?,
                head_before
            );
            assert!(destination.native_sessions[&id].tokens.is_empty());
            assert_eq!(
                destination.native_sessions[&id].commit_version,
                NativeSessionCommitVersion::initial()
            );
            assert!(destination.native_active_session.is_none());
            let after = destination
                .native_session
                .as_mut()
                .context("unchanged fresh target")?
                .snapshot_past()?;
            assert_eq!(after.host_contents(), target_before.host_contents());
            assert_eq!(after.cpu_kv_snapshot(), target_before.cpu_kv_snapshot());
            drop(after);
            assert_eq!(memory.used(Tier::Host), load_governed);
            assert_eq!(process.process_used(Tier::Host), load_process);
            Ok(())
        };
        let mut crc = bytes.clone();
        *crc.last_mut().context("nonempty complete CRC")? ^= 1;
        let truncated = bytes[..bytes.len().checked_sub(1).context("nonempty frame")?].to_vec();
        let mut trailing = bytes.clone();
        trailing.push(0x5a);
        for (bad, reason) in [
            (crc, "checksum"),
            (truncated, "checksum"),
            (trailing, "trailing"),
        ] {
            let error = destination
                .restore_native_session_state(id, &mut bad.as_slice(), Default::default())
                .expect_err(
                    "fresh Engine must reject the corrupt complete frame before publication",
                );
            assert!(format!("{error:#}").contains(reason), "{error:#}");
            assert_unchanged(&mut destination)?;
        }
        let available = memory.available(Tier::Host);
        assert!(available > 1);
        let pressure = super::super::native_session_snapshot::reserve(&memory, available - 1)?;
        assert!(
            destination
                .restore_native_session_state(id, &mut bytes.as_slice(), Default::default())
                .is_err()
        );
        drop(pressure);
        assert_unchanged(&mut destination)?;
    }

    destination.restore_native_session_state(id, &mut bytes.as_slice(), Default::default())?;
    assert!(original.shares_physical_owner(&model(&destination)?.native_physical_owner()?));
    drop(bytes);
    let expected = source.generate_in_session(source_id, request(&history, 4))?;
    let actual = destination.generate_in_session(id, request(&history, 4))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.text, expected.text);
    assert_eq!(peek_head(&destination)?, peek_head(&source)?);
    drop(actual);
    drop(expected);
    drop(history);
    drop(head_before);
    drop(target_before);
    drop(original);
    drop(destination);
    drop(source);
    assert_eq!(
        memory.used(Tier::Host),
        0,
        "the last receiving Model/owner drop releases its actual original grants"
    );
    assert_eq!(process.process_used(Tier::Host), 0);
    Ok(())
}

#[test]
fn native_mtp_complete_file_rejects_proposer_inventory_before_any_target_payload_and_retries()
-> anyhow::Result<()> {
    use sha2::{Digest, Sha256};
    let root = session_fixture()?;
    let mut tested = engine(root.path())?;
    let id = tested.create_session()?;
    tested.generate_in_session(id, request([0, 1], 7))?;
    let before = tested
        .native_session
        .as_mut()
        .context("target")?
        .snapshot_past()?;
    let before_head = peek_head(&tested)?;
    let history = tested.native_sessions[&id].tokens.clone();
    let mut file = Vec::new();
    tested.write_native_session_state(id, &mut file, Default::default())?;
    let json_len = usize::try_from(u64::from_le_bytes(file[40..48].try_into()?))?;
    for missing in [true, false] {
        let mut manifest: serde_json::Value = serde_json::from_slice(&file[56..56 + json_len])?;
        if missing {
            manifest["proposer"] = serde_json::json!({"kind":"none"});
        } else {
            assert_eq!(manifest["proposer"]["state"]["version"], 1);
            let node = &mut manifest["proposer"]["state"]["graph"]["components"][0]["nodes"][0];
            assert!(
                node["schema"].is_string(),
                "tamper the actual nested MTP graph schema, not an absent compatibility field"
            );
            node["schema"] = serde_json::json!("foreign.schema");
        }
        let json = serde_json::to_vec(&manifest)?;
        let mut forged = file[..56].to_vec();
        forged[40..48].copy_from_slice(&(json.len() as u64).to_le_bytes());
        forged.extend_from_slice(&json);
        forged.extend_from_slice(&file[56 + json_len..file.len() - 32]);
        let digest = Sha256::digest(&forged);
        forged.extend_from_slice(&digest);
        let mut reader = std::io::Cursor::new(forged);
        let error = tested
            .restore_native_session_state(id, &mut reader, Default::default())
            .unwrap_err();
        assert!(
            format!("{error:#}").contains(if missing { "proposer" } else { "schema" }),
            "{error:#}"
        );
        assert_eq!(
            reader.position(),
            56 + json.len() as u64,
            "all proposer schemas must be checked before the first target payload byte"
        );
        assert_eq!(peek_head(&tested)?, before_head);
        assert_eq!(
            tested.native_sessions[&id].tokens.as_ref(),
            history.as_ref()
        );
        let after = tested
            .native_session
            .as_mut()
            .context("target after refusal")?
            .snapshot_past()?;
        assert_eq!(after.host_contents(), before.host_contents());
        assert_eq!(after.cpu_kv_snapshot(), before.cpu_kv_snapshot());
    }
    tested.restore_native_session_state(id, &mut file.as_slice(), Default::default())?;
    assert_eq!(peek_head(&tested)?, before_head);
    Ok(())
}

#[test]
fn native_mtp_required_head_alone_makes_owner_admission_atomic() -> anyhow::Result<()> {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let root = session_fixture()?;
    let mut engine = engine(root.path())?;
    let mut reference = self::engine(root.path())?;
    let source = engine.create_session()?;
    let target = engine.create_session()?;
    let reference_source = reference.create_session()?;
    let warm = request([0, 1, 2, 3, 4, 5, 6, 7], 2);
    engine.generate_in_session(source, warm.clone())?;
    reference.generate_in_session(reference_source, warm)?;
    assert!(
        !engine
            .native_session
            .as_mut()
            .unwrap()
            .has_semantic_node_state()?,
        "isolate the independently mutable head from a plain target"
    );
    mtp_head(
        engine
            .native_proposer
            .as_ref()
            .unwrap()
            .as_mtp()
            .context("test requires its actual Native MTP variant")?,
    )?
    .assert_semantic_host_authority(engine.governor.memory())?;
    let history = engine.native_sessions[&source].tokens.clone();
    let version = engine.native_sessions[&source].commit_version;
    let head_before = peek_head(&engine)?;
    let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let bytes = engine
        .native_session
        .as_mut()
        .unwrap()
        .snapshot_reservation_bytes()?;
    let memory = engine.governor.memory().clone();
    // A grantable count is not a guaranteed denial: real admission may reclaim
    // registered idle buffers. Drain those through the actual authority first;
    // keep the live model/capsule owners and all ordinary reclaim behavior.
    let registry = memory
        .pressure_registry(Tier::Host)
        .context("managed MTP Host authority must expose its actual pressure registry")?;
    registry.validate(memory.authority_id(Tier::Host), Tier::Host)?;
    let before_trim = memory.used(Tier::Host);
    let reported = registry.reclaim(u64::MAX)?;
    let after_trim = memory.used(Tier::Host);
    eprintln!(
        "MTP_IDLE_RECLAIM reported={} actual={}",
        reported,
        before_trim.saturating_sub(after_trim)
    );
    let used = memory.used(Tier::Host);
    let headroom = memory.available(Tier::Host);
    eprintln!(
        "MTP_QUOTA_PREMISE used={} grantable={} forecast={} capture={} retained={}",
        memory.used(Tier::Host),
        memory.available(Tier::Host),
        headroom,
        bytes,
        engine.native_sessions[&source].retained_execution.is_some()
    );
    assert!(
        bytes > 0,
        "the required-owner test must impose a nonempty real capture"
    );
    // Model publication has already funded the original empty private owner.
    // Apply pressure at the actual dormant-owner reservation so this still
    // pins the retained transaction rather than an earlier load participant.
    let pressure = std::rc::Rc::new(std::cell::RefCell::new(None));
    let captured_pressure = pressure.clone();
    let phase_memory = memory.clone();
    let error = super::super::runtime::with_native_owner_admission_hook(
        move |actual_bytes| {
            assert_eq!(
                actual_bytes, bytes,
                "the prepared owner inventory is unchanged"
            );
            let headroom = phase_memory.available(Tier::Host);
            let reserve = headroom
                .checked_sub(actual_bytes / 2)
                .context("owner admission test needs headroom for its actual prepare phase")?;
            *captured_pressure.borrow_mut() = Some(super::super::native_session_snapshot::reserve(
                &phase_memory,
                reserve,
            )?);
            assert!(
                phase_memory.available(Tier::Host) < actual_bytes,
                "actual owner reservation must be denied by real capacity"
            );
            Ok(())
        },
        || engine.generate_in_session(target, request([0], 1)),
    )
    .unwrap_err();
    assert!(
        pressure.borrow().is_some(),
        "the actual dormant-owner admission hook executed"
    );
    assert!(
        format!("{error:#}").contains("admit dormant Native owner state"),
        "reach the complete-owner admission, not an unrelated earlier quota: {error:#}"
    );
    drop(pressure.borrow_mut().take());
    assert_eq!(
        memory.used(Tier::Host),
        used,
        "refused owner capture refunds temporary grants"
    );
    assert_eq!(engine.native_active_session, Some(source));
    assert_eq!(engine.native_sessions[&source].commit_version, version);
    let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(after.len(), before.len());
    assert_eq!(after.host_contents(), before.host_contents());
    assert_eq!(after.cpu_kv_snapshot(), before.cpu_kv_snapshot());
    assert_eq!(peek_head(&engine)?, head_before);
    engine.generate_in_session(target, request([0], 1))?;
    let expected = reference.generate_in_session(reference_source, request(&history, 2))?;
    let actual = engine.generate_in_session(source, request(&history, 2))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(peek_head(&engine)?, peek_head(&reference)?);
    Ok(())
}

struct Sink {
    batches: Arc<Mutex<Vec<crate::CommittedTokenBatch>>>,
    cancel_after_publication: Option<StreamingGenerationControl>,
}
struct Permit {
    batches: Arc<Mutex<Vec<crate::CommittedTokenBatch>>>,
    cancel: Option<StreamingGenerationControl>,
}
impl crate::TokenBatchPermit for Permit {
    fn publish(self: Box<Self>, batch: crate::CommittedTokenBatch) {
        self.batches.lock().unwrap().push(batch);
        if let Some(control) = self.cancel {
            control.cancel();
        }
    }
}
impl crate::TokenBatchSink for Sink {
    fn reserve(&mut self) -> anyhow::Result<Box<dyn crate::TokenBatchPermit>> {
        Ok(Box::new(Permit {
            batches: self.batches.clone(),
            cancel: self.cancel_after_publication.clone(),
        }))
    }
}

#[test]
fn native_mtp_stream_abort_restores_head_after_real_second_verifier_execution() -> anyhow::Result<()>
{
    let root = session_fixture()?;
    assert_mtp_stream_abort_after_second_verifier(root.path())
}

fn assert_mtp_stream_abort_after_second_verifier(root: &Path) -> anyhow::Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut tested = engine(root)?;
    let mut reference = engine(root)?;
    let source = tested.create_session()?;
    let reference_source = reference.create_session()?;
    let before_head = peek_head(&tested)?;
    let reference_control = StreamingGenerationControl::new();
    let reference_batches = Arc::new(Mutex::new(Vec::new()));
    let mut reference_sink = Sink {
        batches: reference_batches.clone(),
        cancel_after_publication: Some(reference_control.clone()),
    };
    reference
        .generate_committed_batches_with_tool_policy_sink(
            Some(reference_source),
            request([0, 1], 8),
            ToolCallPolicy::Disabled,
            reference_control,
            None,
            &mut reference_sink,
        )
        .expect_err("reference stops immediately after its first durable quantum");
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = forwards.clone();
    let control = crate::GenerationControl::from_cancellation_probe(|| false)
        .with_checkpoint(move |boundary| {
            if boundary == crate::GenerationBoundary::AfterVerifier {
                let verifier = observed.fetch_add(1, Ordering::SeqCst) + 1;
                anyhow::ensure!(
                    verifier != 2,
                    "intentional second MTP verifier failure after head execution"
                );
            }
            Ok(())
        })
        .into_streaming()?;
    let batches = Arc::new(Mutex::new(Vec::new()));
    let mut sink = Sink {
        batches: batches.clone(),
        cancel_after_publication: None,
    };
    let error = tested
        .generate_committed_batches_with_tool_policy_sink(
            Some(source),
            request([0, 1], 8),
            ToolCallPolicy::Disabled,
            control,
            None,
            &mut sink,
        )
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("intentional second MTP verifier failure"),
        "{error:#}"
    );
    assert_eq!(forwards.load(Ordering::SeqCst), 2);
    assert_eq!(batches.lock().unwrap().len(), 1);
    assert_eq!(reference_batches.lock().unwrap().len(), 1);
    assert_eq!(
        tested.native_sessions[&source].tokens,
        reference.native_sessions[&reference_source].tokens
    );
    let expected = reference.native_session.as_mut().unwrap().snapshot_past()?;
    let actual = tested.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(actual.host_contents(), expected.host_contents());
    assert_eq!(actual.cpu_kv_snapshot(), expected.cpu_kv_snapshot());
    let reference_model = reference
        .native_proposer
        .as_ref()
        .and_then(NativeProposerModel::as_mtp)
        .context("actual committed reference participant")?;
    assert!(
        mtp_head(reference_model)?.completed_executions()? > 0,
        "the committed first quantum must execute a real head"
    );
    if reference_model.runtime_config.kernel_state_lifetime
        == onnx_genai_metadata::MtpKernelStateLifetime::ProposalLocal
    {
        assert_eq!(peek_head(&reference)?, before_head);
    } else {
        assert_ne!(
            peek_head(&reference)?,
            before_head,
            "nonlocal kernel state must preserve the committed first quantum"
        );
    }
    assert_eq!(
        full_mtp_capsule_bytes(&tested)?,
        full_mtp_capsule_bytes(&reference)?,
        "failed executed second verifier restores the full committed private owner, not only the head RNG"
    );
    assert_eq!(
        peek_head(&tested)?,
        peek_head(&reference)?,
        "uncommitted second-quantum head draws must be rolled back too"
    );
    let history = tested.native_sessions[&source].tokens.clone();
    let expected = reference.generate_in_session(reference_source, request(&history, 2))?;
    let actual = tested.generate_in_session(source, request(&history, 2))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(peek_head(&tested)?, peek_head(&reference)?);
    Ok(())
}

fn add_random_target(root: &Path) -> anyhow::Result<()> {
    let path = root.join("model.onnx.textproto");
    let source = std::fs::read_to_string(&path)?;
    anyhow::ensure!(
        source.matches("output: \"logits\"").count() == 1,
        "random target fixture needs one declared logits producer"
    );
    let source = source.replacen(
        "output: \"logits\"",
        "output: \"logits_before_random_target\"",
        1,
    );
    let extra = r#"
  node {
    name: "target_actual_rng"
    op_type: "RandomUniformLike"
    input: "logits_before_random_target"
    output: "target_random_values"
    attribute { name: "seed" type: FLOAT f: 19 }
    attribute { name: "low" type: FLOAT f: -1000 }
    attribute { name: "high" type: FLOAT f: 1000 }
  }
  node {
    name: "target_random_observer"
    op_type: "Add"
    input: "logits_before_random_target"
    input: "target_random_values"
    output: "logits"
  }
"#;
    std::fs::write(
        path,
        source.replacen(
            "  name: \"main_graph\"",
            &format!("{extra}\n  name: \"main_graph\""),
            1,
        ),
    )?;
    Ok(())
}

#[test]
fn native_mtp_sequential_random_target_rejection_matches_plain_rng_kv_and_continuation()
-> anyhow::Result<()> {
    for accepted in [false, true] {
        for declared in ["sequential", "prefix_equivalent"] {
            let root = if accepted {
                accepted_fixture("accepted_prefix", None)?
            } else {
                session_fixture()?
            };
            add_random_target(root.path())?;
            let path = root.path().join("inference_metadata.yaml");
            let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&path)?)?;
            metadata["model"]["target_verification"] = serde_yaml::Value::String(declared.into());
            std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
            let mut tested = engine(root.path())?;
            let mut reference = Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    auto_enable_mtp: false,
                    ..Default::default()
                },
            )?;
            assert!(
                !tested
                    .native_session
                    .as_mut()
                    .unwrap()
                    .batch_verification_is_admitted()?,
                "a semantic target still requires a real accepted-prefix participant even if metadata permits batching"
            );
            let source = tested.create_session()?;
            let reference_source = reference.create_session()?;
            let expected = reference.generate_in_session(reference_source, request([0, 1], 5))?;
            let actual = tested.generate_in_session(source, request([0, 1], 5))?;
            assert_eq!(
                actual.token_ids, expected.token_ids,
                "a rejected hypothesis must not consume target RNG draws"
            );
            assert!(
                tested.last_speculative_stats.proposed_tokens
                    > tested.last_speculative_stats.accepted_tokens,
                "the synthetic RNG target must actually reject a proposed token"
            );
            let expected = reference.native_session.as_mut().unwrap().snapshot_past()?;
            let actual = tested.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(actual.len(), expected.len());
            assert_eq!(actual.semantic_contents(), expected.semantic_contents());
            assert_eq!(actual.host_contents(), expected.host_contents());
            assert_eq!(actual.cpu_kv_snapshot(), expected.cpu_kv_snapshot());
            assert_eq!(
                tested
                    .native_session
                    .as_ref()
                    .unwrap()
                    .primary_conditioning(),
                reference
                    .native_session
                    .as_ref()
                    .unwrap()
                    .primary_conditioning()
            );
            let history = tested.native_sessions[&source].tokens.clone();
            let before_head = peek_head(&tested)?;
            let before_capsule = full_mtp_capsule_bytes(&tested)?;
            let before_hidden = tested
                .native_session
                .as_ref()
                .unwrap()
                .primary_conditioning()
                .unwrap()
                .to_vec();
            let control = crate::GenerationControl::from_cancellation_probe(|| false)
                .with_checkpoint(move |boundary| {
                    if boundary == crate::GenerationBoundary::AfterVerifier {
                        anyhow::bail!("intentional uncommitted random-target verifier failure");
                    }
                    Ok(())
                });
            let error = tested
                .generate_in_session_with_control_callbacks(
                    source,
                    request(&history, 3),
                    control,
                    None,
                    None,
                )
                .unwrap_err();
            assert!(
                format!("{error:#}")
                    .contains("intentional uncommitted random-target verifier failure")
            );
            assert_eq!(peek_head(&tested)?, before_head);
            assert_eq!(
                full_mtp_capsule_bytes(&tested)?,
                before_capsule,
                "actual rejected/aborted verifier restores the complete accepted private owner"
            );
            assert_eq!(
                tested
                    .native_session
                    .as_ref()
                    .unwrap()
                    .primary_conditioning()
                    .unwrap(),
                before_hidden
            );
            let after = tested.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(after.semantic_contents(), expected.semantic_contents());
            assert_eq!(after.host_contents(), expected.host_contents());
            let expected = reference.generate_in_session(reference_source, request(&history, 3))?;
            let actual = tested.generate_in_session(source, request(&history, 3))?;
            assert_eq!(
                actual.token_ids, expected.token_ids,
                "continuation after a real rejected/aborted verify remains ordinary generation"
            );
            let produced = actual.token_ids.len();
            let expected = reference.native_session.as_mut().unwrap().snapshot_past()?;
            let actual = tested.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(actual.semantic_contents(), expected.semantic_contents());
            assert_eq!(actual.host_contents(), expected.host_contents());
            assert_eq!(actual.len(), history.len() + produced.saturating_sub(1));
        }
    }
    Ok(())
}

// Exact independent coefficient oracle: every rank-two f32 initializer is
// zero. Token embeddings, affine coefficients and KV rows are exact zero under
// either row schedule; scalar normalizer constants retain their original data.
fn zero_rank_two_coefficients(path: &Path) -> anyhow::Result<()> {
    // Git checkouts may use CRLF on Windows; this fixture rewrite matches
    // protobuf text lines, not the checkout newline convention.
    let source = std::fs::read_to_string(path)?.replace("\r\n", "\n");
    let mut tail = source.as_str();
    let mut output = String::new();
    let mut changed = 0;
    while let Some(start) = tail.find("  initializer {") {
        output.push_str(&tail[..start]);
        let rest = &tail[start..];
        let end = rest
            .find("\n  }\n")
            .context("synthetic initializer must have a complete tensor body")?
            + "\n  }\n".len();
        let block = &rest[..end];
        let dimensions = block
            .lines()
            .filter_map(|line| line.trim().strip_prefix("dims: "))
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        if dimensions.len() == 2 && block.lines().any(|line| line.trim() == "data_type: 1") {
            let bytes = dimensions
                .iter()
                .try_fold(4usize, |n, dim| n.checked_mul(*dim))
                .context("synthetic coefficient geometry overflow")?;
            let begin = block
                .find("raw_data: \"")
                .context("coefficient oracle requires explicit raw f32 values")?
                + "raw_data: \"".len();
            let stop = begin
                + block[begin..]
                    .find("\"\n")
                    .context("synthetic raw tensor must be terminated")?;
            output.push_str(&block[..begin]);
            output.push_str(&"\\000".repeat(bytes));
            output.push_str(&block[stop..]);
            changed += 1;
        } else {
            output.push_str(block);
        }
        tail = &rest[end..];
    }
    output.push_str(tail);
    anyhow::ensure!(
        changed > 0,
        "exact coefficient oracle must replace actual rank-two affine matrices"
    );
    std::fs::write(path, output)?;
    Ok(())
}

#[test]
fn native_mtp_zero_partial_and_full_acceptance_match_serial_continuation() -> anyhow::Result<()> {
    for (reject_position, accepted) in [(2, 0), (3, 1), (-1, 2)] {
        let root = accepted_fixture("accepted_prefix", None)?;
        let graph = root.path().join("model.onnx.textproto");
        zero_rank_two_coefficients(&graph)?;
        let source = std::fs::read_to_string(&graph)?;
        let marker = "  name: \"main_graph\"";
        assert_eq!(source.matches("output: \"logits\"").count(), 1);
        assert_eq!(source.matches(marker).count(), 1);
        // The zero LM head proposes token zero. Only the target's declared
        // position at the rejection seam instead predicts token one.
        let probe = format!(
            r#"
  initializer {{name:"probe.reject" data_type:7 int64_data:{reject_position}}}
  initializer {{name:"probe.width" data_type:7 int64_data:32}}
  initializer {{name:"probe.scores" data_type:1 dims:2 float_data:0 float_data:20}}
  node {{op_type:"Equal" input:"position_ids" input:"probe.reject" output:"probe.rejects"}}
  node {{op_type:"Cast" input:"probe.rejects" output:"probe.token" attribute {{name:"to" type:INT i:7}}}}
  node {{op_type:"OneHot" input:"probe.token" input:"probe.width" input:"probe.scores" output:"logits" attribute {{name:"axis" type:INT i:-1}}}}
"#
        );
        std::fs::write(
            &graph,
            source
                .replacen("output: \"logits\"", "output: \"probe.unused_logits\"", 1)
                .replacen(marker, &format!("{probe}{marker}"), 1),
        )?;
        let mut actual = engine(root.path())?;
        let mut serial = Engine::from_dir(
            root.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                auto_enable_mtp: false,
                ..Default::default()
            },
        )?;
        let actual_id = actual.create_session()?;
        let serial_id = serial.create_session()?;
        let mut history = vec![0, 1];
        for count in [3, 4] {
            let result = actual.generate_in_session(actual_id, request(&history, count))?;
            let expected = serial.generate_in_session(serial_id, request(&history, count))?;
            assert_eq!(result.token_ids, expected.token_ids);
            if count == 3 {
                let stats = &actual.last_speculative_stats;
                assert!(stats.proposed_tokens >= 2);
                assert_eq!(
                    stats.accepted_tokens, accepted,
                    "reject at {reject_position}"
                );
            }
            history.extend_from_slice(&result.token_ids);
            let actual_target = actual.native_session.as_mut().unwrap();
            let serial_target = serial.native_session.as_mut().unwrap();
            assert_eq!(actual_target.current_len(), history.len() - 1);
            assert_eq!(
                actual_target.primary_conditioning(),
                serial_target.primary_conditioning()
            );
            let actual_snapshot = actual_target.snapshot_past()?;
            let serial_snapshot = serial_target.snapshot_past()?;
            assert_eq!(actual_snapshot.len(), serial_snapshot.len());
            assert_eq!(
                actual_snapshot.host_contents(),
                serial_snapshot.host_contents()
            );
            assert_eq!(
                actual_snapshot.cpu_kv_snapshot(),
                serial_snapshot.cpu_kv_snapshot()
            );
            assert_eq!(
                actual_snapshot.semantic_contents(),
                serial_snapshot.semantic_contents()
            );
        }
    }
    Ok(())
}

#[test]
fn native_mtp_declared_prefix_batch_retains_plain_last_token_cursor_and_features()
-> anyhow::Result<()> {
    let root = session_fixture()?;
    zero_rank_two_coefficients(&root.path().join("model.onnx.textproto"))?;
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&path)?)?;
    metadata["model"]["target_verification"] =
        serde_yaml::Value::String("prefix_equivalent".into());
    std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
    let mut tested = engine(root.path())?;
    assert!(
        tested
            .native_session
            .as_mut()
            .unwrap()
            .batch_verification_is_admitted()?
    );
    let mut reference = Engine::from_dir(
        root.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            auto_enable_mtp: false,
            ..Default::default()
        },
    )?;
    let source = tested.create_session()?;
    let reference_source = reference.create_session()?;
    let expected = reference.generate_in_session(reference_source, request([0, 1], 3))?;
    let actual = tested.generate_in_session(source, request([0, 1], 3))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    let expected = reference.native_session.as_mut().unwrap().snapshot_past()?;
    let actual = tested.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.host_contents(), expected.host_contents());
    assert_eq!(actual.cpu_kv_snapshot(), expected.cpu_kv_snapshot());
    assert_eq!(
        tested
            .native_session
            .as_ref()
            .unwrap()
            .primary_conditioning(),
        reference
            .native_session
            .as_ref()
            .unwrap()
            .primary_conditioning()
    );
    Ok(())
}

#[test]
fn native_mtp_uses_declared_input_ports_and_rejects_missing_bindings() -> anyhow::Result<()> {
    let root = session_fixture()?;
    let reference_root = session_fixture()?;
    let path = root.path().join("mtp/model.onnx.textproto");
    let graph = std::fs::read_to_string(&path)?;
    anyhow::ensure!(graph.contains("\"inputs_embeds\"") && graph.contains("\"hidden_states\""));
    std::fs::write(
        path,
        graph
            .replace("\"inputs_embeds\"", "\"declared_token_features\"")
            .replace("\"hidden_states\"", "\"declared_target_features\""),
    )?;
    let metadata_path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&metadata_path)?)?;
    let inputs = metadata["pipeline"]["workflow"]["components"]["mtp"]["ports"]["inputs"]
        .as_mapping_mut()
        .context("fixture MTP port declaration")?;
    for (old, new) in [
        ("inputs_embeds", "declared_token_features"),
        ("hidden_states", "declared_target_features"),
    ] {
        let port = inputs
            .remove(serde_yaml::Value::String(old.into()))
            .context("old fixture MTP port")?;
        inputs.insert(serde_yaml::Value::String(new.into()), port);
    }
    metadata["speculative"]["proposal_execution"]["token_embedding_input"] =
        serde_yaml::Value::String("declared_token_features".into());
    metadata["speculative"]["proposal_execution"]["target_hidden_input"] =
        serde_yaml::Value::String("declared_target_features".into());
    std::fs::write(&metadata_path, serde_yaml::to_string(&metadata)?)?;
    let mut renamed = engine(root.path())?;
    let mut reference = engine(reference_root.path())?;
    let actual = renamed.generate(request([1, 2], 5))?;
    let expected = reference.generate(request([1, 2], 5))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(peek_head(&renamed)?, peek_head(&reference)?);

    let inputs = metadata["pipeline"]["workflow"]["components"]["mtp"]["ports"]["inputs"]
        .as_mapping_mut()
        .context("fixture MTP port declaration")?;
    let port = inputs
        .remove(serde_yaml::Value::String("declared_target_features".into()))
        .context("renamed fixture MTP port")?;
    inputs.insert(
        serde_yaml::Value::String("missing_declared_features".into()),
        port,
    );
    metadata["speculative"]["proposal_execution"]["target_hidden_input"] =
        serde_yaml::Value::String("missing_declared_features".into());
    std::fs::write(metadata_path, serde_yaml::to_string(&metadata)?)?;
    let error = match engine(root.path()) {
        Ok(_) => anyhow::bail!("a missing declared MTP input must fail admission"),
        Err(error) => error,
    };
    let message = format!("{error:#}");
    assert!(message.contains("missing_declared_features"), "{message}");
    Ok(())
}

#[test]
fn native_mtp_default_stream_loads_real_head_batches_and_matches_plain_target() -> anyhow::Result<()>
{
    let root = fixture()?;
    // No auto_enable_mtp or request speculative-mode override: the admitted
    // package uses the actual default loader and default request selection.
    let mut enabled = engine(root.path())?;
    let mut ordinary = Engine::from_dir(
        root.path(),
        EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            auto_enable_mtp: false,
            ..Default::default()
        },
    )?;
    assert!(ordinary.native_proposer.is_none());
    let before_head = peek_head(&enabled)?;
    let before_executions = mtp_head(
        enabled
            .native_proposer
            .as_ref()
            .and_then(NativeProposerModel::as_mtp)
            .context("default MTP model")?,
    )?
    .completed_executions()?;
    let generation = request([0, 1], 7);
    assert!(generation.options.speculative_mode.is_none());
    let expected = ordinary.generate(generation.clone())?;
    let batches = Arc::new(Mutex::new(Vec::new()));
    let mut sink = Sink {
        batches: batches.clone(),
        cancel_after_publication: None,
    };
    let actual = enabled.generate_committed_batches_with_tool_policy_sink(
        None,
        generation,
        ToolCallPolicy::Disabled,
        StreamingGenerationControl::new(),
        None,
        &mut sink,
    )?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.text, expected.text);
    assert_eq!(actual.retained_cache_tokens, expected.retained_cache_tokens);
    assert!(enabled.last_speculative_stats().verification_steps > 0);
    assert!(
        mtp_head(
            enabled
                .native_proposer
                .as_ref()
                .and_then(NativeProposerModel::as_mtp)
                .context("default MTP model")?
        )?
        .completed_executions()?
            > before_executions,
        "the default stream must actually execute its seeded head"
    );
    assert_eq!(
        peek_head(&enabled)?,
        before_head,
        "the default proposal-local head must restore its actual declared initial kernel boundary on every outcome"
    );
    let batches = batches.lock().unwrap();
    assert!(
        batches.iter().any(|batch| batch.len() > 1),
        "the default stream must publish a real verified multi-token durable quantum"
    );
    let published = batches
        .iter()
        .flat_map(|batch| batch.events())
        .map(|event| event.token_id)
        .collect::<Vec<_>>();
    assert_eq!(published.as_slice(), actual.token_ids.as_ref());
    let actual_past = enabled
        .native_session
        .as_mut()
        .context("default Native target")?
        .snapshot_past()?;
    let expected_past = ordinary
        .native_session
        .as_mut()
        .context("plain Native target")?
        .snapshot_past()?;
    assert_eq!(actual_past.len(), expected_past.len());
    assert_eq!(
        actual_past.cpu_kv_snapshot(),
        expected_past.cpu_kv_snapshot()
    );
    Ok(())
}

#[test]
fn native_mtp_local_and_retained_kernels_survive_warm_none_then_fork_and_reenable()
-> anyhow::Result<()> {
    for retained in [false, true] {
        let root = if retained {
            session_fixture()?
        } else {
            fixture()?
        };
        let mut engine = engine(root.path())?;
        let initial = peek_head(&engine)?;
        let source = engine.create_session()?;
        engine.generate_in_session(source, request([0, 1], 7))?;
        let before = peek_head(&engine)?;
        if retained {
            assert_ne!(before, initial);
        } else {
            assert_eq!(before, initial);
        }
        let head = || -> anyhow::Result<&crate::pipeline::NativeProposerGraph> {
            mtp_head(
                engine
                    .native_proposer
                    .as_ref()
                    .and_then(NativeProposerModel::as_mtp)
                    .context("real MTP model")?,
            )
        };
        let executed = head()?.completed_executions()?;
        let history = engine.native_sessions[&source].tokens.clone();
        let physical = engine
            .native_session
            .as_ref()
            .context("real target")?
            .current_len();
        let mut none = request(&history, 2);
        none.options.speculative_mode = Some(SpeculativeMode::None);
        let ordinary = engine.generate_in_session(source, none)?;
        assert_eq!(ordinary.prefix_cache_hit_len, physical);
        assert_eq!(
            mtp_head(
                engine
                    .native_proposer
                    .as_ref()
                    .and_then(NativeProposerModel::as_mtp)
                    .context("real MTP model")?
            )?
            .completed_executions()?,
            executed,
            "warm explicit None must execute no head work"
        );
        assert_eq!(
            peek_head(&engine)?,
            before,
            "None must preserve the complete closed head boundary"
        );
        let history = engine.native_sessions[&source].tokens.clone();
        let plan = engine.prepare_session_fork(source, SessionPosition::new(history.len()))?;
        let child = engine.fork_session(plan)?;
        assert_eq!(
            peek_head(&engine)?,
            before,
            "fork must not lazily resynchronize a disabled head"
        );
        let target_cursor = engine
            .native_session
            .as_ref()
            .context("target before reenable")?
            .current_len();
        let expected = engine.generate_in_session(source, request(&history, 4))?;
        assert_eq!(expected.prefix_cache_hit_len, target_cursor);
        let expected_head = peek_head(&engine)?;
        let expected_state = engine
            .native_session
            .as_mut()
            .context("target after reenable")?
            .snapshot_past()?;
        let actual = engine.generate_in_session(child, request(&history, 4))?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.text, expected.text);
        assert_eq!(peek_head(&engine)?, expected_head);
        let actual_state = engine
            .native_session
            .as_mut()
            .context("fork target")?
            .snapshot_past()?;
        assert_eq!(actual_state.host_contents(), expected_state.host_contents());
        assert_eq!(
            actual_state.cpu_kv_snapshot(),
            expected_state.cpu_kv_snapshot()
        );
        if !retained {
            assert_eq!(expected_head, initial);
        }
    }
    Ok(())
}

#[test]
fn native_mtp_default_local_cancel_after_real_proposal_restores_initial_kernel_and_retries()
-> anyhow::Result<()> {
    let root = fixture()?;
    let mut tested = engine(root.path())?;
    let mut reference = engine(root.path())?;
    let source = tested.create_session()?;
    let before = peek_head(&tested)?;
    let executions = mtp_head(
        tested
            .native_proposer
            .as_ref()
            .and_then(NativeProposerModel::as_mtp)
            .context("default MTP")?,
    )?
    .completed_executions()?;
    let control = crate::GenerationControl::from_cancellation_probe(|| false)
        .with_checkpoint(|boundary| {
            anyhow::ensure!(
                boundary != crate::GenerationBoundary::AfterProposer,
                "intentional default-local cancellation after real head proposal"
            );
            Ok(())
        })
        .into_streaming()?;
    let batches = Arc::new(Mutex::new(Vec::new()));
    let mut sink = Sink {
        batches: batches.clone(),
        cancel_after_publication: None,
    };
    let error = tested
        .generate_committed_batches_with_tool_policy_sink(
            Some(source),
            request([0, 1], 7),
            ToolCallPolicy::Disabled,
            control,
            None,
            &mut sink,
        )
        .expect_err("cancel after the first real proposal");
    assert!(format!("{error:#}").contains("intentional default-local cancellation"));
    assert!(batches.lock().unwrap().is_empty());
    assert!(tested.native_sessions[&source].tokens.is_empty());
    assert!(
        mtp_head(
            tested
                .native_proposer
                .as_ref()
                .and_then(NativeProposerModel::as_mtp)
                .context("default MTP")?
        )?
        .completed_executions()?
            > executions
    );
    assert_eq!(
        peek_head(&tested)?,
        before,
        "failed default-local proposal must leave the actual declared initial kernel boundary"
    );
    let expected = reference.generate(request([0, 1], 7))?;
    let actual = tested.generate_in_session(source, request([0, 1], 7))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.text, expected.text);
    let actual = tested
        .native_session
        .as_mut()
        .context("actual target")?
        .snapshot_past()?;
    let expected = reference
        .native_session
        .as_mut()
        .context("reference target")?
        .snapshot_past()?;
    assert_eq!(actual.host_contents(), expected.host_contents());
    assert_eq!(actual.cpu_kv_snapshot(), expected.cpu_kv_snapshot());
    assert_eq!(peek_head(&tested)?, before);
    Ok(())
}

/// Author the mask's actual ONNX axis inputs for a growing single-input MTP
/// fixture. The sanitized source contains zero literals and only happens to
/// execute at P=0,T=1. Do not promote that accident to a general cache contract.
fn author_growing_mtp_mask(root: &Path, metadata: &mut serde_yaml::Value) -> anyhow::Result<()> {
    use prost::Message;
    use std::collections::BTreeSet;
    let source = root.join("mtp/model.onnx.textproto");
    let mut model = onnx_runtime_loader::proto::decode_model(
        &onnx_runtime_loader::read_model_binary(
            &source,
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )?,
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )?;
    let graph = model.graph.as_mut().context("authored MTP graph")?;
    // CumSum must scan the token axis; Slice must select that same axis.
    // Key positions broadcast as [B,1,K]; queries as [B,T,1], then the
    // attention mask gains its independent head axis as [B,1,T,K].
    for (name, value, scalar, consumers) in [
        ("const_1_i64", 1_i64, true, vec![("CumSum_node_9", 1)]),
        (
            "const_1d_2",
            1_i64,
            false,
            vec![
                ("Unsqueeze_node_10", 1),
                ("Slice_node_14", 3),
                ("Unsqueeze_node_17", 1),
                ("Unsqueeze_node_22", 1),
            ],
        ),
        ("const_1d_3", 2_i64, false, vec![("Unsqueeze_node_15", 1)]),
    ] {
        let actual = graph
            .node
            .iter()
            .flat_map(|node| {
                node.input
                    .iter()
                    .enumerate()
                    .filter(|(_, input)| input.as_str() == name)
                    .map(|(index, _)| (node.name.clone(), index))
            })
            .collect::<BTreeSet<_>>();
        let expected = consumers
            .into_iter()
            .map(|(node, index)| (node.to_owned(), index))
            .collect::<BTreeSet<_>>();
        anyhow::ensure!(
            actual == expected,
            "authored mask literal '{name}' has unexpected consumers: {actual:?}; review every ONNX axis use before changing its value"
        );
        let matches = graph
            .initializer
            .iter_mut()
            .filter(|tensor| tensor.name == name)
            .collect::<Vec<_>>();
        anyhow::ensure!(
            matches.len() == 1,
            "authored mask axis '{name}' must identify exactly one actual initializer"
        );
        let tensor = matches
            .into_iter()
            .next()
            .context("one checked initializer")?;
        anyhow::ensure!(
            tensor.data_type == 7
                && tensor.dims == if scalar { vec![] } else { vec![1] }
                && tensor.raw_data == 0_i64.to_le_bytes()
                && tensor.int64_data.is_empty(),
            "authored mask axis '{name}' no longer has the checked sanitized INT64 scalar/vector source; revalidate its declared ONNX input"
        );
        tensor.raw_data = value.to_le_bytes().to_vec();
    }
    let artifact = "mtp/growing-mask.onnx";
    std::fs::write(root.join(artifact), model.encode_to_vec())?;
    metadata["pipeline"]["workflow"]["components"]["mtp"]["implementation"]["artifact"] =
        serde_yaml::Value::String(artifact.into());
    Ok(())
}

fn accepted_fixture(private: &str, kernel: Option<&str>) -> anyhow::Result<tempfile::TempDir> {
    let root = fixture()?;
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&path)?)?;
    metadata["speculative"]["proposal_execution"]["state"] =
        serde_yaml::from_str(&format!("kind: {private}"))?;
    if private == "accepted_prefix" {
        author_growing_mtp_mask(root.path(), &mut metadata)?;
        // Declare real, independent head KV cells/ports. An empty recurrent
        // list is invalid metadata and would not test capability admission.
        let mut group =
            metadata["pipeline"]["workflow"]["serving"]["state_service"]["groups"]["decoder_kv"]
                .clone();
        let mut aliases = serde_yaml::Mapping::new();
        let mut recurrent = Vec::new();
        for suffix in ["0000", "0001"] {
            let old = format!("decoder_kv.{suffix}");
            let name = format!("mtp_kv.{suffix}");
            let mut cell = metadata["pipeline"]["workflow"]["state"][&old].clone();
            cell["service_group"] = serde_yaml::Value::String("mtp_kv".into());
            metadata["pipeline"]["workflow"]["state"][&name] = cell;
            let binding = group["ports"]["decoder"][&old].clone();
            let input = binding["input"]
                .as_str()
                .context("actual head input binding")?;
            let output = binding["output"]
                .as_str()
                .context("actual head output binding")?;
            assert!(
                metadata["pipeline"]["workflow"]["components"]["mtp"]["ports"]["inputs"][input]
                    .is_mapping()
            );
            assert!(
                metadata["pipeline"]["workflow"]["components"]["mtp"]["ports"]["outputs"][output]
                    .is_mapping()
            );
            recurrent.push(serde_yaml::to_value(
                serde_json::json!({"state":name,"input":input,"output":output}),
            )?);
            aliases.insert(serde_yaml::Value::String(name.clone()), binding);
            metadata["speculative"]["rollback_state"]
                .as_sequence_mut()
                .context("rollback inventory")?
                .push(serde_yaml::Value::String(name));
        }
        group["ports"] =
            serde_yaml::to_value(std::collections::BTreeMap::from([("mtp", aliases)]))?;
        metadata["pipeline"]["workflow"]["serving"]["state_service"]["groups"]["mtp_kv"] = group;
        metadata["speculative"]["proposal_execution"]["state"]["recurrent"] =
            serde_yaml::Value::Sequence(recurrent);
    }
    if let Some(lifetime) = kernel {
        metadata["speculative"]["proposal_execution"]["kernel_state_lifetime"] =
            serde_yaml::Value::String(lifetime.into());
    } else {
        metadata["speculative"]["proposal_execution"]
            .as_mapping_mut()
            .context("MTP proposal mapping")?
            .remove(serde_yaml::Value::String("kernel_state_lifetime".into()));
    }
    std::fs::write(&path, serde_yaml::to_string(&metadata)?)?;
    Ok(root)
}

fn full_mtp_capsule_bytes(engine: &Engine) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
    let model = engine
        .native_proposer
        .as_ref()
        .and_then(NativeProposerModel::as_mtp)
        .context("actual Native MTP participant")?;
    let state = model.capture_native_state()?;
    let layout = state.portable_layout(model, Default::default(), engine.governor.memory())?;
    let mut payload = Vec::new();
    state.write_portable_payload(&layout, &mut payload)?;
    Ok((serde_json::to_vec(&layout)?, payload))
}

#[test]
fn native_mtp_accepted_public_paths_preserve_metadata_none_fork_and_complete_import()
-> anyhow::Result<()> {
    for (private, kernel) in [
        ("accepted_prefix", None),
        ("accepted_prefix", Some("proposal_local")),
        ("accepted_prefix", Some("session_retained")),
        ("proposal_local", Some("accepted_prefix")),
    ] {
        let root = accepted_fixture(private, kernel)?;
        let metadata =
            onnx_genai_metadata::load_metadata(&root.path().join("inference_metadata.yaml"))?;
        let resolved = crate::config::ResolvedMtpConfig::from_canonical_metadata(
            &metadata,
            root.path(),
            metadata
                .model
                .as_ref()
                .and_then(|m| m.vocab_size)
                .context("actual declared vocabulary")?,
            3,
        )?;
        resolved.require_native_state_contract()?;
        if private == "accepted_prefix" {
            assert_eq!(resolved.cache_scope(), crate::MtpCacheScope::AcceptedPrefix);
            assert!(!resolved.recurrent_cells.is_empty());
            if kernel.is_none() {
                assert_eq!(
                    resolved.kernel_state_lifetime,
                    onnx_genai_metadata::MtpKernelStateLifetime::AcceptedPrefix,
                    "omitted kernel metadata must retain its authored AcceptedPrefix meaning"
                );
            }
        }
        let mut tested = engine(root.path())?;
        let target = tested
            .native_session
            .as_ref()
            .context("actual selected replay target")?;
        let allocator = target.inference_session().host_tensor_allocator()?;
        let actual = allocator.host_payload_funding().context(
            "selected replay capability must publish a target with real managed Host payloads",
        )?;
        let funding = target.semantic_payload_scope()?.host_resource_funding()?;
        assert!(
            funding.matches_host_payload(&actual),
            "the loaded target must use its original governor and process manager, not a shadow domain"
        );
        assert_eq!(
            target.current_len(),
            0,
            "cold resource selection must not execute a seed/model input"
        );
        let model = tested
            .native_proposer
            .as_ref()
            .and_then(NativeProposerModel::as_mtp)
            .context("actual admitted complete participant")?;
        assert_eq!(mtp_head(model)?.completed_executions()?, 0);
        model
            .native_target_contract()?
            .validate(tested.native_session.as_ref().context("actual target")?)?;
        let source = tested.create_session()?;
        tested.generate_in_session(source, request([0, 1], 7))?;
        let before = full_mtp_capsule_bytes(&tested)?;
        let executions = mtp_head(
            tested
                .native_proposer
                .as_ref()
                .and_then(NativeProposerModel::as_mtp)
                .context("actual model")?,
        )?
        .completed_executions()?;
        let history = tested.native_sessions[&source].tokens.clone();
        let mut none = request(&history, 2);
        none.options.speculative_mode = Some(SpeculativeMode::None);
        tested.generate_in_session(source, none)?;
        assert_eq!(
            full_mtp_capsule_bytes(&tested)?,
            before,
            "explicit None preserves the complete private cache/carry/cells/kernels/anchor, not only graph bytes"
        );
        assert_eq!(
            mtp_head(
                tested
                    .native_proposer
                    .as_ref()
                    .and_then(NativeProposerModel::as_mtp)
                    .context("actual model")?
            )?
            .completed_executions()?,
            executions
        );
        let history = tested.native_sessions[&source].tokens.clone();
        let plan = tested.prepare_session_fork(source, SessionPosition::new(history.len()))?;
        let child = tested.fork_session(plan)?;
        assert_eq!(full_mtp_capsule_bytes(&tested)?, before);
        let expected = tested.generate_in_session(source, request(&history, 4))?;
        let expected_capsule = full_mtp_capsule_bytes(&tested)?;
        let actual = tested.generate_in_session(child, request(&history, 4))?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.text, expected.text);
        assert_eq!(full_mtp_capsule_bytes(&tested)?, expected_capsule);
        drop((actual, expected, history, before, tested));
        // Same real public constructor, fresh never-forwarded receiver, CRC,
        // truncated EOF, trailing byte, true pressure and unchanged two ledgers,
        // original owner, full language retry and final last-owner release.
        assert_fresh_mtp_engine_import_failures(root.path())?;
        assert_mtp_stream_abort_after_second_verifier(root.path())?;
    }
    Ok(())
}

#[path = "indexed_tests.rs"]
mod indexed_tests;
