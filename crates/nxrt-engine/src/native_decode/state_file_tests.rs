use super::*;
use sha2::{Digest, Sha256};
const HEADER: u64 = 56;
use crate::{Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest};

fn path(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}
fn load(path: &Path) -> anyhow::Result<Engine> {
    Engine::from_dir(
        path,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_state_files: crate::NativeStateFilePolicy::Required,
            ..EngineConfig::default()
        },
    )
}
fn request(tokens: impl AsRef<[TokenId]>, count: usize) -> GenerateRequest {
    let mut r = GenerateRequest::new(GeneratePrompt::TokenIds(tokens.as_ref().to_vec()));
    r.options.session_prompt_mode = crate::SessionPromptMode::Full;
    r.options.max_new_tokens = count;
    r.options.greedy = true;
    r.options.stop_on_eos = false;
    r
}
fn save(engine: &mut Engine, session: SessionId) -> anyhow::Result<Vec<u8>> {
    let mut file = Vec::new();
    let report =
        engine.write_native_session_state(session, &mut file, NativeStateFileLimits::default())?;
    assert_eq!(report.bytes, file.len() as u64);
    assert_eq!(report.logical_tokens, engine.session_token_count(session)?);
    assert!(report.materialized_tokens < report.logical_tokens);
    Ok(file)
}
fn assert_state(
    engine: &mut Engine,
    baseline: &NativePastSnapshot,
    tokens: &[TokenId],
    target: SessionId,
) -> anyhow::Result<()> {
    let actual = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(actual.len, baseline.len);
    assert_eq!(actual.host_contents(), baseline.host_contents());
    assert_eq!(actual.last_conditioning, baseline.last_conditioning);
    assert_eq!(actual.conditioning_identity, baseline.conditioning_identity);
    if let (Some(a), Some(b)) = (&actual.cpu_kv, &baseline.cpu_kv) {
        assert_eq!(a.logical_len, b.logical_len);
        assert_eq!(a.entries.len(), b.entries.len());
        for (a, b) in a.entries.iter().zip(&b.entries) {
            assert_eq!(a.pair, b.pair);
            assert_eq!(a.dtype, b.dtype);
            assert_eq!(a.rows, b.rows);
            assert!(
                a.shape
                    .iter()
                    .zip(&b.shape)
                    .enumerate()
                    .all(|(axis, (a, b))| axis == 2 || a == b)
            );
        }
    } else {
        assert_eq!(actual.cpu_kv.is_some(), baseline.cpu_kv.is_some());
    }
    assert_eq!(engine.native_sessions[&target].tokens.as_slice(), tokens);
    Ok(())
}

fn audio_file_inputs(level: f32) -> anyhow::Result<NativeRequestInputValues> {
    let root = path("onnx_genai_workflows/audio_reasoning_decoder");
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("inference_metadata.yaml"))?)?;
    let shape =
        metadata["pipeline"]["workflow"]["inputs"]["request.audio_features"]["contract"]["shape"]
            .as_array()
            .context("audio fixture declares concrete feature extents")?
            .iter()
            .map(|v| usize::try_from(v.as_u64().context("fixture extent")?).map_err(Into::into))
            .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(NativeRequestInputValues::new(vec![(
        "audio_features".into(),
        Tensor::from_f32(&shape, &vec![level; shape.iter().product()])?,
    )]))
}

fn audio_file_token(word: &str) -> anyhow::Result<TokenId> {
    let tokenizer: serde_json::Value = serde_json::from_slice(&std::fs::read(path(
        "onnx_genai_workflows/audio_reasoning_decoder/tokenizer.json",
    ))?)?;
    Ok(u32::try_from(
        tokenizer["model"]["vocab"][word]
            .as_u64()
            .context("audio fixture vocabulary token")?,
    )?)
}

#[test]
fn conditioned_state_file_cross_restart_retains_identity_and_changed_audio_resets_kv()
-> anyhow::Result<()> {
    let root = path("onnx_genai_workflows/audio_reasoning_decoder");
    let mut original = load(&root)?;
    let source = original.create_session()?;
    let silence = audio_file_inputs(-20.0)?;
    let signal = audio_file_inputs(0.0)?;
    let prompt = vec![audio_file_token("hello")?, audio_file_token("tok22")?];
    let file = original.with_native_request_inputs(&silence, |engine| {
        let result = engine.generate_in_session(source, request(&prompt, 1))?;
        assert_eq!(result.token_ids, [audio_file_token("world")?]);
        save(engine, source)
    })?;
    let tokens = original.native_sessions[&source].tokens.clone();
    let baseline = original.native_session.as_mut().unwrap().snapshot_past()?;
    assert!(baseline.conditioning_identity.is_some());
    drop(original);

    let mut restarted = load(&root)?;
    let target = restarted.create_session()?;
    restarted.restore_native_session_state(
        target,
        &mut file.as_slice(),
        NativeStateFileLimits::default(),
    )?;
    assert_state(&mut restarted, &baseline, &tokens, target)?;
    restarted.with_native_request_inputs(&silence, |engine| {
        let result = engine.generate_in_session(target, request(&tokens, 1))?;
        assert_eq!(result.token_ids, [audio_file_token("world")?]);
        Ok(())
    })?;
    restarted.with_native_request_inputs(&signal, |engine| {
        let result = engine.generate_in_session(target, request(&tokens, 1))?;
        // The real decoder emits tok21 if old silence KV survives this switch.
        assert_eq!(result.token_ids, [audio_file_token("hello")?]);
        Ok(())
    })?;
    Ok(())
}

#[test]
fn conditioned_state_file_active_mismatch_refuses_before_payload_and_retries() -> anyhow::Result<()>
{
    let mut engine = load(&path("onnx_genai_workflows/audio_reasoning_decoder"))?;
    let source = engine.create_session()?;
    let prompt = vec![audio_file_token("hello")?, audio_file_token("tok22")?];
    let silence = audio_file_inputs(-20.0)?;
    let signal = audio_file_inputs(0.0)?;
    let file = engine.with_native_request_inputs(&silence, |engine| {
        engine.generate_in_session(source, request(&prompt, 1))?;
        save(engine, source)
    })?;
    let tokens = engine.native_sessions[&source].tokens.clone();
    let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
    engine.with_native_request_inputs(&signal, |engine| {
        let mut reader = std::io::Cursor::new(file.as_slice());
        let error = engine
            .restore_native_session_state(source, &mut reader, NativeStateFileLimits::default())
            .expect_err("different active conditioning must refuse");
        assert!(format!("{error:#}").contains("conditioning"), "{error:#}");
        let manifest = u64::from_le_bytes(file[40..48].try_into()?);
        assert_eq!(reader.position(), HEADER + manifest);
        assert_state(engine, &before, &tokens, source)
    })?;
    engine.with_native_request_inputs(&silence, |engine| {
        engine.restore_native_session_state(
            source,
            &mut file.as_slice(),
            NativeStateFileLimits::default(),
        )?;
        let result = engine.generate_in_session(source, request(&tokens, 1))?;
        assert_eq!(result.token_ids, [audio_file_token("world")?]);
        Ok(())
    })?;
    Ok(())
}

#[test]
fn state_file_cross_restart_preserves_kv_hidden_pending_token_and_continuation()
-> anyhow::Result<()> {
    for fixture in [
        "tiny-native-engine",
        "tiny-native-scalar-gqa",
        "tiny-mtp-full",
    ] {
        let root = path(fixture);
        let mut original = load(&root)?;
        let source = original.create_session()?;
        original.generate_in_session(source, request(vec![0], 3))?;
        let tokens = original.native_sessions[&source].tokens.clone();
        let baseline = original.native_session.as_mut().unwrap().snapshot_past()?;
        let file = save(&mut original, source)?;
        let expected = original
            .generate_in_session(source, request(tokens.clone(), 3))?
            .token_ids;
        drop(original);
        let mut restarted = load(&root)?;
        let target = restarted.create_session()?;
        let report = restarted.restore_native_session_state(
            target,
            &mut file.as_slice(),
            NativeStateFileLimits::default(),
        )?;
        assert_eq!(report.bytes, file.len() as u64);
        assert_eq!(report.logical_tokens, tokens.len());
        assert_eq!(report.materialized_tokens, baseline.len);
        assert_state(&mut restarted, &baseline, &tokens, target)?;
        assert_eq!(
            restarted
                .generate_in_session(target, request(tokens, 3))?
                .token_ids,
            expected
        );
    }
    Ok(())
}

#[test]
fn state_file_restores_live_cpu_rows_into_a_smaller_initial_capacity() -> anyhow::Result<()> {
    let root = path("tiny-native-scalar-gqa");
    let mut original = load(&root)?;
    let source = original.create_session()?;
    original.generate_in_session(source, request(vec![0], 6))?;
    let file = save(&mut original, source)?;
    let tokens = original.native_sessions[&source].tokens.clone();
    let baseline = original.native_session.as_mut().unwrap().snapshot_past()?;
    let expected = original
        .generate_in_session(source, request(tokens.clone(), 2))?
        .token_ids;
    drop(original);
    let mut restarted = load(&root)?;
    let native = restarted.native_session.as_mut().unwrap();
    native.cpu_kv = cpu::DecodeCpuKvState::new(
        &mut native.session,
        &native.present_to_past,
        2,
        native.semantic_payload_scope.as_ref(),
    )?;
    assert_eq!(native.cpu_kv.as_ref().unwrap().max_len, 2);
    let target = restarted.create_session()?;
    restarted.restore_native_session_state(
        target,
        &mut file.as_slice(),
        NativeStateFileLimits::default(),
    )?;
    assert!(
        restarted
            .native_session
            .as_ref()
            .unwrap()
            .cpu_kv
            .as_ref()
            .unwrap()
            .max_len
            >= baseline.len
    );
    assert_state(&mut restarted, &baseline, &tokens, target)?;
    assert_eq!(
        restarted
            .generate_in_session(target, request(tokens, 2))?
            .token_ids,
        expected
    );
    Ok(())
}

#[test]
fn state_file_cross_mode_restores_between_inplace_and_host_copy_cpu_kv() -> anyhow::Result<()> {
    let root = path("tiny-native-scalar-gqa");

    // 1. Save from an in-place CPU KV executor, restore into a host-copy executor.
    let mut inplace_engine = load(&root)?;
    assert!(
        inplace_engine
            .native_session
            .as_ref()
            .unwrap()
            .cpu_kv
            .is_some()
    );
    let src = inplace_engine.create_session()?;
    inplace_engine.generate_in_session(src, request(vec![0], 4))?;
    let inplace_file = save(&mut inplace_engine, src)?;
    let tokens = inplace_engine.native_sessions[&src].tokens.clone();
    let expected = inplace_engine
        .generate_in_session(src, request(tokens.clone(), 2))?
        .token_ids;
    drop(inplace_engine);

    let mut copy_engine = load(&root)?;
    copy_engine.native_session.as_mut().unwrap().cpu_kv = None;
    let copy_target = copy_engine.create_session()?;
    copy_engine.restore_native_session_state(
        copy_target,
        &mut inplace_file.as_slice(),
        NativeStateFileLimits::default(),
    )?;
    // 2. Save from the host-copy executor, verify continuation matches, then
    //    restore that host-copy file back into a fresh in-place executor.
    let copy_file = save(&mut copy_engine, copy_target)?;
    assert_eq!(
        copy_engine
            .generate_in_session(copy_target, request(tokens.clone(), 2))?
            .token_ids,
        expected
    );
    drop(copy_engine);

    let mut restored_inplace = load(&root)?;
    assert!(
        restored_inplace
            .native_session
            .as_ref()
            .unwrap()
            .cpu_kv
            .is_some()
    );
    let inplace_target = restored_inplace.create_session()?;
    restored_inplace.restore_native_session_state(
        inplace_target,
        &mut copy_file.as_slice(),
        NativeStateFileLimits::default(),
    )?;
    assert_eq!(
        restored_inplace
            .generate_in_session(inplace_target, request(tokens, 2))?
            .token_ids,
        expected
    );
    Ok(())
}

fn edit_manifest(
    file: &[u8],
    edit: impl FnOnce(&mut serde_json::Value),
) -> anyhow::Result<Vec<u8>> {
    let len = usize::try_from(u64::from_le_bytes(file[40..48].try_into()?))?;
    let mut value = serde_json::from_slice(&file[HEADER as usize..HEADER as usize + len])?;
    edit(&mut value);
    let json = serde_json::to_vec(&value)?;
    let mut result = file[..HEADER as usize].to_vec();
    result[40..48].copy_from_slice(&(json.len() as u64).to_le_bytes());
    // Forge a self-consistent outer length so malformed target contracts reach
    // their typed preflight, rather than only tripping the outer size check.
    let target: NativePastPortableLayout = serde_json::from_value(value["target"].clone())?;
    assert_eq!(value["proposer"]["kind"], "none");
    result[48..56].copy_from_slice(&target.payload_bytes()?.to_le_bytes());
    result.extend(json);
    result.extend_from_slice(&file[HEADER as usize + len..file.len() - 32]);
    let digest = Sha256::digest(&result);
    result.extend_from_slice(&digest);
    Ok(result)
}

#[test]
fn state_file_rejects_corruption_and_forged_layouts_without_touching_live_state()
-> anyhow::Result<()> {
    let mut engine = load(&path("tiny-native-engine"))?;
    let target = engine.create_session()?;
    engine.generate_in_session(target, request(vec![0], 3))?;
    let file = save(&mut engine, target)?;
    let mut candidates = vec![
        (file[..file.len() - 1].to_vec(), "checksum"),
        (
            edit_manifest(&file, |v| {
                v["target"]["past"][0]["dtype"] = serde_json::json!(255)
            })?,
            "dtype",
        ),
        (
            edit_manifest(&file, |v| {
                v["target"]["past"][0]["dtype"] = serde_json::json!(12)
            })?,
            "dtype/rank",
        ),
        (
            edit_manifest(&file, |v| {
                v["target"]["past"][0]["shape"][0] = serde_json::json!(2)
            })?,
            "byte count",
        ),
        (
            edit_manifest(&file, |v| v["target"]["len"] = serde_json::json!(4))?,
            "axis",
        ),
        (
            edit_manifest(&file, |v| v["tokens"][0] = serde_json::json!(u32::MAX))?,
            "vocabulary",
        ),
        (
            edit_manifest(&file, |v| {
                v["extra"] = serde_json::json!(true);
            })?,
            "unknown field",
        ),
        (
            edit_manifest(&file, |v| {
                v["target"]["past"].as_array_mut().unwrap().pop();
            })?,
            "tensor count",
        ),
        (
            edit_manifest(&file, |v| {
                let first = v["target"]["past"][0].clone();
                v["target"]["past"][1] = first;
            })?,
            "duplicated",
        ),
    ];
    let mut checksum = file.clone();
    let last = checksum.len() - 33;
    checksum[last] ^= 1;
    candidates.push((checksum, "checksum mismatch"));
    let mut trailing = file.clone();
    trailing.push(0);
    candidates.push((trailing, "trailing data"));
    let mut magic = file.clone();
    magic[7] ^= 1;
    candidates.push((magic, "magic/version"));
    let mut identity = file.clone();
    identity[8] ^= 1;
    candidates.push((identity, "model identity"));
    let mut length = file.clone();
    length[40..48].copy_from_slice(&u64::MAX.to_le_bytes());
    candidates.push((length, "overflow"));
    let mut payload = file.clone();
    payload[48..56].copy_from_slice(&0_u64.to_le_bytes());
    candidates.push((payload, "payload length"));
    let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let tokens = engine.native_sessions[&target].tokens.clone();
    let stamp = engine.native_access_counter;
    let generation = engine.native_sessions[&target].generation;
    let used = MemoryGovernor::used(engine.governor.memory(), Tier::Host);
    for (candidate, reason) in candidates {
        let error = engine
            .restore_native_session_state(
                target,
                &mut candidate.as_slice(),
                NativeStateFileLimits::default(),
            )
            .unwrap_err();
        assert!(
            format!("{error:#}").contains(reason),
            "expected {reason:?}, got {error:#}"
        );
        assert_state(&mut engine, &baseline, &tokens, target)?;
        assert_eq!(engine.native_sessions[&target].generation, generation);
        assert_eq!(engine.native_access_counter, stamp);
        assert_eq!(
            MemoryGovernor::used(engine.governor.memory(), Tier::Host),
            used
        );
    }
    Ok(())
}

#[test]
fn state_file_enforces_limits_memory_admission_and_opt_in() -> anyhow::Result<()> {
    let mut engine = load(&path("tiny-native-engine"))?;
    let target = engine.create_session()?;
    engine.generate_in_session(target, request(vec![0], 3))?;
    let file = save(&mut engine, target)?;
    let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let tokens = engine.native_sessions[&target].tokens.clone();
    for limits in [
        NativeStateFileLimits {
            max_bytes: 100,
            ..Default::default()
        },
        NativeStateFileLimits {
            max_manifest_bytes: 1,
            ..Default::default()
        },
        NativeStateFileLimits {
            max_tokens: 1,
            ..Default::default()
        },
    ] {
        assert!(
            engine
                .restore_native_session_state(target, &mut file.as_slice(), limits)
                .is_err()
        );
        let mut output = Vec::new();
        assert!(
            engine
                .write_native_session_state(target, &mut output, limits)
                .is_err()
        );
        assert!(
            output.is_empty(),
            "admission failure must precede the first byte"
        );
        assert_state(&mut engine, &baseline, &tokens, target)?;
    }
    let memory = engine.governor.memory().clone();
    let guard = reserve(&memory, engine.governor.snapshot().host_ram.headroom)?;
    let error = engine
        .restore_native_session_state(target, &mut file.as_slice(), Default::default())
        .unwrap_err();
    assert!(format!("{error:#}").contains("complete Native state metadata"));
    assert_eq!(
        engine.native_session.as_ref().unwrap().current_len(),
        baseline.len()
    );
    assert_eq!(
        engine.native_sessions[&target].tokens.as_ref(),
        tokens.as_ref()
    );
    drop(guard);
    // Exact state comparison also deep-copies real descriptors and must obtain
    // its own admission; pressure release does not execute or alter the model.
    assert_state(&mut engine, &baseline, &tokens, target)?;
    let mut disabled = Engine::from_dir(&path("tiny-native-engine"), EngineConfig::default())?;
    let session = disabled.create_session()?;
    disabled.generate_in_session(session, request(vec![0], 1))?;
    assert!(
        disabled
            .write_native_session_state(session, &mut Vec::new(), Default::default())
            .unwrap_err()
            .to_string()
            .contains("native_state_files=Required")
    );
    assert!(
        disabled
            .restore_native_session_state(session, &mut file.as_slice(), Default::default())
            .unwrap_err()
            .to_string()
            .contains("native_state_files=Required")
    );
    Ok(())
}

#[test]
fn state_file_identity_is_fixed_at_load_and_rejects_changed_metadata_after_restart()
-> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    for name in [
        "model.onnx.textproto",
        "tokenizer.json",
        "inference_metadata.yaml",
    ] {
        std::fs::copy(
            path("tiny-native-engine").join(name),
            root.path().join(name),
        )?;
    }
    let mut engine = load(root.path())?;
    let session = engine.create_session()?;
    engine.generate_in_session(session, request(vec![0], 2))?;
    let file = save(&mut engine, session)?;
    let metadata_path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata_path)?)?;
    metadata["model"]["max_sequence_length"] = serde_yaml::Value::from(1000);
    std::fs::write(metadata_path, serde_yaml::to_string(&metadata)?)?;
    assert_eq!(
        save(&mut engine, session)?,
        file,
        "saving must use loaded identity rather than re-read changed files"
    );
    drop(engine);
    let mut restarted = load(root.path())?;
    let target = restarted.create_session()?;
    let error = restarted
        .restore_native_session_state(target, &mut file.as_slice(), Default::default())
        .unwrap_err();
    assert!(error.to_string().contains("model identity"));
    assert_eq!(restarted.session_token_count(target)?, 0);
    Ok(())
}

fn compressed_package() -> anyhow::Result<tempfile::TempDir> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-deepseek-v4-csa");
    let dir = tempfile::tempdir()?;
    for name in ["inference_metadata.yaml", "model.onnx.textproto"] {
        std::fs::copy(source.join(name), dir.path().join(name))?;
    }
    let metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(
        source.join("inference_metadata.yaml"),
    )?)?;
    let count = metadata["package"]["tokenizer"]["vocab_size"]
        .as_u64()
        .context("compressed fixture vocabulary")?;
    let vocabulary: serde_json::Map<String, serde_json::Value> = (0..count)
        .map(|i| (format!("t{i}"), serde_json::json!(i)))
        .collect();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::to_vec(&serde_json::json!({
            "version":"1.0", "truncation":null, "padding":null, "added_tokens":[],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"}, "post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":vocabulary,"unk_token":"t0"}
        }))?,
    )?;
    Ok(dir)
}

#[test]
fn state_file_compressed_records_cursors_and_partial_carries_survive_restart() -> anyhow::Result<()>
{
    let root = compressed_package()?;
    for prompt in [vec![1], vec![1, 2, 3], vec![1, 2, 3, 4, 5, 6, 7]] {
        let mut engine = load(root.path())?;
        let session = engine.create_session()?;
        engine.generate_in_session(session, request(prompt, 1))?;
        let native = engine.native_session.as_ref().unwrap();
        let record = native
            .compressed_state
            .records()
            .next()
            .context("fixture needs compressed record")?;
        let name = record.input.clone();
        let axis = record.sequence_axis;
        let file = save(&mut engine, session)?;
        let tokens = engine.native_sessions[&session].tokens.clone();
        let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let expected = engine
            .generate_in_session(session, request(tokens.clone(), 3))?
            .token_ids;
        drop(engine);
        let mut restarted = load(root.path())?;
        let target = restarted.create_session()?;
        restarted.restore_native_session_state(target, &mut file.as_slice(), Default::default())?;
        assert_state(&mut restarted, &baseline, &tokens, target)?;
        let forged = edit_manifest(&file, |v| {
            let spec = v["target"]["past"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|s| s["name"] == name)
                .unwrap();
            spec["shape"][axis] = serde_json::json!(spec["shape"][axis].as_u64().unwrap() + 1);
            let shape = spec["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap() as usize)
                .collect::<Vec<_>>();
            spec["bytes"] = serde_json::json!(
                bytes(
                    dtype(spec["dtype"].as_u64().unwrap() as u8).unwrap(),
                    &shape
                )
                .unwrap()
            );
        })?;
        let error = restarted
            .restore_native_session_state(target, &mut forged.as_slice(), Default::default())
            .unwrap_err();
        assert!(
            error
                .downcast_ref::<crate::native_decode::CompressedStateTransitionRefusal>()
                .is_some(),
            "{error:#}"
        );
        assert_state(&mut restarted, &baseline, &tokens, target)?;
        assert_eq!(
            restarted
                .generate_in_session(target, request(tokens, 3))?
                .token_ids,
            expected
        );
    }
    Ok(())
}

#[test]
fn state_file_invalid_inplace_binding_is_rejected_before_capacity_or_state_changes()
-> anyhow::Result<()> {
    let mut engine = load(&path("tiny-native-scalar-gqa"))?;
    let session = engine.create_session()?;
    engine.generate_in_session(session, request(vec![0], 3))?;
    let file = save(&mut engine, session)?;
    let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let tokens = engine.native_sessions[&session].tokens.clone();
    let forged = edit_manifest(&file, |v| {
        v["target"]["cpu"][1]["pair"][1] = serde_json::json!("wrong-port")
    })?;
    let error = engine
        .restore_native_session_state(session, &mut forged.as_slice(), Default::default())
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("mismatched ports/dtype/geometry/cursor")
    );
    assert_state(&mut engine, &baseline, &tokens, session)?;
    Ok(())
}

#[test]
fn state_file_writer_io_failure_does_not_change_or_retain_session_state() -> anyhow::Result<()> {
    struct FullDisk;
    impl Write for FullDisk {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("test disk is full"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut engine = load(&path("tiny-native-engine"))?;
    let session = engine.create_session()?;
    engine.generate_in_session(session, request(vec![0], 3))?;
    let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let tokens = engine.native_sessions[&session].tokens.clone();
    let before = MemoryGovernor::used(engine.governor.memory(), Tier::Host);
    let error = engine
        .write_native_session_state(session, &mut FullDisk, Default::default())
        .unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("storage space and permissions") && message.contains("disk is full"),
        "{message}"
    );
    assert_state(&mut engine, &baseline, &tokens, session)?;
    assert_eq!(
        MemoryGovernor::used(engine.governor.memory(), Tier::Host),
        before
    );
    Ok(())
}

#[test]
fn state_file_configuration_requires_native_and_admits_interpreted_cpu() -> anyhow::Result<()> {
    let error = Engine::from_dir(
        &path("tiny-native-engine"),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            native_state_files: crate::NativeStateFilePolicy::Required,
            ..Default::default()
        },
    )
    .err()
    .context("ORT state files must fail before loading a decoder")?;
    assert!(
        error.to_string().contains("requires backend=native"),
        "{error:#}"
    );
    let interpreted = Engine::from_dir(
        &path("onnx_genai_workflows/reranking"),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_state_files: crate::NativeStateFilePolicy::Required,
            ..Default::default()
        },
    )?;
    assert!(
        !interpreted.holds_decode_core(),
        "ordinary interpreted Native CPU participants are now admitted at load"
    );
    Ok(())
}

fn managed_native_file_fixture(
    limit: u64,
) -> anyhow::Result<(
    NativeDecodeSession,
    onnx_runtime_memory_governor::ProcessMemoryManager,
    Arc<onnx_runtime_memory_governor::LedgerGovernor>,
)> {
    use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
    let manager = ProcessMemoryManager::new()?;
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        onnx_runtime_memory_api::DeviceKey::HOST,
        0,
        limit,
        0,
    )));
    let provider = Arc::new(CpuExecutionProvider::initialized_with_resources(
        CpuMemoryResources::default()
            .with_buffer_memory(CpuBufferMemory::governed(&manager, books.clone())?)?,
    )?);
    let original = super::super::tests::tiny_decoder(false);
    let graph = original.graph().clone();
    drop(original);
    let session = InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(onnx_runtime_loader::WeightStore::new()),
        Path::new("."),
        provider,
        None,
    )?;
    let mut native = NativeDecodeSession::from_session_with_io(
        session,
        &super::super::tests::tiny_decoder_io(),
    )?;
    native.bind_semantic_payload_scope(crate::ProcessorAllocationScope::external_host(
        books.clone(),
        &manager,
    )?)?;
    native.state_identity = Some([17; 32]);
    Ok((native, manager, books))
}

#[test]
fn managed_state_file_owned_payload_survives_source_drop_and_pressure_retry() -> anyhow::Result<()>
{
    let limit = 1024 * 1024;
    let (mut native, manager, books) = managed_native_file_fixture(limit)?;
    let _ = native.decode(&[2, 3], 0)?;
    let allocator = native.session.host_tensor_allocator()?;
    let snapshot = native.snapshot_past()?;
    for tensor in snapshot.past.values() {
        assert_eq!(tensor.to_vec_f32(), vec![2., 3.]);
    }
    let mut file = Vec::new();
    let layout = snapshot.portable_layout(NativeStateFileLimits::default(), books.as_ref())?;
    snapshot.write_portable_payload(&layout, &mut file)?;
    drop(layout);
    let before = native.snapshot_past()?;
    let used = books.used(Tier::Host);
    let blocker = allocator.array::<u8>(usize::try_from(limit - used - 1)?)?;
    let mut input = std::io::Cursor::new(file.as_slice());
    let refused = read_target_payload(&native, &snapshot, &mut input, books.as_ref());
    assert_eq!(
        input.position(),
        0,
        "refused target layout/proof admission must precede every payload byte"
    );
    let mut refused_output = Vec::new();
    let refused_write = snapshot
        .portable_layout(NativeStateFileLimits::default(), books.as_ref())
        .and_then(|layout| snapshot.write_portable_payload(&layout, &mut refused_output));
    assert!(refused_write.is_err());
    assert!(
        refused_output.is_empty(),
        "refused serialization admission must not publish a partial file"
    );
    assert!(
        refused.is_err(),
        "state file read must refuse exhausted actual Host authority"
    );
    assert_eq!(native.current_len(), 2);
    assert!(
        native.snapshot_past().is_err(),
        "snapshot copy must also require real additional headroom"
    );
    assert_eq!(native.past.len(), before.past.len());
    for (name, tensor) in &native.past {
        assert_eq!(tensor.as_bytes(), before.past[name].as_bytes());
    }
    drop(blocker);
    let decoded = read_target_payload(&native, &snapshot, &mut file.as_slice(), books.as_ref())?;
    assert_eq!(decoded.state.len, 2);
    for tensor in decoded.state.past.values() {
        assert_eq!(tensor.to_vec_f32(), vec![2., 3.]);
    }
    native.restore_past_snapshot(&decoded.state)?;
    let _ = native.decode(&[5], 2)?;
    for tensor in native.past.values() {
        assert_eq!(tensor.to_vec_f32(), vec![2., 3., 5.]);
    }
    drop(before);
    drop(snapshot);
    drop(allocator);
    drop(native);
    assert!(
        manager.process_used(Tier::Host) > 0,
        "decoded tensor backing must retain its real manager owner after source session drop"
    );
    for tensor in decoded.state.past.values() {
        assert_eq!(tensor.to_vec_f32(), vec![2., 3.]);
    }
    drop(decoded);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert!(manager.snapshot()?.allocations.is_empty());
    Ok(())
}

#[test]
fn managed_cpu_snapshot_and_growth_admit_contiguous_live_rows_before_copy() -> anyhow::Result<()> {
    let limit = 4096;
    let (native, manager, books) = managed_native_file_fixture(limit)?;
    let allocator = native.session.host_tensor_allocator()?;
    let mut binding = native.session.allocate_device_binding(
        "past_key_values.0.key",
        Some("present.0.key"),
        DataType::Float32,
        vec![1, 2, 8, 2],
        vec![1, 2, 2, 2],
    )?;
    let mut expected = vec![0u8; 128];
    for (block, values) in [[1f32, 2., 3., 4.], [11., 12., 13., 14.]]
        .iter()
        .enumerate()
    {
        for (index, value) in values.iter().enumerate() {
            expected[block * 64 + index * 4..block * 64 + (index + 1) * 4]
                .copy_from_slice(&value.to_le_bytes());
        }
    }
    binding.write_bytes(0, &expected)?;
    let mut state = DecodeCpuKvState::from_parts_for_test(
        vec![binding],
        vec![("present.0.key".into(), "past_key_values.0.key".into())],
        8,
        2,
    );
    let used = books.used(Tier::Host);
    let empty = cpu::CpuKvSnapshotRows::new(&allocator, 2, 0)?;
    assert_eq!(books.used(Tier::Host), used);
    let empty_row: &[u8] = &[];
    assert_eq!(empty.iter().collect::<Vec<_>>(), vec![empty_row, empty_row]);
    drop(empty);
    let blocker = allocator.array::<u8>(usize::try_from(limit - used - 1)?)?;
    let transfers = state.binding_for_test(0).transfer_stats();
    assert!(
        state
            .snapshot(&allocator, super::NativeSnapshotPurpose::Independent)
            .is_err()
    );
    assert_eq!(
        state.binding_for_test(0).transfer_stats(),
        transfers,
        "snapshot must admit destination before any source copy"
    );
    assert_eq!(state.binding_for_test(0).read_bytes()?, expected);
    drop(blocker);
    let snapshot = state.snapshot(&allocator, super::NativeSnapshotPurpose::Independent)?;
    assert_eq!(
        snapshot.entries[0].rows.iter().collect::<Vec<_>>(),
        vec![&expected[..16], &expected[64..80]]
    );
    // Old cache, live staging and replacement must all fit simultaneously.
    let used = books.used(Tier::Host);
    let blocker = allocator.array::<u8>(usize::try_from(limit - used - (32 + 256 - 1))?)?;
    assert!(state.grow_to(&native.session, 16, 2).is_err());
    assert_eq!(state.max_len, 8);
    assert_eq!(state.binding_for_test(0).read_bytes()?, expected);
    drop(blocker);
    state.grow_to(&native.session, 16, 2)?;
    state.restore_snapshot(&snapshot)?;
    let restored = state.snapshot(&allocator, super::NativeSnapshotPurpose::Independent)?;
    assert_eq!(restored.logical_len, snapshot.logical_len);
    assert_eq!(restored.entries[0].rows, snapshot.entries[0].rows);
    drop(restored);
    drop(snapshot);
    drop(state);
    drop(allocator);
    drop(native);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert!(manager.snapshot()?.allocations.is_empty());
    Ok(())
}

struct TargetPayload {
    state: NativePastSnapshot,
}
fn read_target_payload(
    native: &NativeDecodeSession,
    source: &NativePastSnapshot,
    reader: &mut impl std::io::Read,
    memory: &dyn onnx_runtime_memory_governor::MemoryGovernor,
) -> anyhow::Result<TargetPayload> {
    let limits = NativeStateFileLimits::default();
    let layout = source.portable_layout(limits, memory)?;
    let proof = native.validate_portable_layout(layout, limits, memory)?;
    let raw_metadata = Arc::new(memory.reserve(
        Tier::Host,
        0,
        crate::engine::Holder::NativeSessionSnapshot.role(),
        crate::engine::Holder::NativeSessionSnapshot.id(),
    )?);
    let publication = crate::native_file_publication::NativeFilePublication::new(
        native.semantic_payload_scope()?,
    );
    let state = native.read_portable_payload(
        proof,
        reader,
        memory,
        raw_metadata,
        publication.read_lease(),
    )?;
    publication.commit();
    Ok(TargetPayload { state })
}

#[test]
fn complete_file_capture_restore_replaces_legacy_quota_and_keeps_imported_metadata_until_last_owner()
-> anyhow::Result<()> {
    let mut engine = load(&path("tiny-native-engine"))?;
    let id = engine.create_session()?;
    engine.generate_in_session(id, request([0], 3))?;
    let file = save(&mut engine, id)?;
    engine.restore_native_session_state(id, &mut file.as_slice(), Default::default())?;
    let books = engine.governor.memory().clone();
    let parsed = std::sync::Arc::downgrade(
        &engine
            .native_session
            .as_ref()
            .unwrap()
            .snapshot_funding
            .as_ref()
            .unwrap()
            ._read
            .as_ref()
            .unwrap()
            ._parsed_metadata,
    );
    let mut steady = None;
    for _ in 0..8 {
        let capsule = engine.capture_native_session(id)?;
        engine.restore_native_session(id, capsule)?;
        let used = MemoryGovernor::used(&books, Tier::Host);
        if let Some(expected) = steady {
            assert_eq!(
                used, expected,
                "repeated complete capture/restore must replace legacy quota instead of retaining an operation-history chain"
            );
        } else {
            steady = Some(used);
        }
        assert!(
            parsed.upgrade().is_some(),
            "fresh copied capsules retain independently shared imported metadata grants"
        );
    }
    drop(file);
    drop(engine);
    assert!(
        parsed.upgrade().is_none(),
        "the last target owner must refund its parsed metadata grant"
    );
    assert_eq!(MemoryGovernor::used(&books, Tier::Host), 0);
    Ok(())
}

#[test]
fn snapshot_funding_alias_retains_major_lease_without_wrapper_credits() -> anyhow::Result<()> {
    let mut engine = load(&path("tiny-native-engine"))?;
    let id = engine.create_session()?;
    engine.generate_in_session(id, request([0], 3))?;
    let capsule = engine.capture_native_session(id)?;
    engine.restore_native_session(id, capsule)?;
    let owner = engine
        .native_session
        .as_ref()
        .unwrap()
        .snapshot_funding
        .as_ref()
        .unwrap()
        .clone();
    let alias = owner.clone();
    assert!(Arc::ptr_eq(&owner.backing, &alias.backing));
    let backing = Arc::downgrade(&owner.backing);
    let lease = Arc::downgrade(owner._legacy_snapshot_quota.as_ref().unwrap());
    drop(engine);
    assert!(lease.upgrade().is_some());
    drop(owner);
    assert!(backing.upgrade().is_some());
    assert!(lease.upgrade().is_some());
    drop(alias);
    assert!(backing.upgrade().is_none());
    assert!(
        lease.upgrade().is_none(),
        "the last actual funding owner releases the major snapshot lease"
    );
    Ok(())
}
