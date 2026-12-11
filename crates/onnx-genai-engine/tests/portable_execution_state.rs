//! Complete portable execution state, including semantic kernel progression.
#![cfg(feature = "native-backend")]

use onnx_genai_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, NativeDecodeDevice,
    NativeStateFileLimits, NativeStateFilePolicy,
};
use std::{io::Cursor, path::Path};

fn engine() -> anyhow::Result<Engine> {
    Engine::from_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-random-state"),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            native_state_files: NativeStateFilePolicy::Required,
            ..Default::default()
        },
    )
}

fn request() -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 1;
    request.options.temperature = 0.0;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request
}

#[test]
fn seeded_native_progression_matches_independent_counter_oracle_before_restore()
-> anyhow::Result<()> {
    let mut engine = engine()?;
    let session = engine.create_session()?;
    // Independent Python counter permutation, recorded with the fixture. This
    // control distinguishes a broken decoder/oracle from a broken restore.
    for (step, expected) in [0, 1, 0, 1, 0, 0, 0, 0, 0, 1].into_iter().enumerate() {
        let actual = engine.generate_in_session(session, request())?;
        assert_eq!(&*actual.token_ids, &[expected], "seeded forward {step}");
    }
    Ok(())
}

#[test]
fn native_state_file_restores_seeded_kernel_progression_in_a_fresh_worker() -> anyhow::Result<()> {
    let mut source = engine()?;
    let session = source.create_session()?;
    assert_eq!(
        &*source.generate_in_session(session, request())?.token_ids,
        &[0]
    );
    let mut file = Vec::new();
    source.write_native_session_state(session, &mut file, NativeStateFileLimits::default())?;
    let expected = source.generate_in_session(session, request())?;
    assert_eq!(
        &*expected.token_ids,
        &[1],
        "independent seeded logits pair1"
    );

    let mut destination = engine()?;
    let target = destination.create_session()?;
    destination.restore_native_session_state(
        target,
        &mut Cursor::new(file),
        NativeStateFileLimits::default(),
    )?;
    let actual = destination.generate_in_session(target, request())?;
    assert_eq!(
        actual.token_ids, expected.token_ids,
        "fresh-worker restore must resume kernel progression, not just KV/history"
    );
    Ok(())
}

#[test]
fn native_snapshot_restores_seeded_kernel_progression_after_same_worker_execution()
-> anyhow::Result<()> {
    let mut engine = engine()?;
    let session = engine.create_session()?;
    assert_eq!(
        &*engine.generate_in_session(session, request())?.token_ids,
        &[0]
    );
    let saved = engine.capture_native_session(session)?;
    let expected = engine.generate_in_session(session, request())?;
    assert_eq!(
        &*expected.token_ids,
        &[1],
        "independent seeded logits pair1"
    );
    engine.restore_native_session(session, saved)?;
    let actual = engine.generate_in_session(session, request())?;
    assert_eq!(
        actual.token_ids, expected.token_ids,
        "in-memory restore must rewind physical kernel progression"
    );
    Ok(())
}

#[test]
fn empty_slot_file_restores_initial_kernel_state_after_live_progress() -> anyhow::Result<()> {
    let mut engine = engine()?;
    let mut initial = Vec::new();
    engine.write_native_slot_state(&mut initial, NativeStateFileLimits::default())?;
    assert_eq!(&*engine.generate(request())?.token_ids, &[0]);
    assert_eq!(&*engine.generate(request())?.token_ids, &[1]);
    engine
        .restore_native_slot_state(&mut Cursor::new(initial), NativeStateFileLimits::default())?;
    assert_eq!(engine.native_slot_state().unwrap().materialized_tokens, 0);
    assert_eq!(&*engine.generate(request())?.token_ids, &[0]);
    Ok(())
}
#[test]
fn corrupt_file_refusal_preserves_live_kernel_progress_and_valid_retry() -> anyhow::Result<()> {
    let mut engine = engine()?;
    let session = engine.create_session()?;
    assert_eq!(
        &*engine.generate_in_session(session, request())?.token_ids,
        &[0]
    );
    let mut file = Vec::new();
    engine.write_native_session_state(session, &mut file, NativeStateFileLimits::default())?;
    let mut corrupt = file.clone();
    *corrupt.last_mut().unwrap() ^= 1;
    let error = engine
        .restore_native_session_state(
            session,
            &mut Cursor::new(corrupt),
            NativeStateFileLimits::default(),
        )
        .expect_err("corrupt checksum must fail before live-state writes");
    assert!(
        format!("{error:#}").contains("checksum mismatch"),
        "{error:#}"
    );
    assert_eq!(
        &*engine.generate_in_session(session, request())?.token_ids,
        &[1]
    );
    engine.restore_native_session_state(
        session,
        &mut Cursor::new(file),
        NativeStateFileLimits::default(),
    )?;
    assert_eq!(
        &*engine.generate_in_session(session, request())?.token_ids,
        &[1]
    );
    Ok(())
}

#[test]
fn failed_forward_restores_kernel_progress_for_cold_and_prefix_preserving_turns()
-> anyhow::Result<()> {
    for warm in [false, true] {
        let mut engine = engine()?;
        let session = engine.create_session()?;
        if warm {
            assert_eq!(
                &*engine.generate_in_session(session, request())?.token_ids,
                &[0]
            );
        }
        let before = engine.session_token_count(session)?;
        let mut next = request();
        if warm {
            next.prompt = GeneratePrompt::TokenIds(vec![0, 0, 0]);
        }
        let control = onnx_genai_engine::GenerationControl::new().with_checkpoint(|boundary| {
            if boundary == onnx_genai_engine::GenerationBoundary::AfterDecoderForward {
                anyhow::bail!("injected post-forward precommit failure");
            }
            Ok(())
        });
        let error = engine
            .generate_in_session_with_control_callbacks(session, next.clone(), control, None, None)
            .expect_err("injected checkpoint must abort after a real forward");
        assert!(
            format!("{error:#}").contains("injected post-forward precommit failure"),
            "{error:#}"
        );
        assert_eq!(engine.session_token_count(session)?, before);
        assert_eq!(
            &*engine.generate_in_session(session, next)?.token_ids,
            &[if warm { 1 } else { 0 }],
            "aborted turn must not consume semantic random progress (warm={warm})"
        );
    }
    Ok(())
}

#[test]
fn foreign_missing_and_duplicate_node_manifest_refuse_before_payload_and_retry()
-> anyhow::Result<()> {
    use sha2::{Digest, Sha256};
    let mut engine = engine()?;
    let session = engine.create_session()?;
    assert_eq!(
        &*engine.generate_in_session(session, request())?.token_ids,
        &[0]
    );
    let mut original = Vec::new();
    engine.write_native_session_state(session, &mut original, NativeStateFileLimits::default())?;
    let old_len = u64::from_le_bytes(original[40..48].try_into()?) as usize;
    let original_manifest: serde_json::Value = serde_json::from_slice(&original[56..56 + old_len])?;
    assert_eq!(&original[..8], b"NXRTNC01");
    let node_bytes = |manifest: &serde_json::Value| -> u64 {
        manifest["target"]["node_states"]
            .as_array()
            .expect("the complete target manifest carries its semantic inventory")
            .iter()
            .map(|node| {
                node["bytes"]
                    .as_u64()
                    .expect("authored node payload length")
            })
            .try_fold(0u64, u64::checked_add)
            .expect("fixture node payload inventory fits u64")
    };
    let original_node_bytes = node_bytes(&original_manifest);
    let original_payload_bytes = u64::from_le_bytes(original[48..56].try_into()?);
    for mutation in ["schema", "node", "missing", "duplicate"] {
        let mut manifest = original_manifest.clone();
        match mutation {
            "schema" => {
                manifest["target"]["node_states"][0]["schema"] =
                    serde_json::json!("foreign/codec/v99")
            }
            "node" => manifest["target"]["node_states"][0]["node"] = serde_json::json!(u32::MAX),
            "missing" => manifest["target"]["node_states"] = serde_json::json!([]),
            "duplicate" => {
                let duplicate = manifest["target"]["node_states"][0].clone();
                manifest["target"]["node_states"]
                    .as_array_mut()
                    .unwrap()
                    .push(duplicate);
            }
            _ => unreachable!(),
        }
        let json = serde_json::to_vec(&manifest)?;
        let mut file = original[..56].to_vec();
        file[40..48].copy_from_slice(&(json.len() as u64).to_le_bytes());
        // Keep the complete header consistent with the tampered layout so the
        // rejection proves semantic inventory validation, before payload I/O.
        let declared_payload = original_payload_bytes
            .checked_sub(original_node_bytes)
            .and_then(|bytes| bytes.checked_add(node_bytes(&manifest)))
            .expect("fixture payload size fits the complete frame header");
        file[48..56].copy_from_slice(&declared_payload.to_le_bytes());
        file.extend_from_slice(&json);
        file.extend_from_slice(&original[56 + old_len..original.len() - 32]);
        let checksum = Sha256::digest(&file);
        file.extend_from_slice(&checksum);
        let mut input = Cursor::new(file);
        let error = engine
            .restore_native_session_state(session, &mut input, NativeStateFileLimits::default())
            .expect_err("invalid semantic inventory must be refused");
        assert!(
            format!("{error:#}").contains("semantic"),
            "{mutation}: {error:#}"
        );
        assert_eq!(
            input.position(),
            56 + json.len() as u64,
            "{mutation}: refusal must precede tensor/node payload reads"
        );
        let mut after = Vec::new();
        engine.write_native_session_state(session, &mut after, NativeStateFileLimits::default())?;
        assert_eq!(
            after, original,
            "{mutation}: refusal must preserve the exact executable state"
        );
    }
    assert_eq!(
        &*engine.generate_in_session(session, request())?.token_ids,
        &[1]
    );
    engine.restore_native_session_state(
        session,
        &mut Cursor::new(original),
        NativeStateFileLimits::default(),
    )?;
    assert_eq!(
        &*engine.generate_in_session(session, request())?.token_ids,
        &[1]
    );
    Ok(())
}

#[test]
fn named_sessions_isolate_kernel_progress_and_reset_only_the_selected_owner() -> anyhow::Result<()>
{
    let mut engine = engine()?;
    let a = engine.create_session()?;
    let b = engine.create_session()?;
    assert_eq!(&*engine.generate_in_session(a, request())?.token_ids, &[0]);
    assert_eq!(
        &*engine.generate_in_session(b, request())?.token_ids,
        &[0],
        "new owner starts at its declared initial kernel state"
    );
    assert_eq!(
        &*engine.generate_in_session(a, request())?.token_ids,
        &[1],
        "returning owner resumes its kernel state without replay drift"
    );
    engine.reset_session(a)?;
    assert_eq!(
        &*engine.generate_in_session(b, request())?.token_ids,
        &[1],
        "resetting a must preserve b"
    );
    assert_eq!(
        &*engine.generate_in_session(a, request())?.token_ids,
        &[0],
        "explicit owner reset restores its declared initial state"
    );
    Ok(())
}

#[test]
fn restoring_a_file_for_one_owner_preserves_the_other_active_owner() -> anyhow::Result<()> {
    let mut engine = engine()?;
    let a = engine.create_session()?;
    let b = engine.create_session()?;
    assert_eq!(&*engine.generate_in_session(a, request())?.token_ids, &[0]);
    let mut saved = Vec::new();
    engine.write_native_session_state(a, &mut saved, NativeStateFileLimits::default())?;
    assert_eq!(&*engine.generate_in_session(b, request())?.token_ids, &[0]);
    engine.restore_native_session_state(
        a,
        &mut Cursor::new(saved),
        NativeStateFileLimits::default(),
    )?;
    assert_eq!(
        &*engine.generate_in_session(b, request())?.token_ids,
        &[1],
        "restoring A must retain B's executable boundary"
    );
    assert_eq!(&*engine.generate_in_session(a, request())?.token_ids, &[1]);
    Ok(())
}

fn nested_package() -> anyhow::Result<tempfile::TempDir> {
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-random-state");
    let temporary = tempfile::tempdir()?;
    for item in std::fs::read_dir(&source)? {
        let item = item?;
        if item.file_type()?.is_file() {
            std::fs::copy(item.path(), temporary.path().join(item.file_name()))?;
        }
    }
    let model = temporary.path().join("model.onnx.textproto");
    let mut text = std::fs::read_to_string(&model)?.replace("\r\n", "\n");
    let start = text
        .find("  node {\n    output: \"logits\"\n    name: \"semantic-random-stream\"")
        .expect("the authored fixture has one explicit logits stream");
    let mut depth = 0;
    let mut end = None;
    for (offset, character) in text[start..].char_indices() {
        if character == '{' {
            depth += 1;
        }
        if character == '}' {
            depth -= 1;
            if depth == 0 {
                end = Some(start + offset + 1);
                break;
            }
        }
    }
    let random_body = |name: &str| {
        format!(
            r#"
      name: "{name}"
      node {{ output: "branch_logits" name: "same-leaf-stream" op_type: "RandomUniform"
        attribute {{ name: "dtype" i: 1 type: INT }}
        attribute {{ name: "seed" f: 7.0 type: FLOAT }}
        attribute {{ name: "shape" ints: 1 ints: 1 ints: 2 type: INTS }}
      }}
      output {{ name: "branch_logits" type {{ tensor_type {{ elem_type: 1 shape {{ dim {{ dim_value: 1 }} dim {{ dim_value: 1 }} dim {{ dim_value: 2 }} }} }} }} }}
    "#
        )
    };
    let replacement = format!(
        r#"
  node {{ input: "input_ids" output: "selected_sum" op_type: "ReduceSum" attribute {{ name: "keepdims" i: 0 type: INT }} }}
  node {{ input: "selected_sum" output: "selected_branch" op_type: "Cast" attribute {{ name: "to" i: 9 type: INT }} }}
  node {{ input: "selected_branch" output: "logits" name: "nested-logits-stream" op_type: "If"
    attribute {{ name: "then_branch" type: GRAPH g {{ {} }} }}
    attribute {{ name: "else_branch" type: GRAPH g {{ {} }} }}
  }}
    "#,
        random_body("positive-input"),
        random_body("zero-input")
    );
    text.replace_range(start..end.expect("balanced authored node"), &replacement);
    std::fs::write(model, text)?;
    Ok(temporary)
}
fn package_engine(path: &Path) -> anyhow::Result<Engine> {
    Engine::from_dir(
        path,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            native_state_files: NativeStateFilePolicy::Required,
            ..Default::default()
        },
    )
}
#[test]
fn native_nested_if_file_preserves_executed_and_unseen_branch_paths() -> anyhow::Result<()> {
    use sha2::{Digest, Sha256};
    let package = nested_package()?;
    let mut source = package_engine(package.path())?;
    let original_owner = source.create_session()?;
    assert_eq!(
        &*source
            .generate_in_session(original_owner, request())?
            .token_ids,
        &[0]
    );
    let mut saved = Vec::new();
    source.write_native_session_state(
        original_owner,
        &mut saved,
        NativeStateFileLimits::default(),
    )?;
    let length = u64::from_le_bytes(saved[40..48].try_into()?) as usize;
    let manifest: serde_json::Value = serde_json::from_slice(&saved[56..56 + length])?;
    assert_eq!(&saved[..8], b"NXRTNC01");
    let states = manifest["target"]["node_states"].as_array().unwrap();
    assert_eq!(
        states.len(),
        2,
        "include the unseen branch before its first execution"
    );
    assert_eq!(
        states[0]["node"], states[1]["node"],
        "authored leaf ids collide"
    );
    assert_ne!(
        states[0]["graphs"], states[1]["graphs"],
        "lexical scopes distinguish the two codecs"
    );
    let mut target = package_engine(package.path())?;
    let owner = target.create_session()?;
    target.restore_native_session_state(
        owner,
        &mut Cursor::new(saved.clone()),
        NativeStateFileLimits::default(),
    )?;
    for mutation in ["attribute", "index"] {
        let mut wrong = manifest.clone();
        if mutation == "attribute" {
            wrong["target"]["node_states"][0]["graphs"][0]["attribute"] =
                manifest["target"]["node_states"][1]["graphs"][0]["attribute"].clone();
        } else {
            wrong["target"]["node_states"][0]["graphs"][0]["index"] = serde_json::json!(0);
        }
        let json = serde_json::to_vec(&wrong)?;
        let mut file = saved[..56].to_vec();
        file[40..48].copy_from_slice(&(json.len() as u64).to_le_bytes());
        file.extend_from_slice(&json);
        file.extend_from_slice(&saved[56 + length..saved.len() - 32]);
        let digest = Sha256::digest(&file);
        file.extend_from_slice(&digest);
        let mut reader = Cursor::new(file);
        let error = target
            .restore_native_session_state(owner, &mut reader, NativeStateFileLimits::default())
            .expect_err("wrong lexical graph path must fail before payload reads");
        assert!(
            format!("{error:#}").contains("semantic node/schema mismatch"),
            "{error:#}"
        );
        assert_eq!(reader.position(), 56 + json.len() as u64);
        let mut after = Vec::new();
        target.write_native_session_state(owner, &mut after, NativeStateFileLimits::default())?;
        assert_eq!(after, saved, "refusal preserves the exact nested state");
    }
    let mut then = request();
    then.prompt = GeneratePrompt::TokenIds(vec![1]);
    assert_eq!(
        &*target.generate_in_session(owner, then)?.token_ids,
        &[0],
        "unseen branch starts at its own initial counter"
    );
    assert_eq!(
        &*target.generate_in_session(owner, request())?.token_ids,
        &[1],
        "executed branch resumes its saved counter"
    );
    Ok(())
}
