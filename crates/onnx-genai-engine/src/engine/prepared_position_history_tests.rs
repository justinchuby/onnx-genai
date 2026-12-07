// Full actual replacement-state transaction tests; the cold frontend wrapper
// separately covers ordinary whole/cache/reset/cap and portable history bytes.
fn assert_real_position_snapshot(
    snapshot: &crate::native_decode::NativePastSnapshot,
    expected: &[i32],
) {
    let contents = snapshot.host_contents();
    let (shape, dtype, bytes) = contents
        .get("past_position_history")
        .expect("actual declared global history owner");
    assert_eq!(*dtype, DataType::Int32);
    assert_eq!(shape, &vec![1, expected.len()]);
    assert_eq!(
        bytes,
        &expected
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    );
    assert!(
        snapshot.cpu_kv_snapshot().is_none(),
        "replacement coordinates must not use a KV-only inplace/mirror snapshot"
    );
    assert_eq!(snapshot.len(), expected.len());
}
fn assert_same_complete_position_snapshot(
    actual: &crate::native_decode::NativePastSnapshot,
    expected: &crate::native_decode::NativePastSnapshot,
) {
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.host_contents(), expected.host_contents());
    assert_eq!(actual.cpu_kv_snapshot(), expected.cpu_kv_snapshot());
    assert_eq!(actual.semantic_contents(), expected.semantic_contents());
}
#[test]
fn original_position_history_native_full_snapshot_fork_foreign_authority_and_partial_rewind_refusal()
-> anyhow::Result<()> {
    let source = dense_frontend_engine_source::MptSource::cohorts().remove(1);
    let root = tempfile::tempdir()?;
    let path = root.path().join("position-source.gguf");
    std::fs::write(&path, source.bytes_with_tokenizer())?;
    let mut policy = config();
    policy.context_limit = std::num::NonZeroUsize::new(6);
    let provider: Arc<dyn crate::MemoryAuthorityProvider> = SharedImportAuthority::new();
    let prepared = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider.clone()),
        ModelLoadControl::uncancelled(),
    )?;
    let foreign: Arc<dyn crate::MemoryAuthorityProvider> = SharedImportAuthority::new();
    let error = Engine::from_prepared_with_memory_authority_provider(
        prepared.clone(),
        policy.clone(),
        foreign,
    )
    .err()
    .expect("foreign actual Host authority must refuse");
    assert!(
        format!("{error:#}").contains("different Host/process authority"),
        "{error:#}"
    );
    let mut primary = Engine::from_prepared_with_memory_authority_provider(
        prepared.clone(),
        policy.clone(),
        provider.clone(),
    )?;
    let mut fork =
        Engine::from_prepared_with_memory_authority_provider(prepared, policy, provider)?;
    // Real source inputs near Int32 max; state records coordinates, not indices.
    let positions = [i32::MAX - 3, i32::MAX - 2];
    let routed = onnx_runtime_session::Tensor::from_i64(
        &[1, 2],
        &positions.iter().map(|v| i64::from(*v)).collect::<Vec<_>>(),
    )?;
    let logits = primary
        .native_decode_session_mut()
        .unwrap()
        .decode_with_step_inputs(&[0, 1], 0, &[("position_ids".into(), routed)])?;
    let expected = source.reference_positions(&[0, 1], &positions, None);
    let actual = logits.iter().flatten().copied().collect::<Vec<_>>();
    for (i, (&a, &e)) in actual.iter().zip(&expected.floats["logits"]).enumerate() {
        assert!(
            a.is_finite() && (a - e).abs() <= 0.00015 * (1. + e.abs()),
            "near-limit prefill logits[{i}] actual={a} expected={e}"
        );
    }
    assert_eq!(actual.len(), expected.floats["logits"].len());
    let baseline = primary
        .native_decode_session_mut()
        .unwrap()
        .snapshot_past()?;
    assert_real_position_snapshot(&baseline, &positions);
    let step =
        || onnx_runtime_session::Tensor::from_i64(&[1, 1], &[i64::from(i32::MAX - 1)]).unwrap();
    let first = primary
        .native_decode_session_mut()
        .unwrap()
        .decode_with_step_inputs(&[2], 2, &[("position_ids".into(), step())])?;
    let complete = primary
        .native_decode_session_mut()
        .unwrap()
        .snapshot_past()?;
    assert_real_position_snapshot(&complete, &[positions[0], positions[1], i32::MAX - 1]);
    let error = primary
        .native_decode_session_mut()
        .unwrap()
        .rewind(1)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("whole replacement state"),
        "{error:#}"
    );
    assert_same_complete_position_snapshot(
        &primary
            .native_decode_session_mut()
            .unwrap()
            .snapshot_past()?,
        &complete,
    );
    primary
        .native_decode_session_mut()
        .unwrap()
        .restore_past_snapshot(&baseline)?;
    assert_same_complete_position_snapshot(
        &primary
            .native_decode_session_mut()
            .unwrap()
            .snapshot_past()?,
        &baseline,
    );
    let replay = primary
        .native_decode_session_mut()
        .unwrap()
        .decode_with_step_inputs(&[2], 2, &[("position_ids".into(), step())])?;
    assert_eq!(replay, first);
    fork.native_decode_session_mut()
        .unwrap()
        .restore_past_snapshot(&baseline)?;
    assert_same_complete_position_snapshot(
        &fork.native_decode_session_mut().unwrap().snapshot_past()?,
        &baseline,
    );
    let branch = fork
        .native_decode_session_mut()
        .unwrap()
        .decode_with_step_inputs(&[3], 2, &[("position_ids".into(), step())])?;
    assert_ne!(
        branch, first,
        "actual fork token must affect its own graph outputs"
    );
    assert_same_complete_position_snapshot(
        &primary
            .native_decode_session_mut()
            .unwrap()
            .snapshot_past()?,
        &complete,
    );
    assert_real_position_snapshot(
        &fork.native_decode_session_mut().unwrap().snapshot_past()?,
        &[positions[0], positions[1], i32::MAX - 1],
    );
    assert_eq!(
        std::fs::read_dir(root.path())?.count(),
        1,
        "no generated model artifacts"
    );
    Ok(())
}
#[test]
fn original_position_history_native_post_forward_cancel_restores_all_state_and_preserves_complete_history()
-> anyhow::Result<()> {
    let source = dense_frontend_engine_source::MptSource::cohorts().remove(1);
    let root = tempfile::tempdir()?;
    let path = root.path().join("position-source.gguf");
    std::fs::write(&path, source.bytes_with_tokenizer())?;
    let mut policy = config();
    // Named requests append carried conversation; retain room for a second turn.
    policy.context_limit = std::num::NonZeroUsize::new(19);
    let prepared =
        Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())?;
    let mut engine = Engine::from_prepared(prepared.clone(), policy.clone())?;
    let options = crate::GenerateOptions {
        max_new_tokens: 2,
        greedy: true,
        stop_on_eos: false,
        ..Default::default()
    };
    let request = |tokens: Vec<u32>| crate::GenerateRequest {
        prompt: crate::GeneratePrompt::TokenIds(tokens),
        options: options.clone(),
    };
    let session = engine.create_session()?;
    let first = engine.generate_in_session(session, request(vec![0, 1]))?;
    assert_eq!(first.token_ids.len(), 2);
    assert_eq!(first.prefix_cache_hit_len, 0);
    let baseline = engine
        .native_decode_session_mut()
        .unwrap()
        .snapshot_past()?;
    assert_real_position_snapshot(&baseline, &[0, 1, 2]);
    let before_forwards = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let before_count = before_forwards.clone();
    let before_control =
        crate::pipeline::GenerationControl::new().with_checkpoint(move |boundary| {
            if boundary == crate::pipeline::GenerationBoundary::AfterDecoderForward {
                before_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            if boundary == crate::pipeline::GenerationBoundary::BeforeWorkflowNode {
                anyhow::bail!("cancel position history before actual workflow execution");
            }
            Ok(())
        });
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            request(vec![3, 4]),
            before_control,
            None,
            None,
        )
        .expect_err("pre-workflow cancellation must refuse before a Native forward");
    assert!(
        format!("{error:#}").contains("cancel position history before actual workflow execution"),
        "{error:#}"
    );
    assert_eq!(before_forwards.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert_same_complete_position_snapshot(
        &engine
            .native_decode_session_mut()
            .unwrap()
            .snapshot_past()?,
        &baseline,
    );
    let observed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = observed.clone();
    let control = crate::pipeline::GenerationControl::new().with_checkpoint(move |boundary| {
        if boundary == crate::pipeline::GenerationBoundary::AfterDecoderForward {
            count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            anyhow::bail!("cancel position history after actual Native forward");
        }
        Ok(())
    });
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            request(vec![3, 4]),
            control,
            None,
            None,
        )
        .expect_err("actual forward cancellation must abort history publication");
    assert!(
        format!("{error:#}").contains("cancel position history after actual Native forward"),
        "{error:#}"
    );
    assert_eq!(observed.load(std::sync::atomic::Ordering::SeqCst), 1);
    let actual = engine
        .native_decode_session_mut()
        .unwrap()
        .snapshot_past()?;
    assert_same_complete_position_snapshot(&actual, &baseline);
    // Compare the appended turn with an independent, uncancelled session.
    let mut clean = Engine::from_prepared(prepared, policy)?;
    let clean_session = clean.create_session()?;
    let clean_first = clean.generate_in_session(clean_session, request(vec![0, 1]))?;
    assert_eq!(clean_first.token_ids, first.token_ids);
    let expected = clean.generate_in_session(clean_session, request(vec![3, 4]))?;
    let retry = engine.generate_in_session(session, request(vec![3, 4]))?;
    assert_eq!(retry.token_ids, expected.token_ids);
    assert!(
        [0, baseline.len()].contains(&retry.prefix_cache_hit_len),
        "reuse may retain complete owned history, but cannot slice a KV-only prefix"
    );
    assert_real_position_snapshot(
        &engine
            .native_decode_session_mut()
            .unwrap()
            .snapshot_past()?,
        &[0, 1, 2, 3, 4, 5, 6],
    );
    Ok(())
}
