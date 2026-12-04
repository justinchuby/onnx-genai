//! Public Native construction, catch-up/fork and complete-file transaction for
//! the same indexed state contract as the computed numeric head unit fixture.
use super::*;

fn indexed_fixture() -> anyhow::Result<tempfile::TempDir> {
    let root = accepted_fixture("accepted_prefix", None)?;
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&path)?)?;
    let yaml = |value: serde_json::Value| -> anyhow::Result<serde_yaml::Value> {
        Ok(serde_yaml::to_value(value)?)
    };
    // Keep the actual target and its original KV inventory. Only the head's
    // append group is replaced by the declared indexed participant.
    let workflow = &mut metadata["pipeline"]["workflow"];
    let state = workflow["state"].as_mapping_mut().context("state map")?;
    for name in ["mtp_kv.0000", "mtp_kv.0001"] {
        state.remove(serde_yaml::Value::String(name.into()));
    }
    workflow["serving"]["state_service"]["groups"]
        .as_mapping_mut()
        .context("groups")?
        .remove(serde_yaml::Value::String("mtp_kv".into()));
    let mut input_ports = serde_json::json!({
        "inputs_embeds":{"dtype":"float32","shape":[1,1,16],"batch_layout":{"kind":"request_aligned","axis":0}},
        "hidden_states":{"dtype":"float32","shape":[1,1,16],"batch_layout":{"kind":"request_aligned","axis":0}}
    });
    let mut output_ports = serde_json::json!({"mtp_hidden":{"dtype":"float32","shape":[1,1,16],"batch_layout":{"kind":"request_aligned","axis":0}}});
    let mut recurrent = Vec::new();
    let mut rollback = Vec::new();
    let mut seed = vec![0f32; 64];
    seed[0] = 10.;
    seed[17] = 20.;
    seed[34] = 30.;
    seed[51] = 40.;
    for (name, dtype, shape, seed_value, group) in [
        (
            "state.buffer",
            "float32",
            vec![1, 4, 16],
            serde_json::json!(seed),
            "indexed_buffer",
        ),
        (
            "state.index",
            "int64",
            vec![1],
            serde_json::json!(2),
            "indexed_controls",
        ),
        (
            "state.length",
            "int64",
            vec![1],
            serde_json::json!(3),
            "indexed_controls",
        ),
    ] {
        let contract = serde_json::json!({"dtype":dtype,"shape":shape,"batch_layout":{"kind":"request_aligned","axis":0}});
        input_ports[name] = contract.clone();
        output_ports[format!("{name}.next")] = contract.clone();
        workflow["inputs"][format!("{name}.seed")] = yaml(
            serde_json::json!({"contract":contract,"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":seed_value}),
        )?;
        workflow["state"][name] = yaml(
            serde_json::json!({"contract":contract,"class":"semantic","scope":"invocation","initializer":format!("{name}.seed"),"recurrence":{"kind":"invariant"},"management":"runtime","release_boundary":"invocation","service_group":group}),
        )?;
        recurrent
            .push(serde_json::json!({"state":name,"input":name,"output":format!("{name}.next")}));
        rollback.push(name.to_string());
    }
    workflow["inputs"]["package.capacity"] = yaml(
        serde_json::json!({"contract":{"dtype":"int64","shape":[]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":4}),
    )?;
    let groups = &mut workflow["serving"]["state_service"]["groups"];
    groups["indexed_buffer"] = yaml(
        serde_json::json!({"kind":"full_attention","sequence_axis":1,"layout":"bsh","logical_lengths":"state.length","aliasing":"forbidden",
        "update":{"kind":"indexed_scatter","write_indices":"state.index","capacity":"package.capacity","write_indices_ports":{"mtp":"state.index"},"kv_length_ports":{"mtp":"state.length"}},
        "reuse":{"prefix_reusable":true,"evictable_prefix":false},"capabilities":{"rollback_positions":8,"snapshot":true,"fork":true},
        "ports":{"mtp":{"state.buffer":{"input":"state.buffer","output":"state.buffer.next"}}}}),
    )?;
    groups["indexed_controls"] = yaml(
        serde_json::json!({"kind":"recurrent","layout":"b","aliasing":"forbidden","update":{"kind":"replace"},
        "reuse":{"prefix_reusable":true,"evictable_prefix":false},"capabilities":{"rollback_positions":8,"snapshot":true,"fork":true},
        "ports":{"mtp":{"state.index":{"input":"state.index","output":"state.index.next"},"state.length":{"input":"state.length","output":"state.length.next"}}}}),
    )?;
    workflow["components"]["mtp"]["ports"]["inputs"] = yaml(input_ports)?;
    workflow["components"]["mtp"]["ports"]["outputs"] = yaml(output_ports)?;
    workflow["components"]["mtp"]["implementation"]["artifact"] =
        serde_yaml::Value::String("mtp/indexed-head.onnx.textproto".into());
    // Same participant boundary as the already-supported literal AcceptedPrefix:
    // these are invocation-private semantic state-service cells, not generic
    // workflow SessionLease cells. The explicit MTP AcceptedPrefix contract
    // retains their complete physical participant across proposals/requests;
    // ordinary generation must NOT execute an unregistered extra head Invoke.
    metadata["speculative"]["proposal_execution"]["state"]["recurrent"] =
        yaml(serde_json::Value::Array(recurrent))?;
    let inventory = metadata["speculative"]["rollback_state"]
        .as_sequence_mut()
        .context("rollback")?;
    inventory.retain(|name| {
        !name
            .as_str()
            .is_some_and(|name| name.starts_with("mtp_kv."))
    });
    inventory.extend(rollback.into_iter().map(serde_yaml::Value::String));
    std::fs::write(
        root.path().join("mtp/indexed-head.onnx.textproto"),
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/mtp-indexed/head-16.onnx.textproto"
        )),
    )?;
    let head_path = root.path().join("mtp/indexed-head.onnx.textproto");
    let limits = onnx_runtime_loader::OnnxLoadLimits::default();
    let model = onnx_runtime_loader::proto::decode_model(
        &onnx_runtime_loader::read_model_binary(&head_path, &limits)?,
        &limits,
    )?;
    let graph = model.graph.context("indexed fixture actual head graph")?;
    for (section, actual) in [("inputs", &graph.input), ("outputs", &graph.output)] {
        let actual = actual
            .iter()
            .map(|port| port.name.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        let declared = metadata["pipeline"]["workflow"]["components"]["mtp"]["ports"][section]
            .as_mapping()
            .context("declared indexed ports")?
            .keys()
            .map(|name| name.as_str().context("indexed port name"))
            .collect::<anyhow::Result<std::collections::BTreeSet<_>>>()?;
        anyhow::ensure!(
            actual == declared,
            "indexed fixture's actual ONNX {section} differ from its declared invocation ports: actual={actual:?} declared={declared:?}"
        );
    }
    std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
    Ok(root)
}

#[test]
fn native_mtp_indexed_public_none_reenable_fork_and_complete_import_keep_actual_state()
-> anyhow::Result<()> {
    let root = indexed_fixture()?;
    let metadata =
        onnx_genai_metadata::load_metadata(&root.path().join("inference_metadata.yaml"))?;
    let resolved =
        crate::config::ResolvedMtpConfig::from_canonical_metadata(&metadata, root.path(), 32, 3)?;
    resolved.require_native_state_contract()?;
    assert!(matches!(
        &resolved.proposal_state,
        onnx_genai_metadata::MtpProposalState::AcceptedPrefix { .. }
    ));
    for cell in &resolved.recurrent_cells {
        assert_eq!(
            cell.state.class,
            onnx_genai_metadata::WorkflowStateClass::Semantic
        );
        assert_eq!(
            cell.state.scope,
            onnx_genai_metadata::WorkflowStateScope::Invocation
        );
        assert_eq!(
            cell.state.management,
            onnx_genai_metadata::StateManagement::Runtime
        );
        assert_eq!(
            cell.state.release_boundary,
            Some(onnx_genai_metadata::StateReleaseBoundary::Invocation)
        );
    }
    assert!(
        resolved
            .recurrent_cells
            .iter()
            .any(|cell| cell.storage.indexed.is_some())
    );
    let mut tested = engine(root.path())?;
    let model = tested
        .native_proposer
        .as_ref()
        .and_then(NativeProposerModel::as_mtp)
        .context("actual MTP")?;
    assert_eq!(
        mtp_head(model)?.completed_executions()?,
        0,
        "source/capability admission cannot execute a head"
    );
    let source = tested.create_session()?;
    tested.generate_in_session(source, request([0, 1], 6))?;
    let original = full_mtp_capsule_bytes(&tested)?;
    let history = tested.native_sessions[&source].tokens.clone();
    let mut none = request(&history, 2);
    none.options.speculative_mode = Some(SpeculativeMode::None);
    tested.generate_in_session(source, none)?;
    assert_eq!(full_mtp_capsule_bytes(&tested)?, original);
    let history = tested.native_sessions[&source].tokens.clone();
    let fork = tested.prepare_session_fork(source, SessionPosition::new(history.len()))?;
    let child = tested.fork_session(fork)?;
    let expected = tested.generate_in_session(source, request(&history, 3))?;
    let complete = full_mtp_capsule_bytes(&tested)?;
    let actual = tested.generate_in_session(child, request(&history, 3))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.text, expected.text);
    assert_eq!(
        full_mtp_capsule_bytes(&tested)?,
        complete,
        "catch-up/fork must preserve full indexed state, not just emitted target IDs"
    );
    // Existing public helpers perform actual fresh-receiver CRC/EOF/trailing
    // byte/pressure refusals, no-forward/original-owner checks and healthy retry.
    indexed_import_failures(root.path())?;
    indexed_stream_abort(root.path())?;
    Ok(())
}

#[test]
fn native_mtp_indexed_invalid_capacity_and_missing_cursor_refuse_cold_then_same_source_retry()
-> anyhow::Result<()> {
    let root = indexed_fixture()?;
    let path = root.path().join("inference_metadata.yaml");
    let good = std::fs::read(&path)?;
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&good)?;
    metadata["pipeline"]["workflow"]["inputs"]["package.capacity"]["default"] =
        serde_yaml::Value::Number(5.into());
    std::fs::write(&path, serde_yaml::to_string(&metadata)?)?;
    let error = match engine(root.path()) {
        Ok(_) => anyhow::bail!("capacity mismatch unexpectedly loaded"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("capacity"), "{error:#}");
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&good)?;
    metadata["speculative"]["proposal_execution"]["state"]["recurrent"]
        .as_sequence_mut()
        .context("recurrent")?
        .retain(|binding| binding["state"].as_str() != Some("state.index"));
    std::fs::write(&path, serde_yaml::to_string(&metadata)?)?;
    assert!(engine(root.path()).is_err());
    // Real generic session leases still require a real registered workflow
    // reader/writer. MTP's explicit private participant is not a blanket
    // exemption for arbitrary session-scoped metadata.
    let mut generic_session: serde_yaml::Value = serde_yaml::from_slice(&good)?;
    for name in ["state.buffer", "state.index", "state.length"] {
        let cell = &mut generic_session["pipeline"]["workflow"]["state"][name];
        cell["scope"] = serde_yaml::Value::String("session".into());
        cell["release_boundary"] = serde_yaml::Value::String("session".into());
    }
    std::fs::write(&path, serde_yaml::to_string(&generic_session)?)?;
    let error = match engine(root.path()) {
        Ok(_) => anyhow::bail!(
            "generic SessionLease without a workflow reader/writer unexpectedly loaded"
        ),
        Err(error) => error,
    };
    let reason = format!("{error:#}");
    assert!(
        reason.contains("no step invokes") || reason.contains("unambiguous final writer"),
        "{reason}"
    );
    std::fs::write(&path, good)?;
    let mut healthy = engine(root.path())?;
    let session = healthy.create_session()?;
    assert!(
        !healthy
            .generate_in_session(session, request([0, 1], 2))?
            .token_ids
            .is_empty()
    );
    Ok(())
}

// Adapted exact public transaction controls retain the original assertions.
// A raw standalone decoder probe lacks indexed inputs; compare complete
// serialized participant/RNG state instead of calling that legacy test probe.
fn indexed_import_failures(root: &Path) -> anyhow::Result<()> {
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
        let pressure = crate::engine::native_session_snapshot::reserve(&memory, available - 1)?;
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
    assert_eq!(
        full_mtp_capsule_bytes(&destination)?,
        full_mtp_capsule_bytes(&source)?
    );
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

fn indexed_stream_abort(root: &Path) -> anyhow::Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut tested = engine(root)?;
    let mut reference = engine(root)?;
    let source = tested.create_session()?;
    let reference_source = reference.create_session()?;
    let before_head = full_mtp_capsule_bytes(&tested)?;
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
        assert_eq!(full_mtp_capsule_bytes(&reference)?, before_head);
    } else {
        assert_ne!(
            full_mtp_capsule_bytes(&reference)?,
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
        full_mtp_capsule_bytes(&tested)?,
        full_mtp_capsule_bytes(&reference)?,
        "uncommitted second-quantum head draws must be rolled back too"
    );
    let history = tested.native_sessions[&source].tokens.clone();
    let expected = reference.generate_in_session(reference_source, request(&history, 2))?;
    let actual = tested.generate_in_session(source, request(&history, 2))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(
        full_mtp_capsule_bytes(&tested)?,
        full_mtp_capsule_bytes(&reference)?
    );
    Ok(())
}
