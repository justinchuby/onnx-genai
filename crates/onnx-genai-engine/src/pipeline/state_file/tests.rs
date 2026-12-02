//! Actual canonical transaction/publication boundary harness. No external tool
//! is implemented here: the declared effect domain's committed cursor and the
//! real output journal are exercised on two independently loaded Native workers.
use super::*;
use crate::pipeline::output::OutputPublicationJournal;
use crate::pipeline::turn_transaction::TurnTransaction;
use crate::pipeline::workflow::SessionLeaseGuard;
use crate::{
    Engine, EngineConfig, EngineDecodeBackend, NativeDecodeDevice, NativeStateFilePolicy, SessionId,
};
use onnx_genai_metadata::WorkflowEmitMode;
use std::path::Path;

fn copy_tree(from: &Path, to: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}
fn package(legacy: bool) -> anyhow::Result<tempfile::TempDir> {
    let root = tempfile::tempdir()?;
    copy_tree(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decoder"),
        root.path(),
    )?;
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    if !legacy {
        metadata["schema_version"] = serde_yaml::Value::String("v1.5".into());
    }
    let workflow = &mut metadata["pipeline"]["workflow"];
    let sampler = workflow["components"]["token_sampler"]
        .as_mapping_mut()
        .unwrap();
    sampler.remove(serde_yaml::Value::String("contract".into()));
    sampler.remove(serde_yaml::Value::String("application_overridable".into()));
    if legacy {
        workflow["outputs"].as_mapping_mut().unwrap().insert(
            serde_yaml::Value::String("legacy".into()),
            serde_yaml::from_str("contract: {dtype: int64, shape: [legacy_items]}\nrole: tensor\nstage: pre_adapter\n")?,
        );
    } else {
        for output in workflow["outputs"].as_mapping_mut().unwrap().values_mut() {
            output["family"] = serde_yaml::from_str("{kind: materialized}")?;
        }
        for (name, family, role) in [
            ("revision", "{kind: revisions, version: '1'}", "tensor"),
            ("events", "{kind: events}", "event"),
            ("materialized", "{kind: materialized}", "tensor"),
        ] {
            let declaration = format!(
                "contract: {{dtype: int64, shape: [{name}_items]}}\nrole: {role}\nstage: pre_adapter\nfamily: {family}\n"
            );
            workflow["outputs"].as_mapping_mut().unwrap().insert(
                serde_yaml::Value::String(name.into()),
                serde_yaml::from_str(&declaration)?,
            );
        }
    }
    if workflow["effects"].is_null() {
        workflow["effects"] = serde_yaml::Value::Mapping(Default::default());
    }
    workflow["effects"].as_mapping_mut().unwrap().insert(
        serde_yaml::Value::String("file.boundary".into()),
        serde_yaml::from_str("{retry: transactional}")?,
    );
    std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
    Ok(root)
}
fn engine(path: &Path) -> anyhow::Result<Engine> {
    Engine::from_dir(
        path,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            native_state_files: NativeStateFilePolicy::Required,
            ..EngineConfig::default()
        },
    )
}
fn value(values: &[i64]) -> anyhow::Result<Value> {
    Ok(Value::from_slice_i64(
        values,
        &[i64::try_from(values.len())?],
    )?)
}
fn boundary(
    engine: &Engine,
    owner: SessionId,
    action: impl FnOnce(&mut OutputPublicationJournal) -> anyhow::Result<()>,
) -> anyhow::Result<Vec<WorkflowOutputPublication>> {
    let runtime = &engine.workflow;
    let owner = owner.to_string();
    let stamp = runtime.bind_session_turn_version(&owner)?;
    let _lease = SessionLeaseGuard::acquire(&runtime.worker.session_leases, &owner)?;
    let advance = runtime.prepare_session_version_advance(&owner, &stamp)?;
    let mut transaction = TurnTransaction::admit(
        runtime.worker.next_turn_transaction_id(),
        Some(&owner),
        runtime.resolved_state_plan(),
        runtime.transaction_effect_domains(),
        runtime.output_names(),
        &runtime.worker.session_state.borrow(),
        &runtime.worker.session_effects.borrow(),
        &runtime.worker.session_outputs.borrow(),
        TurnPublicationMode::CommitOnly,
    )?;
    let mut journal = OutputPublicationJournal::new(
        transaction.id(),
        runtime.workflow_spec(),
        transaction.output_baselines()?,
    )?;
    action(&mut journal)?;
    transaction.stage_effects()?;
    journal.finalize_on_commit()?;
    transaction.stage_outputs(journal.committed_states()?)?;
    let outcome = transaction.commit(
        &mut runtime.worker.session_state.borrow_mut(),
        &mut runtime.worker.session_effects.borrow_mut(),
        &mut runtime.worker.session_outputs.borrow_mut(),
    )?;
    advance.commit();
    journal.record_commit(&outcome)?;
    Ok(journal.take())
}
fn file(engine: &Engine, owner: SessionId) -> anyhow::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let summary = engine.write_workflow_session_state(owner, &mut bytes, Default::default())?;
    assert_eq!(summary.materialized_tokens, None);
    Ok(bytes)
}
fn rewrite_manifest(
    bytes: &[u8],
    edit: impl FnOnce(&mut serde_json::Value),
) -> anyhow::Result<Vec<u8>> {
    let length = usize::try_from(u64::from_le_bytes(bytes[40..48].try_into()?))?;
    let mut manifest: serde_json::Value = serde_json::from_slice(&bytes[56..56 + length])?;
    edit(&mut manifest);
    let json = serde_json::to_vec(&manifest)?;
    let mut changed = bytes[..40].to_vec();
    changed.extend_from_slice(&(json.len() as u64).to_le_bytes());
    changed.extend_from_slice(&bytes[48..56]);
    changed.extend_from_slice(&json);
    changed.extend_from_slice(&bytes[56 + length..bytes.len() - 32]);
    changed.extend_from_slice(&Sha256::digest(&changed));
    Ok(changed)
}

fn future(engine: &Engine, owner: SessionId) -> anyhow::Result<Vec<WorkflowOutputPublication>> {
    boundary(engine, owner, |journal| {
        let error = journal
            .publish(
                "revision",
                Some("analysis"),
                &WorkflowEmitMode::Append,
                Some(value(&[99])?),
            )
            .unwrap_err();
        assert!(format!("{error:#}").contains("finalized output 'revision' stream 'analysis'"));
        journal.publish(
            "revision",
            Some("new-stream"),
            &WorkflowEmitMode::Append,
            Some(value(&[90])?),
        )?;
        journal.publish(
            "events",
            Some("named-event"),
            &WorkflowEmitMode::Event,
            Some(value(&[30])?),
        )?;
        journal.publish(
            "materialized",
            None,
            &WorkflowEmitMode::Append,
            Some(value(&[12])?),
        )?;
        Ok(())
    })
}
#[test]
fn workflow_file_preserves_real_effect_and_output_protocol_continuations_across_workers()
-> anyhow::Result<()> {
    let package = package(false)?;
    let mut source = engine(package.path())?;
    let owner = source.create_session()?;
    boundary(&source, owner, |journal| {
        journal.publish(
            "revision",
            Some("analysis"),
            &WorkflowEmitMode::Append,
            Some(value(&[1])?),
        )?;
        journal.publish(
            "revision",
            Some("analysis"),
            &WorkflowEmitMode::Append,
            Some(value(&[2])?),
        )?;
        journal.publish(
            "revision",
            Some("analysis"),
            &WorkflowEmitMode::Retract,
            None,
        )?;
        journal.publish(
            "revision",
            Some("analysis"),
            &WorkflowEmitMode::Append,
            Some(value(&[3])?),
        )?;
        journal.publish(
            "events",
            Some("named-event"),
            &WorkflowEmitMode::Event,
            Some(value(&[20])?),
        )?;
        journal.publish(
            "events",
            Some("named-event"),
            &WorkflowEmitMode::Event,
            Some(value(&[21])?),
        )?;
        journal.publish(
            "materialized",
            None,
            &WorkflowEmitMode::Append,
            Some(value(&[10])?),
        )?;
        journal.publish(
            "materialized",
            None,
            &WorkflowEmitMode::Append,
            Some(value(&[11])?),
        )?;
        Ok(())
    })?;
    for _ in 0..2 {
        boundary(&source, owner, |_| Ok(()))?;
    }
    assert_eq!(
        source
            .workflow
            .session_effect_cursor(&owner.to_string(), "file.boundary"),
        Some(3)
    );
    {
        let states = source.workflow.worker.session_outputs.borrow();
        let state = &states[&(
            owner.to_string(),
            "revision".into(),
            OutputStreamId("analysis".into()),
        )];
        assert_eq!(
            (state.head, state.cursor, state.lineage, state.closed),
            (5, 5, 4, true)
        );
        assert_eq!(state.payload.as_ref().unwrap().to_vec_i64()?, vec![3]);
    }
    let saved = file(&source, owner)?;
    let mut destination = engine(package.path())?;
    let target = destination.create_session()?;
    let other = destination.create_session()?;
    // Deliberately different local transaction/version history; the file does
    // not import those authorities. The other conversation must stay intact.
    for _ in 0..5 {
        boundary(&destination, target, |_| Ok(()))?;
    }
    boundary(&destination, other, |journal| {
        journal.publish(
            "events",
            Some("other"),
            &WorkflowEmitMode::Event,
            Some(value(&[42])?),
        )
    })?;
    let other_before = file(&destination, other)?;
    let target_before = file(&destination, target)?;
    for mutation in 0..3 {
        let invalid = rewrite_manifest(&saved, |manifest| {
            let output = manifest["outputs"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|output| output["name"] == "revision")
                .unwrap();
            let stream = output["streams"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|stream| stream["stream"] == "analysis")
                .unwrap();
            match mutation {
                0 => stream["cursor"] = serde_json::json!(6),
                1 => stream["lineage"] = serde_json::json!(0),
                _ => stream["legacy_event_sequence"] = serde_json::json!(9),
            }
        })?;
        let manifest_length = u64::from_le_bytes(invalid[40..48].try_into()?);
        let manager = destination.governor().process_memory_manager();
        let used = manager.process_used(onnx_runtime_memory_api::Tier::Host);
        let mut reader = std::io::Cursor::new(&invalid);
        let error = destination
            .restore_workflow_session_state(target, &mut reader, Default::default())
            .unwrap_err();
        assert!(format!("{error:#}").contains("stream 'analysis'"));
        assert_eq!(
            reader.position(),
            56 + manifest_length,
            "checksummed malformed stream facts refuse before payload reads"
        );
        assert_eq!(
            manager.process_used(onnx_runtime_memory_api::Tier::Host),
            used
        );
        assert_eq!(file(&destination, target)?, target_before);
    }
    destination.restore_workflow_session_state(target, &mut &saved[..], Default::default())?;
    assert_eq!(file(&destination, target)?, saved);
    assert_eq!(file(&destination, other)?, other_before);
    let source_publications = future(&source, owner)?;
    let destination_publications = future(&destination, target)?;
    for publications in [&source_publications, &destination_publications] {
        assert!(publications.iter().any(|publication| matches!(publication,
            WorkflowOutputPublication::Event { output, stream, sequence: OutputSequence(3), .. }
                if output == "events" && stream.0 == "named-event")));
        assert!(publications.iter().any(|publication| matches!(publication,
            WorkflowOutputPublication::Revision(envelope)
                if envelope.output == "revision" && envelope.stream.0 == "new-stream"
                && envelope.sequence == OutputSequence(1) && envelope.base == OutputLineage(0))));
    }
    for (engine, session) in [(&source, owner), (&destination, target)] {
        let states = engine.workflow.worker.session_outputs.borrow();
        let state = &states[&(
            session.to_string(),
            "materialized".into(),
            OutputStreamId("materialized".into()),
        )];
        assert_eq!(
            (state.head, state.cursor, state.lineage, state.closed),
            (3, 3, 3, false)
        );
        assert_eq!(
            state.payload.as_ref().unwrap().to_vec_i64()?,
            vec![12],
            "the committed head retains the actual last append chunk"
        );
    }
    assert_eq!(
        source
            .workflow
            .session_effect_cursor(&owner.to_string(), "file.boundary"),
        Some(4)
    );
    assert_eq!(
        destination
            .workflow
            .session_effect_cursor(&target.to_string(), "file.boundary"),
        Some(4)
    );
    // This compares every committed head, cursor, lineage, closure, payload and
    // kernel capsule after a real subsequent publication, not just byte replay.
    assert_eq!(file(&source, owner)?, file(&destination, target)?);
    assert_eq!(file(&destination, other)?, other_before);
    Ok(())
}

fn abort_legacy(engine: &Engine, owner: SessionId) -> anyhow::Result<()> {
    let runtime = &engine.workflow;
    let owner = owner.to_string();
    let stamp = runtime.bind_session_turn_version(&owner)?;
    let _lease = SessionLeaseGuard::acquire(&runtime.worker.session_leases, &owner)?;
    let _advance = runtime.prepare_session_version_advance(&owner, &stamp)?;
    let mut transaction = TurnTransaction::admit(
        runtime.worker.next_turn_transaction_id(),
        Some(&owner),
        runtime.resolved_state_plan(),
        runtime.transaction_effect_domains(),
        runtime.output_names(),
        &runtime.worker.session_state.borrow(),
        &runtime.worker.session_effects.borrow(),
        &runtime.worker.session_outputs.borrow(),
        TurnPublicationMode::CommitOnly,
    )?;
    let mut journal = OutputPublicationJournal::new(
        transaction.id(),
        runtime.workflow_spec(),
        transaction.output_baselines()?,
    )?;
    journal.publish(
        "legacy",
        None,
        &WorkflowEmitMode::Event,
        Some(value(&[99])?),
    )?;
    journal.publish(
        "legacy",
        None,
        &WorkflowEmitMode::Append,
        Some(value(&[98])?),
    )?;
    let outcome = journal.abort_outcome(&mut transaction, TurnAbortReason::ExecutionFailure)?;
    let TurnTransactionOutcome::AbortToBaseline { streams, .. } = outcome else {
        anyhow::bail!("expected canonical abort");
    };
    let baseline = streams
        .iter()
        .find(|state| state.output == "legacy" && state.stream.0 == "legacy")
        .unwrap();
    assert_eq!(
        (baseline.head, baseline.sequence, baseline.lineage),
        (1, 1, 1)
    );
    assert_eq!(baseline.legacy_event_sequence, Some(OutputSequence(2)));
    assert!(runtime.session_version_matches(&owner, &stamp));
    Ok(())
}
#[test]
fn workflow_file_and_fork_preserve_mixed_legacy_allocators_payload_and_abort_baselines()
-> anyhow::Result<()> {
    let package = package(true)?;
    let mut source = engine(package.path())?;
    let owner = source.create_session()?;
    boundary(&source, owner, |journal| {
        journal.publish(
            "legacy",
            None,
            &WorkflowEmitMode::Event,
            Some(value(&[20])?),
        )?;
        journal.publish(
            "legacy",
            None,
            &WorkflowEmitMode::Append,
            Some(value(&[7])?),
        )?;
        journal.publish(
            "legacy",
            None,
            &WorkflowEmitMode::Event,
            Some(value(&[21])?),
        )?;
        Ok(())
    })?;
    {
        let states = source.workflow.worker.session_outputs.borrow();
        let state = &states[&(
            owner.to_string(),
            "legacy".into(),
            OutputStreamId("legacy".into()),
        )];
        assert_eq!(
            (state.head, state.cursor, state.lineage, state.closed),
            (1, 1, 1, false)
        );
        assert_eq!(state.legacy_event_sequence, Some(OutputSequence(2)));
        assert_eq!(state.payload.as_ref().unwrap().to_vec_i64()?, vec![7]);
    }
    let saved = file(&source, owner)?;
    let plan = source.prepare_session_fork(owner, crate::SessionPosition::new(0))?;
    let child = source.fork_session(plan)?;
    assert_eq!(
        file(&source, child)?,
        saved,
        "fork capture and installation carry both independent allocators"
    );
    let mut destination = engine(package.path())?;
    let target = destination.create_session()?;
    destination.restore_workflow_session_state(target, &mut &saved[..], Default::default())?;
    assert_eq!(file(&destination, target)?, saved);
    abort_legacy(&destination, target)?;
    assert_eq!(
        file(&destination, target)?,
        saved,
        "aborted publication changes neither allocator nor committed payload"
    );
    for (engine, owner) in [(&source, owner), (&destination, target)] {
        let publications = boundary(engine, owner, |journal| {
            journal.publish(
                "legacy",
                None,
                &WorkflowEmitMode::Event,
                Some(value(&[30])?),
            )?;
            journal.publish(
                "legacy",
                None,
                &WorkflowEmitMode::Append,
                Some(value(&[8])?),
            )?;
            journal.publish(
                "legacy",
                None,
                &WorkflowEmitMode::Event,
                Some(value(&[31])?),
            )?;
            Ok(())
        })?;
        let events = publications
            .iter()
            .filter_map(|publication| match publication {
                WorkflowOutputPublication::Event {
                    output, sequence, ..
                } if output == "legacy" => Some(sequence.0),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(events, vec![3, 4]);
        let states = engine.workflow.worker.session_outputs.borrow();
        let state = &states[&(
            owner.to_string(),
            "legacy".into(),
            OutputStreamId("legacy".into()),
        )];
        assert_eq!((state.head, state.cursor, state.lineage), (2, 2, 2));
        assert_eq!(state.legacy_event_sequence, Some(OutputSequence(4)));
        assert_eq!(state.payload.as_ref().unwrap().to_vec_i64()?, vec![8]);
    }
    assert_eq!(file(&source, owner)?, file(&destination, target)?);
    assert_eq!(
        file(&source, child)?,
        saved,
        "the fork child's allocator remains independent"
    );
    Ok(())
}
