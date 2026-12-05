//! Actual computed Native indexed state. No ORT execution or counter-as-cursor oracle.
use super::super::super::{NativeMtpPhysical, fixed_cells};
use super::*;
use crate::config::{
    ResolvedMtpCell, ResolvedMtpCellStorage, ResolvedMtpConfig, ResolvedMtpIndexedStorage,
};
use crate::pipeline::WorkflowStateValue;
use crate::speculative::{LinearEmbedder, LinearLmHead, MtpProposer};

fn config(path: std::path::PathBuf) -> anyhow::Result<ResolvedMtpConfig> {
    let mut config = ResolvedMtpConfig::from_manual(crate::MtpConfig {
        head_model: path,
        target_hidden_output: "target.hidden".into(),
        embedding_weights: "unused.embedding".into(),
        lm_head_weights: "unused.head".into(),
        vocab_size: 7,
        hidden_size: 7,
        kv_mode: MtpDraftKvMode::GrowCache,
        num_speculative_tokens: 2,
    });
    let mut cells = Vec::new();
    let seeds = [
        serde_json::json!([
            10., 0., 0., 0., 0., 0., 0., 0., 20., 0., 0., 0., 0., 0., 0., 0., 30., 0., 0., 0., 0.,
            0., 0., 0., 40., 0., 0., 0.
        ]),
        serde_json::json!(2),
        serde_json::json!(3),
    ];
    for ((name, dtype, shape), seed) in [
        ("state.buffer", "float32", vec![1, 4, 7]),
        ("state.index", "int64", vec![1]),
        ("state.length", "int64", vec![1]),
    ]
    .into_iter()
    .zip(seeds)
    {
        cells.push(ResolvedMtpCell {
            storage: ResolvedMtpCellStorage { sequence_axis: None,
                update: Some(onnx_genai_metadata::StateUpdate::Replace), indexed: None },
            binding: serde_json::from_value(serde_json::json!({"state":name,"input":name,"output":format!("{name}.next")}))?,
            state: serde_json::from_value(serde_json::json!({"contract":{"dtype":dtype,"shape":shape},"scope":"session","initializer":format!("{name}.seed"),"recurrence":{"kind":"invariant"}}))?,
            initializer: serde_json::from_value(serde_json::json!({"contract":{"dtype":dtype,"shape":shape},"role":{"kind":"opaque"},"source":{"kind":"literal"},"default":seed}))?,
        });
    }
    cells[0].storage.sequence_axis = Some(1);
    cells[0].storage.update = Some(onnx_genai_metadata::StateUpdate::IndexedScatter {
        write_indices: "state.index".into(),
        capacity: "package.capacity".into(),
        write_indices_ports: BTreeMap::from([("mtp".into(), "state.index".into())]),
        kv_length_ports: BTreeMap::from([("mtp".into(), "state.length".into())]),
    });
    cells[0].storage.indexed = Some(ResolvedMtpIndexedStorage {
        group: "indexed".into(),
        logical_lengths: "state.length".into(),
        capacity_name: "package.capacity".into(),
        capacity: serde_json::from_value(
            serde_json::json!({"contract":{"dtype":"int64","shape":[]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"default":4}),
        )?,
        capacity_ports: vec!["state.capacity".into()],
    });
    config.proposal_state = serde_json::from_value(serde_json::json!({"kind":"accepted_prefix",
        "recurrent":cells.iter().map(|cell|serde_json::to_value(&cell.binding)).collect::<Result<Vec<_>,_>>()?}))?;
    config.recurrent_cells = cells;
    Ok(config)
}
fn load(
    f: &Fixture,
    config: &ResolvedMtpConfig,
) -> anyhow::Result<(
    Arc<NativeProposerGraph>,
    MtpDecodeSession<'static>,
    CacheOwner,
)> {
    let head = NativeProposerGraph::load(NativeProposerGraphLoad {
        onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
        component_name: "indexed_mtp",
        path: &config.public_config.head_model,
        package_root: f.root.path(),
        graph_weights: &crate::keyed_weights::GraphWeightFiles::default(),
        device: &NativeDecodeDevice::Cpu,
        resources: f.resources.clone(),
        mapping_admission: None,
        portable_files: true,
    })?;
    head.bind_semantic_payload_scope(f.scope.clone())?;
    head.bind_scoped_host_inputs()?;
    let session = MtpDecodeSession::from_executor_with_state_bindings(
        head.executor(),
        MtpDecodeOptions {
            kv_mode: MtpDraftKvMode::GrowCache,
            ..Default::default()
        },
        &config.indexed_state_bindings(),
    )?;
    config.require_native_state_contract()?;
    config.require_native_head_contract(&session)?;
    let owner = CacheOwner::new(f.scope.clone(), session.snapshot_past())?;
    Ok((head, session, owner))
}
fn weights() -> anyhow::Result<(LinearEmbedder, LinearLmHead)> {
    let embedding = (0..7)
        .flat_map(|row| (0..7).map(move |col| if row == col { 2. } else { 0. }))
        .collect();
    let identity = (0..7)
        .flat_map(|row| (0..7).map(move |col| if row == col { 1. } else { 0. }))
        .collect();
    Ok((
        LinearEmbedder::new(embedding, 7, 7)?,
        LinearLmHead::new(identity, 7, 7)?,
    ))
}
fn oracle(
    buffer: &mut [[f32; 7]; 4],
    index: &mut usize,
    length: &mut usize,
    hidden: &[f32],
    token: usize,
) -> [f32; 7] {
    for (col, value) in buffer[*index].iter_mut().enumerate() {
        *value = hidden[col] + if col == token { 2. } else { 0. };
    }
    *length = (*length).max(*index + 1);
    *index = (*index + 1) % 4;
    std::array::from_fn(|col| buffer[..*length].iter().map(|row| row[col]).sum())
}
fn initial_buffer() -> [[f32; 7]; 4] {
    [
        [10., 0., 0., 0., 0., 0., 0.],
        [0., 20., 0., 0., 0., 0., 0.],
        [0., 0., 30., 0., 0., 0., 0.],
        [0., 0., 0., 40., 0., 0., 0.],
    ]
}
fn cells_bytes(
    physical: &NativeMtpPhysical<LinearEmbedder, LinearLmHead>,
) -> anyhow::Result<Vec<Vec<u8>>> {
    physical
        .cells
        .as_ref()
        .context("indexed cells")?
        .capture()
        .raw_payloads()
}
fn fixture() -> anyhow::Result<(Fixture, ResolvedMtpConfig)> {
    let f = Fixture::new()?;
    let path = f.root.path().join("head.onnx.textproto");
    std::fs::write(
        &path,
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/mtp-indexed/head-7.onnx.textproto"
        )),
    )?;
    let config = config(path)?;
    Ok((f, config))
}

#[test]
fn native_mtp_indexed_scatter_uses_real_destination_valid_length_and_computed_payload()
-> anyhow::Result<()> {
    let (f, config) = fixture()?;
    let (head, session, _cache) = load(&f, &config)?;
    let (embedder, lm_head) = weights()?;
    let inner = MtpProposer::from_decode_session(
        session,
        embedder,
        lm_head,
        crate::MtpCacheScope::AcceptedPrefix,
    )?;
    let mut physical = NativeMtpPhysical::new(inner, head, &config)?;
    let original = cells_bytes(&physical)?;
    let mut buffer = initial_buffer();
    let mut index = 2;
    let mut length = 3;
    let mut hidden = vec![1., 2., 3., 4., 5., 6., 7.];
    for (position, token) in [6, 0, 3, 2].into_iter().enumerate() {
        let expected = oracle(&mut buffer, &mut index, &mut length, &hidden, token);
        let result = physical.forward_input(token as u32, &hidden, position)?;
        assert_eq!(result.state(), expected);
        assert_eq!(
            result.prediction() as usize,
            (0..7)
                .max_by(|&a, &b| expected[a].total_cmp(&expected[b]))
                .unwrap()
        );
        let actual = cells_bytes(&physical)?;
        assert_eq!(
            actual[0],
            buffer
                .iter()
                .flatten()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>()
        );
        assert_eq!(actual[1], (index as i64).to_ne_bytes());
        assert_eq!(actual[2], (length as i64).to_ne_bytes());
        assert_eq!(
            physical.inner.tensor_snapshot().len(),
            position + 1,
            "runner provenance is not logical length/capacity"
        );
        hidden = result.state().to_vec();
    }
    assert_ne!(cells_bytes(&physical)?, original);
    physical.cells.as_mut().context("cells")?.reset()?;
    assert_eq!(cells_bytes(&physical)?, original);
    Ok(())
}

#[test]
fn native_mtp_indexed_error_unwind_and_same_owner_retry_restore_overwritten_rows()
-> anyhow::Result<()> {
    let (f, config) = fixture()?;
    let (head, session, _) = load(&f, &config)?;
    let (embedder, lm_head) = weights()?;
    let inner = MtpProposer::from_decode_session(
        session,
        embedder,
        lm_head,
        crate::MtpCacheScope::AcceptedPrefix,
    )?;
    let mut physical = NativeMtpPhysical::new(inner, head.clone(), &config)?;
    let first = physical.forward_input(6, &[1., 2., 3., 4., 5., 6., 7.], 0)?;
    let undo = physical.capture_boundary()?;
    let bytes = cells_bytes(&physical)?;
    let old_alias = undo.clone();
    let expected = physical
        .forward_input(0, first.state(), 1)?
        .state()
        .to_vec();
    physical.restore_boundary(undo.clone())?;
    for panic in [false, true] {
        let error = crate::engine::native_state_boundary(
            "indexed after actual ScatterND",
            || -> anyhow::Result<()> {
                drop(physical.forward_input(0, first.state(), 1)?);
                if panic {
                    panic!("indexed failure after actual buffer overwrite");
                }
                anyhow::bail!("indexed Result error after actual buffer overwrite")
            },
        );
        assert!(error.is_err());
        assert_ne!(
            cells_bytes(&physical)?,
            bytes,
            "fault must follow a real indexed update"
        );
        physical.restore_boundary(undo.clone())?;
        assert_eq!(cells_bytes(&physical)?, bytes);
        assert_eq!(
            old_alias
                .cells
                .as_ref()
                .context("old complete owner")?
                .raw_payloads()?,
            bytes
        );
        assert_eq!(
            physical.forward_input(0, first.state(), 1)?.state(),
            expected
        );
        physical.restore_boundary(undo.clone())?;
    }
    assert!(head.completed_executions()? >= 6);
    Ok(())
}

#[test]
fn native_mtp_indexed_import_numeric_bounds_and_nonliteral_refuse_before_install_or_forward()
-> anyhow::Result<()> {
    let (f, mut config) = fixture()?;
    let (head, session, _) = load(&f, &config)?;
    let mut cells =
        fixed_cells::FixedCells::new(&session, &config, f.scope.clone())?.context("cells")?;
    let old = cells.capture();
    let bytes = old.raw_payloads()?;
    let executions = head.completed_executions()?;
    for (slot, bad) in [(1, 5_i64), (1, -1), (2, 5), (2, -1)] {
        let mut values = Vec::new();
        for (i, value) in old.0.values.iter().enumerate() {
            let replacement;
            let source: &onnx_genai_model_io::Value = if i == slot {
                replacement = onnx_genai_model_io::Value::from_slice_i64(&[bad], &[1])?;
                &replacement
            } else {
                value
            };
            values.push(WorkflowStateValue::capture(source, &f.scope)?);
        }
        assert!(fixed_cells::own_state(old.0.phase, old.0.schema.clone(), values).is_err());
        assert_eq!(cells.capture().raw_payloads()?, bytes);
    }
    // A terminal destination equal to capacity is representable, but cannot
    // authorize one more write; old storage remains the legal retry owner.
    let mut values = Vec::new();
    for (i, value) in old.0.values.iter().enumerate() {
        if i == 1 {
            values.push(WorkflowStateValue::capture(
                &onnx_genai_model_io::Value::from_slice_i64(&[4], &[1])?,
                &f.scope,
            )?);
        } else {
            values.push(WorkflowStateValue::capture(value, &f.scope)?);
        }
    }
    let exhausted = fixed_cells::own_state(old.0.phase, old.0.schema.clone(), values)?;
    assert!(
        cells.validate_cold(&exhausted).is_err(),
        "advanced numeric controls cannot masquerade as a no-forward cold import"
    );
    cells.install(exhausted)?;
    assert!(cells.inputs().is_err());
    cells.restore(old)?;
    assert!(cells.inputs().is_ok());
    assert_eq!(head.completed_executions()?, executions);
    config.recurrent_cells[0].initializer.source =
        onnx_genai_metadata::WorkflowInputSource::Request;
    assert!(config.require_native_state_contract().is_err());
    assert_eq!(head.completed_executions()?, executions);
    Ok(())
}

#[test]
fn native_mtp_indexed_explicit_bindings_override_legacy_cache_names_without_append_alias()
-> anyhow::Result<()> {
    let (f, mut config) = fixture()?;
    let source = std::fs::read_to_string(&config.public_config.head_model)?
        .replace("\"state.buffer.next\"", "\"present.0.key\"")
        .replace("\"state.buffer\"", "\"past_key_values.0.key\"");
    std::fs::write(&config.public_config.head_model, source)?;
    config.recurrent_cells[0].binding.input = "past_key_values.0.key".into();
    config.recurrent_cells[0].binding.output = "present.0.key".into();
    let (head, session, _) = load(&f, &config)?;
    assert_eq!(
        session.cache_inputs().count(),
        0,
        "actual metadata indexed owner must not be duplicated as append KV"
    );
    let (embedder, lm_head) = weights()?;
    let inner = MtpProposer::from_decode_session(
        session,
        embedder,
        lm_head,
        crate::MtpCacheScope::AcceptedPrefix,
    )?;
    let mut physical = NativeMtpPhysical::new(inner, head, &config)?;
    let value = physical.forward_input(6, &[1., 2., 3., 4., 5., 6., 7.], 0)?;
    assert_eq!(value.state(), [11., 22., 3., 4., 5., 6., 9.]);
    assert_eq!(physical.inner.tensor_snapshot().len(), 1);
    Ok(())
}

#[test]
fn native_mtp_indexed_computed_invalid_next_cursor_aborts_proposal_and_same_owner_retries()
-> anyhow::Result<()> {
    use crate::speculative::{SpeculativeProposer, SpeculativeProposerContext};
    let (f, config) = fixture()?;
    let mut graph = std::fs::read_to_string(&config.public_config.head_model)?.replace(
        "output: \"state.index.next\"",
        "output: \"state.index.safe\"",
    );
    let end = graph.rfind('}').context("graph end")?;
    graph.insert_str(end,r#"
initializer {name:"fault.column" data_type:7 int64_data:6}
initializer {name:"fault.threshold" data_type:1 float_data:1}
initializer {name:"fault.amount" data_type:7 int64_data:4}
initializer {name:"fault.shape" data_type:7 dims:1 int64_data:1}
node {op_type:"Gather" input:"inputs_embeds" input:"fault.column" output:"fault.last" attribute {name:"axis" type:INT i:2}}
node {op_type:"Reshape" input:"fault.last" input:"fault.shape" output:"fault.scalar"}
node {op_type:"Greater" input:"fault.scalar" input:"fault.threshold" output:"fault.bool"}
node {op_type:"Cast" input:"fault.bool" output:"fault.int" attribute {name:"to" type:INT i:7}}
node {op_type:"Mul" input:"fault.int" input:"fault.amount" output:"fault.offset"}
node {op_type:"Add" input:"state.index.safe" input:"fault.offset" output:"state.index.next"}
"#);
    std::fs::write(&config.public_config.head_model, graph)?;
    let (head, session, _) = load(&f, &config)?;
    let (embedder, lm_head) = weights()?;
    let inner = MtpProposer::from_decode_session(
        session,
        embedder,
        lm_head,
        crate::MtpCacheScope::AcceptedPrefix,
    )?;
    let mut physical = NativeMtpPhysical::new(inner, head.clone(), &config)?;
    let before = cells_bytes(&physical)?;
    let old = physical.capture_boundary()?;
    let chain = crate::logits::ProcessorChain::new(f.scope.clone());
    let options = crate::GenerateOptions::default();
    let context = |seed| SpeculativeProposerContext {
        width: 2,
        context_tokens: &[0],
        generated_tokens: &[],
        generated_text: "",
        first_step: 0,
        options: &options,
        chain: &chain,
        target_hidden: Some(&[0.25; 7]),
        target_hidden_layers: None,
        guaranteed_token: Some(seed),
    };
    let error = physical
        .propose(&context(6))
        .expect_err("computed next cursor7 must be refused after real ScatterND");
    assert!(format!("{error:#}").contains("destination 7"), "{error:#}");
    assert_eq!(
        head.completed_executions()?,
        1,
        "failure must follow an actual head execution"
    );
    assert_eq!(cells_bytes(&physical)?, before);
    assert_eq!(
        physical.inner.tensor_snapshot().len(),
        0,
        "automatic complete proposal undo restores runner provenance too"
    );
    assert!(physical.attempt.is_none());
    let retry = physical.propose(&context(0))?;
    assert_eq!(retry.tokens.len(), 2);
    assert_eq!(head.completed_executions()?, 2);
    assert_ne!(cells_bytes(&physical)?, before);
    physical.restore_boundary(old)?;
    assert_eq!(cells_bytes(&physical)?, before);
    Ok(())
}

#[test]
fn native_mtp_fixed_cell_envelopes_share_real_payload_at_pressure_and_buffer_retry_is_healthy()
-> anyhow::Result<()> {
    let (f, config) = fixture()?;
    let (_head, session, _cache) = load(&f, &config)?;
    let mut cells = fixed_cells::FixedCells::new(&session, &config, f.scope.clone())?
        .context("actual indexed cells")?;
    let original = cells.capture();
    let expected = original.raw_payloads()?;
    let values = original
        .0
        .values
        .iter()
        .map(|value| WorkflowStateValue::capture(value, &f.scope))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let base = f.manager.process_used(Tier::Host);
    f.manager.set_process_limit(Tier::Host, base)?;
    let imported = fixed_cells::own_state(original.0.phase, original.0.schema.clone(), values)?;
    assert_eq!(imported.raw_payloads()?, expected);
    let alias = imported.clone();
    cells.install(imported)?;
    assert!(std::rc::Rc::ptr_eq(&cells.capture().0, &alias.0));
    assert!(
        f.scope
            .allocate::<u8>(
                usize::try_from(LIMIT * 2)?,
                ProcessorAllocationRole::Scratch
            )
            .is_err(),
        "ordinary metadata must not bypass real numeric buffer admission"
    );
    assert_eq!(cells.capture().raw_payloads()?, expected);
    cells.restore(original)?;
    assert!(cells.inputs().is_ok());
    f.manager.set_process_limit(Tier::Host, LIMIT)?;
    let mut retry = f
        .scope
        .allocate::<u8>(128, ProcessorAllocationRole::Scratch)?;
    retry.as_mut_slice().fill(7);
    assert!(retry.as_slice().iter().all(|&value| value == 7));
    assert_eq!(
        alias.raw_payloads()?,
        expected,
        "external state alias retains actual payload"
    );
    Ok(())
}
