use super::*;
use crate::{Engine, EngineConfig, EngineDecodeBackend, NativePluginHostArenaCapacities};
use onnx_runtime_memory_governor::ProcessMemoryManager;
use std::collections::BTreeSet;

fn capacities(bytes: u64) -> NativePluginHostArenaCapacities {
    NativePluginHostArenaCapacities {
        weights: onnx_runtime_ep_api::CapacityRange::exact(bytes),
        session_workspace: onnx_runtime_ep_api::CapacityRange::exact(bytes),
        step_workspace: onnx_runtime_ep_api::CapacityRange::exact(bytes),
    }
}

fn plugin(host_arenas: Option<NativePluginHostArenaCapacities>) -> NativeDecodeDevice {
    let library = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .map(std::path::PathBuf::from)
        .expect("set NXRT_MLX_PLUGIN_PATH to the resource-enabled production MLX plugin");
    assert!(
        library.is_file(),
        "MLX plugin does not exist: {}",
        library.display()
    );
    NativeDecodeDevice::Plugin {
        library,
        registration_name: None,
        session_options: Default::default(),
        provider_name: "mlx".into(),
        require_full_graph: false,
        dimension_overrides: Vec::new(),
        plugin_host_resources: host_arenas.map(crate::NativePluginHostResources::Arenas),
    }
}

fn package() -> anyhow::Result<tempfile::TempDir> {
    package_with_external_layout(64, 72)
}

fn package_with_external_layout(
    offset: usize,
    file_bytes: usize,
) -> anyhow::Result<tempfile::TempDir> {
    anyhow::ensure!(
        file_bytes >= offset + 8,
        "external fixture must retain both bias values"
    );
    use onnx_runtime_ir::WeightRef;
    let root = tempfile::tempdir()?;
    let source = tiny_decoder(false);
    let mut graph = source.graph().clone();
    let raw = graph.outputs()[0];
    graph
        .value_mut(raw)
        .set_name(Some("unbiased_logits".into()));
    let mut shape = graph.value(raw).shape().to_vec();
    *shape.last_mut().unwrap() = 2.into();
    let logits = graph.create_named_value("logits", DataType::Float32, shape);
    let past = graph
        .inputs()
        .iter()
        .copied()
        .find(|&value| graph.value(value).name.as_deref() == Some("past_key_values.0.key"))
        .unwrap();
    let history = graph.create_value(DataType::Float32, vec![]);
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![past],
        history,
        &[
            ("axes", Attribute::Ints(vec![0, 1, 2, 3])),
            ("keepdims", Attribute::Int(0)),
        ],
    );
    let contextual = graph.create_value(DataType::Float32, graph.value(raw).shape().to_vec());
    insert_op(&mut graph, "Add", vec![raw, history], contextual, &[]);
    let bias = graph.create_named_value("external_bias", DataType::Float32, static_shape([2]));
    graph.set_initializer(
        bias,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![2],
            [(-1_f32).to_le_bytes(), 1_f32.to_le_bytes()].concat(),
        ))),
    );
    insert_op(&mut graph, "Add", vec![contextual, bias], logits, &[]);
    let mut outputs = graph.outputs().to_vec();
    outputs[0] = logits;
    graph.set_outputs(outputs);
    let mut model =
        onnx_runtime_loader::encode_model_proto(&onnx_runtime_loader::Model::new(&graph))?;
    let bias = model
        .graph
        .as_mut()
        .unwrap()
        .initializer
        .iter_mut()
        .find(|tensor| tensor.name == "external_bias")
        .unwrap();
    bias.raw_data.clear();
    bias.data_location = 1;
    bias.external_data = [
        ("location", "weights.bin".to_owned()),
        ("offset", offset.to_string()),
        ("length", "8".to_owned()),
    ]
    .into_iter()
    .map(
        |(key, value)| onnx_runtime_loader::proto::onnx::StringStringEntryProto {
            key: key.into(),
            value,
        },
    )
    .collect();
    let mut bytes = vec![0; offset];
    bytes.extend([(-1_f32).to_le_bytes(), 1_f32.to_le_bytes()].concat());
    bytes.resize(file_bytes, 0);
    std::fs::write(root.path().join("weights.bin"), bytes)?;
    std::fs::write(root.path().join("decoder.onnx"), model.encode_to_vec())?;
    let authored = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-engine");
    let metadata = std::fs::read_to_string(authored.join("inference_metadata.yaml"))?
        .replace("artifact: model.onnx.textproto", "artifact: decoder.onnx");
    std::fs::write(root.path().join("inference_metadata.yaml"), metadata)?;
    std::fs::copy(
        authored.join("tokenizer.json"),
        root.path().join("tokenizer.json"),
    )?;
    Ok(root)
}

// These are retained native arena grants, not a count of all transient loans or RSS.
fn arena_grants(manager: &ProcessMemoryManager, minimum: u64) -> BTreeSet<u64> {
    manager
        .snapshot()
        .unwrap()
        .external_capacities
        .into_iter()
        .filter(|row| row.tier == onnx_runtime_memory_api::Tier::Host && row.bytes >= minimum)
        .map(|row| row.id)
        .collect()
}

fn governor(host_bytes: u64) -> anyhow::Result<crate::EngineResourceGovernor> {
    crate::EngineResourceGovernor::new(
        crate::ResourceLimits {
            host_ram_limit: crate::ResourceLimit::Bytes(host_bytes),
            vram_limit: crate::ResourceLimit::Bytes(1 << 20),
            ..Default::default()
        },
        false,
        onnx_genai_scheduler::ModelKvConfig::known(1, 1),
        0,
    )
    .map_err(Into::into)
}

fn decoder(
    path: &Path,
    governor: &crate::EngineResourceGovernor,
    host_arenas: NativePluginHostArenaCapacities,
) -> anyhow::Result<NativeDecodeSession> {
    decoder_on(path, governor, plugin(Some(host_arenas)))
}

fn decoder_on(
    path: &Path,
    governor: &crate::EngineResourceGovernor,
    device: NativeDecodeDevice,
) -> anyhow::Result<NativeDecodeSession> {
    let io = tiny_decoder_io();
    NativeDecodeSession::load_with_resources(
        crate::native_model_source::NativeModelSource::File((path).to_path_buf()),
        device,
        NativeDecodeLoadOptions {
            onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
            state_scope: crate::ProcessorAllocationScope::external_host(
                Arc::new(governor.memory().clone()),
                &governor.process_memory_manager(),
            )?,
            parameter_overlay_sources: &[],
            external_mapping_admission: Some(governor.mapping_admission()),
            keyed_weight_files: &[],
            cpu_resources: governor.cpu_memory_resources(Default::default()),
            #[cfg(feature = "native-cuda")]
            cuda_offload_policy: None,
            #[cfg(feature = "native-cuda")]
            cuda_memory_governor: Arc::new(governor.memory().clone()),
            #[cfg(feature = "native-cuda")]
            process_memory_manager: governor.process_memory_manager(),
            io: Some(&io),
            metadata_max_len: Some(16),
            key_sequence_lengths_policy: crate::decode::KeySequenceLengthsPolicy::Canonical,
            decode_precision: onnx_runtime_session::DecodePrecision::Model,
            decode_batch: Some(1),
        },
    )
}

fn host_page_size() -> anyhow::Result<usize> {
    #[cfg(unix)]
    {
        // SAFETY: querying this process's page size has no pointer arguments.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        anyhow::ensure!(
            page > 0,
            "query the host page size for the mapped MLX fixture"
        );
        Ok(usize::try_from(page)?)
    }
    #[cfg(not(unix))]
    {
        anyhow::bail!("MLX Engine test requires a Unix Metal host")
    }
}

fn engine_mode(scoped: bool) -> anyhow::Result<()> {
    // NoCopy import requires an actual page-aligned source and a page-rounded
    // file tail. Keep the ordinary short-file fixture for scoped-copy tests.
    let page = host_page_size()?;
    let root = package_with_external_layout(page, 2 * page)?;
    let mut engine = Engine::from_dir(
        root.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(plugin(scoped.then(|| capacities(8 << 20)))),
            limits: crate::ResourceLimits {
                host_ram_limit: crate::ResourceLimit::Bytes(96 << 20),
                vram_limit: crate::ResourceLimit::Bytes(16 << 20),
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    assert!(
        engine._environment.is_none(),
        "Native Engine must not create ORT"
    );
    assert!(
        engine.native_session.is_some(),
        "use the actual decoder loader"
    );
    let manager = engine.governor.process_memory_manager();
    let ids = arena_grants(&manager, 8 << 20);
    assert_eq!(ids.len(), if scoped { 3 } else { 0 });
    for _ in 0..2 {
        let mut request = crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![0, 1]));
        request.options.greedy = true;
        request.options.max_new_tokens = 3;
        request.options.stop_on_eos = false;
        let output = engine.generate(request)?;
        assert_eq!(&*output.token_ids, &[1, 1, 1]);
        assert_eq!(
            arena_grants(&manager, 8 << 20),
            ids,
            "warm requests must reuse the original retained native arenas"
        );
    }
    drop(engine);
    assert!(
        arena_grants(&manager, 8 << 20).is_disjoint(&ids),
        "original native arena grants retire after the Engine releases its backend"
    );
    Ok(())
}

#[test]
#[ignore = "requires production resource-enabled MLX/Metal; set NXRT_MLX_PLUGIN_PATH"]
fn engine_plugin_arenas_execute_real_warm_generation() -> anyhow::Result<()> {
    engine_mode(true)
}

#[test]
#[ignore = "requires production resource-enabled MLX/Metal; set NXRT_MLX_PLUGIN_PATH"]
fn engine_unscoped_plugin_executes_real_warm_generation() -> anyhow::Result<()> {
    engine_mode(false)
}

#[test]
#[ignore = "requires production resource-enabled MLX/Metal; set NXRT_MLX_PLUGIN_PATH"]
fn plugin_scope_shortage_recovers_and_new_sessions_own_independent_arenas() -> anyhow::Result<()> {
    let root = package()?;
    let path = root.path().join("decoder.onnx");
    let small = governor(20 << 20)?;
    let error = match decoder(&path, &small, capacities(8 << 20)) {
        Ok(_) => anyhow::bail!("three arenas must not fit in the actual small Host authority"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("Host arena"), "{error:#}");
    let mut preferred = capacities(4 << 20);
    preferred.weights = onnx_runtime_ep_api::CapacityRange::new(4 << 20, 16 << 20)?;
    preferred.session_workspace = onnx_runtime_ep_api::CapacityRange::new(4 << 20, 8 << 20)?;
    preferred.step_workspace = onnx_runtime_ep_api::CapacityRange::new(4 << 20, 8 << 20)?;
    let mut recovered = decoder(&path, &small, preferred)?;
    assert_eq!(
        arena_grants(&small.process_memory_manager(), 4 << 20).len(),
        3,
        "oversized group preferences must leave three live minimum-fit arenas"
    );
    assert_eq!(recovered.decode(&[1], 0)?.last().unwrap(), &[0., 2.]);
    drop(recovered);

    let shared = governor(96 << 20)?;
    let manager = shared.process_memory_manager();
    let config = capacities(8 << 20);
    let mut first = decoder(&path, &shared, config)?;
    let first_ids = arena_grants(&manager, 8 << 20);
    assert_eq!(first_ids.len(), 3);
    let mut second = decoder(&path, &shared, config)?;
    let both = arena_grants(&manager, 8 << 20);
    let second_ids: BTreeSet<_> = both.difference(&first_ids).copied().collect();
    assert_eq!(
        second_ids.len(),
        3,
        "configuration clones do not share arenas"
    );
    let prefill = first.decode(&[0, 1], 0)?;
    assert_eq!(prefill.get(0).unwrap(), &[-1., 1.]);
    assert_eq!(prefill.last().unwrap(), &[0., 2.]);
    drop(prefill);
    let saved = first.snapshot_past()?;
    assert_eq!(first.decode(&[1], 2)?.last().unwrap(), &[1., 3.]);
    assert_eq!(first.decode(&[1], 3)?.last().unwrap(), &[2., 4.]);
    first.restore_past_snapshot(&saved)?;
    assert_eq!(first.current_len(), 2);
    assert_eq!(
        first.snapshot_past()?.host_contents(),
        saved.host_contents()
    );
    assert_eq!(
        first.decode(&[1], 2)?.last().unwrap(),
        &[1., 3.],
        "A→B→restore A must restore actual KV-dependent output through the plugin"
    );
    assert_eq!(second.decode(&[1], 0)?.last().unwrap(), &[0., 2.]);
    drop(first);
    assert_eq!(arena_grants(&manager, 8 << 20), second_ids);
    assert_eq!(second.decode(&[1], 1)?.last().unwrap(), &[1., 3.]);
    drop(second);
    assert!(arena_grants(&manager, 8 << 20).is_disjoint(&both));
    Ok(())
}

#[test]
#[ignore = "requires production MLX plus its prior image; set NXRT_MLX_LEGACY_PLUGIN_PATH"]
fn legacy_plugin_cannot_certify_opaque_semantic_state() -> anyhow::Result<()> {
    let root = package()?;
    let governor = governor(64 << 20)?;
    let mut device = plugin(Some(capacities(8 << 20)));
    let NativeDecodeDevice::Plugin { library, .. } = &mut device else {
        unreachable!()
    };
    *library = std::env::var_os("NXRT_MLX_LEGACY_PLUGIN_PATH")
        .map(std::path::PathBuf::from)
        .context("set NXRT_MLX_LEGACY_PLUGIN_PATH to a plugin without semantic inventory")?;
    let mut opaque = decoder_on(&root.path().join("decoder.onnx"), &governor, device)?;
    let error = opaque
        .snapshot_past()
        .err()
        .context("an opaque plugin must refuse an actual portable snapshot request")?;
    let message = format!("{error:#}");
    assert!(message.contains("semantic"), "{message}");
    assert!(message.contains("nxrt_get_semantic_state_api"), "{message}");
    Ok(())
}

#[test]
#[ignore = "requires production resource-enabled MLX/Metal; set NXRT_MLX_PLUGIN_PATH"]
fn random_plugin_claim_cannot_certify_stateless_inventory() -> anyhow::Result<()> {
    let root = package()?;
    let path = root.path().join("decoder.onnx");
    let mut model =
        onnx_runtime_loader::proto::onnx::ModelProto::decode(std::fs::read(&path)?.as_slice())?;
    let graph = model.graph.as_mut().unwrap();
    let logits = graph
        .node
        .iter_mut()
        .find(|node| node.output.iter().any(|name| name == "logits"))
        .unwrap();
    logits.output[0] = "deterministic_logits".into();
    graph
        .node
        .push(onnx_runtime_loader::proto::onnx::NodeProto {
            op_type: "RandomNormalLike".into(),
            input: vec!["deterministic_logits".into()],
            output: vec!["random_logits".into()],
            ..Default::default()
        });
    graph
        .node
        .push(onnx_runtime_loader::proto::onnx::NodeProto {
            op_type: "Add".into(),
            input: vec!["deterministic_logits".into(), "random_logits".into()],
            output: vec!["logits".into()],
            ..Default::default()
        });
    std::fs::write(&path, model.encode_to_vec())?;
    let governor = governor(64 << 20)?;
    let mut random = decoder(&path, &governor, capacities(8 << 20))?;
    let error = random
        .snapshot_past()
        .err()
        .context("a plugin claim consuming hidden RNG state must refuse a stateless snapshot")?;
    let message = format!("{error:#}");
    assert!(message.contains("semantic"), "{message}");
    assert!(message.contains("RandomNormalLike"), "{message}");
    Ok(())
}
