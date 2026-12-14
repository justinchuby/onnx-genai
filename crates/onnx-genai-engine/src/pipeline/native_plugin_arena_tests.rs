use super::*;
use crate::NativePluginHostArenaCapacities;
use std::collections::BTreeSet;

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn trusted_device_plugin_runs_static_engine_component_without_host_fallback() -> anyhow::Result<()>
{
    use onnx_runtime_session::{
        plugin_interop::PluginDeviceEnumeration, plugin_interop::PluginDeviceFactory,
        plugin_interop::PluginDeviceGeometry,
    };
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let root = tempfile::tempdir()?;
    let library = root.path().join("fixture.so");
    anyhow::ensure!(
        std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-I"])
            .arg(crates.join("onnx-genai-ort/ort-sys/third_party/onnxruntime/include"))
            .arg(crates.join("onnx-runtime-session/tests/fixtures/plugin_device_profile.c"))
            .arg("-o")
            .arg(&library)
            .status()?
            .success(),
        "compile the synchronous fake Device plugin"
    );
    let path = root.path().join("component.onnx.textproto");
    std::fs::write(
        &path,
        r#"
        ir_version: 10
        opset_import { domain: "" version: 13 }
        graph {
            name: "static-device-component"
            node { input: "w" input: "x" output: "sum" op_type: "Add" }
            node { input: "sum" input: "y" output: "out" op_type: "Sub" }
            initializer { name: "w" data_type: 1 dims: 1 float_data: 6 }
            input { name: "x" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
            input { name: "y" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
            output { name: "out" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
        }
        "#,
    )?;
    let load = |device| {
        NativeComponentSet::load(
            NativeComponentSources::Files {
                models: &BTreeMap::from([("projection".into(), path.clone())]),
                weights: &crate::keyed_weights::GraphWeightFiles::default(),
            },
            device,
            Default::default(),
            None,
            &Default::default(),
        )
    };
    let host = NativeDecodeDevice::Plugin {
        library: library.clone(),
        registration_name: Some("initializer".into()),
        session_options: Default::default(),
        provider_name: "custom:42".into(),
        require_full_graph: true,
        dimension_overrides: vec![],
        plugin_host_resources: None,
    };
    let error = load(&host)
        .err()
        .expect("strict Host must not opt in to Device");
    assert!(
        format!("{error:#}").contains("fixture reached Host CreateEp"),
        "{error:#}"
    );
    // SAFETY: The fixture copies and computes synchronously and never retains boundary buffers.
    let strict_spec = |library, geometry| unsafe {
        crate::StrictDevicePluginSpec::new(
            library,
            Some("initializer".into()),
            "fixture",
            onnx_runtime_ir::DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            geometry,
        )
    };
    let symbolic = NativeDecodeDevice::TrustedDevicePlugin(strict_spec(
        root.path().join("must-not-load.so"),
        PluginDeviceGeometry::Symbolic,
    )?);
    let error = load(&symbolic)
        .err()
        .expect("workflow must reject symbolic geometry before loading the plugin");
    assert!(
        format!("{error:#}").contains("requires Strict Device with Static geometry"),
        "{error:#}"
    );
    let device = NativeDecodeDevice::TrustedDevicePlugin(strict_spec(
        library,
        PluginDeviceGeometry::Static,
    )?);
    let device = crate::engine::resolve_native_decode_device(Some(device), &Default::default())?;
    let error =
        crate::native_decode::NativeDecodeSession::load_with_io(&path, device.clone(), None, None)
            .err()
            .expect("decoder construction must reject a trusted Device profile");
    assert!(
        error
            .to_string()
            .contains("does not support trusted Device retained state"),
        "{error:#}"
    );
    let mut components = load(&device)?;
    let x = Value::from_f32_slice_as(&[5.], &[1], DataType::Float32)?;
    let y = Value::from_f32_slice_as(&[2.], &[1], DataType::Float32)?;
    let mut run = |storage| {
        components.run_component(
            "projection",
            &[("x", &x), ("y", &y)],
            &BTreeMap::new(),
            &BTreeMap::new(),
            None,
            storage,
        )
    };
    let error = run(NativeHostInvocationStorage::PrivateScratch)
        .err()
        .expect("private scratch must not fall back to reusable storage");
    assert!(
        format!("{error:#}").contains("cannot use private Host arenas"),
        "{error:#}"
    );
    for _ in 0..2 {
        let output = run(NativeHostInvocationStorage::CompletedReusable)?;
        assert_eq!(output[0].0, "out");
        assert_eq!(output[0].1.to_vec_f32_lossy()?, [9.]);
    }
    drop(components);

    std::fs::copy(
        crates.join("../tests/fixtures/onnx_genai_workflows/transcription_features/tokenizer.json"),
        root.path().join("tokenizer.json"),
    )?;
    std::fs::write(
        root.path().join("inference_metadata.yaml"),
        r#"
schema_version: v1.16
package:
  tokenizer:
    algorithm: word_level
    vocab_size: 32
    artifacts: [{location: tokenizer.json}]
    special_tokens: {bos_token_id: 2, eos_token_id: [3]}
pipeline:
  workflow:
    manifest: {}
    publication_mode: commit_only
    inputs:
      x:
        contract: {dtype: float32, shape: [1]}
        role: {kind: opaque}
        source: {kind: application, name: x}
        externally_suppliable: true
      y:
        contract: {dtype: float32, shape: [1]}
        role: {kind: opaque}
        source: {kind: application, name: y}
        externally_suppliable: true
    outputs:
      result:
        contract: {dtype: float32, shape: [1]}
        role: tensor
        stage: pre_adapter
        family: {kind: materialized}
    components:
      projection:
        implementation: {kind: onnx, artifact: component.onnx.textproto}
    steps:
      - kind: invoke
        component: projection
        inputs: {x: x, y: y}
        outputs: {out: projected}
      - {kind: emit, value: projected, output: result, mode: replace}
"#,
    )?;
    let config = crate::EngineConfig {
        decode_backend: crate::EngineDecodeBackend::Native,
        native_device: Some(device),
        ..crate::fixture_engine_config()
    };
    let mut engine = crate::Engine::from_dir(root.path(), config)?;
    let request = crate::PipelineGenerateRequest::new(crate::GenerateRequest::new(
        crate::GeneratePrompt::TokenIds(vec![2]),
    ))
    .with_input("x", x)
    .with_input("y", y);
    assert_eq!(
        engine
            .run_pipeline_outputs(request)?
            .aggregate("result")
            .context("read the Device component output published by Engine")?
            .to_vec_f32_lossy()?,
        [9.]
    );
    Ok(())
}

#[test]
#[ignore = "requires production resource-enabled MLX/Metal; set NXRT_MLX_PLUGIN_PATH"]
fn component_loader_keeps_plugin_arenas_across_real_warm_invocations() -> anyhow::Result<()> {
    let library = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .map(PathBuf::from)
        .context("set NXRT_MLX_PLUGIN_PATH to the resource-enabled production MLX plugin")?;
    anyhow::ensure!(
        library.is_file(),
        "MLX plugin does not exist: {}",
        library.display()
    );
    let root = tempfile::tempdir()?;
    let path = root.path().join("component.onnx.textproto");
    std::fs::write(
        &path,
        r#"
        ir_version: 10
        opset_import { domain: "" version: 13 }
        graph {
            name: "retained-native-plugin-arenas"
            node { input: "x" input: "w" output: "y" op_type: "Add" }
            initializer { name: "w" data_type: 1 dims: 2 float_data: -1 float_data: 1 }
            input { name: "x" type { tensor_type { elem_type: 1 shape { dim { dim_value: 2 } } } } }
            output { name: "y" type { tensor_type { elem_type: 1 shape { dim { dim_value: 2 } } } } }
        }
    "#,
    )?;
    let governor = crate::EngineResourceGovernor::new(
        crate::ResourceLimits {
            host_ram_limit: crate::ResourceLimit::Bytes(64 << 20),
            vram_limit: crate::ResourceLimit::Bytes(1 << 20),
            ..Default::default()
        },
        false,
        onnx_genai_scheduler::ModelKvConfig::known(1, 1),
        0,
    )?;
    let manager = governor.process_memory_manager();
    let device = NativeDecodeDevice::Plugin {
        library,
        registration_name: None,
        session_options: Default::default(),
        provider_name: "mlx".into(),
        require_full_graph: false,
        dimension_overrides: Vec::new(),
        plugin_host_resources: Some(crate::NativePluginHostResources::Arenas(
            NativePluginHostArenaCapacities {
                weights: onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
                session_workspace: onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
                step_workspace: onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
            },
        )),
    };
    let mut components = NativeComponentSet::load(
        crate::pipeline::native_component::NativeComponentSources::Files {
            models: &BTreeMap::from([("projection".into(), path)]),
            weights: &crate::keyed_weights::GraphWeightFiles::default(),
        },
        &device,
        governor.managed_cpu_memory_resources(Default::default())?,
        Some(governor.mapping_admission()),
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )?;
    let arenas = || -> BTreeSet<u64> {
        manager
            .snapshot()
            .unwrap()
            .external_capacities
            .into_iter()
            .filter(|row| row.tier == onnx_runtime_memory_api::Tier::Host && row.bytes >= 8 << 20)
            .map(|row| row.id)
            .collect()
    };
    let original = arenas();
    assert_eq!(
        original.len(),
        3,
        "one real component prepares its own three retained arenas"
    );
    for values in [[-3., 2.], [4., 5.], [-1., 0.]] {
        let x = Value::from_f32_slice_as(&values, &[2], DataType::Float32)?;
        let output = components.run_component(
            "projection",
            &[("x", &x)],
            &BTreeMap::new(),
            &BTreeMap::new(),
            None,
            NativeHostInvocationStorage::CompletedReusable,
        )?;
        assert_eq!(output[0].0, "y");
        assert_eq!(
            output[0].1.to_vec_f32_lossy()?,
            [values[0] - 1., values[1] + 1.]
        );
        assert_eq!(
            arenas(),
            original,
            "warm component calls retain their original arenas"
        );
    }
    assert_eq!(components.run_count(), 3);
    drop(components);
    assert!(
        arenas().is_disjoint(&original),
        "component destruction releases its native arena backing"
    );
    Ok(())
}

#[test]
#[ignore = "requires production MLX semantic inventory/Metal; set NXRT_MLX_PLUGIN_PATH"]
fn shared_plugin_provider_keeps_each_graphs_actual_compiled_artifact() -> anyhow::Result<()> {
    let library = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .map(PathBuf::from)
        .context("set NXRT_MLX_PLUGIN_PATH to the production MLX plugin with semantic inventory")?;
    let root = tempfile::tempdir()?;
    let paths = [
        root.path().join("add.onnx.textproto"),
        root.path().join("mul.onnx.textproto"),
    ];
    for (path, operation, weight) in [(&paths[0], "Add", 1), (&paths[1], "Mul", 2)] {
        std::fs::write(
            path,
            format!(
                r#"
            ir_version: 10
            opset_import {{ domain: "" version: 13 }}
            graph {{
                name: "same-local-ids-distinct-compiled-plan"
                node {{ input: "x" input: "w" output: "y" op_type: "{operation}" }}
                initializer {{ name: "w" data_type: 1 dims: 2 float_data: {weight} float_data: {weight} }}
                input {{ name: "x" type {{ tensor_type {{ elem_type: 1 shape {{ dim {{ dim_value: 2 }} }} }} }} }}
                output {{ name: "y" type {{ tensor_type {{ elem_type: 1 shape {{ dim {{ dim_value: 2 }} }} }} }} }}
            }}
        "#
            ),
        )?;
    }
    let cpu: Arc<dyn onnx_runtime_ep_api::ExecutionProvider> = Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(Default::default())?,
    );
    let plugin = Arc::new(onnx_runtime_session::PluginExecutionProvider::new(
        onnx_runtime_session::plugin_interop::NativePluginSpec::host(
            library,
            None,
            "shared_semantic_plugin",
            "mlx",
            Default::default(),
            onnx_runtime_session::plugin_interop::HostPluginPlacement::AllowCpuFallback,
        )?,
        cpu.clone(),
    )?);
    let build = |path: &Path| {
        InferenceSession::builder()
            .model(path)
            .execution_provider(plugin.clone())
            .cpu_fallback_provider(cpu.clone())
            .option("optimization", "none")
            .build()
            .map_err(anyhow::Error::from)
    };
    let mut first = build(&paths[0])?;
    // No first Run or inventory may populate an executor kernel cache before
    // compiling the second graph with the same provider and local node IDs.
    let mut second = build(&paths[1])?;
    let mut cloned = InferenceSession::builder()
        .model_graph(first.graph().clone(), first.initializer_store().clone())
        .execution_provider(plugin)
        .cpu_fallback_provider(cpu)
        .option("optimization", "none")
        .build()?;
    let x = Tensor::from_f32(&[2], &[1., 2.])?;
    for (session, expected) in [
        (&mut first, [2., 3.]),
        (&mut second, [2., 4.]),
        (&mut cloned, [2., 3.]),
    ] {
        let mut semantic_states = 0;
        session.visit_node_execution_states(|_, _| {
            semantic_states += 1;
            Ok(())
        })?;
        assert_eq!(
            semantic_states, 0,
            "only an actual stateless declaration certifies this plan"
        );
        assert_eq!(session.run(&[("x", &x)])?[0].to_vec_f32(), expected);
    }
    Ok(())
}
