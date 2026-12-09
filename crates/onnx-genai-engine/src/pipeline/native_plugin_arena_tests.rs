use super::*;
use crate::NativePluginHostArenaCapacities;
use std::collections::BTreeSet;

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
        library,
        None,
        "shared_semantic_plugin",
        "mlx",
        cpu.clone(),
        Default::default(),
    )?);
    let build = |path: &Path| {
        InferenceSession::builder()
            .model(path)
            .execution_provider(plugin.clone())
            .fallback_execution_provider(cpu.clone())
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
        .fallback_execution_provider(cpu)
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
