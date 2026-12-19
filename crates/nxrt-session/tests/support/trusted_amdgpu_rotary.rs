use std::{collections::HashMap, sync::Arc};

use nxrt_ep_api::abi::{
    PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    amdgpu_plugin::discover_amdgpu_plugin_library,
};
use nxrt_ir::{Attribute, Dim, SymbolId, TensorData, WeightRef};
use nxrt_session::PluginExecutionProvider;

use super::*;

const FREQUENCY: [f32; 3] = [1., 0.125, -0.5];

fn rotary_graph(axis: i64, axes_overridable: bool) -> (Graph, [SymbolId; 2]) {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let b = Dim::Symbolic(batch);
    let s = Dim::Symbolic(sequence);
    let (position_shape, column_shape, output_shape) = if axis == -1 {
        ([b, s], [b, s, 1.into()], [b, s, 3.into()])
    } else {
        (
            [b, 3.into()],
            [1.into(), b, 3.into()],
            [1.into(), b, 3.into()],
        )
    };
    let f32 = DataType::Float32;
    let i64 = DataType::Int64;
    let positions = graph.create_named_value("positions", i64, position_shape.to_vec());
    graph.add_input(positions);
    let axes = graph.create_named_value("axes", i64, static_shape([1]));
    graph.set_initializer(
        axes,
        WeightRef::Inline(TensorData::from_raw(i64, vec![1], axis.to_le_bytes().to_vec()).into()),
    );
    if axes_overridable {
        graph.add_input(axes);
    }
    let frequency = graph.create_named_value("frequency", f32, static_shape([FREQUENCY.len()]));
    graph.set_initializer(
        frequency,
        WeightRef::Inline(
            TensorData::from_raw(
                f32,
                vec![FREQUENCY.len()],
                FREQUENCY.map(f32::to_le_bytes).concat(),
            )
            .into(),
        ),
    );
    let cast = graph.create_value(f32, position_shape.to_vec());
    let column = graph.create_value(f32, column_shape.to_vec());
    let phase = graph.create_value(f32, output_shape.to_vec());
    let cosine = graph.create_named_value("cosine", f32, output_shape.to_vec());
    let sine = graph.create_named_value("sine", f32, output_shape.to_vec());
    let mut cast_node = Node::new(NodeId(0), "Cast", vec![Some(positions)], vec![cast]);
    cast_node.attributes.insert("to".into(), Attribute::Int(1));
    graph.insert_node(cast_node);
    for (op, inputs, output) in [
        ("Unsqueeze", vec![Some(cast), Some(axes)], column),
        ("Mul", vec![Some(frequency), Some(column)], phase),
        ("Cos", vec![Some(phase)], cosine),
        ("Sin", vec![Some(phase)], sine),
    ] {
        graph.insert_node(Node::new(NodeId(0), op, inputs, vec![output]));
    }
    graph.set_outputs(vec![sine, cosine]);
    (graph, [batch, sequence])
}

fn symbolic_rocm() -> Result<Arc<PluginExecutionProvider>, Box<dyn std::error::Error>> {
    // SAFETY: Load the locally built first-party AMD plugin.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            discover_amdgpu_plugin_library()?,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )
    }?;
    Ok(Arc::new(PluginExecutionProvider::new(
        spec,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?))
}

fn source(graph: Graph) -> SessionBuilder {
    InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("optimization", "none")
        .option("opset_conversion", "none")
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_symbolic_rocm_fuses_rotary_phase_with_resident_weights_and_reversed_results()
-> Result<(), Box<dyn std::error::Error>> {
    let (mut graph, [batch, sequence]) = rotary_graph(-1, false);
    let unused = graph.create_named_value("unused_weight", DataType::Float32, static_shape([2]));
    graph.set_initializer(
        unused,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [0.25f32, 0.75].map(f32::to_le_bytes).concat(),
            )
            .into(),
        ),
    );
    graph.validate().unwrap();
    let provider = symbolic_rocm()?;
    let session = source(graph.clone())
        .execution_provider(provider.clone())
        .build()?;
    let mut cpu = source(graph).device(DevicePreference::Cpu).build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    assert_eq!(session.graph().num_nodes(), 1);
    let node = session.graph().nodes().values().next().unwrap();
    assert_eq!(node.op_type, PLUGIN_FUSED_OP);
    assert_eq!(
        node.input_values().count(),
        1,
        "axes and weights are not feeds"
    );
    let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
    assert_eq!(artifact.kernel().registered_device_ordinal(), Some(0));
    let region = artifact.shape_graph();
    assert_eq!(region.num_nodes(), 5);
    assert!(
        region
            .initializers()
            .keys()
            .any(|&id| { region.value(id).name.as_deref() == Some("unused_weight") }),
        "the unused initializer must reach the strict source graph"
    );
    let mut initializers: Vec<_> = region
        .nodes()
        .values()
        .flat_map(Node::input_values)
        .filter(|&id| region.is_constant_initializer(id))
        .map(|id| region.value(id).name.as_deref().unwrap())
        .collect();
    initializers.sort_unstable();
    assert_eq!(initializers, ["axes", "frequency"]);
    assert_eq!(
        session
            .outputs()
            .iter()
            .map(|value| value.name.as_str())
            .collect::<Vec<_>>(),
        ["sine", "cosine"],
    );
    let resident =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Resident; 2])?;
    let readback =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host; 2])?;
    for (b, s) in [(1, 1), (2, 43), (1, 7)] {
        let positions: Vec<_> = (0..b * s).map(|i| (i as i64) * 29 - 17).collect();
        let input = Tensor::from_i64(&[b, s], &positions)?;
        let symbols = HashMap::from([(batch, b), (sequence, s)]);
        let uploaded = resident.upload_input(0, input.as_bytes(), Some(&symbols))?;
        let outputs = resident.run(vec![PluginDeviceInput::Resident(&uploaded)], Some(&symbols))?;
        assert!(matches!(
            outputs.as_slice(),
            [
                PluginDeviceOutput::Resident(_),
                PluginDeviceOutput::Resident(_)
            ]
        ));
        let output = readback.run(vec![PluginDeviceInput::Resident(&uploaded)], Some(&symbols))?;
        let expected = cpu.run(&[("positions", &input)])?;
        let [
            PluginDeviceOutput::Host(sine),
            PluginDeviceOutput::Host(cosine),
        ] = output.as_slice()
        else {
            panic!("strict rotary needs two explicit readbacks");
        };
        for (port, (actual, expected)) in [sine, cosine].into_iter().zip(expected).enumerate() {
            assert_eq!(expected.shape, [b, s, FREQUENCY.len()]);
            let expected = expected.to_vec_f32();
            assert_eq!(actual.len(), expected.len() * size_of::<f32>());
            for (lane, (actual, expected)) in actual
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_ne_bytes)
                .zip(expected)
                .enumerate()
            {
                assert!(
                    (actual - expected).abs() <= 2e-6,
                    "port {port} shape [{b},{s},3] lane {lane}: GPU {actual} vs CPU {expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_symbolic_rocm_rejects_rotary_without_final_immutable_axes()
-> Result<(), Box<dyn std::error::Error>> {
    let provider = symbolic_rocm()?;
    for (axis, overridable) in [(0, false), (-1, true)] {
        let (graph, _) = rotary_graph(axis, overridable);
        graph.validate().unwrap();
        let error = source(graph)
            .execution_provider(provider.clone())
            .build()
            .err()
            .expect("strict ROCm must reject an unproved rotary graph, not fall back");
        let error = format!("{error:#}");
        let expected = if overridable {
            "does not declare overridable initializer input support for 'axes'"
        } else {
            "Device initializers require one complete claim"
        };
        assert!(error.contains(expected), "{error}");
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_symbolic_rocm_rejects_a_rotary_region_with_only_one_observed_result()
-> Result<(), Box<dyn std::error::Error>> {
    let (mut graph, _) = rotary_graph(-1, false);
    graph.set_outputs(vec![graph.outputs()[0]]);
    graph.validate().unwrap();
    let mut cpu = source(graph.clone())
        .device(DevicePreference::Cpu)
        .build()?;
    let position = Tensor::from_i64(&[1, 1], &[0])?;
    let result = cpu.run(&[("positions", &position)])?;
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].to_vec_f32(), [0.; 3]);
    let error = source(graph)
        .execution_provider(symbolic_rocm()?)
        .build()
        .err()
        .expect("strict ROCm must decline an unobserved sine or cosine without falling back");
    let error = format!("{error:#}");
    assert!(
        error.contains("the Device outputs must depend on every node"),
        "{error}"
    );
    Ok(())
}
