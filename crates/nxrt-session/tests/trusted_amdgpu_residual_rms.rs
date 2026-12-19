#![cfg(target_os = "linux")]

use std::{collections::HashMap, sync::Arc};

use nxrt_ep_api::abi::{
    PLUGIN_FUSED_OP, PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
    PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition, PluginPartitionArtifact,
    StrictDevicePluginSpec, amdgpu_plugin::discover_amdgpu_plugin_library,
};
use nxrt_ir::{Attribute, DataType, DeviceType, Dim, Graph, Node, NodeId, TensorData, WeightRef};
use nxrt_session::{DevicePreference, InferenceSession, PluginExecutionProvider, Tensor};

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_residual_rms_preserves_rounded_sum_and_reversed_output_ports()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let batch = graph.intern_symbol("batch");
    let seq = graph.intern_symbol("seq");
    let width = 193;
    let shape = vec![batch.into(), seq.into(), width.into()];
    let [a, b, residual, normalized] = ["lhs", "rhs", "residual", "normalized"]
        .map(|name| graph.create_named_value(name, DataType::Float32, shape.clone()));
    let scale = graph.create_named_value("scale", DataType::Float32, vec![Dim::Static(width)]);
    graph.set_initializer(
        scale,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![width],
                (0..width)
                    .flat_map(|i| (0.25 + (i % 15) as f32 * 0.125).to_le_bytes())
                    .collect(),
            )
            .into(),
        ),
    );
    graph.set_inputs(vec![a, b]);
    graph.set_outputs(vec![normalized, residual]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![residual],
    ));
    let mut norm = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(residual), Some(scale)],
        vec![normalized],
    );
    norm.attributes.insert("axis".into(), Attribute::Int(2));
    norm.attributes
        .insert("epsilon".into(), Attribute::Float(0.01));
    graph.insert_node(norm);

    let build = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("optimization", "none")
    };
    // SAFETY: Load the first-party plugin; the fixture supplies concrete symbolic extents.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            discover_amdgpu_plugin_library()?,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )?
    };
    let ep = Arc::new(PluginExecutionProvider::new(
        spec,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let mut cpu = build().device(DevicePreference::Cpu).build()?;
    let gpu = build().execution_provider(ep.clone()).build()?;
    assert!(gpu.execution_provider_fallback_report().is_none());
    assert_eq!(gpu.graph().num_nodes(), 1);
    let compiled = gpu.graph().nodes().values().next().unwrap();
    assert_eq!(compiled.op_type, PLUGIN_FUSED_OP);
    assert_eq!(compiled.input_values().count(), 2);
    assert_eq!(
        compiled
            .runtime_artifact::<PluginPartitionArtifact>()
            .unwrap()
            .shape_graph()
            .num_nodes(),
        2,
    );
    let resident = ep.prepare_resident_invocation(&gpu, &[PluginOutputDisposition::Resident; 2])?;
    let readback = ep.prepare_resident_invocation(&gpu, &[PluginOutputDisposition::Host; 2])?;
    for (b, s) in [(1, 1), (2, 5)] {
        let mut lhs: Vec<_> = (0..b * s * width)
            .map(|i| ((i % 17) as f32 - 8.) / 64.)
            .collect();
        let mut rhs: Vec<_> = (0..b * s * width)
            .map(|i| ((i % 13) as f32 - 6.) / 64.)
            .collect();
        lhs[0] = 16_777_216.;
        rhs[0] = 1.;
        let lhs = Tensor::from_f32(&[b, s, width], &lhs)?;
        let rhs = Tensor::from_f32(&[b, s, width], &rhs)?;
        let expected = cpu.run(&[("lhs", &lhs), ("rhs", &rhs)])?;
        let extents = HashMap::from([(batch, b), (seq, s)]);
        let x = resident.upload_input(0, lhs.as_bytes(), Some(&extents))?;
        let y = resident.upload_input(1, rhs.as_bytes(), Some(&extents))?;
        let inputs = || {
            vec![
                PluginDeviceInput::Resident(&x),
                PluginDeviceInput::Resident(&y),
            ]
        };
        assert!(matches!(
            resident.run(inputs(), Some(&extents))?.as_slice(),
            [
                PluginDeviceOutput::Resident(_),
                PluginDeviceOutput::Resident(_)
            ]
        ));
        let output = readback.run(inputs(), Some(&extents))?;
        let [
            PluginDeviceOutput::Host(norm),
            PluginDeviceOutput::Host(sum),
        ] = output.as_slice()
        else {
            panic!("expected normalized output followed by residual");
        };
        assert_eq!(sum.as_slice(), expected[1].as_bytes());
        assert_eq!(norm.len(), expected[0].as_bytes().len());
        for (&actual, want) in norm.as_chunks::<4>().0.iter().zip(expected[0].to_vec_f32()) {
            let actual = f32::from_ne_bytes(actual);
            assert!(
                (actual - want).abs() <= 2e-6 * (1.0 + want.abs()),
                "{actual} vs {want}"
            );
        }
    }
    Ok(())
}
