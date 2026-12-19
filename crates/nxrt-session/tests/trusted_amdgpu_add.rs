#![cfg(target_os = "linux")]

use nxrt_ep_api::abi::{
    PLUGIN_FUSED_OP, PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
    PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition, PluginPartitionArtifact,
    StrictDevicePluginSpec,
    amdgpu_plugin::{AMDGPU_PROVIDER_NAME, discover_amdgpu_plugin_library},
};
use nxrt_ir::{DataType, DeviceType, Dim, Graph, Node, NodeId};
use nxrt_session::{InferenceSession, PluginExecutionProvider, Tensor};
use std::{collections::HashMap, sync::Arc};

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_add_reuses_resident_output_and_recovers_bad_extents()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let shape = vec![
        Dim::Symbolic(batch),
        Dim::Symbolic(sequence),
        Dim::Static(37),
    ];
    let lhs = graph.create_named_value("lhs", DataType::Float32, shape.clone());
    let rhs = graph.create_named_value("rhs", DataType::Float32, shape.clone());
    let y = graph.create_named_value("y", DataType::Float32, shape);
    graph.set_inputs(vec![lhs, rhs]);
    graph.set_outputs(vec![y]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(lhs), Some(rhs)],
        vec![y],
    ));
    // SAFETY: Load the trusted bundled plugin and bind every symbolic axis
    // explicitly for each invocation.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            discover_amdgpu_plugin_library()?,
            None,
            AMDGPU_PROVIDER_NAME,
            DeviceType::Rocm,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )
    }?;
    let provider = Arc::new(PluginExecutionProvider::new(
        spec,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(provider.clone())
        .option("optimization", "none")
        .option("opset_conversion", "none")
        .build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    assert_eq!(session.graph().nodes().len(), 1);
    let node = session.graph().nodes().values().next().unwrap();
    assert_eq!(node.op_type, PLUGIN_FUSED_OP);
    let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
    assert_eq!(artifact.kernel().registered_device_ordinal(), Some(0));
    let resident =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Resident])?;
    let read = provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host])?;
    for (b, s) in [(1, 1), (2, 5)] {
        let shape = [b, s, 37];
        let lhs: Vec<_> = (0..b * s * 37).map(|i| (i as f32 - 40.) / 13.).collect();
        let rhs: Vec<_> = (0..b * s * 37)
            .map(|i| ((i * 3) % 29) as f32 / 7.)
            .collect();
        let a = Tensor::from_f32(&shape, &lhs)?;
        let b_tensor = Tensor::from_f32(&shape, &rhs)?;
        let extents = HashMap::from([(batch, b), (sequence, s)]);
        let a = resident.upload_input(0, a.as_bytes(), Some(&extents))?;
        let b_tensor = resident.upload_input(1, b_tensor.as_bytes(), Some(&extents))?;
        let args = || {
            vec![
                PluginDeviceInput::Resident(&a),
                PluginDeviceInput::Resident(&b_tensor),
            ]
        };
        let wrong = HashMap::from([(batch, b), (sequence, s + 1)]);
        let Err(error) = resident.run(args(), Some(&wrong)) else {
            panic!("wrong extents must not publish an output");
        };
        assert!(
            error
                .to_string()
                .contains("resident input must be a distinct completed"),
            "{error}"
        );
        let output = resident.run(args(), Some(&extents))?;
        let [PluginDeviceOutput::Resident(sum)] = output.as_slice() else {
            panic!("Add must produce resident device output");
        };
        let result = read.run(
            vec![
                PluginDeviceInput::Resident(sum),
                PluginDeviceInput::Resident(&b_tensor),
            ],
            Some(&extents),
        )?;
        let [PluginDeviceOutput::Host(actual)] = result.as_slice() else {
            panic!("expected only the final explicit readback");
        };
        let expected: Vec<_> = lhs
            .into_iter()
            .zip(rhs)
            .flat_map(|(a, b)| ((a + b) + b).to_ne_bytes())
            .collect();
        assert_eq!(*actual, expected);
    }
    Ok(())
}
