#![cfg(target_os = "linux")]

use nxrt_ep_api::abi::{
    PLUGIN_FUSED_OP, PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition,
    PluginPartitionArtifact,
};
use nxrt_ir::{DataType, DeviceType, Graph, Node, NodeId, static_shape};
use nxrt_session::{DevicePreference, InferenceSession, SessionBuilder, SessionError, Tensor};

fn matmul_graph(dtype: DataType, opset: u64) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), opset);
    let a = graph.create_named_value("a", dtype, static_shape([2, 2]));
    let b = graph.create_named_value("b", dtype, static_shape([2, 2]));
    let y = graph.create_named_value("y", dtype, static_shape([2, 2]));
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![y],
    ));
    graph
}

fn builder(index: u32, dtype: DataType, opset: u64) -> SessionBuilder {
    InferenceSession::builder()
        .model_graph(matmul_graph(dtype, opset), Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index,
        })
}

fn build(index: u32, dtype: DataType, opset: u64) -> Result<InferenceSession, Box<SessionError>> {
    builder(index, dtype, opset)
        .option("optimization", "none")
        .option("opset_conversion", "none")
        .build()
        .map_err(Box::new)
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn discovered_rocm_plugin_executes_matmul_with_resident_reuse()
-> Result<(), Box<dyn std::error::Error>> {
    let mut session = build(0, DataType::Float32, 29)?;
    assert!(session.execution_provider_fallback_report().is_none());
    let a = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.])?;
    let b = Tensor::from_f32(&[2, 2], &[5., 6., 7., 8.])?;
    let host = session.run(&[("a", &a), ("b", &b)])?;
    assert_eq!(host[0].to_vec_f32(), [19., 22., 43., 50.]);

    let nodes = session.graph().nodes();
    assert_eq!(nodes.len(), 1);
    let node = nodes.values().next().unwrap();
    assert_eq!(node.op_type, PLUGIN_FUSED_OP);
    let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
    let kernel = artifact.kernel();
    assert_eq!(kernel.registered_device_ordinal(), Some(0));
    let resident = kernel.prepare_device_invocation(&[PluginOutputDisposition::Resident])?;
    let readback = kernel.prepare_device_invocation(&[PluginOutputDisposition::Host])?;
    let product = resident.run(
        vec![
            PluginDeviceInput::Host(a.as_bytes()),
            PluginDeviceInput::Host(b.as_bytes()),
        ],
        None,
    )?;
    let [PluginDeviceOutput::Resident(product)] = product.as_slice() else {
        panic!("AMD GPU plugin must produce a resident product");
    };
    let twice = readback.run(
        vec![
            PluginDeviceInput::Resident(product),
            PluginDeviceInput::Host(b.as_bytes()),
        ],
        None,
    )?;
    let [PluginDeviceOutput::Host(twice)] = twice.as_slice() else {
        panic!("expected explicit readback of the second product");
    };
    assert_eq!(
        twice.as_slice(),
        [249_f32, 290., 565., 658.].map(f32::to_ne_bytes).concat()
    );
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn rocm_plugin_rejects_bad_ordinal_and_unclaimed_matmul() {
    let invalid = build(u32::MAX, DataType::Float32, 29)
        .err()
        .expect("invalid GPU ordinal");
    assert!(format!("{invalid:#}").contains("ordinal"), "{invalid:#}");
    assert!(
        build(0, DataType::Int32, 29).is_err(),
        "strict ROCm must never fall back to CPU MatMul"
    );
    assert!(
        build(0, DataType::Float32, 28).is_err(),
        "strict ROCm must reject pre-29 graphs"
    );
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn standard_opset_conversion_routes_legacy_matmul_to_the_rocm_plugin()
-> Result<(), Box<dyn std::error::Error>> {
    let mut session = builder(0, DataType::Float32, 13)
        .option("opset_conversion", "strict")
        .build()?;
    assert_eq!(session.graph().opset_import(""), Some(29));
    assert!(session.execution_provider_fallback_report().is_none());
    let node = session.graph().nodes().values().next().unwrap();
    assert_eq!(node.op_type, PLUGIN_FUSED_OP);
    let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
    assert_eq!(artifact.kernel().registered_device_ordinal(), Some(0));
    let a = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.])?;
    let b = Tensor::from_f32(&[2, 2], &[5., 6., 7., 8.])?;
    assert_eq!(
        session.run(&[("a", &a), ("b", &b)])?[0].to_vec_f32(),
        [19., 22., 43., 50.]
    );
    assert!(matches!(
        builder(0, DataType::Int32, 13)
            .option("opset_conversion", "strict")
            .build(),
        Err(SessionError::OpsetConversion { diagnostics }) if diagnostics.contains("unsupported after conversion")
    ));
    Ok(())
}
