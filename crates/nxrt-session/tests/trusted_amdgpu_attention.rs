#![cfg(target_os = "linux")]

use std::{collections::HashMap, sync::Arc};

use nxrt_ep_api::abi::{
    PLUGIN_FUSED_OP, PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
    PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition, PluginPartitionArtifact,
    StrictDevicePluginSpec, amdgpu_plugin::discover_amdgpu_plugin_library,
};
use nxrt_ir::{Attribute, DataType, DeviceType, Dim, Graph, Node, NodeId, SymbolId};
use nxrt_session::{DevicePreference, InferenceSession, PluginExecutionProvider, Tensor};

fn graph(b: usize, qh: usize, kh: usize, kd: usize, vd: usize) -> (Graph, [SymbolId; 3]) {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let seq = graph.intern_symbol("sequence");
    let past = graph.intern_symbol("past");
    let present = graph.intern_symbol("present");
    let activation = |width| vec![Dim::Static(b), Dim::Symbolic(seq), Dim::Static(width)];
    let kv = |length, width| {
        vec![
            Dim::Static(b),
            Dim::Static(kh),
            Dim::Symbolic(length),
            Dim::Static(width),
        ]
    };
    let q = graph.create_named_value("q", DataType::Float32, activation(qh * kd));
    let k = graph.create_named_value("k", DataType::Float32, activation(kh * kd));
    let v = graph.create_named_value("v", DataType::Float32, activation(kh * vd));
    let pk = graph.create_named_value("past_k", DataType::Float32, kv(past, kd));
    let pv = graph.create_named_value("past_v", DataType::Float32, kv(past, vd));
    let y = graph.create_named_value("y", DataType::Float32, activation(qh * vd));
    let yo_k = graph.create_named_value("present_k", DataType::Float32, kv(present, kd));
    let yo_v = graph.create_named_value("present_v", DataType::Float32, kv(present, vd));
    graph.set_inputs(vec![q, k, v, pk, pv]);
    graph.set_outputs(vec![y, yo_k, yo_v]);
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
        vec![y, yo_k, yo_v],
    );
    node.attributes.extend([
        ("is_causal".into(), Attribute::Int(1)),
        ("q_num_heads".into(), Attribute::Int(qh as i64)),
        ("kv_num_heads".into(), Attribute::Int(kh as i64)),
        ("scale".into(), Attribute::Float(0.17)),
    ]);
    graph.insert_node(node);
    (graph, [seq, past, present])
}

fn data(shape: [usize; 3], salt: usize) -> Tensor {
    let count = shape.iter().product::<usize>();
    let values: Vec<_> = (0..count)
        .map(|i| (((i * 13 + salt * 7) % 31) as f32 - 15.) / 16.)
        .collect();
    Tensor::from_f32(&shape, &values).unwrap()
}

fn as_f32(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|part| f32::from_ne_bytes(part.try_into().unwrap()))
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn symbolic_rocm_attention_reuses_present_kv_across_prefill_and_decode()
-> Result<(), Box<dyn std::error::Error>> {
    let library = discover_amdgpu_plugin_library()?;
    // SAFETY: this test trusts the local AMD plugin. The caller supplies
    // concrete logical extents for every symbolic port on each invocation.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            library,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )
    }?;
    for (batch, qh, kh, kd, vd) in [(2, 6, 3, 64, 64), (1, 4, 2, 137, 131)] {
        let (graph, [sequence, past, present]) = graph(batch, qh, kh, kd, vd);
        let builder = || {
            InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .option("optimization", "none")
                .option("opset_conversion", "none")
        };
        let mut cpu = builder().device(DevicePreference::Cpu).build()?;
        let cpu_provider = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?);
        let provider = Arc::new(PluginExecutionProvider::new(spec.clone(), cpu_provider)?);
        let session = builder().execution_provider(provider.clone()).build()?;
        assert!(session.execution_provider_fallback_report().is_none());
        let node = session.graph().nodes().values().next().unwrap();
        assert_eq!(node.op_type, PLUGIN_FUSED_OP);
        let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
        assert_eq!(artifact.kernel().registered_device_ordinal(), Some(0));
        let source = artifact.shape_graph().nodes().values().next().unwrap();
        assert!(source.inputs()[3].is_none());
        let execution = provider.prepare_resident_invocation(
            &session,
            &[
                PluginOutputDisposition::Host,
                PluginOutputDisposition::Resident,
                PluginOutputDisposition::Resident,
            ],
        )?;
        let readback =
            provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host; 3])?;
        let mut pk = Tensor::zeros(DataType::Float32, vec![batch, kh, 0, kd])?;
        let mut pv = Tensor::zeros(DataType::Float32, vec![batch, kh, 0, vd])?;
        let mut resident = None;
        let mut p = 0;
        for s in [3, 1, 2] {
            let q = data([batch, s, qh * kd], 11 + p);
            let k = data([batch, s, kh * kd], 23 + p);
            let v = data([batch, s, kh * vd], 37 + p);
            let expected = cpu.run(&[
                ("q", &q),
                ("k", &k),
                ("v", &v),
                ("past_k", &pk),
                ("past_v", &pv),
            ])?;
            let extents = HashMap::from([(sequence, s), (past, p), (present, p + s)]);
            let inputs = || {
                let mut inputs = vec![
                    PluginDeviceInput::Host(q.as_bytes()),
                    PluginDeviceInput::Host(k.as_bytes()),
                    PluginDeviceInput::Host(v.as_bytes()),
                ];
                if let Some((pk, pv)) = &resident {
                    inputs.extend([
                        PluginDeviceInput::Resident(pk),
                        PluginDeviceInput::Resident(pv),
                    ]);
                } else {
                    inputs.extend([PluginDeviceInput::Host(&[]), PluginDeviceInput::Host(&[])]);
                }
                inputs
            };
            let bytes = readback.run(inputs(), Some(&extents))?;
            let [
                PluginDeviceOutput::Host(y),
                PluginDeviceOutput::Host(next_k),
                PluginDeviceOutput::Host(next_v),
            ] = bytes.as_slice()
            else {
                panic!("expected three explicit readbacks");
            };
            let want = expected[0].to_vec_f32();
            assert_eq!(y.len(), want.len() * 4);
            assert!(
                as_f32(y)
                    .zip(want)
                    .all(|(got, want)| (got - want).abs() <= 2e-5),
                "B={batch} S={s} P={p} QH={qh} K={kd} V={vd}"
            );
            assert_eq!(next_k.as_slice(), expected[1].as_bytes());
            assert_eq!(next_v.as_slice(), expected[2].as_bytes());
            let [actual, k_resident, v_resident]: [_; 3] = execution
                .run(inputs(), Some(&extents))?
                .try_into()
                .ok()
                .expect("three outputs");
            assert!(matches!(actual, PluginDeviceOutput::Host(actual) if actual == *y));
            let (
                PluginDeviceOutput::Resident(k_resident),
                PluginDeviceOutput::Resident(v_resident),
            ) = (k_resident, v_resident)
            else {
                panic!("KV must remain resident");
            };
            resident = Some((k_resident, v_resident));
            pk = expected[1].clone();
            pv = expected[2].clone();
            p += s;
        }
        let (rk, rv) = resident.as_ref().unwrap();
        let q = data([batch, 1, qh * kd], 41);
        let k = data([batch, 1, kh * kd], 43);
        let v = data([batch, 1, kh * vd], 47);
        let wrong = HashMap::from([(sequence, 1), (past, p), (present, p + 2)]);
        let Err(error) = execution.run(
            vec![
                PluginDeviceInput::Host(q.as_bytes()),
                PluginDeviceInput::Host(k.as_bytes()),
                PluginDeviceInput::Host(v.as_bytes()),
                PluginDeviceInput::Resident(rk),
                PluginDeviceInput::Resident(rv),
            ],
            Some(&wrong),
        ) else {
            panic!("mismatched logical present extent must not publish outputs");
        };
        assert!(
            error.to_string().contains("requested shape differs"),
            "{error:#}"
        );
    }
    Ok(())
}
