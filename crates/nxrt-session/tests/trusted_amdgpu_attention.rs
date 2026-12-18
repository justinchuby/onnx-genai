#![cfg(target_os = "linux")]

use std::{collections::HashMap, sync::Arc};

use nxrt_ep_api::abi::{
    PLUGIN_FUSED_OP, PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
    PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition, PluginPartitionArtifact,
    StrictDevicePluginSpec, amdgpu_plugin::discover_amdgpu_plugin_library,
};
use nxrt_ir::{Attribute, DataType, DeviceType, Dim, Graph, Node, NodeId, SymbolId};
use nxrt_session::{DevicePreference, InferenceSession, PluginExecutionProvider, Tensor};

fn graph(
    b: usize,
    qh: usize,
    kh: usize,
    kd: usize,
    vd: usize,
    scale: f32,
) -> (Graph, [SymbolId; 3]) {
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
        ("scale".into(), Attribute::Float(scale)),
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

fn symbolic_rocm_spec() -> Result<StrictDevicePluginSpec, Box<dyn std::error::Error>> {
    let library = discover_amdgpu_plugin_library()?;
    // SAFETY: this test trusts the local AMD plugin. The caller supplies
    // concrete logical extents for every symbolic port on each invocation.
    Ok(unsafe {
        StrictDevicePluginSpec::new(
            library,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )
    }?)
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn symbolic_rocm_attention_reuses_present_kv_across_prefill_and_decode()
-> Result<(), Box<dyn std::error::Error>> {
    let spec = symbolic_rocm_spec()?;
    for (batch, qh, kh, kd, vd) in [(2, 6, 3, 64, 64), (1, 4, 2, 137, 131)] {
        let (graph, [sequence, past, present]) = graph(batch, qh, kh, kd, vd, 0.17);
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
        let inputs = || {
            vec![
                PluginDeviceInput::Host(q.as_bytes()),
                PluginDeviceInput::Host(k.as_bytes()),
                PluginDeviceInput::Host(v.as_bytes()),
                PluginDeviceInput::Resident(rk),
                PluginDeviceInput::Resident(rv),
            ]
        };
        let Err(error) = execution.run(inputs(), Some(&wrong)) else {
            panic!("mismatched logical present extent must not publish outputs");
        };
        let detail = error.to_string();
        assert!(detail.contains("requested shape differs"), "{error:#}");
        assert!(
            detail.contains(&format!("requested {:?}", [batch, kh, p + 1, kd]))
                && detail.contains(&format!("bound {:?}", [batch, kh, p + 2, kd])),
            "{error:#}"
        );
        assert!(!detail.contains("quarantined"), "{error:#}");
        let right = HashMap::from([(sequence, 1), (past, p), (present, p + 1)]);
        let actual = execution.run(inputs(), Some(&right))?;
        let expected = cpu.run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("past_k", &pk),
            ("past_v", &pv),
        ])?;
        let [
            PluginDeviceOutput::Host(y),
            PluginDeviceOutput::Resident(_),
            PluginDeviceOutput::Resident(_),
        ] = actual.as_slice()
        else {
            panic!("retry must publish Y and resident K/V");
        };
        assert_eq!(y.len(), expected[0].as_bytes().len());
        assert!(
            as_f32(y)
                .zip(expected[0].to_vec_f32())
                .all(|(got, want)| (got - want).abs() <= 2e-5)
        );
        assert!(session.execution_provider_fallback_report().is_none());
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn symbolic_rocm_attention_keeps_large_finite_values_finite()
-> Result<(), Box<dyn std::error::Error>> {
    let (graph, [sequence, past, present]) = graph(1, 2, 1, 1, 1, 0.17);
    let builder = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "none")
    };
    let mut cpu = builder().device(DevicePreference::Cpu).build()?;
    let provider = Arc::new(PluginExecutionProvider::new(
        symbolic_rocm_spec()?,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let session = builder().execution_provider(provider.clone()).build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    let invoke =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host; 3])?;
    let large = f32::from_bits(0x7f00_0000); // 2^127; its FP32 sum with itself overflows.
    let q = Tensor::from_f32(&[1, 2, 2], &[0.; 4])?;
    let k = Tensor::from_f32(&[1, 2, 1], &[0.; 2])?;
    let v = Tensor::from_f32(&[1, 2, 1], &[large; 2])?;
    let empty = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 1])?;
    let expected = cpu.run(&[
        ("q", &q),
        ("k", &k),
        ("v", &v),
        ("past_k", &empty),
        ("past_v", &empty),
    ])?;
    assert_eq!(expected[0].to_vec_f32(), [large; 4]);
    let actual = invoke.run(
        [&q, &k, &v, &empty, &empty]
            .map(|t| PluginDeviceInput::Host(t.as_bytes()))
            .into(),
        Some(&HashMap::from([(sequence, 2), (past, 0), (present, 2)])),
    )?;
    assert_eq!(actual.len(), 3);
    for (got, want) in actual.iter().zip(expected) {
        assert!(matches!(got, PluginDeviceOutput::Host(bytes) if bytes == want.as_bytes()));
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn symbolic_rocm_attention_matches_native_cpu_for_nonfinite_scores()
-> Result<(), Box<dyn std::error::Error>> {
    let (graph, [sequence, past, present]) = graph(1, 1, 1, 1, 1, 1.0);
    let builder = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "none")
    };
    let mut cpu = builder().device(DevicePreference::Cpu).build()?;
    let provider = Arc::new(PluginExecutionProvider::new(
        symbolic_rocm_spec()?,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let session = builder().execution_provider(provider.clone()).build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    let invoke =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host; 3])?;
    let extents = HashMap::from([(sequence, 1), (past, 1), (present, 2)]);
    let large = f32::from_bits(0x7180_0000); // 2^100, with an overflowing FP32 product.
    let q = Tensor::from_f32(&[1, 1, 1], &[large])?;
    let v = Tensor::from_f32(&[1, 1, 1], &[7.])?;
    let pv = Tensor::from_f32(&[1, 1, 1, 1], &[-2.])?;
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    for (name, keys, y) in [
        ("leading -inf", [-large, 0.], 7.),
        ("trailing -inf", [0., -large], -2.),
        ("all -inf", [-large, -large], 0.),
        ("+inf and finite", [large, 0.], f32::NAN),
        ("NaN and finite", [f32::NAN, 0.], f32::NAN),
        ("NaN and -inf", [f32::NAN, -large], 0.),
    ] {
        let pk = Tensor::from_f32(&[1, 1, 1, 1], &keys[..1])?;
        let k = Tensor::from_f32(&[1, 1, 1], &keys[1..])?;
        let expected = cpu.run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("past_k", &pk),
            ("past_v", &pv),
        ])?;
        let cpu_y = expected[0].to_vec_f32();
        assert_eq!(cpu_y.len(), 1);
        assert!(same(cpu_y[0], y), "{name}: CPU Y={cpu_y:?}, want {y:?}");
        let actual = invoke.run(
            [&q, &k, &v, &pk, &pv]
                .map(|tensor| PluginDeviceInput::Host(tensor.as_bytes()))
                .into(),
            Some(&extents),
        )?;
        let [
            PluginDeviceOutput::Host(actual_y),
            PluginDeviceOutput::Host(actual_k),
            PluginDeviceOutput::Host(actual_v),
        ] = actual.as_slice()
        else {
            panic!("{name}: expected Y and both KV readbacks");
        };
        assert_eq!(actual_y.len(), 4);
        let gpu_y = as_f32(actual_y).next().unwrap();
        assert!(same(gpu_y, y), "{name}: ROCm Y={gpu_y:?}, CPU Y={cpu_y:?}");
        assert_eq!(actual_k.as_slice(), expected[1].as_bytes(), "{name}: K");
        assert_eq!(actual_v.as_slice(), expected[2].as_bytes(), "{name}: V");
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn symbolic_rocm_attention_applies_additive_causal_bias_to_future_scores()
-> Result<(), Box<dyn std::error::Error>> {
    let (graph, [sequence, past, present]) = graph(1, 1, 1, 1, 1, 1.0);
    let builder = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "none")
    };
    let mut cpu = builder().device(DevicePreference::Cpu).build()?;
    let provider = Arc::new(PluginExecutionProvider::new(
        symbolic_rocm_spec()?,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let session = builder().execution_provider(provider.clone()).build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    let invoke =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host; 3])?;
    let extents = HashMap::from([(sequence, 2), (past, 0), (present, 2)]);
    let large = f32::from_bits(0x7180_0000); // 2^100; squaring overflows FP32.
    let empty = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 1])?;
    let v = Tensor::from_f32(&[1, 2, 1], &[7., 9.])?;
    for (name, query, keys, want) in [
        (
            "masked positive overflow",
            [large, 0.],
            [0., large],
            [f32::NAN, 8.],
        ),
        (
            "masked negative overflow",
            [large, 0.],
            [0., -large],
            [7., 8.],
        ),
        ("masked NaN key", [1., 0.], [0., f32::NAN], [f32::NAN; 2]),
        (
            "masked zero times infinity",
            [0.; 2],
            [0., f32::INFINITY],
            [f32::NAN; 2],
        ),
        ("masked finite score", [1., 0.], [0., 4.], [7., 8.]),
    ] {
        let q = Tensor::from_f32(&[1, 2, 1], &query)?;
        let k = Tensor::from_f32(&[1, 2, 1], &keys)?;
        let expected = cpu.run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("past_k", &empty),
            ("past_v", &empty),
        ])?;
        let actual = invoke.run(
            [&q, &k, &v, &empty, &empty]
                .map(|tensor| PluginDeviceInput::Host(tensor.as_bytes()))
                .into(),
            Some(&extents),
        )?;
        let [
            PluginDeviceOutput::Host(actual_y),
            PluginDeviceOutput::Host(actual_k),
            PluginDeviceOutput::Host(actual_v),
        ] = actual.as_slice()
        else {
            panic!("{name}: expected Y and both KV readbacks");
        };
        let cpu_y = expected[0].to_vec_f32();
        let gpu_y: Vec<_> = as_f32(actual_y).collect();
        for (device, got) in [("CPU", cpu_y), ("ROCm", gpu_y)] {
            assert_eq!(got.len(), want.len());
            assert!(
                got.iter()
                    .zip(want)
                    .all(|(&x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())),
                "{name}: {device} Y={got:?}, expected {want:?}"
            );
        }
        assert_eq!(actual_k.as_slice(), expected[1].as_bytes(), "{name}: K");
        assert_eq!(actual_v.as_slice(), expected[2].as_bytes(), "{name}: V");
    }
    Ok(())
}
