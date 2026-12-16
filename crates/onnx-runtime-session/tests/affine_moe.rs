use onnx_runtime_ir::{Attribute as A, DataType as D, Graph, Node, NodeId, static_shape};
use onnx_runtime_ir::{dequantize_packed::Format, routed_moe::OP};
use onnx_runtime_session::{InferenceSession, Tensor};

use onnx_runtime_ort_testkit::routed_moe::{
    Fixture, fixture, fixture_banks, input, ints, unfused_reference,
};

#[test]
fn affine_moe_cpu_executes_selected_fusion_against_standard_graph() {
    for t in [1, 4] {
        let Fixture {
            mut graph, banks, ..
        } = fixture(t);
        let mut reference = InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
        // Serialized ONNX uses names as SSA edges; the original in-memory
        // fixture deliberately left its intermediate values anonymous.
        let value_ids: Vec<_> = graph.values().iter().map(|(id, _)| id).collect();
        for id in value_ids {
            let mut value = graph.value_mut(id);
            if value.name.is_none() {
                value.set_name(Some(format!("moe_value_{}", id.0)));
            }
        }
        let source_bytes =
            onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph)).unwrap();
        let decoded = onnx_runtime_loader::load_model_bytes(
            &source_bytes,
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )
        .unwrap();
        let mut fused = InferenceSession::from_graph(decoded).unwrap();
        assert_eq!(
            fused
                .graph()
                .node(
                    fused
                        .graph()
                        .value(fused.graph().outputs()[0])
                        .producer()
                        .unwrap()
                )
                .op_type,
            OP
        );
        assert!(fused.execution_provider_fallback_report().is_none());
        assert_eq!(
            fused.graph().opset_imports().get("pkg.nxrt._private"),
            Some(&1)
        );
        let fused_bytes =
            onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(fused.graph()))
                .unwrap();
        let mut reloaded = InferenceSession::from_graph(
            onnx_runtime_loader::load_model_bytes(
                &fused_bytes,
                &onnx_runtime_loader::OnnxLoadLimits::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let target = fused.graph().node(
            fused
                .graph()
                .value(fused.graph().outputs()[0])
                .producer()
                .unwrap(),
        );
        assert_eq!(target.domain(), "pkg.nxrt._private");
        assert_eq!(fused.graph().effective_opset(target), Some(1));
        assert!(
            fused
                .graph()
                .nodes()
                .values()
                .all(|node| node.domain() != "pkg.nxrt")
        );
        assert!(
            reference
                .graph()
                .nodes()
                .values()
                .filter(|n| n.op_type == "GroupedMatMul")
                .all(|n| n.is_default_domain() && reference.graph().effective_opset(n) == Some(29))
        );
        assert_eq!(
            reference
                .graph()
                .nodes()
                .values()
                .filter(|n| n.op_type == "GroupedMatMul")
                .count(),
            2
        );
        let mut x: Vec<_> = (0..t * 16).map(|i| (i as f32 % 17.0 - 8.0) / 8.0).collect();
        if t > 1 {
            x[32] = f32::NAN;
        }
        let logits = [
            2.0f32,
            2.0,
            7.0,
            -30.0,
            2.0,
            -31.0,
            -31.0,
            2.0,
            1.0,
            f32::NAN,
            1.0,
            1.0,
        ];
        let packed = |n: usize, d: usize| {
            (0..3 * n * (d / 2))
                .map(|i| (i.wrapping_mul(47) ^ (i / 9)) as u8)
                .collect::<Vec<_>>()
        };
        let w1 = packed(64usize, 16usize);
        let w2 = packed(16usize, 32usize);
        let s2: Vec<_> = (0..96)
            .map(|i| {
                // Expert 0 is selected with a small but nonzero probability on
                // row 1. Its down projection is nonfinite, and must be masked.
                if i < 32 {
                    f32::MAX
                } else if i % 2 == 0 {
                    0.0625
                } else {
                    0.125
                }
            })
            .collect();
        let tensors = [
            ("x", Tensor::from_f32(&[1, t, 16], &x).unwrap()),
            (
                "router",
                Tensor::from_f32(
                    &[t, 3],
                    &logits.into_iter().cycle().take(t * 3).collect::<Vec<_>>(),
                )
                .unwrap(),
            ),
            (
                "w1",
                Tensor::from_raw(D::Uint8, vec![3, 64, 8], &w1).unwrap(),
            ),
            (
                "s1",
                Tensor::from_f32(&[3, 64, 1], &[0.125f32; 192]).unwrap(),
            ),
            (
                "z1",
                Tensor::from_raw(D::Uint8, vec![3, 64, 1], &[0xf7u8; 192]).unwrap(),
            ),
            (
                "w2",
                Tensor::from_raw(D::Uint8, vec![3, 16, 16], &w2).unwrap(),
            ),
            ("s2", Tensor::from_f32(&[3, 16, 2], &s2).unwrap()),
            (
                "z2",
                Tensor::from_raw(D::Uint8, vec![3, 16, 1], &[0xe9u8; 48]).unwrap(),
            ),
        ];
        let inputs: Vec<_> = tensors
            .iter()
            .map(|(name, tensor)| (*name, tensor))
            .collect();
        let got = fused.run(&inputs).unwrap();
        let reloaded_output = reloaded.run(&inputs).unwrap();
        let got_bits = got[0]
            .to_vec_f32()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        let reloaded_bits = reloaded_output[0]
            .to_vec_f32()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(
            got_bits, reloaded_bits,
            "private fused model must survive serialization and execute identically"
        );
        let want = reference.run(&inputs).unwrap();
        assert_eq!(got[0].shape, [1, t, 16]);
        let got = got[0].to_vec_f32();
        let want = want[0].to_vec_f32();
        assert!(want[..16].iter().any(|v| v.abs() > 0.01));
        if t > 1 {
            assert!(want[16..32].iter().all(|v| v.is_finite()));
            assert!(want[32..48].iter().all(|v| v.is_nan()));
            assert!(want[48..64].iter().all(|&v| v == 0.0));
        }
        for (got, want) in got.into_iter().zip(want) {
            if want.is_nan() {
                assert!(got.is_nan());
                continue;
            }
            assert!(
                (got - want).abs() <= 1e-6 * (1.0 + want.abs()),
                "{got} != {want}"
            );
        }
    }
}

#[test]
fn affine_moe_declines_observable_routes_and_changed_topk() {
    for expose in [true, false] {
        let Fixture {
            mut graph,
            selected,
            top,
            ..
        } = fixture(2);
        if expose {
            graph.add_output(selected);
        } else {
            graph
                .node_mut(top)
                .attributes_mut()
                .insert("largest".into(), A::Int(0));
        }
        let session = InferenceSession::from_graph(graph).unwrap();
        assert!(!session.graph().nodes().values().any(|n| n.op_type == OP));
        assert!(
            session
                .graph()
                .nodes()
                .values()
                .any(|n| n.op_type == "TopK")
        );
    }
}

fn encoded_inputs(
    t: usize,
    h: usize,
    i: usize,
    formats: [Option<Format>; 2],
) -> Vec<(String, Tensor)> {
    let mut x = (0..t * h)
        .map(|j| (j as f32 % 17. - 8.) * 0.13)
        .collect::<Vec<_>>();
    if t > 2 {
        x[2 * h] = f32::NAN;
    }
    let logits = [2., 2., 7., -30., 2., -31., -31., 2., 1., f32::NAN, 1., 1.];
    let mut inputs = vec![
        ("x".into(), Tensor::from_f32(&[1, t, h], &x).unwrap()),
        (
            "router".into(),
            Tensor::from_f32(
                &[t, 3],
                &logits.into_iter().cycle().take(t * 3).collect::<Vec<_>>(),
            )
            .unwrap(),
        ),
    ];
    for (p, (n, d)) in [(2 * i, h), (h, i)].into_iter().enumerate() {
        let w = format!("w{}", p + 1);
        if let Some(format) = formats[p] {
            let (width, bytes) = format.block();
            let per_expert = n * (d / width) * bytes;
            let mut data = vec![0x11u8; 3 * per_expert];
            // Expert zero is an inactive, nonfinite branch for token one.
            data[..per_expert].fill(0xff);
            inputs.push((
                w,
                Tensor::from_raw(D::Uint8, vec![data.len()], &data).unwrap(),
            ));
        } else {
            let blocks = d / 16;
            inputs.push((
                w,
                Tensor::from_raw(D::Uint8, vec![3, n, d / 2], &vec![0x88; 3 * n * d / 2]).unwrap(),
            ));
            let mut scales = vec![0.013f32; 3 * n * blocks];
            if p == 1 {
                scales[..n * blocks].fill(f32::MAX);
            }
            inputs.push((
                format!("s{}", p + 1),
                Tensor::from_f32(&[3, n, blocks], &scales).unwrap(),
            ));
            inputs.push((
                format!("z{}", p + 1),
                Tensor::from_raw(
                    D::Uint8,
                    vec![3, n, blocks.div_ceil(2)],
                    &vec![0x77; 3 * n * blocks.div_ceil(2)],
                )
                .unwrap(),
            ));
        }
    }
    inputs
}

#[test]
fn whole_routed_moe_fuses_all_canonical_formats_and_mixed_banks_through_serialization() {
    for &format in Format::ALL {
        for formats in [
            [Some(format), Some(format)],
            [Some(format), None],
            [None, Some(format)],
        ] {
            let h = formats[0].map_or(16, |f| f.block().0);
            let i = formats[1].map_or(32, |f| f.block().0);
            let Fixture {
                mut graph, banks, ..
            } = fixture_banks(4, h, i, formats);
            let mut reference =
                InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
            let ids = graph.values().iter().map(|(id, _)| id).collect::<Vec<_>>();
            for id in ids {
                if graph.value(id).name.is_none() {
                    graph
                        .value_mut(id)
                        .set_name(Some(format!("routed_{}", id.0)));
                }
            }
            let bytes = onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph))
                .unwrap();
            let mut fused = InferenceSession::from_graph(
                onnx_runtime_loader::load_model_bytes(
                    &bytes,
                    &onnx_runtime_loader::OnnxLoadLimits::default(),
                )
                .unwrap(),
            )
            .unwrap();
            let target = fused.graph().node(
                fused
                    .graph()
                    .value(fused.graph().outputs()[0])
                    .producer()
                    .unwrap(),
            );
            assert_eq!(target.op_type, OP, "{} {formats:?}", format.name());
            assert_eq!(target.domain(), "pkg.nxrt._private");
            assert_eq!(target.inputs().len(), 8);
            for (p, format) in formats.iter().enumerate() {
                if format.is_some() {
                    assert_eq!(&target.inputs()[3 + 3 * p..5 + 3 * p], &[None, None]);
                }
            }
            let bytes =
                onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(fused.graph()))
                    .unwrap();
            let mut reloaded = InferenceSession::from_graph(
                onnx_runtime_loader::load_model_bytes(
                    &bytes,
                    &onnx_runtime_loader::OnnxLoadLimits::default(),
                )
                .unwrap(),
            )
            .unwrap();
            let tensors = encoded_inputs(4, h, i, formats);
            let inputs = tensors
                .iter()
                .map(|(n, t)| (n.as_str(), t))
                .collect::<Vec<_>>();
            let got = fused.run(&inputs).unwrap()[0].to_vec_f32();
            let reloaded = reloaded.run(&inputs).unwrap()[0].to_vec_f32();
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                reloaded.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            let want = reference.run(&inputs).unwrap()[0].to_vec_f32();
            assert_eq!(got.len(), 4 * h);
            assert!(
                want[h..2 * h].iter().all(|v| v.is_finite()),
                "inactive NaN expert must be masked"
            );
            assert!(want[2 * h..3 * h].iter().all(|v| v.is_nan()));
            assert!(want[3 * h..].iter().all(|&v| v == 0.));
            for (index, (&a, &b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
                    "{} {formats:?} output {index}: {a:?} != {b:?}",
                    format.name()
                );
            }
        }
    }
}

#[test]
fn rounded_packed_decoding_and_observable_routes_keep_the_original_graph() {
    for dtype in [D::Float16, D::BFloat16] {
        let Fixture {
            mut graph, banks, ..
        } = fixture_banks(1, 32, 32, [Some(Format::Q4_0); 2]);
        let dq = graph.value(banks[0]).producer().unwrap();
        let mut node = graph.node(dq).clone();
        let rounded = graph.create_value(dtype, static_shape([3, 64, 32]));
        node.set_outputs(vec![Some(rounded)]);
        node.attributes
            .insert("output_dtype".into(), A::Int(dtype.to_onnx() as i64));
        graph.replace_node(dq, node);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(rounded)], vec![banks[0]]);
        cast.attributes
            .insert("to".into(), A::Int(D::Float32.to_onnx() as i64));
        graph.insert_node(cast);
        let session = InferenceSession::from_graph(graph).unwrap();
        assert!(!session.graph().nodes().values().any(|n| n.op_type == OP));
        assert!(
            session
                .graph()
                .nodes()
                .values()
                .any(|n| n.op_type == "GroupedMatMul")
        );
    }
    let Fixture {
        mut graph,
        selected,
        ..
    } = fixture_banks(1, 32, 32, [Some(Format::Q4_0); 2]);
    graph.add_output(selected);
    let session = InferenceSession::from_graph(graph).unwrap();
    assert!(!session.graph().nodes().values().any(|n| n.op_type == OP));
    assert!(
        session
            .graph()
            .nodes()
            .values()
            .any(|n| n.op_type == "TopK")
    );
}

#[test]
fn packed_and_mixed_fusions_use_one_exact_governed_lane_and_trim_it() {
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    use std::sync::Arc;
    let peak = (100 * 4usize).next_multiple_of(align_of::<usize>()) as u64
        + (3 * size_of::<usize>()) as u64;
    for formats in [
        [Some(Format::Q4_0), Some(Format::Q8_0)],
        [Some(Format::Q4_0), None],
        [None, Some(Format::Q8_0)],
    ] {
        for budget in [peak - 1, peak] {
            let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                budget,
                0,
            )));
            let manager = ProcessMemoryManager::new().unwrap();
            let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
            let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
                onnx_runtime_ep_cpu::DerivedWeightMemory::governed(
                    books.as_ref(),
                    HolderId::new(13),
                )
                .unwrap(),
                Default::default(),
            )
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
            let cpu =
                onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources)
                    .unwrap();
            let mut graph = fixture_banks(2, 32, 32, formats).graph;
            let ids = graph.values().iter().map(|(id, _)| id).collect::<Vec<_>>();
            for id in ids {
                if graph.value(id).name.is_none() {
                    graph
                        .value_mut(id)
                        .set_name(Some(format!("budget_{}", id.0)));
                }
            }
            let bytes = onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph))
                .unwrap();
            let mut session = InferenceSession::builder()
                .model_bytes(bytes.to_vec())
                .execution_provider(Arc::new(cpu))
                .build()
                .unwrap();
            assert!(session.graph().nodes().values().any(|n| n.op_type == OP));
            let tensors = encoded_inputs(2, 32, 32, formats);
            let inputs = tensors
                .iter()
                .map(|(n, t)| (n.as_str(), t))
                .collect::<Vec<_>>();
            let report = session
                .prepare_with_device_bindings(&inputs, &mut [])
                .unwrap();
            assert!(report.require_complete().is_err());
            assert_eq!(books.used(Tier::Host), 0);
            if budget < peak {
                assert!(session.run(&inputs).is_err());
                assert_eq!(books.used(Tier::Host), 0);
                assert!(manager.snapshot().unwrap().allocations.is_empty());
                continue;
            }
            let mut identity = None;
            for iteration in 0..4 {
                let output = session.run(&inputs).unwrap();
                assert_eq!(output[0].shape, [1, 2, 32]);
                assert!(output[0].to_vec_f32().iter().all(|v| v.is_finite()));
                let snapshot = manager.snapshot().unwrap();
                assert_eq!(snapshot.allocations.len(), 1);
                assert_eq!(
                    snapshot.allocations[0].identity,
                    *identity.get_or_insert(snapshot.allocations[0].identity)
                );
                assert_eq!(books.used(Tier::Host), peak);
                if iteration == 1 {
                    pool.trim_idle(u64::MAX).unwrap();
                    identity = None;
                    assert_eq!(books.used(Tier::Host), 0);
                }
            }
            drop(session);
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(manager.process_used(Tier::Host), 0);
        }
    }
}

mod softmax_first {
    use super::*;
    use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
    use onnx_runtime_ir::routed_moe::softmax_first::OP;
    use onnx_runtime_optimizer::quantized_grouped::QuantizedGroupedFusion;
    use onnx_runtime_optimizer::routed_moe::softmax_first::Fusion;

    use onnx_runtime_ort_testkit::routed_moe::softmax_first_fixture;

    fn rewrite(graph: &mut Graph) {
        let ctx = PassContext::new();
        QuantizedGroupedFusion.run(graph, &ctx).unwrap();
        Fusion::new(|_, _| true).run(graph, &ctx).unwrap();
    }

    fn dynamic_softmax_fixture(k: usize, formats: [Option<Format>; 2]) -> Fixture {
        use onnx_runtime_ir::{Dim, SymbolConstraints, SymbolId};
        let mut f = softmax_first_fixture(5, k, 32, 32, 16, formats);
        for (id, name) in [(0, "tokens"), (1, "routes")] {
            f.graph.symbol_constraints.insert(
                SymbolId(id),
                SymbolConstraints::new(SymbolId(id), Some(name.into())),
            );
        }
        for id in f
            .graph
            .values()
            .iter()
            .map(|(id, _)| id)
            .collect::<Vec<_>>()
        {
            let mut value = f.graph.value_mut(id);
            value
                .name_mut()
                .get_or_insert_with(|| format!("dynamic_softmax_{}", id.0));
            let new_shape = value
                .shape()
                .iter()
                .map(|&dim| match dim {
                    Dim::Static(5) => Dim::Symbolic(SymbolId(0)),
                    Dim::Static(n) if n == 5 * k => Dim::Symbolic(SymbolId(1)),
                    dim => dim,
                })
                .collect();
            value.set_shape(new_shape);
        }
        f
    }

    #[test]
    fn dynamic_softmax_first_reuses_source_and_private_sessions_across_token_counts() {
        for k in [1, 2] {
            for formats in [
                [None, None],
                [Some(Format::Q4_0), None],
                [None, Some(Format::Q8_0)],
                [Some(Format::Q4_0), Some(Format::Q8_0)],
            ] {
                for unit_axis in [None, Some(0), Some(1)] {
                    let Fixture {
                        mut graph, banks, ..
                    } = dynamic_softmax_fixture(k, formats);
                    let softmax = graph
                        .nodes()
                        .values()
                        .find(|n| n.op_type == "Softmax")
                        .unwrap()
                        .clone();
                    let mut shape = vec![
                        onnx_runtime_ir::Dim::Symbolic(onnx_runtime_ir::SymbolId(0)),
                        onnx_runtime_ir::Dim::Static(3),
                    ];
                    if let Some(axis) = unit_axis {
                        shape.insert(axis, onnx_runtime_ir::Dim::Static(1));
                    }
                    graph.value_mut(graph.inputs()[1]).set_shape(shape.clone());
                    graph
                        .value_mut(softmax.outputs()[0].unwrap())
                        .set_shape(shape);
                    let mut reference =
                        InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
                    let bytes =
                        onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph))
                            .unwrap();
                    let mut fused = InferenceSession::from_graph(
                        onnx_runtime_loader::load_model_bytes(
                            &bytes,
                            &onnx_runtime_loader::OnnxLoadLimits::default(),
                        )
                        .unwrap(),
                    )
                    .unwrap();
                    assert!(
                        fused.graph().nodes().values().any(|n| n.op_type == OP),
                        "k={k} banks={formats:?}"
                    );
                    let bytes = onnx_runtime_loader::encode_model(
                        &onnx_runtime_loader::Model::new(fused.graph()),
                    )
                    .unwrap();
                    let mut reloaded = InferenceSession::from_graph(
                        onnx_runtime_loader::load_model_bytes(
                            &bytes,
                            &onnx_runtime_loader::OnnxLoadLimits::default(),
                        )
                        .unwrap(),
                    )
                    .unwrap();
                    for t in [0, 1, 4, 7, 2, 0] {
                        let mut tensors = encoded_inputs(t, 32, 32, formats);
                        tensors[0].1 =
                            Tensor::from_f32(&[t, 32], &tensors[0].1.to_vec_f32()).unwrap();
                        let mut shape = vec![t, 3];
                        if let Some(axis) = unit_axis {
                            shape.insert(axis, 1);
                        }
                        tensors[1].1 =
                            Tensor::from_f32(&shape, &tensors[1].1.to_vec_f32()).unwrap();
                        let inputs = tensors
                            .iter()
                            .map(|(name, tensor)| (name.as_str(), tensor))
                            .collect::<Vec<_>>();
                        let want = reference.run(&inputs).unwrap();
                        assert_eq!(want[0].shape, [t, 32]);
                        let expected = want[0].to_vec_f32();
                        assert_eq!(expected.len(), t * 32);
                        for session in [&mut fused, &mut reloaded] {
                            let got = session.run(&inputs).unwrap();
                            assert_eq!(got[0].shape, [t, 32]);
                            let values = got[0].to_vec_f32();
                            assert_eq!(values.len(), expected.len());
                            for (a, b) in values.iter().zip(&expected) {
                                assert!(
                                    a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
                                    "T={t} k={k} banks={formats:?}: {a:?} != {b:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[derive(Default)]
    struct WholeGraphProbe {
        expected_fused: bool,
        compiler: onnx_runtime_session::NativeGraphCompiler,
        claims: std::sync::Mutex<Vec<bool>>,
        compiled: std::sync::atomic::AtomicUsize,
    }
    impl WholeGraphProbe {
        fn check_complete_source(&self, graph: &Graph, owner: NodeId) {
            let body = &graph.subgraphs()[&(owner, "then_branch".into())];
            assert_eq!(
                body.nodes().values().any(|n| n.op_type == OP),
                self.expected_fused
            );
            assert_eq!(
                body.nodes().values().any(|n| n.op_type == "GroupedMatMul"),
                !self.expected_fused
            );
            assert!(
                graph.nodes().values().any(|n| n.op_type == "Identity"
                    && n.output_values()
                        .any(|id| graph.value(id).name.as_deref() == Some("x"))),
                "whole owning graph must retain the capture's sibling producer"
            );
        }
    }
    impl onnx_runtime_ep_api::GraphKernelCompiler for WholeGraphProbe {
        fn claim_graph(
            &self,
            graph: &Graph,
            leaf: &dyn onnx_runtime_ep_api::ExecutionProvider,
        ) -> onnx_runtime_ep_api::Result<Vec<NodeId>> {
            let claims = self.compiler.claim_graph(graph, leaf)?;
            for (id, node) in graph.nodes().iter().filter(|(_, n)| n.op_type == "If") {
                self.check_complete_source(graph, id);
                assert_eq!(node.inputs().len(), 1);
                self.claims.lock().unwrap().push(claims.contains(&id));
            }
            Ok(claims)
        }
        fn compile(
            &self,
            request: onnx_runtime_ep_api::GraphKernelRequest<'_>,
            leaf: std::sync::Arc<dyn onnx_runtime_ep_api::ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> onnx_runtime_ep_api::Result<Box<dyn onnx_runtime_ep_api::Kernel>> {
            assert_eq!(request.node.op_type, "If");
            self.check_complete_source(request.graph, request.node.id());
            assert!(
                request
                    .graph
                    .subgraphs()
                    .contains_key(&(request.node.id(), "then_branch".into()))
            );
            assert!(
                request
                    .graph
                    .subgraphs()
                    .contains_key(&(request.node.id(), "else_branch".into()))
            );
            for name in ["x", "router", "w1", "w2"] {
                assert!(
                    request.inputs.iter().flatten().any(|&id| request
                        .graph
                        .value(id)
                        .name
                        .as_deref()
                        == Some(name)),
                    "missing lexical boundary {name}"
                );
            }
            let result = self.compiler.compile(request, leaf, shapes, opset)?;
            self.compiled
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(result)
        }
    }

    fn conditional_moe(mut body: Graph) -> (Graph, NodeId) {
        let mut parent = Graph::new();
        parent.set_opset_imports(body.opset_imports().clone());
        parent.symbol_constraints = body.symbol_constraints.clone();
        let condition = input(&mut parent, "condition", D::Bool, &[1]);
        for &id in body.inputs() {
            let value = body.value(id);
            let capture = parent.create_named_value(
                value.name.clone().unwrap(),
                value.dtype(),
                value.shape().to_vec(),
            );
            if value.name.as_deref() == Some("x") {
                let raw = parent.create_named_value("raw_x", value.dtype(), value.shape().to_vec());
                parent.add_input(raw);
                parent.insert_node(Node::new(
                    NodeId(0),
                    "Identity",
                    vec![Some(raw)],
                    vec![capture],
                ));
            } else {
                parent.add_input(capture);
            }
        }
        let x = body.value(body.inputs()[0]).clone();
        let mut alternative = Graph::new();
        alternative.set_opset_imports(body.opset_imports().clone());
        let captured = alternative.create_named_value("x", D::Float32, x.shape().to_vec());
        let out = alternative.create_named_value("else_output", D::Float32, x.shape().to_vec());
        alternative.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(captured)],
            vec![out],
        ));
        alternative.add_output(out);
        body.set_inputs(Vec::new());
        let output = parent.create_named_value("parent_output", D::Float32, x.shape().to_vec());
        let owner = parent.insert_node(Node::new(
            NodeId(0),
            "If",
            vec![Some(condition)],
            vec![output],
        ));
        parent.set_subgraph(owner, "then_branch", body);
        parent.set_subgraph(owner, "else_branch", alternative);
        parent.add_output(output);
        (parent, owner)
    }

    #[test]
    fn native_ep_claims_complete_dynamic_moe_if_and_executes_captured_banks() {
        use onnx_runtime_ep_api::{EpConfig, ExecutionProvider};
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
            ProcessMemoryManager,
        };
        use std::sync::{Arc, atomic::Ordering};
        for formats in [
            [None, None],
            [Some(Format::Q4_0), None],
            [None, Some(Format::Q8_0)],
            [Some(Format::Q4_0), Some(Format::Q8_0)],
        ] {
            for pre_fused in [false, true] {
                for reload in [false, true] {
                    let Fixture { graph, banks, .. } = dynamic_softmax_fixture(2, formats);
                    let mut reference =
                        InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
                    let body = if pre_fused {
                        let session = InferenceSession::from_graph(graph).unwrap();
                        assert!(session.graph().nodes().values().any(|n| n.op_type == OP));
                        session.graph().clone()
                    } else {
                        graph
                    };
                    let (mut parent, owner) = conditional_moe(body);
                    // Nested GraphProto bodies inherit the model's imports.
                    for body in parent.subgraph_values_mut() {
                        body.clear_opset_imports();
                    }
                    let bytes = onnx_runtime_loader::encode_model(
                        &onnx_runtime_loader::Model::new(&parent),
                    )
                    .unwrap();
                    let parent = if reload {
                        onnx_runtime_loader::load_model_bytes(
                            &bytes,
                            &onnx_runtime_loader::OnnxLoadLimits::default(),
                        )
                        .unwrap()
                    } else {
                        parent
                    };
                    let probe = Arc::new(WholeGraphProbe {
                        expected_fused: pre_fused,
                        ..Default::default()
                    });
                    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                        DeviceKey::HOST,
                        0,
                        128 * 1024 * 1024,
                        0,
                    )));
                    let manager = ProcessMemoryManager::new().unwrap();
                    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
                    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
                        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(
                            books.as_ref(),
                            HolderId::new(17),
                        )
                        .unwrap(),
                        Default::default(),
                    )
                    .unwrap()
                    .with_workspace_pool(pool.clone())
                    .unwrap();
                    let mut cpu =
                        onnx_runtime_ep_cpu::CpuExecutionProvider::with_resources(resources)
                            .unwrap()
                            .with_graph_compiler(probe.clone());
                    cpu.initialize(&EpConfig::default()).unwrap();
                    assert!(
                        cpu.claim_graph(&parent).unwrap().contains(&owner),
                        "whole If not claimed: banks={formats:?}, pre_fused={pre_fused}"
                    );
                    assert_eq!(
                        books.used(Tier::Host),
                        0,
                        "discovery must not retain a workspace or derived bank"
                    );
                    assert!(manager.snapshot().unwrap().allocations.is_empty());
                    let mut session = InferenceSession::from_graph_with_provider(
                        parent,
                        Arc::new(onnx_runtime_loader::WeightStore::new()),
                        std::path::Path::new("."),
                        Arc::new(cpu),
                        None,
                    )
                    .unwrap();
                    for (condition, t) in [
                        (true, 0),
                        (false, 1),
                        (true, 4),
                        (true, 1),
                        (false, 4),
                        (true, 4),
                        (true, 0),
                    ] {
                        let mut tensors = encoded_inputs(t, 32, 32, formats);
                        tensors[0].1 =
                            Tensor::from_f32(&[t, 32], &tensors[0].1.to_vec_f32()).unwrap();
                        tensors[1].1 =
                            Tensor::from_f32(&[1, t, 3], &tensors[1].1.to_vec_f32()).unwrap();
                        let inputs = tensors
                            .iter()
                            .map(|(name, tensor)| (name.as_str(), tensor))
                            .collect::<Vec<_>>();
                        let expected = if condition {
                            reference.run(&inputs).unwrap()[0].to_vec_f32()
                        } else {
                            tensors[0].1.to_vec_f32()
                        };
                        let flag =
                            Tensor::from_raw(D::Bool, vec![1], &[u8::from(condition)]).unwrap();
                        let mut inputs = inputs;
                        inputs[0].0 = "raw_x";
                        inputs.push(("condition", &flag));
                        let outputs = session.run(&inputs).unwrap();
                        assert_eq!(outputs[0].shape, [t, 32]);
                        let got = outputs[0].to_vec_f32();
                        assert_eq!(got.len(), expected.len());
                        for (a, b) in got.iter().zip(&expected) {
                            assert!(
                                a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
                                "banks={formats:?} pre_fused={pre_fused} cond={condition} T={t}: {a:?}!={b:?}"
                            );
                        }
                    }
                    let mut tensors = encoded_inputs(4, 32, 32, formats);
                    tensors[0].1 = Tensor::from_f32(&[4, 32], &tensors[0].1.to_vec_f32()).unwrap();
                    tensors[1].1 =
                        Tensor::from_f32(&[1, 4, 3], &tensors[1].1.to_vec_f32()).unwrap();
                    let flag = Tensor::from_raw(D::Bool, vec![1], &[1]).unwrap();
                    let mut inputs = tensors
                        .iter()
                        .map(|(name, tensor)| (name.as_str(), tensor))
                        .collect::<Vec<_>>();
                    inputs[0].0 = "raw_x";
                    inputs.push(("condition", &flag));
                    drop(session.run(&inputs).unwrap());
                    let identity = manager
                        .snapshot()
                        .unwrap()
                        .allocations
                        .into_iter()
                        .map(|a| a.identity)
                        .collect::<Vec<_>>();
                    assert!(!identity.is_empty());
                    let charge = books.used(Tier::Host);
                    for _ in 0..4 {
                        drop(session.run(&inputs).unwrap());
                        assert_eq!(
                            manager
                                .snapshot()
                                .unwrap()
                                .allocations
                                .into_iter()
                                .map(|a| a.identity)
                                .collect::<Vec<_>>(),
                            identity,
                            "warm control-flow execution replaced workspace backing"
                        );
                        assert_eq!(books.used(Tier::Host), charge);
                    }
                    drop(session);
                    pool.trim_idle(u64::MAX).unwrap();
                    assert_eq!(books.used(Tier::Host), 0);
                    assert_eq!(manager.process_used(Tier::Host), 0);
                    assert!(probe.claims.lock().unwrap().iter().all(|&claimed| claimed));
                    assert!(probe.compiled.load(Ordering::Relaxed) > 0);
                }
            }
        }
    }

    #[test]
    fn native_moe_if_claim_declines_missing_bodies_and_unsupported_leaf() {
        use onnx_runtime_ep_api::{EpConfig, ExecutionProvider, GraphKernelCompiler};
        let mut cpu = onnx_runtime_ep_cpu::CpuExecutionProvider::new().unwrap();
        cpu.initialize(&EpConfig::default()).unwrap();
        let compiler = onnx_runtime_session::NativeGraphCompiler::default();
        for missing in [false, true] {
            let (mut parent, owner) = conditional_moe(
                dynamic_softmax_fixture(2, [Some(Format::Q4_0), Some(Format::Q8_0)]).graph,
            );
            if missing {
                parent.clear_subgraphs();
            } else {
                let alternative = parent.subgraph_mut(owner, &"else_branch".into()).unwrap();
                let mut node = alternative.nodes().values().next().unwrap().clone();
                node.op_type = "UnsupportedMoeBranchLeaf".into();
                alternative.replace_node(node.id(), node);
            }
            assert!(
                !compiler
                    .claim_graph(&parent, &cpu)
                    .unwrap()
                    .contains(&owner),
                "missing={missing}"
            );
        }
    }

    #[test]
    fn dynamic_softmax_first_rejects_inconsistent_symbols_and_unproved_products() {
        use onnx_runtime_ir::{Dim, SymbolId};
        for k in [1, 2] {
            for case in 0..9 {
                let mut graph = dynamic_softmax_fixture(k, [None; 2]).graph;
                let symbol = Dim::Symbolic(SymbolId(9));
                let first_grouped = graph
                    .nodes()
                    .values()
                    .find(|n| {
                        n.op_type == "GroupedMatMul"
                            && n.inputs().first() == Some(&Some(graph.inputs()[0]))
                    })
                    .unwrap()
                    .id();
                let down_grouped = graph
                    .nodes()
                    .values()
                    .find(|n| n.op_type == "GroupedMatMul" && n.id() != first_grouped)
                    .unwrap()
                    .id();
                let down = graph.node(down_grouped).clone();
                match case {
                    0 => {
                        let first_input = graph.inputs()[0];
                        graph.value_mut(first_input).set_dim(0, symbol);
                    }
                    1 => graph
                        .value_mut(down.inputs()[0].unwrap())
                        .set_dim(0, symbol),
                    2 => graph
                        .value_mut(down.outputs()[0].unwrap())
                        .set_dim(0, Dim::Static(5 * k)),
                    3 | 8 => {
                        let softmax = graph
                            .nodes()
                            .values()
                            .find(|n| n.op_type == "Softmax")
                            .unwrap()
                            .clone();
                        let leading = if case == 3 {
                            Dim::Static(2)
                        } else {
                            Dim::Symbolic(SymbolId(0))
                        };
                        graph.value_mut(graph.inputs()[1]).set_dim(0, leading);
                        graph
                            .value_mut(softmax.outputs()[0].unwrap())
                            .set_dim(0, leading);
                    }
                    4 => {
                        let reshape = graph.value(down.inputs()[0].unwrap()).producer().unwrap();
                        let wrong = ints(&mut graph, &[1, 32]);
                        graph.replace_input(reshape, 1, Some(wrong));
                    }
                    5 => {
                        let first_output = graph.outputs()[0];
                        graph.value_mut(first_output).set_dim(0, symbol);
                    }
                    6 => {
                        if k == 1 {
                            for value in [
                                down.inputs()[0].unwrap(),
                                down.inputs()[2].unwrap(),
                                down.outputs()[0].unwrap(),
                            ] {
                                graph.value_mut(value).set_dim(0, symbol);
                            }
                        } else {
                            graph
                                .value_mut(graph.node(first_grouped).outputs()[0].unwrap())
                                .set_dim(0, symbol);
                        }
                    }
                    _ => {
                        let wrong_rows = if k == 1 {
                            Dim::Symbolic(SymbolId(1))
                        } else {
                            Dim::Symbolic(SymbolId(0))
                        };
                        for value in [
                            down.inputs()[0].unwrap(),
                            down.inputs()[2].unwrap(),
                            down.outputs()[0].unwrap(),
                        ] {
                            graph.value_mut(value).set_dim(0, wrong_rows);
                        }
                    }
                }
                rewrite(&mut graph);
                assert!(
                    !graph.nodes().values().any(|n| n.op_type == OP),
                    "k={k} case={case}"
                );
                assert!(graph.nodes().values().any(|n| n.op_type == "TopK"));
            }
        }
    }

    #[test]
    fn cpu_softmax_first_moe_matches_source_and_private_reload() {
        for (t, k, h, i, block, logits) in [
            (0, 2, 16, 32, 16, vec![]),
            (1, 2, 5, 5, 5, vec![2., 1., 0.]),
            (1, 2, 5, 35, 5, vec![2., 1., 0.]),
            (1, 3, 16, 32, 16, vec![0.; 3]),
            (1, 1, 16, 18, 2, vec![2., 1., 0.]),
            (1, 2, 16, 18, 2, vec![2., 1., 0.]),
            (1, 3, 16, 18, 2, vec![2., 1., 0.]),
            (1, 1, 16, 32, 16, vec![0., f32::from_bits(1), -1000.]),
            (1, 2, 16, 32, 16, vec![-1000., 0., -2000.]),
            (
                4,
                2,
                16,
                32,
                16,
                vec![2., 2., 7., -30., 2., -31., -31., 2., 1., f32::NAN, 1., 1.],
            ),
        ] {
            let Fixture {
                mut graph,
                banks,
                selected,
                ..
            } = softmax_first_fixture(t, k, h, i, block, [None; 2]);
            let ids = graph.values().iter().map(|(id, _)| id).collect::<Vec<_>>();
            for id in ids {
                graph
                    .value_mut(id)
                    .name_mut()
                    .get_or_insert_with(|| format!("softmax_first_{}", id.0));
            }
            let mut reference_graph = unfused_reference(&graph, banks);
            reference_graph.add_output(selected);
            let mut reference = InferenceSession::from_graph(reference_graph.clone()).unwrap();
            let bytes = onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph))
                .unwrap();
            let mut fused = InferenceSession::from_graph(
                onnx_runtime_loader::load_model_bytes(
                    &bytes,
                    &onnx_runtime_loader::OnnxLoadLimits::default(),
                )
                .unwrap(),
            )
            .unwrap();
            assert!(
                fused.graph().nodes().values().any(|n| n.op_type == OP),
                "T={t} k={k}"
            );
            assert!(
                fused
                    .graph()
                    .nodes()
                    .values()
                    .any(|n| n.op_type == "Softmax")
            );
            assert!(!fused.graph().nodes().values().any(|n| n.op_type == "TopK"));
            let bytes =
                onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(fused.graph()))
                    .unwrap();
            let mut reloaded = InferenceSession::from_graph(
                onnx_runtime_loader::load_model_bytes(
                    &bytes,
                    &onnx_runtime_loader::OnnxLoadLimits::default(),
                )
                .unwrap(),
            )
            .unwrap();
            let mut x = (0..t * h)
                .map(|n| (n as f32 % 17. - 8.) * 0.13)
                .collect::<Vec<_>>();
            if t > 2 {
                x[2 * h] = f32::NAN;
            }
            let mut tensors = vec![
                ("x".into(), Tensor::from_f32(&[t, h], &x).unwrap()),
                (
                    "router".into(),
                    Tensor::from_f32(&[1, t, 3], &logits).unwrap(),
                ),
            ];
            let mut clean_codes = Vec::new();
            for (bank, (width, depth)) in [(2 * i, h), (h, i)].into_iter().enumerate() {
                let blocks = depth / block;
                let mut data = (0usize..3 * width * (depth.div_ceil(2)))
                    .map(|n| {
                        (n.wrapping_mul(37) ^ (n / (depth.div_ceil(2))).wrapping_mul(11)) as u8
                    })
                    .collect::<Vec<_>>();
                if !depth.is_multiple_of(2) {
                    let mut clean = data.clone();
                    for row in 0..3 * width {
                        let last = (row + 1) * depth.div_ceil(2) - 1;
                        clean[last] &= 15;
                        data[last] |= 0xf0;
                    }
                    clean_codes.push((
                        tensors.len(),
                        Tensor::from_raw(D::Uint8, vec![3, width, depth.div_ceil(2)], &clean)
                            .unwrap(),
                    ));
                }
                let mut scales = vec![0.013; 3 * width * blocks];
                if t == 1 && k == 2 && i == 32 && bank == 1 {
                    scales[..width * blocks].fill(f32::MAX);
                }
                tensors.push((
                    format!("w{}", bank + 1),
                    Tensor::from_raw(D::Uint8, vec![3, width, depth.div_ceil(2)], &data).unwrap(),
                ));
                tensors.push((
                    format!("s{}", bank + 1),
                    Tensor::from_f32(&[3, width, blocks], &scales).unwrap(),
                ));
                tensors.push((
                    format!("z{}", bank + 1),
                    Tensor::from_raw(
                        D::Uint8,
                        vec![3, width, blocks.div_ceil(2)],
                        &vec![0x77; 3 * width * blocks.div_ceil(2)],
                    )
                    .unwrap(),
                ));
            }
            let inputs = tensors
                .iter()
                .map(|(name, value)| (name.as_str(), value))
                .collect::<Vec<_>>();
            let want = reference.run(&inputs).unwrap();
            assert_eq!(want[0].shape, [t, h]);
            let expected = want[0].to_vec_f32();
            assert_eq!(expected.len(), t * h);
            for session in [&mut fused, &mut reloaded] {
                let got = session.run(&inputs).unwrap();
                assert_eq!(got[0].shape, [t, h]);
                let got = got[0].to_vec_f32();
                assert_eq!(got.len(), expected.len());
                for (index, (&a, &b)) in got.iter().zip(&expected).enumerate() {
                    assert!(
                        a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
                        "T={t} k={k} output {index}: {a:?} != {b:?}"
                    );
                }
            }
            if t == 1 && k == 1 && i == 32 {
                assert_eq!(want.last().unwrap().to_vec_i64(), [0]);
                // A real counterexample: ranking logits would pick expert 1,
                // whereas full-axis Softmax rounds both probabilities to .5.
                let softmax = reference_graph
                    .nodes()
                    .values()
                    .find(|n| n.op_type == "Softmax")
                    .unwrap()
                    .id();
                let mut n = reference_graph.node_mut(softmax);
                n.set_op_type("Identity");
                n.attributes_mut().clear();
                let mut logits_ranked = InferenceSession::from_graph(reference_graph).unwrap();
                let wrong = logits_ranked.run(&inputs).unwrap();
                assert_eq!(wrong.last().unwrap().to_vec_i64(), [1]);
                assert_ne!(
                    wrong[0]
                        .to_vec_f32()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
            if t == 1 && k == 2 && i == 32 {
                assert!(
                    expected.iter().all(|v| v.is_nan()),
                    "unmasked zero probability times nonfinite down projection must remain NaN"
                );
            }
            if !clean_codes.is_empty() {
                for (index, tensor) in clean_codes {
                    tensors[index].1 = tensor;
                }
                let clean_inputs = tensors
                    .iter()
                    .map(|(name, value)| (name.as_str(), value))
                    .collect::<Vec<_>>();
                for session in [&mut reference, &mut fused, &mut reloaded] {
                    let got = session.run(&clean_inputs).unwrap()[0].to_vec_f32();
                    assert_eq!(
                        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "odd padding affected source/fused output H={h} I={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn softmax_first_all_canonical_packed_and_mixed_banks_match_source_and_reload() {
        let mut cases = Vec::new();
        for &format in Format::ALL {
            cases.extend([
                [Some(format), None],
                [None, Some(format)],
                [Some(format), Some(format)],
            ]);
        }
        cases.push([Some(Format::Q4_0), Some(Format::Q8_0)]);
        for formats in cases {
            let t = 7;
            let h = formats[0].map_or(16, |f| f.block().0);
            let i = formats[1].map_or(32, |f| f.block().0);
            let Fixture {
                mut graph, banks, ..
            } = softmax_first_fixture(t, 2, h, i, 16, formats);
            for id in graph.values().iter().map(|(id, _)| id).collect::<Vec<_>>() {
                graph
                    .value_mut(id)
                    .name_mut()
                    .get_or_insert_with(|| format!("packed_softmax_{}", id.0));
            }
            let mut reference =
                InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
            let bytes = onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph))
                .unwrap();
            let mut fused = InferenceSession::from_graph(
                onnx_runtime_loader::load_model_bytes(
                    &bytes,
                    &onnx_runtime_loader::OnnxLoadLimits::default(),
                )
                .unwrap(),
            )
            .unwrap();
            let target = fused
                .graph()
                .nodes()
                .values()
                .find(|n| n.op_type == OP)
                .expect("actual CPU whole-region fusion");
            assert_eq!(target.domain(), onnx_runtime_ir::RUNTIME_DOMAIN);
            for (bank, format) in formats.iter().enumerate() {
                if format.is_some() {
                    assert_eq!(&target.inputs()[3 + 3 * bank..5 + 3 * bank], &[None, None]);
                }
            }
            let bytes =
                onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(fused.graph()))
                    .unwrap();
            let mut reloaded = InferenceSession::from_graph(
                onnx_runtime_loader::load_model_bytes(
                    &bytes,
                    &onnx_runtime_loader::OnnxLoadLimits::default(),
                )
                .unwrap(),
            )
            .unwrap();
            let mut tensors = encoded_inputs(t, h, i, formats);
            tensors[0].1 = Tensor::from_f32(&[t, h], &vec![0.25; t * h]).unwrap();
            tensors[1].1 = Tensor::from_f32(
                &[1, t, 3],
                &[2., 2., 7., -1000., 0., -2000.]
                    .into_iter()
                    .cycle()
                    .take(t * 3)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            for (bank, (width, depth)) in [(2 * i, h), (h, i)].into_iter().enumerate() {
                if let Some(format) = formats[bank] {
                    let (block, bytes) = format.block();
                    let per_expert = width * (depth / block) * bytes;
                    let data = (0..3)
                        .flat_map(|expert| vec![0x11 + expert as u8; per_expert])
                        .collect::<Vec<_>>();
                    tensors
                        .iter_mut()
                        .find(|(name, _)| *name == format!("w{}", bank + 1))
                        .unwrap()
                        .1 = Tensor::from_raw(D::Uint8, vec![data.len()], &data).unwrap();
                } else {
                    tensors
                        .iter_mut()
                        .find(|(name, _)| *name == format!("s{}", bank + 1))
                        .unwrap()
                        .1 = Tensor::from_f32(
                        &[3, width, depth / 16],
                        &vec![0.013; 3 * width * (depth / 16)],
                    )
                    .unwrap();
                }
            }
            let inputs = tensors
                .iter()
                .map(|(name, tensor)| (name.as_str(), tensor))
                .collect::<Vec<_>>();
            let want = reference.run(&inputs).unwrap();
            assert_eq!(want[0].shape, [t, h]);
            let expected = want[0].to_vec_f32();
            assert_eq!(expected.len(), t * h);
            assert!(
                expected.iter().all(|v| v.is_finite()),
                "finite numerical cohort {formats:?}"
            );
            for session in [&mut fused, &mut reloaded] {
                let got = session.run(&inputs).unwrap()[0].to_vec_f32();
                assert_eq!(got.len(), expected.len());
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{formats:?}"
                );
            }
        }
    }
    #[test]
    fn softmax_first_rejects_rounded_packed_decode_and_observable_regions() {
        for variant in 0..3 {
            let Fixture {
                mut graph, banks, ..
            } = softmax_first_fixture(2, 2, 32, 32, 16, [Some(Format::Q4_0); 2]);
            if variant == 0 {
                let decode = graph.value(banks[0]).producer().unwrap();
                let rounded =
                    graph.create_value(D::Float16, graph.value(banks[0]).shape().to_vec());
                let mut n = graph.node(decode).clone();
                n.set_outputs(vec![Some(rounded)]);
                n.attributes
                    .insert("output_dtype".into(), A::Int(D::Float16.to_onnx() as i64));
                graph.replace_node(decode, n);
                let mut cast = Node::new(NodeId(0), "Cast", vec![Some(rounded)], vec![banks[0]]);
                cast.attributes
                    .insert("to".into(), A::Int(D::Float32.to_onnx() as i64));
                graph.insert_node(cast);
            } else if variant == 1 {
                graph.add_output(banks[0]);
            } else {
                let projection = graph
                    .nodes()
                    .values()
                    .find(|n| n.op_type == "GroupedMatMul")
                    .unwrap()
                    .outputs()[0]
                    .unwrap();
                graph.add_output(projection);
            }
            let session = InferenceSession::from_graph(graph).unwrap();
            assert!(
                !session.graph().nodes().values().any(|n| n.op_type == OP),
                "variant {variant}"
            );
            assert!(
                session
                    .graph()
                    .nodes()
                    .values()
                    .any(|node| node.op_type == "TopK")
            );
            if variant == 0 {
                assert!(
                    session
                        .graph()
                        .nodes()
                        .values()
                        .any(|node| node.op_type == "DequantizePacked"
                            && node.attr("output_dtype").and_then(A::as_int)
                                == Some(D::Float16.to_onnx() as i64))
                );
                assert!(
                    session
                        .graph()
                        .nodes()
                        .values()
                        .any(|node| node.op_type == "Cast"
                            && node.attr("to").and_then(A::as_int)
                                == Some(D::Float32.to_onnx() as i64))
                );
            } else {
                let observed = session.graph().outputs()[1];
                let producer = session
                    .graph()
                    .node(session.graph().value(observed).producer().unwrap());
                if variant == 1 {
                    assert_eq!(producer.op_type, "DequantizePacked");
                } else {
                    assert!(matches!(
                        producer.op_type.as_str(),
                        "GroupedMatMul" | onnx_runtime_ir::quantized_grouped::PACKED_OP
                    ));
                }
            }
        }
    }

    #[test]
    fn packed_softmax_first_empty_and_unmasked_nonfinite_routes_match_source() {
        for formats in [
            [Some(Format::Q4_0), None],
            [None, Some(Format::Q8_0)],
            [Some(Format::Q4_0), Some(Format::Q8_0)],
        ] {
            for t in [0, 1] {
                let Fixture {
                    mut graph, banks, ..
                } = softmax_first_fixture(t, 2, 32, 32, 16, formats);
                for id in graph.values().iter().map(|(id, _)| id).collect::<Vec<_>>() {
                    graph
                        .value_mut(id)
                        .name_mut()
                        .get_or_insert_with(|| format!("empty_packed_{}", id.0));
                }
                let mut reference =
                    InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
                let mut fused = InferenceSession::from_graph(graph).unwrap();
                assert!(
                    fused
                        .graph()
                        .nodes()
                        .values()
                        .any(|node| node.op_type == OP)
                );
                let bytes = onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(
                    fused.graph(),
                ))
                .unwrap();
                let mut reloaded = InferenceSession::from_graph(
                    onnx_runtime_loader::load_model_bytes(
                        &bytes,
                        &onnx_runtime_loader::OnnxLoadLimits::default(),
                    )
                    .unwrap(),
                )
                .unwrap();
                let mut tensors = encoded_inputs(t, 32, 32, formats);
                tensors[0].1 = Tensor::from_f32(&[t, 32], &tensors[0].1.to_vec_f32()).unwrap();
                tensors[1].1 =
                    Tensor::from_f32(&[1, t, 3], &[-1000., 0., -2000.][..t * 3]).unwrap();
                let inputs = tensors
                    .iter()
                    .map(|(name, value)| (name.as_str(), value))
                    .collect::<Vec<_>>();
                for session in [&mut reference, &mut fused, &mut reloaded] {
                    let out = session.run(&inputs).unwrap();
                    assert_eq!(out[0].shape, [t, 32]);
                    let values = out[0].to_vec_f32();
                    assert_eq!(values.len(), t * 32);
                    if t > 0 {
                        assert!(
                            values.iter().all(|value| value.is_nan()),
                            "zero selected probability must not mask a nonfinite expert: {formats:?}"
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn odd_affine_and_packed_banks_share_the_same_softmax_first_operation() {
        let Fixture {
            mut graph, banks, ..
        } = softmax_first_fixture(1, 2, 5, 160, 5, [None, Some(Format::Q4_0)]);
        for id in graph.values().iter().map(|(id, _)| id).collect::<Vec<_>>() {
            graph
                .value_mut(id)
                .name_mut()
                .get_or_insert_with(|| format!("odd_mixed_{}", id.0));
        }
        let mut reference = InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
        let mut fused = InferenceSession::from_graph(graph).unwrap();
        assert!(
            fused
                .graph()
                .nodes()
                .values()
                .any(|node| node.op_type == OP)
        );
        let bytes =
            onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(fused.graph()))
                .unwrap();
        let mut reloaded = InferenceSession::from_graph(
            onnx_runtime_loader::load_model_bytes(
                &bytes,
                &onnx_runtime_loader::OnnxLoadLimits::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let tensors = [
            (
                "x",
                Tensor::from_f32(&[1, 5], &[0.1, 0.2, 0.3, 0.4, 0.5]).unwrap(),
            ),
            (
                "router",
                Tensor::from_f32(&[1, 1, 3], &[2., 2., 7.]).unwrap(),
            ),
            (
                "w1",
                Tensor::from_raw(
                    D::Uint8,
                    vec![3, 320, 3],
                    &(0..3 * 320 * 3)
                        .map(|index| if index % 3 == 2 { 0xf8 } else { 0x88 })
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
            ),
            ("s1", Tensor::from_f32(&[3, 320, 1], &[0.1; 960]).unwrap()),
            (
                "z1",
                Tensor::from_raw(D::Uint8, vec![3, 320, 1], &[0x77; 960]).unwrap(),
            ),
            (
                "w2",
                Tensor::from_raw(D::Uint8, vec![1350], &[0x11; 1350]).unwrap(),
            ),
        ];
        let inputs = tensors
            .iter()
            .map(|(name, tensor)| (*name, tensor))
            .collect::<Vec<_>>();
        let expected = reference.run(&inputs).unwrap()[0].to_vec_f32();
        assert_eq!(expected.len(), 5);
        assert!(expected.iter().all(|v| v.is_finite()));
        for session in [&mut fused, &mut reloaded] {
            let out = session.run(&inputs).unwrap();
            assert_eq!(out[0].shape, [1, 5]);
            assert_eq!(
                out[0]
                    .to_vec_f32()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    fn preserve_projections(graph: &mut Graph) {
        Fusion::new(|_, _| true)
            .preserve_placeable_projections()
            .run(graph, &PassContext::new())
            .unwrap();
    }

    fn projection_count(graph: &Graph) -> usize {
        graph
            .nodes()
            .values()
            .filter(|node| {
                node.domain() == onnx_runtime_ir::RUNTIME_DOMAIN
                    && matches!(
                        node.op_type.as_str(),
                        onnx_runtime_ir::quantized_grouped::OP
                            | onnx_runtime_ir::quantized_grouped::PACKED_OP
                    )
            })
            .count()
    }

    #[test]
    fn placement_preserves_both_original_affine_packed_and_mixed_projection_stages() {
        for formats in [
            [None, None],
            [Some(Format::Q4_0), None],
            [None, Some(Format::Q8_0)],
            [Some(Format::Q4_0), Some(Format::Q8_0)],
        ] {
            for dynamic in [false, true] {
                let mut graph = if dynamic {
                    dynamic_softmax_fixture(2, formats).graph
                } else {
                    softmax_first_fixture(8, 2, 32, 32, 16, formats).graph
                };
                QuantizedGroupedFusion
                    .run(&mut graph, &PassContext::new())
                    .unwrap();
                assert_eq!(projection_count(&graph), 2, "{formats:?}");
                let before = format!("{:?}", graph.nodes());
                let mut ordinary = graph.clone();
                Fusion::new(|_, _| true)
                    .run(&mut ordinary, &PassContext::new())
                    .unwrap();
                assert_eq!(
                    ordinary
                        .nodes()
                        .values()
                        .filter(|node| node.op_type == OP)
                        .count(),
                    1
                );
                preserve_projections(&mut graph);
                assert_eq!(
                    format!("{:?}", graph.nodes()),
                    before,
                    "source nodes/edges/attributes changed: {formats:?}, dynamic={dynamic}"
                );
                assert_eq!(projection_count(&graph), 2);
                assert!(!graph.nodes().values().any(|node| node.op_type == OP));
                for operation in ["Softmax", "TopK", "Exp", "Split", "ReduceSum"] {
                    assert_eq!(
                        graph
                            .nodes()
                            .values()
                            .filter(|node| node.op_type == operation)
                            .count(),
                        1,
                        "{operation}"
                    );
                }
            }
        }
    }

    #[test]
    fn placement_keeps_native_whole_fusion_if_either_projection_is_not_exportable() {
        for (h, i, block, formats) in [
            (16, 18, 2, [None, None]),
            (32, 18, 2, [Some(Format::Q4_0), None]),
            (18, 32, 2, [None, Some(Format::Q8_0)]),
        ] {
            let mut graph = softmax_first_fixture(2, 2, h, i, block, formats).graph;
            QuantizedGroupedFusion
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert_eq!(projection_count(&graph), 2);
            preserve_projections(&mut graph);
            assert_eq!(
                graph
                    .nodes()
                    .values()
                    .filter(|node| node.op_type == OP)
                    .count(),
                1,
                "H={h}, I={i}, {formats:?}"
            );
            assert_eq!(projection_count(&graph), 0);
            assert!(!graph.nodes().values().any(|node| node.op_type == "TopK"));
        }
    }

    #[test]
    fn placement_mode_does_not_bypass_source_routing_or_observability_guards() {
        for variant in ["smallest", "observable_routes", "wrong_softmax_axis"] {
            let Fixture {
                mut graph,
                selected,
                top,
                ..
            } = softmax_first_fixture(2, 2, 32, 32, 16, [None; 2]);
            match variant {
                "smallest" => {
                    graph
                        .node_mut(top)
                        .attributes_mut()
                        .insert("largest".into(), A::Int(0));
                }
                "observable_routes" => graph.add_output(selected),
                "wrong_softmax_axis" => {
                    let id = graph
                        .nodes()
                        .values()
                        .find(|n| n.op_type == "Softmax")
                        .unwrap()
                        .id();
                    graph
                        .node_mut(id)
                        .attributes_mut()
                        .insert("axis".into(), A::Int(1));
                }
                _ => unreachable!(),
            }
            QuantizedGroupedFusion
                .run(&mut graph, &PassContext::new())
                .unwrap();
            let before = format!("{:?}", graph.nodes());
            preserve_projections(&mut graph);
            assert_eq!(format!("{:?}", graph.nodes()), before, "{variant}");
            assert!(!graph.nodes().values().any(|node| node.op_type == OP));
        }
    }

    #[test]
    fn preserved_stages_match_full_source_for_dynamic_empty_threshold_and_nonfinite_rows() {
        use std::sync::Arc;
        for formats in [
            [None, None],
            [Some(Format::Q4_0), None],
            [None, Some(Format::Q8_0)],
            [Some(Format::Q4_0), Some(Format::Q8_0)],
        ] {
            let Fixture {
                mut graph, banks, ..
            } = dynamic_softmax_fixture(2, formats);
            // CPU provider preparation runs even at optimization=none. Keep
            // the complete Exp observable to pin this numeric projection
            // oracle independently of the configured-cache tests.
            let exponential = graph
                .nodes()
                .values()
                .find(|node| node.op_type == "Exp")
                .unwrap()
                .outputs()[0]
                .unwrap();
            graph.add_output(exponential);
            let mut reference =
                InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
            QuantizedGroupedFusion
                .run(&mut graph, &PassContext::new())
                .unwrap();
            preserve_projections(&mut graph);
            assert_eq!(projection_count(&graph), 2);
            let mut staged = InferenceSession::builder()
                .model_graph(graph, Arc::new(onnx_runtime_loader::WeightStore::new()))
                .option("optimization", "none")
                .build()
                .unwrap();
            assert_eq!(projection_count(staged.graph()), 2);
            for t in [0, 1, 7, 8, 9, 0, 1] {
                let mut tensors = encoded_inputs(t, 32, 32, formats);
                tensors[0].1 = Tensor::from_f32(&[t, 32], &tensors[0].1.to_vec_f32()).unwrap();
                tensors[1].1 = Tensor::from_f32(&[1, t, 3], &tensors[1].1.to_vec_f32()).unwrap();
                let args = tensors
                    .iter()
                    .map(|(name, value)| (name.as_str(), value))
                    .collect::<Vec<_>>();
                let expected = reference.run(&args).unwrap();
                let actual = staged.run(&args).unwrap();
                assert_eq!(actual[0].shape, [t, 32]);
                assert_eq!(actual[1].shape, [t, 2, 32]);
                for (a, b) in actual[1].to_vec_f32().iter().zip(expected[1].to_vec_f32()) {
                    assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan());
                }
                let expected = expected[0].to_vec_f32();
                let actual = actual[0].to_vec_f32();
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(&expected) {
                    assert!(
                        a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
                        "T={t}, {formats:?}: {a:?} != {b:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn softmax_first_moe_admission() {
        let mut accepted = softmax_first_fixture(2, 2, 16, 32, 16, [None; 2]).graph;
        assert_eq!(accepted.opset_imports().len(), 1);
        assert_eq!(accepted.opset_imports().get(""), Some(&29));
        assert!(accepted.nodes().values().all(Node::is_default_domain));
        rewrite(&mut accepted);
        let target = accepted.nodes().values().find(|n| n.op_type == OP).unwrap();
        assert_eq!(target.domain(), "pkg.nxrt._private");
        assert_eq!(accepted.opset_imports().get(target.domain()), Some(&1));
        assert_eq!(accepted.effective_opset(target), Some(1));
        assert!(accepted.nodes().values().all(|n| n.domain() != "pkg.nxrt"));
        assert!(accepted.nodes().values().any(|n| n.op_type == "Softmax"));
        assert!(!accepted.nodes().values().any(|n| n.op_type == "TopK"));

        for variant in [
            "smallest",
            "observable_routes",
            "wrong_softmax_axis",
            "wrong_scale_shape",
        ] {
            let Fixture {
                mut graph,
                selected,
                top,
                ..
            } = softmax_first_fixture(2, 2, 16, 32, 16, [None; 2]);
            match variant {
                "smallest" => {
                    graph
                        .node_mut(top)
                        .attributes_mut()
                        .insert("largest".into(), A::Int(0));
                }
                "observable_routes" => graph.add_output(selected),
                "wrong_softmax_axis" => {
                    let id = graph
                        .nodes()
                        .values()
                        .find(|n| n.op_type == "Softmax")
                        .unwrap()
                        .id();
                    graph
                        .node_mut(id)
                        .attributes_mut()
                        .insert("axis".into(), A::Int(1));
                }
                "wrong_scale_shape" => {
                    let id = graph
                        .nodes()
                        .values()
                        .find(|n| n.op_type == "DequantizeLinear")
                        .unwrap()
                        .id();
                    graph
                        .node_mut(id)
                        .attributes_mut()
                        .insert("block_size".into(), A::Int(8));
                }
                _ => unreachable!(),
            }
            rewrite(&mut graph);
            assert!(
                !graph.nodes().values().any(|n| n.op_type == OP),
                "{variant}"
            );
            for op in ["TopK", "Split", "ReduceSum"] {
                assert!(
                    graph.nodes().values().any(|n| n.op_type == op),
                    "{variant}: lost {op}"
                );
            }
        }
        let mut reversed_masked = super::fixture(2).graph;
        rewrite(&mut reversed_masked);
        assert!(!reversed_masked.nodes().values().any(|n| n.op_type == OP));
        assert!(
            reversed_masked
                .nodes()
                .values()
                .any(|n| n.op_type == "Where")
        );
    }

    #[test]
    fn softmax_first_preserves_packed_projections_outside_affine_target() {
        let mut graph = softmax_first_fixture(2, 2, 16, 32, 16, [None; 2]).graph;
        let ctx = PassContext::new();
        QuantizedGroupedFusion.run(&mut graph, &ctx).unwrap();
        let id = graph
            .nodes()
            .values()
            .find(|node| {
                node.op_type == onnx_runtime_ir::quantized_grouped::OP
                    && node.attr("depth").and_then(A::as_int) == Some(32)
            })
            .unwrap()
            .id();
        let codes = graph.node(id).inputs()[1].unwrap();
        // Use the canonical metadata parser just as a packed grouped projection does.
        let mut projection = graph.node(id).clone();
        projection.op_type = onnx_runtime_ir::quantized_grouped::PACKED_OP.into();
        projection.set_inputs(vec![
            projection.inputs()[0],
            Some(codes),
            projection.inputs()[2],
        ]);
        projection.attributes = [
            ("format".into(), A::String(Format::Q8_0.name().into())),
            ("shape".into(), A::Ints(vec![3, 16, 32])),
        ]
        .into();
        let metadata =
            onnx_runtime_ir::dequantize_packed::Metadata::from_node(&projection).unwrap();
        graph
            .value_mut(codes)
            .set_shape(static_shape([metadata.packed_bytes()]));
        graph.replace_node(id, projection);
        Fusion::new(|_, banks| {
            banks.iter().all(|bank| {
                matches!(
                    bank,
                    onnx_runtime_ir::routed_moe::BankEncoding::Affine { .. }
                )
            })
        })
        .run(&mut graph, &ctx)
        .unwrap();
        assert!(!graph.nodes().values().any(|node| node.op_type == OP));
        assert!(graph.nodes().values().any(|node| node.id() == id));
        assert!(graph.nodes().values().any(|node| node.op_type == "TopK"));
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires a CUDA device and NVRTC"
    )]
    fn softmax_first_moe_native_cuda_matches_decomposed_graph() {
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_ep_cuda::{CudaExecutionProvider, build_cuda_registry_descriptors};
        use std::{path::Path, sync::Arc};

        let ep = Arc::new(CudaExecutionProvider::initialized(0).expect("initialize CUDA device 0"));
        let plugin = CudaExecutionProvider::new_for_ort_plugin()
            .expect("initialize the shipped CUDA provider configuration");
        assert!(
            !plugin
                .registry()
                .supports(OP, onnx_runtime_ir::RUNTIME_DOMAIN, 1)
        );
        assert!(
            !plugin
                .custom_passes()
                .iter()
                .any(|pass| pass.name() == "SoftmaxFirstMoeFusion")
        );
        assert!(
            !build_cuda_registry_descriptors(plugin.registry())
                .iter()
                .any(|d| d.op_type == OP)
        );
        drop(plugin);

        for (t, poison) in [(1, false), (4, false), (1, true)] {
            let Fixture { graph, banks, .. } = softmax_first_fixture(t, 2, 16, 32, 16, [None; 2]);
            let mut reference =
                InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
            assert!(
                reference
                    .graph()
                    .nodes
                    .values()
                    .any(|n| n.op_type == "TopK")
            );
            let mut cuda = InferenceSession::from_graph_with_provider(
                graph,
                Arc::new(onnx_runtime_loader::WeightStore::new()),
                Path::new("."),
                ep.clone(),
                None,
            )
            .unwrap();
            let target = cuda
                .graph()
                .nodes
                .values()
                .find(|n| n.op_type == OP)
                .unwrap();
            assert_eq!(target.domain, onnx_runtime_ir::RUNTIME_DOMAIN);
            assert_eq!(cuda.graph().effective_opset(target), Some(1));
            assert!(!cuda.graph().nodes.values().any(|n| n.op_type == "QMoE"));
            assert!(
                cuda.execution_provider_fallback_report().is_none(),
                "{:?}",
                cuda.execution_provider_fallback_report()
            );

            let mut x = vec![0.0; t * 16];
            for row in x.chunks_exact_mut(16) {
                row[0] = 1.0;
            }
            let mut w1 = vec![0; 3 * 64 * 8];
            for expert in w1.chunks_exact_mut(64 * 8) {
                expert[0] = 4;
                expert[32 * 8] = 4;
            }
            let mut w2 = vec![0; 3 * 16 * 16];
            for (expert, code) in w2.chunks_exact_mut(16 * 16).zip([1, 2, 4]) {
                for row in expert.chunks_exact_mut(16) {
                    row[0] = code;
                }
            }
            let mut s2 = vec![1.0; 3 * 16 * 2];
            if poison {
                // Expert 1 has a zero softmax probability, but its nonfinite
                // selected projection must still contribute NaN via 0 * Inf.
                s2[32..64].fill(f32::MAX);
            }
            let mut logits = [
                0.0, 0.0, 0.0, // Lower-ID boundary tie, mass is 2/3.
                1.0, 0.0, -1.0, // Excluded expert still contributes to denominator.
                1e-8, 0.0, 2e-8, // Distinct logits, equal rounded FLOAT probabilities.
                5.0, -1000.0, -1000.0,
            ];
            if poison {
                logits[..3].copy_from_slice(&[0.0, -1000.0, -1000.0]);
            }
            let inputs = [
                ("x", Tensor::from_f32(&[t, 16], &x).unwrap()),
                (
                    "router",
                    Tensor::from_f32(
                        &[1, t, 3],
                        &logits.into_iter().cycle().take(t * 3).collect::<Vec<_>>(),
                    )
                    .unwrap(),
                ),
                (
                    "w1",
                    Tensor::from_raw(D::Uint8, vec![3, 64, 8], &w1).unwrap(),
                ),
                ("s1", Tensor::from_f32(&[3, 64, 1], &[0.25; 192]).unwrap()),
                (
                    "z1",
                    Tensor::from_raw(D::Uint8, vec![3, 64, 1], &[0; 192]).unwrap(),
                ),
                (
                    "w2",
                    Tensor::from_raw(D::Uint8, vec![3, 16, 16], &w2).unwrap(),
                ),
                ("s2", Tensor::from_f32(&[3, 16, 2], &s2).unwrap()),
                (
                    "z2",
                    Tensor::from_raw(D::Uint8, vec![3, 16, 1], &[0; 48]).unwrap(),
                ),
            ];
            let inputs: Vec<_> = inputs
                .iter()
                .map(|(name, tensor)| (*name, tensor))
                .collect();
            let got = if t == 4 {
                let mut bindings = Vec::new();
                for &(name, tensor) in &inputs {
                    let mut binding = cuda
                        .allocate_device_binding(
                            name,
                            None::<String>,
                            tensor.dtype,
                            tensor.shape.clone(),
                            tensor.shape.clone(),
                        )
                        .unwrap_or_else(|e| panic!("allocate CUDA input {name}: {e}"));
                    binding
                        .write_bytes(0, tensor.as_bytes())
                        .unwrap_or_else(|e| panic!("upload CUDA input {name}: {e}"));
                    bindings.push(binding);
                }
                let output_name = cuda
                    .graph()
                    .value(cuda.graph().outputs[0])
                    .name
                    .clone()
                    .expect("softmax-first MoE fixture output must be named");
                bindings.push(
                    cuda.allocate_device_output_binding(
                        output_name,
                        D::Float32,
                        vec![t, 16],
                        vec![t, 16],
                    )
                    .expect("allocate CUDA MoE output"),
                );
                let device = ep.device_id();
                assert!(!device.is_host_accessible());
                for binding in &bindings {
                    assert_eq!(binding.allocator().device_id(), device);
                }
                let outputs = cuda
                    .run_with_device_bindings(&[], &mut bindings)
                    .expect("run CUDA MoE with device inputs and output");
                assert_eq!(outputs.len(), 1);
                assert!(outputs[0].is_none(), "output must stay device-bound");
                let output = bindings.last_mut().unwrap();
                assert_eq!(output.logical_shape(), &[t, 16]);
                let bytes = output
                    .read_bytes()
                    .expect("explicitly download CUDA MoE output");
                Tensor::from_raw(D::Float32, vec![t, 16], &bytes).unwrap()
            } else {
                cuda.run(&inputs).unwrap().remove(0)
            };
            let want = reference.run(&inputs).unwrap();
            assert_eq!(got.shape, [t, 16]);
            let got = got.to_vec_f32();
            let want = want[0].to_vec_f32();
            let silu = 1.0 / (1.0 + (-1.0f32).exp());
            let near = |a: f32, b: f32| assert!((a - b).abs() < 2e-6, "got {a}, expected {b}");
            for (&a, &b) in got.iter().zip(&want) {
                if poison {
                    assert!(
                        a.is_nan() && b.is_nan(),
                        "unmasked combine returned {a}, reference {b}"
                    );
                } else {
                    near(a, b);
                }
            }
            if !poison {
                near(got[0], silu);
                if t > 1 {
                    near(
                        got[16],
                        silu * (1.0 + 2.0 * (-1.0f32).exp())
                            / (1.0 + (-1.0f32).exp() + (-2.0f32).exp()),
                    );
                    near(got[32], silu);
                    near(got[48], silu);
                }
            }
        }
    }
}

#[test]
fn standard_routed_moe_empty_tokens_preserve_empty_output() {
    let Fixture { graph, banks, .. } = fixture(0);
    let mut reference = InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
    let tensors = encoded_inputs(0, 16, 32, [None, None]);
    let inputs = tensors
        .iter()
        .map(|(n, t)| (n.as_str(), t))
        .collect::<Vec<_>>();
    let output = reference.run(&inputs).unwrap();
    assert!(output[0].to_vec_f32().is_empty());

    // Exercise actual private-op session execution after fusion, independently
    // of the matcher, exercising the serialized private-op contract directly.
    let fused = InferenceSession::from_graph(fixture(1).graph).unwrap();
    assert!(fused.graph().nodes().values().any(|n| n.op_type == OP));
    let mut graph = fused.graph().clone();
    let x = graph.inputs()[0];
    let router = graph.inputs()[1];
    let y = graph.outputs()[0];
    graph.value_mut(x).set_shape(static_shape([1, 0, 16]));
    graph.value_mut(router).set_shape(static_shape([0, 3]));
    graph.value_mut(y).set_shape(static_shape([1, 0, 16]));
    let bytes =
        onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph)).unwrap();
    let mut reloaded = InferenceSession::from_graph(
        onnx_runtime_loader::load_model_bytes(
            &bytes,
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )
        .unwrap(),
    )
    .unwrap();
    assert!(reloaded.run(&inputs).unwrap()[0].to_vec_f32().is_empty());
}

fn dynamic_fixture(
    formats: [Option<Format>; 2],
    h: usize,
    i: usize,
    unit_axis: Option<usize>,
) -> Fixture {
    use onnx_runtime_ir::{Dim, SymbolId};
    let mut fixture = fixture_banks(5, h, i, formats);
    let graph = &mut fixture.graph;
    for (id, name) in [(0, "tokens"), (1, "selected_rows")] {
        graph.symbol_constraints.insert(
            SymbolId(id),
            onnx_runtime_ir::SymbolConstraints::new(SymbolId(id), Some(name.into())),
        );
    }
    let ids = graph.values().iter().map(|(id, _)| id).collect::<Vec<_>>();
    for id in ids {
        let mut v = graph.value_mut(id);
        v.name_mut()
            .get_or_insert_with(|| format!("dynamic_routed_{}", id.0));
        let new_shape = v
            .shape()
            .iter()
            .map(|&dim| match dim {
                Dim::Static(5) => Dim::Symbolic(SymbolId(0)),
                Dim::Static(10) => Dim::Symbolic(SymbolId(1)),
                dim => dim,
            })
            .collect();
        v.set_shape(new_shape);
    }
    for id in [graph.inputs()[0], graph.outputs()[0]] {
        let mut shape = graph.value(id).shape().to_vec();
        shape.remove(0);
        if let Some(axis) = unit_axis {
            shape.insert(axis, Dim::Static(1));
        }
        graph.value_mut(id).set_shape(shape);
    }
    let shape_output = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "Shape")
        .unwrap()
        .outputs()[0]
        .unwrap();
    let input_rank = graph.value(graph.inputs()[0]).shape().len();
    graph
        .value_mut(shape_output)
        .set_shape(static_shape([input_rank]));
    fixture
}

#[test]
fn dynamic_routed_moe_reuses_serialized_sessions_across_token_counts_and_unit_axes() {
    for formats in [
        [None, None],
        [Some(Format::Q4_0), None],
        [None, Some(Format::Q8_0)],
        [Some(Format::Q4_0), Some(Format::Q8_0)],
    ] {
        for unit_axis in [None, Some(0), Some(1)] {
            let Fixture { graph, banks, .. } = dynamic_fixture(formats, 32, 32, unit_axis);
            let mut reference =
                InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
            let bytes = onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph))
                .unwrap();
            let mut fused = InferenceSession::from_graph(
                onnx_runtime_loader::load_model_bytes(
                    &bytes,
                    &onnx_runtime_loader::OnnxLoadLimits::default(),
                )
                .unwrap(),
            )
            .unwrap();
            assert!(
                fused.graph().nodes().values().any(|n| n.op_type == OP),
                "{formats:?}"
            );
            let bytes =
                onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(fused.graph()))
                    .unwrap();
            let mut reloaded = InferenceSession::from_graph(
                onnx_runtime_loader::load_model_bytes(
                    &bytes,
                    &onnx_runtime_loader::OnnxLoadLimits::default(),
                )
                .unwrap(),
            )
            .unwrap();
            for t in [0, 1, 3, 8, 1, 0] {
                let mut tensors = encoded_inputs(t, 32, 32, formats);
                let mut shape = vec![t, 32];
                if let Some(axis) = unit_axis {
                    shape.insert(axis, 1);
                }
                tensors[0].1 = Tensor::from_f32(&shape, &tensors[0].1.to_vec_f32()).unwrap();
                let inputs = tensors
                    .iter()
                    .map(|(n, t)| (n.as_str(), t))
                    .collect::<Vec<_>>();
                let want = reference.run(&inputs).unwrap();
                assert_eq!(want[0].shape, shape);
                assert_eq!(want[0].to_vec_f32().len(), t * 32);
                for session in [&mut fused, &mut reloaded] {
                    let got = session.run(&inputs).unwrap();
                    assert_eq!(got[0].shape, shape);
                    assert_eq!(got[0].to_vec_f32().len(), want[0].to_vec_f32().len());
                    for (index, (a, b)) in got[0]
                        .to_vec_f32()
                        .iter()
                        .zip(want[0].to_vec_f32())
                        .enumerate()
                    {
                        assert!(
                            a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
                            "{formats:?} unit_axis={unit_axis:?} T={t} output {index}: {a:?} != {b:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dynamic_routed_moe_requires_equal_symbols_and_input_shape_provenance() {
    use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
    use onnx_runtime_ir::{Dim, SymbolId};
    use onnx_runtime_optimizer::{
        quantized_grouped::QuantizedGroupedFusion, routed_moe::RoutedMoeFusion,
    };
    for case in 0..5 {
        let Fixture {
            mut graph,
            selected,
            ..
        } = dynamic_fixture([None, None], 32, 32, None);
        match case {
            0 => {
                let second_input = graph.inputs()[1];
                graph
                    .value_mut(second_input)
                    .set_dim(0, Dim::Symbolic(SymbolId(2)));
            }
            1 => {
                let shape = graph
                    .nodes()
                    .values()
                    .find(|n| n.op_type == "Shape")
                    .unwrap()
                    .id();
                graph.replace_input(shape, 0, Some(graph.inputs()[1]));
            }
            2 => graph.add_output(selected),
            3 => {
                let reshape = graph.value(graph.outputs()[0]).producer().unwrap();
                let constant = ints(&mut graph, &[5, 32]);
                graph.replace_input(reshape, 1, Some(constant));
            }
            _ => {}
        }
        let ctx = PassContext::new();
        QuantizedGroupedFusion.run(&mut graph, &ctx).unwrap();
        RoutedMoeFusion.run(&mut graph, &ctx).unwrap();
        assert_eq!(
            graph.nodes().values().any(|n| n.op_type == OP),
            case == 4,
            "case {case}"
        );
    }
}

#[test]
fn dynamic_packed_projection_keeps_row_width_and_output_proofs() {
    use onnx_runtime_ir::{Dim, SymbolId};
    for (case, should_accept) in [
        (0, true),  // independently named symbolic route rows (#3213)
        (1, true),  // independently named symbolic output rows (#3213)
        (2, false), // conflicting static row counts between activation and routes
        (3, false), // conflicting static row counts between activation and output
        (4, false), // symbolic K width
        (5, false), // wrong static output width N
        (6, true),  // matching baseline
    ] {
        let Fixture { mut graph, .. } =
            dynamic_fixture([Some(Format::Q4_0), Some(Format::Q8_0)], 32, 32, None);
        let root = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "GroupedMatMul")
            .unwrap()
            .clone();
        let a = root.inputs()[0].unwrap();
        let routes = root.inputs()[2].unwrap();
        let y = root.outputs()[0].unwrap();
        match case {
            0 => graph
                .value_mut(routes)
                .set_dim(0, Dim::Symbolic(SymbolId(2))),
            1 => graph.value_mut(y).set_dim(0, Dim::Symbolic(SymbolId(2))),
            2 => {
                graph.value_mut(a).set_dim(0, Dim::Static(4));
                graph.value_mut(routes).set_dim(0, Dim::Static(5));
            }
            3 => {
                graph.value_mut(a).set_dim(0, Dim::Static(4));
                graph.value_mut(y).set_dim(0, Dim::Static(5));
            }
            4 => graph.value_mut(a).set_dim(1, Dim::Symbolic(SymbolId(2))),
            5 => graph.value_mut(y).set_dim(2, Dim::Static(7)),
            _ => {}
        }
        assert_eq!(
            onnx_runtime_ir::quantized_grouped::recognize_packed(&graph, &root).is_ok(),
            should_accept,
            "case {case}"
        );
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn static_routed_moe_shape_source_keeps_int64_dimension_guard() {
    use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
    use onnx_runtime_optimizer::{
        quantized_grouped::QuantizedGroupedFusion, routed_moe::RoutedMoeFusion,
    };
    let mut graph = fixture(1).graph;
    for id in [graph.inputs()[0], graph.outputs()[0]] {
        graph
            .value_mut(id)
            .set_shape(static_shape([i64::MAX as usize + 1, 0, 16]));
    }
    graph
        .value_mut(graph.inputs()[1])
        .set_shape(static_shape([0, 3]));
    let ctx = PassContext::new();
    QuantizedGroupedFusion.run(&mut graph, &ctx).unwrap();
    RoutedMoeFusion.run(&mut graph, &ctx).unwrap();
    assert!(!graph.nodes().values().any(|n| n.op_type == OP));
}

#[test]
fn routed_moe_does_not_guess_symbolic_products_from_leading_axes() {
    use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
    use onnx_runtime_ir::{Dim, SymbolId};
    use onnx_runtime_optimizer::{
        quantized_grouped::QuantizedGroupedFusion, routed_moe::RoutedMoeFusion,
    };
    let t = Dim::Symbolic(SymbolId(0));
    let u = Dim::Symbolic(SymbolId(2));
    for leading in [
        [Dim::Static(2), t],
        [t, Dim::Static(2)],
        [t, t],
        [t, u],
        [u, t],
        [Dim::Static(0), t],
        [t, Dim::Static(0)],
    ] {
        let mut graph = dynamic_fixture([None, None], 32, 32, Some(0)).graph;
        for id in [graph.inputs()[0], graph.outputs()[0]] {
            let mut shape = graph.value(id).shape().to_vec();
            shape[..2].copy_from_slice(&leading);
            graph.value_mut(id).set_shape(shape);
        }
        let ctx = PassContext::new();
        QuantizedGroupedFusion.run(&mut graph, &ctx).unwrap();
        RoutedMoeFusion.run(&mut graph, &ctx).unwrap();
        assert!(
            !graph.nodes().values().any(|n| n.op_type == OP),
            "{leading:?}"
        );
    }
}

#[test]
fn transposed_source_banks_still_fuse_affine_packed_and_mixed_moe() {
    for formats in [
        [None, None],
        [Some(Format::Q4_0), None],
        [None, Some(Format::Q8_0)],
        [Some(Format::Q4_0), Some(Format::Q8_0)],
    ] {
        for rows in [1, 4] {
            let Fixture {
                mut graph, banks, ..
            } = fixture_banks(rows, 32, 32, formats);
            let mut reference =
                InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
            let grouped: Vec<_> = graph
                .nodes()
                .iter()
                .filter(|(_, node)| node.op_type == "GroupedMatMul")
                .map(|(id, node)| (id, node.inputs()[1].unwrap()))
                .collect();
            assert_eq!(grouped.len(), 2);
            for (id, bank) in grouped {
                let shape = graph.value(bank).shape().to_vec();
                let view = graph.create_named_value(
                    format!("grouped_bank_view_{}", id.0),
                    D::Float32,
                    vec![shape[0], shape[2], shape[1]],
                );
                let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(bank)], vec![view]);
                transpose
                    .attributes
                    .insert("perm".into(), A::Ints(vec![0, 2, 1]));
                graph.insert_node(transpose);
                graph.replace_input(id, 1, Some(view));
                graph
                    .node_mut(id)
                    .attributes_mut()
                    .insert("transB".into(), A::Int(0));
            }
            let mut session = InferenceSession::from_graph(graph).unwrap();
            assert!(
                session
                    .graph()
                    .nodes()
                    .values()
                    .any(|node| node.op_type == OP),
                "{formats:?}"
            );
            assert!(
                !session
                    .graph()
                    .nodes()
                    .values()
                    .any(|node| node.op_type == "Transpose")
            );
            let tensors = encoded_inputs(rows, 32, 32, formats);
            let args: Vec<_> = tensors
                .iter()
                .map(|(name, tensor)| (name.as_str(), tensor))
                .collect();
            let expected = reference.run(&args).unwrap()[0].to_vec_f32();
            let actual = session.run(&args).unwrap()[0].to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            assert!(
                expected
                    .iter()
                    .any(|value| value.is_finite() && value.abs() > 1e-6)
            );
            for (actual, expected) in actual.iter().zip(expected) {
                assert!(
                    if expected.is_nan() {
                        actual.is_nan()
                    } else if expected.is_infinite() {
                        *actual == expected
                    } else {
                        actual.is_finite()
                            && (*actual - expected).abs() <= 0.0002 * (1. + expected.abs())
                    },
                    "{formats:?}, rows={rows}: {actual} != {expected}"
                );
            }
        }
    }
}
