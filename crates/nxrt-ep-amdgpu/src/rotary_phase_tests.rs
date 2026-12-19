use std::path::Path;

use nxrt_ep_api::{
    DeviceBuffer, DevicePtr, DevicePtrMut, ExecutionProvider, GraphKernelRequest, GraphKernelScope,
};
use nxrt_ir::{NodeId, TensorData, ValueId, WeightRef, compute_contiguous_strides, static_shape};

use super::*;
use crate::AmdGpuExecutionProvider;

struct Fixture {
    graph: Graph,
    positions: ValueId,
    axes: ValueId,
    frequency: ValueId,
    phase: ValueId,
    cosine: ValueId,
    sine: ValueId,
}

fn fixture(axis: i64, reverse_mul: bool) -> Fixture {
    let mut graph = Graph::new();
    graph.set_opset_import("", crate::ONNX_OPSET);
    let b = Dim::Symbolic(graph.intern_symbol("batch"));
    let s = Dim::Symbolic(graph.intern_symbol("sequence"));
    let positions = graph.create_named_value("positions", POSITIONS, vec![b, s]);
    graph.add_input(positions);
    let axes = graph.create_named_value("axes", POSITIONS, static_shape([1]));
    graph.set_initializer(
        axes,
        WeightRef::Inline(
            TensorData::from_raw(POSITIONS, vec![1], axis.to_le_bytes().to_vec()).into(),
        ),
    );
    let frequency = graph.create_named_value("frequency", FLOAT, static_shape([3]));
    graph.set_initializer(
        frequency,
        WeightRef::Inline(
            TensorData::from_raw(
                FLOAT,
                vec![3],
                [1f32, 0.125, -0.5]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    let cast = graph.create_value(FLOAT, vec![b, s]);
    let column = graph.create_value(FLOAT, vec![b, s, 1.into()]);
    let phase = graph.create_value(FLOAT, vec![b, s, 3.into()]);
    let cosine = graph.create_named_value("cosine", FLOAT, vec![b, s, 3.into()]);
    let sine = graph.create_named_value("sine", FLOAT, vec![b, s, 3.into()]);
    let mut cast_node = Node::new(NodeId(0), "Cast", vec![Some(positions)], vec![cast]);
    cast_node
        .attributes
        .insert("to".into(), Attribute::Int(i64::from(FLOAT.to_onnx())));
    graph.insert_node(cast_node);
    graph.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(cast), Some(axes)],
        vec![column],
    ));
    let [lhs, rhs] = if reverse_mul {
        [frequency, column]
    } else {
        [column, frequency]
    };
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(lhs), Some(rhs)],
        vec![phase],
    ));
    graph.insert_node(Node::new(NodeId(0), "Cos", vec![Some(phase)], vec![cosine]));
    graph.insert_node(Node::new(NodeId(0), "Sin", vec![Some(phase)], vec![sine]));
    graph.set_outputs(vec![sine, cosine]);
    Fixture {
        graph,
        positions,
        axes,
        frequency,
        phase,
        cosine,
        sine,
    }
}

fn bind_plugin_replacement(graph: &mut Graph, pass: &dyn OptimizationPass) {
    let [proposal] = pass
        .closed_replacements(graph)
        .unwrap()
        .try_into()
        .ok()
        .unwrap();
    let root = proposal.replacement.id();
    graph.ensure_opset_import(DOMAIN, VERSION);
    graph.replace_node(root, proposal.replacement);
    for node in proposal
        .source_nodes
        .into_iter()
        .rev()
        .filter(|&id| id != root)
    {
        graph.remove_node(node);
    }
}

#[test]
fn rotary_phase_matches_only_closed_regions_with_bound_final_axis() {
    for (axis, reverse_mul) in [(-1, false), (2, true)] {
        let Fixture {
            mut graph,
            positions,
            axes,
            frequency,
            cosine,
            sine,
            ..
        } = fixture(axis, reverse_mul);
        let replacements = Fuse.closed_replacements(&graph).unwrap();
        assert_eq!(replacements.len(), 1);
        let r = &replacements[0];
        assert_eq!(r.source_nodes.len(), 5);
        assert_eq!(r.replacement.inputs(), [Some(positions), Some(frequency)]);
        assert_eq!(r.replacement.outputs(), [Some(cosine), Some(sine)]);
        assert!(!r.replacement.input_values().any(|id| id == axes));
        bind_plugin_replacement(&mut graph, &Fuse);
        graph.validate().unwrap();
        assert_eq!(graph.num_nodes(), 1);
        assert_eq!(graph.outputs(), [sine, cosine]);
        let node = graph.nodes().values().next().unwrap();
        check_node(&graph, node, VERSION).unwrap();
    }

    let Fixture {
        graph: wrong_axis, ..
    } = fixture(1, false);
    assert!(Fuse.closed_replacements(&wrong_axis).unwrap().is_empty());
    let Fixture {
        mut graph, phase, ..
    } = fixture(-1, false);
    graph.add_output(phase);
    assert!(Fuse.closed_replacements(&graph).unwrap().is_empty());
    let Fixture {
        mut graph,
        axes: overridable,
        ..
    } = fixture(-1, false);
    graph.add_input(overridable);
    assert!(Fuse.closed_replacements(&graph).unwrap().is_empty());
    let Fixture {
        mut graph, axes, ..
    } = fixture(-1, false);
    graph.set_initializer(
        axes,
        WeightRef::Unresolved {
            dtype: POSITIONS,
            dims: vec![1],
        },
    );
    assert!(Fuse.closed_replacements(&graph).unwrap().is_empty());
}

#[test]
fn rotary_phase_does_not_rewrite_direct_sessions_or_propose_an_unused_result() {
    let Fixture {
        mut graph,
        cosine,
        sine,
        ..
    } = fixture(-1, false);
    Fuse.run(&mut graph, &PassContext::new()).unwrap();
    assert_eq!(graph.num_nodes(), 5);
    assert_eq!(graph.opset_import(DOMAIN), None);
    assert_eq!(graph.outputs(), [sine, cosine]);
    for output in [sine, cosine] {
        graph.set_outputs(vec![output]);
        assert!(Fuse.closed_replacements(&graph).unwrap().is_empty());
        graph.validate().unwrap();
    }
}

#[test]
fn rotary_phase_rejects_unaddressable_shapes_without_rejecting_empty_sequence() {
    let shape = |p, f| {
        [
            TensorMetadata::new(POSITIONS, p, true),
            TensorMetadata::new(FLOAT, f, true),
        ]
    };
    assert_eq!(geometry(&shape(&[2, 0], &[3])).unwrap(), ([2, 0, 3], 0, 0));
    assert!(geometry(&shape(&[1, usize::MAX], &[3])).is_err());
    let sequence = (u32::MAX / THREADS + 1) as usize * THREADS as usize;
    assert!(geometry(&shape(&[1, sequence], &[1])).is_err());
}

#[test]
fn rotary_phase_requires_graph_owned_proof_for_its_exact_slots() {
    let Fixture { mut graph, .. } = fixture(-1, false);
    bind_plugin_replacement(&mut graph, &Fuse);
    let proven = graph.nodes().values().next().unwrap();
    check_node(&graph, proven, VERSION).unwrap();
    let no_proof = |graph: &Graph, node: &Node| {
        assert!(
            check_node(graph, node, VERSION)
                .unwrap_err()
                .to_string()
                .contains("missing graph-owned proof")
        );
    };
    let mut authored = Node::new(
        proven.id(),
        OP,
        proven.inputs().to_vec(),
        proven.output_values().collect(),
    );
    authored.set_domain(DOMAIN);
    authored.version = Some(VERSION as i64);
    no_proof(&graph, &authored);

    let Fixture {
        graph: mut other, ..
    } = fixture(-1, false);
    bind_plugin_replacement(&mut other, &Fuse);
    let other_id = other.nodes().keys().next().unwrap();
    other.replace_node(other_id, proven.clone());
    no_proof(&other, other.node(other_id));

    let id = proven.id();
    let [Some(a), Some(b)] = proven.outputs() else {
        panic!("rotary phase proof must bind two outputs");
    };
    let [a, b] = [*a, *b];
    graph.set_node_outputs(id, vec![Some(b), Some(a)]);
    no_proof(&graph, graph.node(id));
}

struct Buffer<'a>(&'a AmdGpuExecutionProvider, Option<DeviceBuffer>);

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        self.0.deallocate(self.1.take().unwrap()).unwrap();
    }
}

#[test]
#[ignore = "requires a visible Linux ROCm GPU and HIPRTC under /opt/rocm"]
fn rotary_phase_executes_both_resident_outputs_against_onnx_reference() {
    let provider = AmdGpuExecutionProvider::load(Path::new("/opt/rocm/lib"), 0).unwrap();
    let Fixture { mut graph, .. } = fixture(-1, false);
    assert!(provider.claim_graph(&graph).unwrap().is_empty());
    let pass = provider
        .custom_passes()
        .into_iter()
        .find(|pass| pass.name() == Fuse.name())
        .expect("HIPRTC must supply the strict Device rotary rewrite");
    bind_plugin_replacement(&mut graph, pass.as_ref());
    let [claimed] = provider.claim_graph(&graph).unwrap().try_into().unwrap();
    let node = graph.node(claimed);
    let kernel = provider
        .get_graph_kernel(
            GraphKernelRequest {
                initializer_resolver: None,
                execution_resources: None,
                scope: GraphKernelScope::Unscoped,
                graph: &graph,
                node,
                inputs: node.inputs(),
            },
            &[],
            VERSION,
        )
        .unwrap();
    assert!(crate::is_stateless_kernel(kernel.as_ref()));
    let device = provider.device_id();
    let upload = |src: &[u8]| {
        let mut allocation = provider.allocate(src.len(), 64).unwrap();
        provider.copy_from_host(src, &mut allocation).unwrap();
        Buffer(&provider, Some(allocation))
    };
    let frequency = [1f32, 0.125, -0.5];
    let freq_bytes: Vec<_> = frequency.into_iter().flat_map(f32::to_le_bytes).collect();
    let freq = upload(&freq_bytes);
    let freq = TensorView::new(
        DevicePtr(freq.1.as_ref().unwrap().as_ptr()),
        FLOAT,
        &[3],
        &[1],
        device,
    );
    for [b, s] in [[1, 1], [2, 43], [2, 0]] {
        let pos_shape = [b, s];
        let pos_stride = compute_contiguous_strides(&pos_shape).unwrap();
        let pos_values: Vec<_> = (0..b * s)
            .map(|i| match i % 9 {
                0 => 0,
                1 => i64::MAX,
                2 => i64::MIN,
                3 => (1 << 24) + 1,
                _ => i as i64 - 17,
            })
            .collect();
        let pos_bytes: Vec<_> = pos_values
            .iter()
            .copied()
            .flat_map(i64::to_le_bytes)
            .collect();
        let pos = upload(&pos_bytes);
        let pos = TensorView::new(
            DevicePtr(pos.1.as_ref().unwrap().as_ptr()),
            POSITIONS,
            &pos_shape,
            &pos_stride,
            device,
        );
        let shape = [b, s, 3];
        let strides = compute_contiguous_strides(&shape).unwrap();
        let count = b * s * 3;
        let dirty = f32::NAN.to_le_bytes().repeat(count + 3);
        let mut cos = upload(&dirty);
        let mut sin = upload(&dirty);
        let output = |v: &mut DeviceBuffer| {
            TensorMut::new(
                DevicePtrMut(v.as_mut_ptr()),
                FLOAT,
                &shape,
                &strides,
                device,
            )
        };
        assert_eq!(
            kernel
                .resolve_output_shapes(&[
                    TensorMetadata::new(POSITIONS, &pos_shape, true),
                    TensorMetadata::new(FLOAT, &[3], true),
                ])
                .unwrap()
                .unwrap(),
            vec![shape.to_vec(), shape.to_vec()]
        );
        kernel
            .execute(
                &[pos, freq],
                &mut [
                    output(cos.1.as_mut().unwrap()),
                    output(sin.1.as_mut().unwrap()),
                ],
            )
            .unwrap();
        for (buffer, reference) in [(&cos, f32::cos as fn(f32) -> f32), (&sin, f32::sin)] {
            let mut observed = vec![0u8; dirty.len()];
            provider
                .copy_to_host(buffer.1.as_ref().unwrap(), &mut observed)
                .unwrap();
            assert_eq!(
                observed[count * 4..],
                dirty[count * 4..],
                "write crossed output extent"
            );
            let expected = pos_values
                .iter()
                .flat_map(|&pos| frequency.map(|f| reference((pos as f32) * f)));
            for (lane, (actual, expected)) in observed[..count * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .zip(expected)
                .enumerate()
            {
                assert!(
                    (actual - expected).abs() <= 2e-6,
                    "{shape:?} lane {lane}: GPU {actual} vs ONNX reference {expected}"
                );
            }
        }
    }
}
