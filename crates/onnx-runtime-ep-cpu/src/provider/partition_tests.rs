use super::*;
use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
use onnx_runtime_ir::{Attribute, Graph, NodeId, ValueId, static_shape};

struct Fixture {
    graph: Graph,
    sparse_decode: NodeId,
    expert_decode: NodeId,
    grouped: NodeId,
}
fn decoded(graph: &mut Graph, name: &str, shape: &[usize]) -> (ValueId, NodeId) {
    let count: usize = shape.iter().product();
    let packed = graph.create_named_value(
        format!("{name}_packed"),
        DataType::Uint8,
        static_shape([count / 32 * 18]),
    );
    graph.add_input(packed);
    let values =
        graph.create_named_value(name, DataType::Float32, static_shape(shape.iter().copied()));
    let mut node = Node::new(
        NodeId(0),
        "DequantizePacked",
        vec![Some(packed)],
        vec![values],
    );
    node.attributes
        .insert("format".into(), Attribute::String("gguf:q4_0".into()));
    node.attributes.insert(
        "shape".into(),
        Attribute::Ints(shape.iter().map(|&n| n as i64).collect()),
    );
    let id = graph.insert_node(node);
    (values, id)
}
fn fixture(table_shape: &[usize], shared_expert_decode: bool) -> Fixture {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let indices = graph.create_named_value("indices", DataType::Int64, static_shape([1]));
    graph.add_input(indices);
    let (table, sparse_decode) = decoded(&mut graph, "table", table_shape);
    let mut gathered_shape = vec![1];
    gathered_shape.extend_from_slice(&table_shape[1..]);
    let gathered =
        graph.create_named_value("gathered", DataType::Float32, static_shape(gathered_shape));
    graph.insert_node(Node::new(
        NodeId(0),
        "Gather",
        vec![Some(table), Some(indices)],
        vec![gathered],
    ));
    graph.add_output(gathered);
    let (experts, expert_decode) = decoded(&mut graph, "experts", &[2, 32, 32]);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 32]));
    let routes = graph.create_named_value("routes", DataType::Int64, static_shape([1, 1]));
    graph.add_input(x);
    graph.add_input(routes);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 1, 32]));
    let mut node = Node::new(
        NodeId(0),
        "GroupedMatMul",
        vec![Some(x), Some(experts), Some(routes)],
        vec![y],
    );
    node.attributes.insert("transB".into(), Attribute::Int(1));
    let grouped = graph.insert_node(node);
    graph.add_output(y);
    if shared_expert_decode {
        let selected = graph.create_named_value(
            "shared_selected",
            DataType::Float32,
            static_shape([1, 32, 32]),
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Gather",
            vec![Some(experts), Some(indices)],
            vec![selected],
        ));
        graph.add_output(selected);
    }
    Fixture {
        graph,
        sparse_decode,
        expert_decode,
        grouped,
    }
}
fn cpu() -> CpuExecutionProvider {
    let mut cpu = CpuExecutionProvider::with_resources_and_backend(
        CpuMemoryResources::default(),
        crate::CpuBackend::Generic,
    );
    cpu.initialize(&EpConfig::default()).unwrap();
    cpu
}
fn run(graph: &mut Graph, passes: Vec<Box<dyn OptimizationPass>>) {
    for pass in passes {
        pass.run(graph, &PassContext::new()).unwrap();
    }
    graph.validate().unwrap();
}
fn signature(graph: &Graph) -> Vec<String> {
    graph
        .nodes()
        .iter()
        .map(|(id, n)| {
            format!(
                "{id:?} {}::{} {:?} {:?}",
                n.domain(),
                n.op_type,
                n.inputs(),
                n.outputs()
            )
        })
        .collect()
}

#[test]
fn sparse_partition_preparation_keeps_whole_bank_grouped_matmul_for_device_claim() {
    let cpu = cpu();
    // Rank-3 sparse tables are legal too: correctness follows whole-row block
    // geometry and exclusive decoded use, not a model-specific table rank.
    for shape in [&[4, 32][..], &[4, 2, 32][..]] {
        let mut f = fixture(shape, false);
        let mut reference = f.graph.clone();
        run(&mut reference, crate::optimizer::cpu_optimization_passes());
        run(&mut f.graph, cpu.partition_preparation_passes());
        assert!(f.graph.try_node(f.sparse_decode).is_none());
        assert!(f.graph.try_node(f.expert_decode).is_some());
        assert_eq!(f.graph.node(f.grouped).op_type, "GroupedMatMul");
        run(&mut f.graph, cpu.custom_passes());
        assert_eq!(signature(&f.graph), signature(&reference));
    }
}

#[test]
fn shared_decoded_expert_bank_cannot_be_erased_by_sparse_preparation() {
    let cpu = cpu();
    let mut f = fixture(&[4, 32], true);
    let mut reference = f.graph.clone();
    run(&mut reference, crate::optimizer::cpu_optimization_passes());
    run(&mut f.graph, cpu.partition_preparation_passes());
    assert!(f.graph.try_node(f.sparse_decode).is_none());
    assert!(
        f.graph.try_node(f.expert_decode).is_some(),
        "shared decoded value must remain live"
    );
    assert_eq!(f.graph.node(f.grouped).op_type, "GroupedMatMul");
    run(&mut f.graph, cpu.custom_passes());
    assert_eq!(signature(&f.graph), signature(&reference));
}

#[test]
fn explicit_expert_partition_preparation_canonicalizes_both_disjoint_boundaries() {
    let target = std::sync::Arc::new(cpu());
    let cpu = cpu();
    let hybrid = cpu
        .fork_with_all_expert_body_provider(
            target,
            onnx_runtime_ep_api::ExpertPlacementPolicy::Cached(
                onnx_runtime_ep_api::ExpertCachePolicy::new(2 << 20, 0.5, 8).unwrap(),
            ),
        )
        .unwrap();
    let mut f = fixture(&[4, 32], false);
    run(&mut f.graph, hybrid.partition_preparation_passes());
    assert!(f.graph.try_node(f.sparse_decode).is_none());
    assert!(f.graph.try_node(f.expert_decode).is_none());
    assert_eq!(f.graph.node(f.grouped).op_type, "PackedGroupedMatMul");
}

fn transpose_expert_bank(f: &mut Fixture) -> NodeId {
    let bank = f.graph.node(f.grouped).inputs()[1].unwrap();
    let shape = f.graph.value(bank).shape().to_vec();
    let view = f.graph.create_named_value(
        "transposed_expert_bank",
        DataType::Float32,
        vec![shape[0], shape[2], shape[1]],
    );
    let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(bank)], vec![view]);
    transpose
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    let id = f.graph.insert_node(transpose);
    f.graph.replace_input(f.grouped, 1, Some(view));
    f.graph
        .node_mut(f.grouped)
        .attributes_mut()
        .insert("transB".into(), Attribute::Int(0));
    id
}
#[test]
fn transposed_grouped_bank_is_canonical_before_quantized_partition_preparation() {
    let host = cpu();
    let hybrid = host
        .fork_with_all_expert_body_provider(
            std::sync::Arc::new(cpu()),
            onnx_runtime_ep_api::ExpertPlacementPolicy::Cached(
                onnx_runtime_ep_api::ExpertCachePolicy::new(2 << 20, 0.5, 8).unwrap(),
            ),
        )
        .unwrap();
    for shared in [false, true] {
        let mut f = fixture(&[4, 32], shared);
        let transpose = transpose_expert_bank(&mut f);
        run(&mut f.graph, hybrid.partition_preparation_passes());
        assert!(f.graph.try_node(transpose).is_none());
        if shared {
            assert!(f.graph.try_node(f.expert_decode).is_some());
            let grouped = f.graph.node(f.grouped);
            assert_eq!(grouped.op_type, "GroupedMatMul");
            assert_eq!(grouped.attr("transB").and_then(Attribute::as_int), Some(1));
        } else {
            assert!(f.graph.try_node(f.expert_decode).is_none());
            assert_eq!(
                f.graph.node(f.grouped).op_type,
                onnx_runtime_ir::quantized_grouped::PACKED_OP
            );
        }
    }
}
#[test]
fn observed_transposed_bank_keeps_decode_and_its_original_output() {
    let host = cpu();
    let hybrid = host
        .fork_with_all_expert_body_provider(
            std::sync::Arc::new(cpu()),
            onnx_runtime_ep_api::ExpertPlacementPolicy::Cached(
                onnx_runtime_ep_api::ExpertCachePolicy::new(2 << 20, 0.5, 8).unwrap(),
            ),
        )
        .unwrap();
    let mut f = fixture(&[4, 32], false);
    let transpose = transpose_expert_bank(&mut f);
    let view = f.graph.node(transpose).outputs()[0].unwrap();
    f.graph.add_output(view);
    run(&mut f.graph, hybrid.partition_preparation_passes());
    assert!(f.graph.try_node(transpose).is_some());
    assert!(f.graph.try_node(f.expert_decode).is_some());
    assert_eq!(f.graph.node(f.grouped).op_type, "GroupedMatMul");
    assert!(f.graph.outputs().contains(&view));
}
