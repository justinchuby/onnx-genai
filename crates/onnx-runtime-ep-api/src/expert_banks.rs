//! Cold physical expert-bank geometry from a selected operator factory.
//!
//! These declarations prove neither ownership nor residency. The caller must
//! separately establish immutable initializer provenance and backing extent.
use onnx_runtime_ir::weight_layout::ExpertTensorLayout;
use onnx_runtime_ir::{Graph, Node, ValueId};

/// A contiguous expert partition of one source operand. This is metadata, not
/// an admission, an allocation, or permission to page a bank independently.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertBankMetadata {
    pub value: ValueId,
    pub layout: ExpertTensorLayout,
}

/// QMoE's positional bank contract, shared by selected CPU/CUDA factories.
/// No payloads or rewritten Cast producers are inspected. Invalid/unresolved
/// declarations with unknown geometry produce no facts instead of guessed ranges.
pub fn qmoe_metadata(graph: &Graph, node: &Node) -> Vec<ExpertBankMetadata> {
    let attr = |key, default| match node.attr(key) {
        Some(a) => a.as_int().and_then(|n| usize::try_from(n).ok()),
        None => Some(default),
    };
    let Some(bits) = attr("expert_weight_bits", 4).filter(|n| matches!(n, 1 | 2 | 4 | 8)) else {
        return Vec::new();
    };
    let Some(block) = attr("block_size", 0).filter(|n| *n > 0) else {
        return Vec::new();
    };
    let mut result = Vec::new();
    for (packed, scales, zero) in [(2, 3, 11), (5, 6, 12), (8, 9, 13)] {
        if node.inputs().get(packed).copied().flatten().is_none() {
            continue;
        }
        let blocks = node.inputs().get(scales).copied().flatten().and_then(|v| {
            if let Some(weight) = graph.initializers().get(&v) {
                (weight.dims().len() == 3).then(|| weight.dims()[2])
            } else {
                let shape = &graph.values().get(v)?.shape();
                (shape.len() == 3).then(|| shape[2].as_static()).flatten()
            }
        });
        for slot in [packed, scales, zero] {
            let Some(value) = node.inputs().get(slot).copied().flatten() else {
                continue;
            };
            let Some(weight) = graph.initializers().get(&value) else {
                continue;
            };
            let Some(layout) = blocks.and_then(|blocks| {
                onnx_runtime_ir::weight_layout::qmoe_expert_tensor_layout(
                    bits,
                    block,
                    blocks,
                    weight.dims(),
                )
            }) else {
                continue;
            };
            result.push(ExpertBankMetadata { value, layout });
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::weight_layout::ExpertStorageOrder;
    use onnx_runtime_ir::{Attribute, DataType, NodeId, WeightRef, static_shape};

    #[test]
    fn qmoe_factories_share_slots_but_never_follow_cast_payload_origins() {
        let mut graph = Graph::new();
        let mut inputs = vec![None; 14];
        for slot in [2, 3, 5, 6] {
            let dims = vec![3, 8, if slot == 2 || slot == 5 { 16 } else { 1 }];
            let value = graph.create_value(DataType::Uint8, static_shape(dims.iter().copied()));
            graph.set_initializer(
                value,
                WeightRef::External {
                    path: "declaration.bin".into(),
                    offset: 0,
                    length: dims.iter().product(),
                    dtype: DataType::Uint8,
                    dims,
                },
            );
            inputs[slot] = Some(value);
        }
        let mut node = Node::new(NodeId(0), "QMoE", inputs, vec![]);
        node.attributes
            .insert("block_size".into(), Attribute::Int(32));
        let facts = qmoe_metadata(&graph, &node);
        assert_eq!(facts.len(), 4);
        assert!(facts.iter().all(|fact| fact.layout.experts == 3));
        let source = node.inputs()[3].unwrap();
        let cast = graph.create_value(DataType::Float32, static_shape([3, 8, 1]));
        graph.insert_node(Node::new(NodeId(0), "Cast", vec![Some(source)], vec![cast]));
        node.set_input(3, Some(cast));
        let facts = qmoe_metadata(&graph, &node);
        assert_eq!(facts.len(), 3);
        assert!(
            facts
                .iter()
                .all(|fact| fact.value != source && fact.value != cast)
        );
        assert!(
            facts
                .iter()
                .all(|fact| fact.layout.order == ExpertStorageOrder::ExpertMajor)
        );
        // A dynamic scale block axis cannot establish FC1 geometry. Keep the
        // independent concrete FC2 facts; never fabricate an interleaved bank.
        graph.value_mut(cast).set_dim(
            2,
            onnx_runtime_ir::Dim::Symbolic(onnx_runtime_ir::SymbolId(0)),
        );
        let facts = qmoe_metadata(&graph, &node);
        assert_eq!(facts.len(), 2);
        assert!(
            facts.iter().all(
                |fact| Some(fact.value) == node.inputs()[5] || Some(fact.value) == node.inputs()[6]
            )
        );
    }
}
