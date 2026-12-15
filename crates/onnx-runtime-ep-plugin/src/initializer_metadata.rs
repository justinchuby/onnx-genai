//! Immutable callback metadata promoted into owned IR facts. No ORT pointer
//! escapes the reader, and original boundaries and lexical identities survive.
use onnx_runtime_ir::Graph;
use std::{borrow::Cow, collections::HashMap, sync::Arc};

/// Give copied immutable metadata an internal initializer identity. Keep ORT's
/// original boundary IDs/order and lexical names, including unused inputs.
pub(crate) fn seed_metadata<'a>(
    original: &'a Graph,
    metadata: &HashMap<String, Arc<onnx_runtime_ir::TensorData>>,
) -> Cow<'a, Graph> {
    let mut graph = Cow::Borrowed(original);
    for (value, info) in original.values().iter() {
        if info.producer().is_some() {
            continue;
        }
        let Some(tensor) = info.name.as_ref().and_then(|name| metadata.get(name)) else {
            continue;
        };
        if info.dtype() != tensor.dtype
            || onnx_runtime_ir::as_static_shape(info.shape()).as_deref()
                != Some(tensor.dims.as_slice())
        {
            continue;
        }
        if original.is_constant_initializer(value) {
            if matches!(original.initializers().get(&value), Some(onnx_runtime_ir::WeightRef::Inline(owner)) if Arc::ptr_eq(owner, tensor))
            {
                continue;
            }
            graph
                .to_mut()
                .set_initializer(value, onnx_runtime_ir::WeightRef::Inline(tensor.clone()));
            continue;
        }
        let uses = original.uses(value);
        if uses.is_empty() {
            continue;
        }
        let graph = graph.to_mut();
        let initializer = graph.create_value(
            tensor.dtype,
            onnx_runtime_ir::static_shape(tensor.dims.iter().copied()),
        );
        graph.set_initializer(
            initializer,
            onnx_runtime_ir::WeightRef::Inline(Arc::clone(tensor)),
        );
        for (node, slot) in uses {
            graph.replace_input(node, slot as usize, Some(initializer));
        }
    }
    graph
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    #[test]
    fn local_initializer_facts_bind_existing_identity_without_boundary_aliases() {
        let mut graph = Graph::new();
        let local = graph.create_named_value("scale", DataType::Float32, static_shape([]));
        graph.set_initializer(
            local,
            WeightRef::Unresolved {
                dtype: DataType::Float32,
                dims: vec![],
            },
        );
        let out = graph.create_value(DataType::Float32, static_shape([]));
        let node = graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(local)],
            vec![out],
        ));
        graph.add_output(out);
        let tensor = Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            2f32.to_le_bytes().to_vec(),
        ));
        let metadata = HashMap::from([("scale".into(), tensor.clone())]);
        let bound = seed_metadata(&graph, &metadata);
        assert_eq!(bound.node(node).inputs(), [Some(local)]);
        assert_eq!(bound.initializers().len(), 1);
        assert!(bound.required_outer_names().is_empty());
        let WeightRef::Inline(payload) = &bound.initializers()[&local] else {
            panic!("bound inline metadata");
        };
        assert!(Arc::ptr_eq(payload, &tensor));
        assert!(
            matches!(seed_metadata(&bound, &metadata), Cow::Borrowed(_)),
            "rebinding the same owned facts must not clone or mutate the graph"
        );
        assert!(
            matches!(graph.initializers()[&local], WeightRef::Unresolved { .. }),
            "source snapshot stays independent"
        );
    }
}
