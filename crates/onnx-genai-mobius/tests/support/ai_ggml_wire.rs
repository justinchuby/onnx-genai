// Exercise the wire boundary on the original packed GGUF bindings. This
// fixture changes only equivalent packed operators in the generated graph.
pub fn encode_packed_ops(graph: &mut onnx_runtime_ir::Graph) -> (usize, usize, usize) {
    use onnx_runtime_ir::{
        Attribute, Node, ai_ggml, dequantize_packed::Format, packed_matmul::PackedMatMul,
        quantized_grouped,
    };
    use std::collections::BTreeSet;

    let captured: std::collections::HashSet<_> = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();
    let mut grouped = 0;
    let mut candidates = BTreeSet::new();
    for id in graph.nodes.keys().collect::<Vec<_>>() {
        let root = graph.node(id);
        if let Ok((decoded, mut wire)) = quantized_grouped::recognize_packed(graph, root) {
            wire.op_type = ai_ggml::MUL_MAT_ID.into();
            wire.version = None;
            wire.domain = ai_ggml::DOMAIN.into();
            wire.attributes.remove("output_dtype");
            graph.replace_node(id, wire);
            candidates.extend(decoded);
            grouped += 1;
        }
    }
    for id in candidates {
        if graph.node(id).output_values().all(|output| {
            graph.uses(output).is_empty()
                && !graph.outputs().contains(&output)
                && !captured.contains(&output)
        }) {
            graph.remove_node(id);
        }
    }
    let mut dense = 0;
    for id in graph.nodes.keys().collect::<Vec<_>>() {
        if !graph.nodes.contains(id) {
            continue;
        }
        let root = graph.node(id);
        let Ok(spec) = PackedMatMul::recognize_dynamic(graph, root, &captured, |name| {
            Format::parse(name).map(Format::block)
        }) else {
            continue;
        };
        let mut wire = Node::new(
            id,
            ai_ggml::MUL_MAT,
            vec![Some(spec.activation), Some(spec.weight)],
            vec![spec.output],
        );
        wire.domain = ai_ggml::DOMAIN.into();
        wire.name.clone_from(&root.name);
        wire.attributes.extend([
            ("format".into(), Attribute::String(spec.format.into_bytes())),
            (
                "shape".into(),
                Attribute::Ints(vec![spec.n as i64, spec.k as i64]),
            ),
        ]);
        graph.replace_node(id, wire);
        for removed in spec.removed {
            graph.remove_node(removed);
        }
        dense += 1;
    }
    let mut decoded = 0;
    for id in graph.nodes.keys().collect::<Vec<_>>() {
        let node = graph.node(id);
        if node.op_type == "DequantizePacked" && node.is_default_domain() {
            let mut wire = node.clone();
            wire.op_type = ai_ggml::DEQUANTIZE.into();
            wire.domain = ai_ggml::DOMAIN.into();
            wire.version = None;
            graph.replace_node(id, wire);
            decoded += 1;
        }
    }
    graph
        .opset_imports
        .insert(ai_ggml::DOMAIN.into(), ai_ggml::VERSION);
    (dense, grouped, decoded)
}
