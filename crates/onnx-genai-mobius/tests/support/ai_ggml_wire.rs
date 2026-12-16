// Exercise the wire boundary on the original packed GGUF bindings. This
// fixture changes only equivalent packed operators in the generated graph.
pub fn encode_packed_ops(graph: &mut onnx_runtime_ir::Graph) -> (usize, usize, usize) {
    use onnx_runtime_ir::{
        Attribute, Dim, Node, ai_ggml,
        dequantize_packed::Format,
        gguf_functions::{VerifiedGgufOp, parse_verified},
        packed_matmul::PackedMatMul,
        quantized_grouped,
    };
    use std::collections::BTreeSet;

    let mut dense = 0;
    let mut grouped = 0;
    let mut decoded = 0;

    // Rewrite already-packaged `pkg.gguf` packed calls to `ai.ggml` wire ops.
    for id in graph.nodes().keys().collect::<Vec<_>>() {
        if !graph.nodes().contains(id) {
            continue;
        }
        let node = graph.node(id).clone();
        let Some(op) = parse_verified(&node) else {
            continue;
        };
        match op {
            VerifiedGgufOp::PackedMulMat(spec) => {
                let mut wire = Node::new(
                    id,
                    ai_ggml::MUL_MAT,
                    node.inputs().to_vec(),
                    node.output_values().collect(),
                );
                wire.set_domain(ai_ggml::DOMAIN);
                wire.name = node.name.clone();
                wire.attributes.extend([
                    (
                        "format".into(),
                        Attribute::String(spec.format.name().as_bytes().to_vec()),
                    ),
                    (
                        "shape".into(),
                        Attribute::Ints(vec![spec.width, spec.depth]),
                    ),
                ]);
                graph.replace_node(id, wire);
                dense += 1;
            }
            VerifiedGgufOp::PackedRouted { config, .. } if config.up.is_none() => {
                let mut wire = Node::new(
                    id,
                    ai_ggml::MUL_MAT_ID,
                    node.inputs().to_vec(),
                    node.output_values().collect(),
                );
                wire.set_domain(ai_ggml::DOMAIN);
                wire.name = node.name.clone();
                wire.attributes.extend([
                    (
                        "format".into(),
                        Attribute::String(config.gate.name().as_bytes().to_vec()),
                    ),
                    ("shape".into(), Attribute::Ints(config.shape.to_vec())),
                ]);
                graph.replace_node(id, wire);
                grouped += 1;
            }
            VerifiedGgufOp::PackedDequantize(spec) => {
                let mut wire = Node::new(
                    id,
                    ai_ggml::DEQUANTIZE,
                    node.inputs().to_vec(),
                    node.output_values().collect(),
                );
                wire.set_domain(ai_ggml::DOMAIN);
                wire.name = node.name.clone();
                wire.attributes.extend([
                    (
                        "format".into(),
                        Attribute::String(spec.format.name().as_bytes().to_vec()),
                    ),
                    ("shape".into(), Attribute::Ints(spec.shape)),
                ]);
                graph.replace_node(id, wire);
                decoded += 1;
            }
            VerifiedGgufOp::PackedGetRows(spec) => {
                if let ([Some(w), Some(ids)], [Some(out)]) = (node.inputs(), node.outputs()) {
                    let deq_val = graph.create_value(
                        spec.output_dtype,
                        spec.shape
                            .iter()
                            .map(|&d| Dim::Static(d as usize))
                            .collect(),
                    );
                    let mut deq = Node::new(id, ai_ggml::DEQUANTIZE, vec![Some(*w)], vec![deq_val]);
                    deq.set_domain(ai_ggml::DOMAIN);
                    deq.attributes.extend([
                        (
                            "format".into(),
                            Attribute::String(spec.format.name().as_bytes().to_vec()),
                        ),
                        ("shape".into(), Attribute::Ints(spec.shape)),
                    ]);
                    let mut gather = Node::new(
                        onnx_runtime_ir::NodeId(0),
                        "Gather",
                        vec![Some(deq_val), Some(*ids)],
                        vec![*out],
                    );
                    gather.attributes.insert("axis".into(), Attribute::Int(0));
                    gather.name = node.name.clone();
                    graph.replace_node(id, deq);
                    graph.insert_node(gather);
                    decoded += 1;
                }
            }
            VerifiedGgufOp::HalfMulMat(_)
            | VerifiedGgufOp::PackedRouted { .. }
            | VerifiedGgufOp::PackedExpertMlp { .. } => {}
        }
    }

    let captured: std::collections::HashSet<_> = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();
    let mut candidates = BTreeSet::new();
    for id in graph.nodes().keys().collect::<Vec<_>>() {
        let root = graph.node(id);
        if let Ok((decoded, mut wire)) = quantized_grouped::recognize_packed(graph, root) {
            wire.op_type = ai_ggml::MUL_MAT_ID.into();
            wire.version = None;
            wire.set_domain(ai_ggml::DOMAIN);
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
    for id in graph.nodes().keys().collect::<Vec<_>>() {
        if !graph.nodes().contains(id) {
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
        wire.set_domain(ai_ggml::DOMAIN);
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
    for id in graph.nodes().keys().collect::<Vec<_>>() {
        let node = graph.node(id);
        if node.op_type == "DequantizePacked" && node.is_default_domain() {
            let mut wire = node.clone();
            wire.op_type = ai_ggml::DEQUANTIZE.into();
            wire.set_domain(ai_ggml::DOMAIN);
            wire.version = None;
            graph.replace_node(id, wire);
            decoded += 1;
        }
    }
    graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
    (dense, grouped, decoded)
}
