//! Shared ONNX IR pattern-matching and `pkg.nxrt._private.drift` rewrite helpers.

use onnx_runtime_ir::graph_rewrite::ClosedReplacement;
use onnx_runtime_ir::pattern::{BoundaryPolicy, Match, MatchBudgetScope, MatchOptions, Pattern};
use onnx_runtime_ir::{Graph, Node, NodeId, ValueId};
use onnx_runtime_optimizer::RecognitionRule;

use super::DRIFT_DOMAIN;

/// Compile a fixed declarative native IR pattern once (typically inside `LazyLock`).
pub(super) fn compile_pattern(text: &str) -> Pattern {
    Pattern::parse_native(text)
        .expect("built-in Drift IR pattern must compile; fix its textual definition")
}

/// Compile a fixed declarative `RecognitionRule` with an explicit traversal anchor.
pub(super) fn compile_rule(name: &str, text: &str, anchor: &str) -> RecognitionRule {
    RecognitionRule::parse(name, text, anchor)
        .expect("built-in Drift recognition rule must compile; fix its textual definition")
}

/// Match options for closed regions whose non-returned intermediates cannot escape.
pub(super) fn closed_options() -> MatchOptions {
    MatchOptions {
        boundary: BoundaryPolicy::OrtBoundary,
        budget_scope: MatchBudgetScope::Root,
        ..Default::default()
    }
}

/// Match options for structural-only recognition (caller checks any partial privacy).
pub(super) fn structural_options() -> MatchOptions {
    MatchOptions {
        boundary: BoundaryPolicy::Structural,
        budget_scope: MatchBudgetScope::Root,
        ..Default::default()
    }
}

/// Every node matched by a pattern must be a plain IR node without overload or
/// pre-bound runtime artifacts.
pub(super) fn no_artifacts_or_overload(graph: &Graph, matched: &Match<'_>) -> bool {
    matched.nodes().iter().all(|&id| {
        let node = graph.node(id);
        node.overload.is_empty() && !node.has_runtime_artifact()
    })
}

/// Check whether `node` is a version-1 operator in `pkg.nxrt._private.drift`.
pub(crate) fn is_drift_op(node: &Node, op: &str) -> bool {
    node.domain == DRIFT_DOMAIN
        && node.op_type == op
        && node.version == Some(1)
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
}

/// Build a version-1 replacement node in `pkg.nxrt._private.drift`.
pub(super) fn drift_node(
    id: NodeId,
    op: &str,
    inputs: Vec<Option<ValueId>>,
    outputs: Vec<ValueId>,
) -> Node {
    let mut node = Node::new(id, op, inputs, outputs);
    node.domain = DRIFT_DOMAIN.into();
    node.version = Some(1);
    node
}

/// Apply closed replacements in one batch and ensure `pkg.nxrt._private.drift`
/// is imported at opset 1 whenever at least one replacement is emitted.
pub(super) fn apply_closed_replacements(graph: &mut Graph, replacements: Vec<ClosedReplacement>) {
    if replacements.is_empty() {
        return;
    }
    graph.opset_imports.entry(DRIFT_DOMAIN.into()).or_insert(1);
    let groups = replacements
        .into_iter()
        .map(|replacement| (replacement.source_nodes, replacement.replacement))
        .collect();
    let outputs = graph.outputs().iter().copied().collect();
    graph.replace_node_groups(groups, &outputs);
}

#[cfg(test)]
mod tests {
    use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
    use onnx_runtime_ir::{
        Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape,
    };

    use super::DRIFT_DOMAIN;

    fn i64_const(graph: &mut Graph, values: &[i64], dims: Vec<usize>) -> onnx_runtime_ir::ValueId {
        let id = graph.create_value(
            DataType::Int64,
            dims.iter()
                .copied()
                .map(onnx_runtime_ir::Dim::Static)
                .collect(),
        );
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        graph.set_initializer(
            id,
            WeightRef::Inline(TensorData::from_raw(DataType::Int64, dims, bytes).into()),
        );
        id
    }

    #[test]
    fn drift_private_passes_rewrite_into_pkg_nxrt_private_drift_domain() {
        // 1) IndexVisibility pass emits pkg.nxrt._private.drift::IndexVisibility (opset 1).
        let mut g = Graph::default();
        g.opset_imports.insert(String::new(), 29);
        let indices = g.create_value(DataType::Int64, static_shape([1, 2, 4]));
        g.add_input(indices);
        let empty = i64_const(&mut g, &[0; 16], vec![1, 2, 8]);
        let zero = i64_const(&mut g, &[0], vec![]);
        let upper = i64_const(&mut g, &[7], vec![]);
        let width = i64_const(&mut g, &[8], vec![]);
        let lo = g.create_value(DataType::Int64, static_shape([1, 2, 4]));
        let safe = g.create_value(DataType::Int64, static_shape([1, 2, 4]));
        let ge = g.create_value(DataType::Bool, static_shape([1, 2, 4]));
        let lt = g.create_value(DataType::Bool, static_shape([1, 2, 4]));
        let valid = g.create_value(DataType::Bool, static_shape([1, 2, 4]));
        let updates = g.create_value(DataType::Int64, static_shape([1, 2, 4]));
        let counts = g.create_value(DataType::Int64, static_shape([1, 2, 8]));
        let out = g.create_value(DataType::Bool, static_shape([1, 2, 8]));
        g.insert_node(Node::new(
            NodeId(0),
            "Max",
            vec![Some(indices), Some(zero)],
            vec![lo],
        ));
        g.insert_node(Node::new(
            NodeId(1),
            "Min",
            vec![Some(lo), Some(upper)],
            vec![safe],
        ));
        g.insert_node(Node::new(
            NodeId(2),
            "GreaterOrEqual",
            vec![Some(indices), Some(zero)],
            vec![ge],
        ));
        g.insert_node(Node::new(
            NodeId(3),
            "Less",
            vec![Some(indices), Some(width)],
            vec![lt],
        ));
        g.insert_node(Node::new(
            NodeId(4),
            "And",
            vec![Some(ge), Some(lt)],
            vec![valid],
        ));
        let mut cast = Node::new(NodeId(5), "Cast", vec![Some(valid)], vec![updates]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Int64 as i64));
        g.insert_node(cast);
        let mut scatter = Node::new(
            NodeId(6),
            "ScatterElements",
            vec![Some(empty), Some(safe), Some(updates)],
            vec![counts],
        );
        scatter.attributes.insert("axis".into(), Attribute::Int(-1));
        scatter
            .attributes
            .insert("reduction".into(), Attribute::String(b"add".to_vec()));
        g.insert_node(scatter);
        g.insert_node(Node::new(
            NodeId(7),
            "Greater",
            vec![Some(counts), Some(zero)],
            vec![out],
        ));
        g.add_output(out);

        crate::drift::visibility::Fuse
            .run(&mut g, &PassContext::new())
            .unwrap();
        g.validate().unwrap();
        assert_eq!(g.opset_imports.get(DRIFT_DOMAIN), Some(&1));
        let vis = g.node(g.value(out).producer().unwrap());
        assert_eq!(vis.domain, DRIFT_DOMAIN);
        assert_eq!(vis.op_type, crate::drift::visibility::OP);
        assert_eq!(vis.version, Some(1));
        assert_eq!(vis.inputs, vec![Some(indices)]);

        // 2) StreamWriteback matches commutative Add/Mul and rejects escaping intermediates.
        let mut sw = Graph::default();
        sw.opset_imports.insert(String::new(), 29);
        let orig = sw.create_value(DataType::Float32, static_shape([1, 1, 16]));
        let blk = sw.create_value(DataType::Float32, static_shape([1, 1, 4]));
        let gates = sw.create_value(DataType::Float32, static_shape([1, 1, 4]));
        for id in [orig, blk, gates] {
            sw.add_input(id);
        }
        let ax_b = i64_const(&mut sw, &[-2], vec![1]);
        let ax_g = i64_const(&mut sw, &[-1], vec![1]);
        let target = i64_const(&mut sw, &[0, 0, 16], vec![3]);
        let blk_u = sw.create_value(DataType::Float32, static_shape([1, 1, 1, 4]));
        let gates_u = sw.create_value(DataType::Float32, static_shape([1, 1, 4, 1]));
        let prod = sw.create_value(DataType::Float32, static_shape([1, 1, 4, 4]));
        let resh = sw.create_value(DataType::Float32, static_shape([1, 1, 16]));
        let sw_out = sw.create_value(DataType::Float32, static_shape([1, 1, 16]));
        sw.insert_node(Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(blk), Some(ax_b)],
            vec![blk_u],
        ));
        sw.insert_node(Node::new(
            NodeId(1),
            "Unsqueeze",
            vec![Some(gates), Some(ax_g)],
            vec![gates_u],
        ));
        // Reversed Mul(gates_u, blk_u) and reversed Add(resh, orig).
        sw.insert_node(Node::new(
            NodeId(2),
            "Mul",
            vec![Some(gates_u), Some(blk_u)],
            vec![prod],
        ));
        sw.insert_node(Node::new(
            NodeId(3),
            "Reshape",
            vec![Some(prod), Some(target)],
            vec![resh],
        ));
        sw.insert_node(Node::new(
            NodeId(4),
            "Add",
            vec![Some(resh), Some(orig)],
            vec![sw_out],
        ));
        sw.add_output(sw_out);

        let mut escaping = sw.clone();
        escaping.add_output(prod);
        assert!(
            crate::drift::stream_writeback::Fuse
                .closed_replacements(&escaping)
                .unwrap()
                .is_empty()
        );

        crate::drift::stream_writeback::Fuse
            .run(&mut sw, &PassContext::new())
            .unwrap();
        sw.validate().unwrap();
        assert_eq!(sw.opset_imports.get(DRIFT_DOMAIN), Some(&1));
        assert_eq!(sw.nodes.len(), 1);
        let fused = sw.node(sw.value(sw_out).producer().unwrap());
        assert_eq!(fused.domain, DRIFT_DOMAIN);
        assert_eq!(fused.op_type, crate::drift::stream_writeback::OP);
        assert_eq!(fused.attr("order").and_then(Attribute::as_int), Some(0));

        // 3) FuseMix handles self-product Mul(Sigmoid(x), Sigmoid(x)).
        let mut mx = Graph::default();
        mx.opset_imports.insert(String::new(), 29);
        let proj = mx.create_value(DataType::Float32, static_shape([1, 1, 8]));
        mx.add_input(proj);
        let sh = i64_const(&mut mx, &[0, 0, 2, 4], vec![4]);
        let axes = i64_const(&mut mx, &[-2], vec![1]);
        let sig = mx.create_value(DataType::Float32, static_shape([1, 1, 8]));
        let prod_m = mx.create_value(DataType::Float32, static_shape([1, 1, 8]));
        let exp_m = mx.create_value(DataType::Float32, static_shape([1, 1, 2, 4]));
        let out_m = mx.create_value(DataType::Float32, static_shape([1, 1, 4]));
        mx.insert_node(Node::new(NodeId(0), "Sigmoid", vec![Some(proj)], vec![sig]));
        mx.insert_node(Node::new(
            NodeId(1),
            "Mul",
            vec![Some(sig), Some(sig)],
            vec![prod_m],
        ));
        mx.insert_node(Node::new(
            NodeId(2),
            "Reshape",
            vec![Some(prod_m), Some(sh)],
            vec![exp_m],
        ));
        let mut rm = Node::new(
            NodeId(3),
            "ReduceMean",
            vec![Some(exp_m), Some(axes)],
            vec![out_m],
        );
        rm.attributes.insert("keepdims".into(), Attribute::Int(0));
        mx.insert_node(rm);
        mx.add_output(out_m);
        crate::drift::stream_writeback::FuseMix
            .run(&mut mx, &PassContext::new())
            .unwrap();
        mx.validate().unwrap();
        let mix_node = mx.node(mx.value(out_m).producer().unwrap());
        assert_eq!(mix_node.domain, DRIFT_DOMAIN);
        assert_eq!(mix_node.op_type, crate::drift::stream_writeback::MIX_OP);
        assert_eq!(mix_node.inputs, vec![Some(proj), Some(sig)]);

        // 4) FuseProjectionSlices matches [0:8] head + [8:12] tail even when an
        // earlier [0:4] head slice shares the same source.
        let mut ps = Graph::default();
        ps.opset_imports.insert(String::new(), 29);
        let src = ps.create_value(DataType::Float32, static_shape([1, 1, 12]));
        ps.add_input(src);
        let f32_const = |g: &mut Graph, val: f32| {
            let id = g.create_value(DataType::Float32, vec![]);
            g.set_initializer(
                id,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Float32, vec![], val.to_le_bytes().to_vec())
                        .into(),
                ),
            );
            id
        };
        let z0 = i64_const(&mut ps, &[0], vec![1]);
        let e4 = i64_const(&mut ps, &[4], vec![1]);
        let e8 = i64_const(&mut ps, &[8], vec![1]);
        let e12 = i64_const(&mut ps, &[12], vec![1]);
        let ax_last = i64_const(&mut ps, &[-1], vec![1]);
        let div_c = f32_const(&mut ps, 2.0);
        let mul_c = f32_const(&mut ps, 3.0);
        let s_decoy = ps.create_value(DataType::Float32, static_shape([1, 1, 4]));
        let d_decoy = ps.create_value(DataType::Float32, static_shape([1, 1, 4]));
        let s_head = ps.create_value(DataType::Float32, static_shape([1, 1, 8]));
        let d_head = ps.create_value(DataType::Float32, static_shape([1, 1, 8]));
        let s_tail = ps.create_value(DataType::Float32, static_shape([1, 1, 4]));
        let d_tail = ps.create_value(DataType::Float32, static_shape([1, 1, 4]));
        let sig_t = ps.create_value(DataType::Float32, static_shape([1, 1, 4]));
        let gate_t = ps.create_value(DataType::Float32, static_shape([1, 1, 4]));
        ps.insert_node(Node::new(
            NodeId(0),
            "Slice",
            vec![Some(src), Some(z0), Some(e4), Some(ax_last)],
            vec![s_decoy],
        ));
        ps.insert_node(Node::new(
            NodeId(1),
            "Div",
            vec![Some(s_decoy), Some(div_c)],
            vec![d_decoy],
        ));
        ps.insert_node(Node::new(
            NodeId(2),
            "Slice",
            vec![Some(src), Some(z0), Some(e8), Some(ax_last)],
            vec![s_head],
        ));
        ps.insert_node(Node::new(
            NodeId(3),
            "Div",
            vec![Some(s_head), Some(div_c)],
            vec![d_head],
        ));
        ps.insert_node(Node::new(
            NodeId(4),
            "Slice",
            vec![Some(src), Some(e8), Some(e12), Some(ax_last)],
            vec![s_tail],
        ));
        ps.insert_node(Node::new(
            NodeId(5),
            "Div",
            vec![Some(s_tail), Some(div_c)],
            vec![d_tail],
        ));
        ps.insert_node(Node::new(
            NodeId(6),
            "Sigmoid",
            vec![Some(d_tail)],
            vec![sig_t],
        ));
        ps.insert_node(Node::new(
            NodeId(7),
            "Mul",
            vec![Some(sig_t), Some(mul_c)],
            vec![gate_t],
        ));
        ps.add_output(d_decoy);
        ps.add_output(d_head);
        ps.add_output(gate_t);
        let reps = crate::drift::stream_writeback::FuseProjectionSlices
            .closed_replacements(&ps)
            .unwrap();
        assert_eq!(reps.len(), 1);
        assert_eq!(reps[0].replacement.domain, DRIFT_DOMAIN);
        assert_eq!(
            reps[0].replacement.outputs,
            vec![Some(d_head), Some(gate_t)]
        );
    }
}
