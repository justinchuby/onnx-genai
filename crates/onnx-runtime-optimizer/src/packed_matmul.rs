//! Provider-selected dense projections over packed and half-precision weights.

use std::collections::BTreeMap;

use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, RUNTIME_DOMAIN, ValueId, WeightRef,
    dequantize_packed::{Format, Metadata},
    graph_rewrite::ClosedReplacement,
    packed_matmul,
    pattern::MatchSession,
};

use crate::{OptimizationPass, PassContext, Result};

pub struct PackedMatMulFusion {
    accepts: fn(&Node) -> bool,
}

impl PackedMatMulFusion {
    pub fn selecting(accepts: fn(&Node) -> bool) -> Self {
        Self { accepts }
    }
}

impl OptimizationPass for PackedMatMulFusion {
    fn name(&self) -> &str {
        "PackedMatMulFusion"
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let captured = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let anchors: Vec<NodeId> = graph
            .nodes
            .iter()
            .filter_map(|(id, node)| {
                (node.is_default_domain() && node.op_type == "MatMul").then_some(id)
            })
            .collect();
        for id in anchors {
            let source = graph.node(id);
            let Some((removed, replacement)) = projection(graph, source, &captured) else {
                continue;
            };
            if !(self.accepts)(&replacement) {
                continue;
            }
            graph.replace_node(id, replacement);
            graph.remove_nodes(&removed);
            graph
                .opset_imports
                .entry(RUNTIME_DOMAIN.into())
                .or_insert(1);
        }
        Ok(())
    }
}

pub(crate) fn projection(
    graph: &Graph,
    source: &Node,
    captured: &std::collections::HashSet<onnx_runtime_ir::ValueId>,
) -> Option<(Vec<NodeId>, Node)> {
    let (removed, replacement) = if let Ok(pattern) =
        packed_matmul::PackedMatMul::recognize_dynamic(graph, source, captured, |name| {
            Format::parse(name).map(Format::block)
        }) {
        let decode = graph.node(*pattern.removed.last().expect("recognizer includes decode"));
        let mut replacement = source.clone();
        replacement.domain = RUNTIME_DOMAIN.into();
        replacement.op_type = packed_matmul::OP.into();
        replacement.version = Some(1);
        replacement.inputs = vec![Some(pattern.activation), Some(pattern.weight)];
        replacement.attributes = decode.attributes.clone();
        (pattern.removed, replacement)
    } else {
        packed_matmul::recognize_half(graph, source, captured).ok()?
    };
    if source.has_runtime_artifact()
        || removed
            .iter()
            .any(|&id| graph.node(id).has_runtime_artifact())
    {
        return None;
    }
    Some((removed, replacement))
}

/// Expose the unchanged storage of a vector reshaped to a single weight row.
fn single_row_weight_view(
    graph: &Graph,
    matrix: ValueId,
    width: usize,
    depth: usize,
) -> Option<(NodeId, ValueId)> {
    if width != 1 {
        return None;
    }
    let view = graph.node(graph.value(matrix).producer?);
    if !view.is_default_domain()
        || view.op_type != "Reshape"
        || !view.overload.is_empty()
        || view.has_runtime_artifact()
        || view.outputs.as_slice() != [Some(matrix)]
        || !view
            .attributes
            .iter()
            .all(|(key, value)| key == "allowzero" && matches!(value.as_int(), Some(0 | 1)))
    {
        return None;
    }
    let [Some(vector), Some(shape)] = view.inputs.as_slice() else {
        return None;
    };
    let value = graph.value(*vector);
    if value.dtype != DataType::Float32
        || value.tensor_shape()?.as_slice() != [Dim::Static(depth)]
        || !graph.is_constant_initializer(*shape)
    {
        return None;
    }
    let WeightRef::Inline(target) = graph.initializers.get(shape)? else {
        return None;
    };
    if target.dtype != DataType::Int64
        || target.dims != [2]
        || onnx_runtime_ir::read_vec_le::<i64>(&target.data).ok()?
            != [1, i64::try_from(depth).ok()?]
    {
        return None;
    }
    Some((view.id, *vector))
}

type Sibling = (Vec<NodeId>, ValueId, ValueId, usize, DataType);

fn extend_swiglu(
    graph: &Graph,
    captured: &std::collections::HashSet<ValueId>,
    siblings: &[Sibling],
    projection_group: &Node,
    members: &[NodeId],
    matcher: &MatchSession<'_>,
    accepts: fn(&Node) -> bool,
    parallel_inputs: &std::collections::HashSet<ValueId>,
) -> Option<ClosedReplacement> {
    for (gate, (_, _, gate_value, width, _)) in siblings.iter().enumerate() {
        for swish in graph
            .consumers(*gate_value)
            .into_iter()
            .map(|id| graph.node(id))
        {
            let [Some(activated)] = swish.outputs.as_slice() else {
                continue;
            };
            if !swish.is_default_domain()
                || swish.op_type != "Swish"
                || swish.inputs.as_slice() != [Some(*gate_value)]
                || graph.effective_opset(swish).is_none_or(|opset| opset < 24)
                || !swish.overload.is_empty()
                || swish.has_runtime_artifact()
                || !swish.attributes.iter().all(|(name, attr)| {
                    name == "alpha" && matches!(attr, Attribute::Float(value) if *value == 1.0)
                })
            {
                continue;
            }
            for mul in graph
                .consumers(*activated)
                .into_iter()
                .map(|id| graph.node(id))
            {
                let ([Some(left), Some(right)], [Some(product)]) =
                    (mul.inputs.as_slice(), mul.outputs.as_slice())
                else {
                    continue;
                };
                if !mul.is_default_domain()
                    || mul.op_type != "Mul"
                    || !mul.overload.is_empty()
                    || !mul.attributes.is_empty()
                    || mul.has_runtime_artifact()
                {
                    continue;
                }
                let other = if left == activated { right } else { left };
                let Some(up) = siblings.iter().position(|(_, _, value, n, _)| {
                    value == other
                        && n == width
                        && graph.value(*value).tensor_shape()
                            == graph.value(*gate_value).tensor_shape()
                }) else {
                    continue;
                };
                if gate == up || parallel_inputs.contains(product) {
                    continue;
                }
                for down in graph
                    .consumers(*product)
                    .into_iter()
                    .map(|id| graph.node(id))
                {
                    let Some((down_nodes, packed)) = projection(graph, down, captured) else {
                        continue;
                    };
                    let ([Some(input), Some(bank)], [Some(output)]) =
                        (packed.inputs.as_slice(), packed.outputs.as_slice())
                    else {
                        continue;
                    };
                    let Ok(metadata) = Metadata::from_node(&packed) else {
                        continue;
                    };
                    let &[down_width, depth] = metadata.shape() else {
                        continue;
                    };
                    if *input != *product
                        || depth != *width
                        || metadata.dtype() != DataType::Float32
                        || metadata.format() != Format::Q8_0
                        || graph.value(*bank).producer.is_some()
                    {
                        continue;
                    }
                    let mut fused = projection_group.clone();
                    fused.id = down.id;
                    fused.inputs.push(Some(*bank));
                    fused.outputs = siblings
                        .iter()
                        .enumerate()
                        .filter(|(index, _)| *index != gate && *index != up)
                        .map(|(_, (_, _, value, _, _))| Some(*value))
                        .chain([Some(*output)])
                        .collect();
                    fused.attributes.insert(
                        "swiglu".into(),
                        Attribute::Ints(vec![
                            i64::try_from(gate).ok()?,
                            i64::try_from(up).ok()?,
                            i64::try_from(down_width).ok()?,
                        ]),
                    );
                    let mut source_nodes = members.to_vec();
                    source_nodes.extend(down_nodes);
                    source_nodes.extend([swish.id, mul.id, down.id]);
                    source_nodes.sort_unstable();
                    source_nodes.dedup();
                    let visible: Vec<_> = fused.output_values().collect();
                    if matcher
                        .first_escaping_use(&source_nodes, &visible)
                        .is_none()
                        && accepts(&fused)
                    {
                        return Some(ClosedReplacement {
                            source_nodes,
                            replacement: fused,
                        });
                    }
                }
            }
        }
    }
    None
}

/// Collect independent transposed-weight projections with a common activation.
pub struct ParallelPackedMatMulFusion {
    accepts: fn(&Node) -> bool,
}

impl ParallelPackedMatMulFusion {
    pub fn selecting(accepts: fn(&Node) -> bool) -> Self {
        Self { accepts }
    }
}

impl OptimizationPass for ParallelPackedMatMulFusion {
    fn name(&self) -> &str {
        "ParallelPackedMatMulFusion"
    }

    fn closed_replacements(&self, graph: &Graph) -> Result<Vec<ClosedReplacement>> {
        let matcher = MatchSession::new(graph)?;
        let captured = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let mut by_activation = BTreeMap::<_, Vec<_>>::new();
        for source in graph.nodes.values() {
            let lowered = if source.domain == RUNTIME_DOMAIN
                && matches!(
                    source.op_type.as_str(),
                    packed_matmul::OP | packed_matmul::HALF_OP
                ) {
                Some((Vec::new(), source.clone()))
            } else if source.is_default_domain() && source.op_type == "MatMul" {
                projection(graph, source, &captured)
            } else {
                continue;
            };
            let (mut members, ports, width, depth, dtype) = if let Some((members, packed)) = lowered
            {
                let ([width, depth], dtype) = if packed.op_type == packed_matmul::HALF_OP {
                    let Ok(metadata) = packed_matmul::half_metadata(&packed) else {
                        continue;
                    };
                    metadata
                } else {
                    let Ok(metadata) = Metadata::from_node(&packed) else {
                        continue;
                    };
                    let &[width, depth] = metadata.shape() else {
                        continue;
                    };
                    if packed.op_type != packed_matmul::OP
                        || metadata.format() != Format::Q8_0
                        || metadata.dtype() != DataType::Float32
                    {
                        continue;
                    }
                    ([width, depth], DataType::Uint8)
                };
                (members, packed.inputs, width, depth, dtype)
            } else {
                let Some(proposal) = crate::transpose_matmul::recognize(graph, source) else {
                    continue;
                };
                let [Some(activation), Some(weight)] = proposal.replacement.inputs.as_slice()
                else {
                    continue;
                };
                let Some([Dim::Static(width), Dim::Static(depth)]) =
                    graph.value(*weight).tensor_shape().map(Vec::as_slice)
                else {
                    continue;
                };
                if graph
                    .value(*activation)
                    .tensor_shape()
                    .and_then(|shape| shape.last())
                    != Some(&Dim::Static(*depth))
                {
                    continue;
                }
                (
                    vec![proposal.source_nodes[0]],
                    proposal.replacement.inputs,
                    *width,
                    *depth,
                    DataType::Float32,
                )
            };
            let [Some(activation), Some(weight)] = ports.as_slice() else {
                continue;
            };
            let [Some(output)] = source.outputs.as_slice() else {
                continue;
            };
            let mut weight = *weight;
            if dtype == DataType::Float32
                && let Some((view, vector)) = single_row_weight_view(graph, weight, width, depth)
            {
                members.push(view);
                weight = vector;
            }
            if graph.value(weight).producer.is_some() || source.has_runtime_artifact() {
                continue;
            }
            members.push(source.id);
            by_activation
                .entry((*activation, depth))
                .or_default()
                .push((members, weight, *output, width, dtype));
        }
        let parallel_inputs: std::collections::HashSet<_> = by_activation
            .iter()
            .filter(|(_, siblings)| siblings.len() > 1)
            .map(|(&(activation, _), _)| activation)
            .collect();
        let mut proposals = Vec::new();
        for ((activation, depth), siblings) in by_activation {
            // Try one submission for two adjacent groups when the provider can
            // still stage the combined banks. Keep the smaller groups when it cannot.
            let propose = |siblings: &[Sibling]| {
                if siblings.len() < 2
                    || siblings
                        .iter()
                        .all(|(_, _, _, _, dtype)| *dtype == DataType::Float32)
                {
                    return None;
                }
                let depth = i64::try_from(depth).ok()?;
                let widths = siblings
                    .iter()
                    .map(|(_, _, _, width, _)| i64::try_from(*width).ok())
                    .collect::<Option<Vec<_>>>()?;
                let mut members: Vec<_> = siblings
                    .iter()
                    .flat_map(|(members, _, _, _, _)| members.iter().copied())
                    .collect();
                let root = *siblings[0]
                    .0
                    .last()
                    .expect("the projection includes its anchor");
                members.sort_unstable();
                members.dedup();
                let outputs: Vec<_> = siblings
                    .iter()
                    .map(|(_, _, output, _, _)| *output)
                    .collect();
                let inputs = std::iter::once(Some(activation))
                    .chain(siblings.iter().map(|(_, weight, _, _, _)| Some(*weight)))
                    .collect();
                let mut fused =
                    Node::new(root, packed_matmul::PARALLEL_OP, inputs, outputs.clone());
                fused.domain = RUNTIME_DOMAIN.into();
                fused.version = Some(1);
                fused
                    .attributes
                    .insert("depth".into(), Attribute::Int(depth));
                fused
                    .attributes
                    .insert("widths".into(), Attribute::Ints(widths));
                fused.attributes.insert(
                    "weight_dtypes".into(),
                    Attribute::Ints(
                        siblings
                            .iter()
                            .map(|(_, _, _, _, dtype)| *dtype as i64)
                            .collect(),
                    ),
                );
                if let Some(chain) = extend_swiglu(
                    graph,
                    &captured,
                    siblings,
                    &fused,
                    &members,
                    &matcher,
                    self.accepts,
                    &parallel_inputs,
                ) {
                    return Some(chain);
                }
                (matcher.first_escaping_use(&members, &outputs).is_none() && (self.accepts)(&fused))
                    .then_some(ClosedReplacement {
                        source_nodes: members,
                        replacement: fused,
                    })
            };
            for candidates in siblings.chunks(8) {
                if candidates.len() > 4
                    && let Some(replacement) = propose(candidates)
                {
                    proposals.push(replacement);
                } else {
                    proposals.extend(candidates.chunks(4).filter_map(propose));
                }
            }
        }
        Ok(proposals)
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        for ClosedReplacement {
            source_nodes,
            replacement,
        } in self.closed_replacements(graph)?
        {
            let root = replacement.id;
            graph.replace_node(root, replacement);
            graph.remove_nodes(
                &source_nodes
                    .into_iter()
                    .filter(|&id| id != root)
                    .collect::<Vec<_>>(),
            );
            graph
                .opset_imports
                .entry(RUNTIME_DOMAIN.into())
                .or_insert(1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Attribute, DataType, Dim};

    fn projection(escaped: Option<&str>, extra_consumer: bool) -> Graph {
        let shape = |dims: &[usize]| dims.iter().copied().map(Dim::Static).collect();
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 29);
        let activation = graph.create_named_value("activation", DataType::Float32, shape(&[1, 32]));
        let packed = graph.create_named_value("packed", DataType::Uint8, shape(&[68]));
        let decoded = graph.create_named_value("decoded", DataType::Float32, shape(&[2, 32]));
        let transposed = graph.create_named_value("transposed", DataType::Float32, shape(&[32, 2]));
        let output = graph.create_named_value("output", DataType::Float32, shape(&[1, 2]));
        graph.add_input(activation);
        graph.add_input(packed);
        graph.add_output(output);
        if escaped == Some("decoded") {
            graph.add_output(decoded);
        }
        if escaped == Some("transposed") {
            graph.add_output(transposed);
        }
        if extra_consumer {
            let other = graph.create_value(DataType::Float32, shape(&[2, 32]));
            graph.add_output(other);
            graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(decoded)],
                vec![other],
            ));
        }
        let mut decode = Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(packed)],
            vec![decoded],
        );
        decode
            .attributes
            .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
        decode
            .attributes
            .insert("shape".into(), Attribute::Ints(vec![2, 32]));
        graph.insert_node(decode);
        graph.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(decoded)],
            vec![transposed],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(activation), Some(transposed)],
            vec![output],
        ));
        graph
    }

    #[test]
    fn parallel_projection_combines_the_tail_only_when_admitted() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(RUNTIME_DOMAIN.into(), 1);
        use onnx_runtime_ir::static_shape as shape;
        let activation = graph.create_value(DataType::Float32, shape([1, 32]));
        graph.add_input(activation);
        for _ in 0..5 {
            let weight = graph.create_value(DataType::Uint8, shape([68]));
            graph.add_input(weight);
            let output = graph.create_value(DataType::Float32, shape([1, 2]));
            graph.add_output(output);
            let mut op = Node::new(
                NodeId(0),
                packed_matmul::OP,
                vec![Some(activation), Some(weight)],
                vec![output],
            );
            op.domain = RUNTIME_DOMAIN.into();
            op.version = Some(1);
            op.attributes
                .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
            op.attributes
                .insert("shape".into(), Attribute::Ints(vec![2, 32]));
            graph.insert_node(op);
        }
        let full = ParallelPackedMatMulFusion::selecting(|_| true)
            .closed_replacements(&graph)
            .unwrap();
        assert_eq!(full.len(), 1);
        assert_eq!(full[0].source_nodes.len(), 5);
        assert_eq!(full[0].replacement.outputs.len(), 5);

        let limited = ParallelPackedMatMulFusion::selecting(|op| op.outputs.len() <= 4)
            .closed_replacements(&graph)
            .unwrap();
        assert_eq!(limited.len(), 1);
        assert_eq!(limited[0].source_nodes.len(), 4);
        assert_eq!(limited[0].replacement.outputs.len(), 4);
    }

    #[test]
    fn selected_packed_matmul_rewrites_dynamic_weights_only_when_private() {
        let mut graph = projection(None, false);
        let matmul = graph
            .nodes
            .values()
            .find(|node| node.op_type == "MatMul")
            .unwrap();
        assert!(
            packed_matmul::PackedMatMul::recognize(&graph, matmul, &Default::default(), |name| {
                Format::parse(name).map(Format::block)
            })
            .is_err(),
            "the existing initializer-only recognizer must remain conservative"
        );
        let boundary = (graph.inputs.clone(), graph.outputs.clone());
        PackedMatMulFusion::selecting(|_| true)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!((graph.inputs.clone(), graph.outputs.clone()), boundary);
        assert_eq!(graph.nodes.len(), 1);
        assert_eq!(
            graph.nodes.values().next().unwrap().op_type,
            packed_matmul::OP
        );
        graph.validate().unwrap();

        for (escaped, extra, accepted) in [
            (Some("decoded"), false, true),
            (Some("transposed"), false, true),
            (None, true, true),
            (None, false, false),
        ] {
            let mut graph = projection(escaped, extra);
            PackedMatMulFusion::selecting(if accepted { |_| true } else { |_| false })
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert!(
                graph
                    .nodes
                    .values()
                    .any(|node| node.op_type == "DequantizePacked")
            );
            assert!(
                !graph
                    .nodes
                    .values()
                    .any(|node| node.op_type == packed_matmul::OP)
            );
        }

        for op in ["DequantizePacked", "Transpose", "MatMul"] {
            let mut graph = projection(None, false);
            let id = graph
                .nodes
                .iter()
                .find_map(|(id, node)| (node.op_type == op).then_some(id))
                .unwrap();
            graph
                .node_mut(id)
                .set_runtime_artifact(std::sync::Arc::new(()));
            PackedMatMulFusion::selecting(|_| true)
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert!(
                !graph
                    .nodes
                    .values()
                    .any(|node| node.op_type == packed_matmul::OP)
            );
        }
    }
}
