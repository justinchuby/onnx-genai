//! Restore the source occurrence axis before independently placing projections.
//! The router input already contains probabilities: no Softmax or rerouting is
//! introduced, and Exp sees the complete [T,k,I] tensor.
use crate::{OptimizationPass, OptimizerError, PassContext, Result};
use onnx_runtime_ir::routed_moe::{
    BankEncoding,
    expert_body::ExpertTensorProgram,
    softmax_first::{Attributes, OP},
};
use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, RUNTIME_DOMAIN, TensorData, ValueId, WeightRef,
    as_static_shape, static_shape,
};
use std::{collections::HashMap, sync::Arc};

pub struct Expand;
struct Expansion {
    graph: Graph,
    bindings: Vec<(ValueId, ValueId)>,
    tokens: Dim,
    token_symbol: Dim,
    route_symbol: Dim,
}
fn ints(g: &mut Graph, values: &[i64]) -> ValueId {
    let v = g.create_value(DataType::Int64, static_shape([values.len()]));
    g.set_initializer(
        v,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![values.len()],
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    v
}
fn op(
    g: &mut Graph,
    name: &str,
    inputs: Vec<Option<ValueId>>,
    dtype: DataType,
    shape: Vec<Dim>,
) -> ValueId {
    let out = g.create_value(dtype, shape);
    let mut n = Node::new(NodeId(0), name, inputs, vec![out]);
    n.version = Some(29);
    g.insert_node(n);
    out
}
struct ProjectionGeometry {
    depth: usize,
    width: usize,
    rows: Dim,
    selections: usize,
}
fn projection(
    g: &mut Graph,
    x: ValueId,
    routes: ValueId,
    slots: &[Option<ValueId>],
    encoding: &BankEncoding,
    geometry: ProjectionGeometry,
) -> std::result::Result<ValueId, String> {
    let ProjectionGeometry {
        depth,
        width,
        rows,
        selections,
    } = geometry;
    let out = g.create_value(
        DataType::Float32,
        vec![rows, Dim::Static(selections), Dim::Static(width)],
    );
    let mut n = Node::new(
        NodeId(0),
        "",
        vec![Some(x), slots[0], Some(routes)],
        vec![out],
    );
    n.set_domain(RUNTIME_DOMAIN);
    n.version = Some(1);
    match encoding {
        BankEncoding::Affine { block, zero } => {
            n.op_type = onnx_runtime_ir::quantized_grouped::OP.into();
            n.extend_inputs([slots[1], slots[2]]);
            for (name, value) in [
                ("depth", depth),
                ("block_size", *block),
                ("zero", usize::from(*zero)),
            ] {
                n.attributes.insert(
                    name.into(),
                    Attribute::Int(
                        i64::try_from(value).map_err(|_| format!("{name} exceeds INT64"))?,
                    ),
                );
            }
            ExpertTensorProgram::from_affine_projection(g, &n)?;
        }
        BankEncoding::Packed(metadata) => {
            if slots[1..].iter().any(Option::is_some) {
                return Err("packed bank must omit affine scale/zero slots".into());
            }
            n.op_type = onnx_runtime_ir::quantized_grouped::PACKED_OP.into();
            n.attributes.insert(
                "format".into(),
                Attribute::String(metadata.format().name().into()),
            );
            n.attributes.insert(
                "shape".into(),
                Attribute::Ints(
                    metadata
                        .shape()
                        .iter()
                        .map(|&v| i64::try_from(v))
                        .collect::<std::result::Result<Vec<_>, _>>()
                        .map_err(|_| "packed shape exceeds INT64")?,
                ),
            );
            n.attributes.insert(
                "output_dtype".into(),
                Attribute::Int(i64::from(metadata.dtype().to_onnx())),
            );
            ExpertTensorProgram::from_packed_projection(g, &n)?;
        }
    }
    g.insert_node(n);
    Ok(out)
}
fn prepare(source: &Graph, node: &Node) -> std::result::Result<Expansion, String> {
    let fail = |detail: &str| {
        format!(
            "{} node {:?} '{}': {detail}",
            node.op_type,
            node.id(),
            node.name
        )
    };
    if node.op_type != OP
        || node.domain() != RUNTIME_DOMAIN
        || !node.overload.is_empty()
        || source.effective_opset(node) != Some(1)
    {
        return Err(fail("expected canonical private SoftmaxFirstRoutedMoE-1"));
    }
    if source
        .opset_imports()
        .get("")
        .or_else(|| source.opset_imports().get("ai.onnx"))
        != Some(&29)
    {
        return Err(fail(
            "occurrence-preserving expansion requires the source standard domain opset 29; retain native execution or supply a graph authored at opset 29 instead of upgrading unrelated operators",
        ));
    }
    let attr = Attributes::from_node(node).map_err(|e| fail(&e))?;
    let [Some(x), Some(router), Some(_), _, _, Some(_), _, _] = node.inputs() else {
        return Err(fail("expected all eight activation/probability/bank slots"));
    };
    let [Some(y)] = node.outputs() else {
        return Err(fail("expected one original output"));
    };
    for id in node.inputs().iter().flatten().chain(std::iter::once(y)) {
        if source.try_value(*id).is_none() {
            return Err(fail(
                "input/output is not live; supply complete source metadata",
            ));
        }
    }
    let shape = |id| {
        source
            .value(id)
            .tensor_shape()
            .ok_or_else(|| fail("all operand ranks must be declared"))
    };
    let xs = shape(*x)?;
    let rs = shape(*router)?;
    let ys = shape(*y)?;
    let (
        [tokens, Dim::Static(hidden)],
        [router_tokens, Dim::Static(experts)],
        [output_tokens, Dim::Static(output_hidden)],
    ) = (xs.as_slice(), rs.as_slice(), ys.as_slice())
    else {
        return Err(fail(
            "require FLOAT X[T,H], probabilities[T,E], Y[T,H] with static H/E",
        ));
    };
    if tokens != router_tokens
        || tokens != output_tokens
        || hidden != output_hidden
        || *hidden == 0
        || *experts == 0
        || attr.k.get() > *experts
        || [*x, *router, *y]
            .into_iter()
            .any(|id| source.value(id).dtype() != DataType::Float32)
    {
        return Err(fail(
            "activation/probability/output dtype or shared token/expert geometry differs; preserve FLOAT source dimensions",
        ));
    }
    let first = match &attr.first {
        BankEncoding::Affine { .. } => as_static_shape(shape(node.inputs()[2].unwrap())?)
            .ok_or_else(|| fail("first bank requires static geometry"))?,
        BankEncoding::Packed(m) => m.shape().to_vec(),
    };
    let [bank_experts, twice, _] = first.as_slice() else {
        return Err(fail("first bank logical geometry must be [E,2I,H]"));
    };
    if bank_experts != experts || *twice == 0 || twice % 2 != 0 {
        return Err(fail(
            "first bank expert count and paired width must match routing",
        ));
    }
    let intermediate = twice / 2;
    let down = match &attr.down {
        BankEncoding::Affine { .. } => as_static_shape(shape(node.inputs()[5].unwrap())?)
            .ok_or_else(|| fail("down bank requires static geometry"))?,
        BankEncoding::Packed(m) => m.shape().to_vec(),
    };
    let expected_down = match &attr.down {
        BankEncoding::Affine { .. } => vec![*experts, *hidden, intermediate.div_ceil(2)],
        BankEncoding::Packed(_) => vec![*experts, *hidden, intermediate],
    };
    if down != expected_down {
        return Err(fail(
            "down bank must preserve the same experts, hidden output and intermediate contraction dimensions",
        ));
    }

    let k = attr.k.get();
    let h = i64::try_from(*hidden).map_err(|_| fail("hidden width exceeds INT64"))?;
    let i = i64::try_from(intermediate).map_err(|_| fail("intermediate width exceeds INT64"))?;
    let ki = i64::try_from(k).map_err(|_| fail("top-k exceeds INT64"))?;
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 29);
    g.set_opset_import(RUNTIME_DOMAIN, 1);
    let token_symbol = Dim::Symbolic(g.intern_symbol("tokens"));
    let route_symbol = Dim::Symbolic(g.intern_symbol("occurrences"));
    let t = if tokens.is_static() {
        *tokens
    } else {
        token_symbol
    };
    let r = match tokens {
        Dim::Static(t) => Dim::Static(
            t.checked_mul(k)
                .ok_or_else(|| fail("occurrence count overflows"))?,
        ),
        _ => route_symbol,
    };
    let mut bindings = Vec::new();
    let mut local = Vec::new();
    for input in node.inputs() {
        local.push(if let Some(id) = input {
            let value = source.value(*id);
            let mut dims = shape(*id)?.clone();
            if *id == *x || *id == *router {
                dims[0] = t;
            }
            let v = g.create_value(value.dtype(), dims);
            g.add_input(v);
            bindings.push((v, *id));
            Some(v)
        } else {
            None
        });
    }
    let top_values = g.create_value(DataType::Float32, vec![t, Dim::Static(k)]);
    let ids = g.create_value(DataType::Int64, vec![t, Dim::Static(k)]);
    let kval = ints(&mut g, &[ki]);
    let mut top = Node::new(
        NodeId(0),
        "TopK",
        vec![local[1], Some(kval)],
        vec![top_values, ids],
    );
    top.version = Some(29);
    for (name, value) in [("axis", -1), ("largest", 1), ("sorted", 1)] {
        top.attributes.insert(name.into(), Attribute::Int(value));
    }
    g.insert_node(top);
    let first = projection(
        &mut g,
        local[0].unwrap(),
        ids,
        &local[2..5],
        &attr.first,
        ProjectionGeometry {
            depth: *hidden,
            width: *twice,
            rows: t,
            selections: k,
        },
    )
    .map_err(|e| fail(&e))?;
    let gate = g.create_value(
        DataType::Float32,
        vec![t, Dim::Static(k), Dim::Static(intermediate)],
    );
    let up = g.create_value(
        DataType::Float32,
        vec![t, Dim::Static(k), Dim::Static(intermediate)],
    );
    let sizes = ints(&mut g, &[i, i]);
    let mut split = Node::new(
        NodeId(0),
        "Split",
        vec![Some(first), Some(sizes)],
        vec![gate, up],
    );
    split.version = Some(29);
    split.attributes.insert("axis".into(), Attribute::Int(-1));
    g.insert_node(split);
    let occurrence = vec![t, Dim::Static(k), Dim::Static(intermediate)];
    let neg = op(
        &mut g,
        "Neg",
        vec![Some(gate)],
        DataType::Float32,
        occurrence.clone(),
    );
    let exp = op(
        &mut g,
        "Exp",
        vec![Some(neg)],
        DataType::Float32,
        occurrence.clone(),
    );
    let one = g.create_value(DataType::Float32, static_shape([]));
    g.set_initializer(
        one,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            1.0f32.to_le_bytes().to_vec(),
        ))),
    );
    let denom = op(
        &mut g,
        "Add",
        vec![Some(one), Some(exp)],
        DataType::Float32,
        occurrence.clone(),
    );
    let silu = op(
        &mut g,
        "Div",
        vec![Some(gate), Some(denom)],
        DataType::Float32,
        occurrence.clone(),
    );
    let activation = op(
        &mut g,
        "Mul",
        vec![Some(silu), Some(up)],
        DataType::Float32,
        occurrence,
    );
    // -1 infers zero rows correctly because all remaining dimensions are
    // strictly positive; no Reshape zero-copy dimension convention is used.
    let ashape = ints(&mut g, &[-1, i]);
    let flat = op(
        &mut g,
        "Reshape",
        vec![Some(activation), Some(ashape)],
        DataType::Float32,
        vec![r, Dim::Static(intermediate)],
    );
    let ishape = ints(&mut g, &[-1, 1]);
    let flat_ids = op(
        &mut g,
        "Reshape",
        vec![Some(ids), Some(ishape)],
        DataType::Int64,
        vec![r, Dim::Static(1)],
    );
    let down = projection(
        &mut g,
        flat,
        flat_ids,
        &local[5..8],
        &attr.down,
        ProjectionGeometry {
            depth: intermediate,
            width: *hidden,
            rows: r,
            selections: 1,
        },
    )
    .map_err(|e| fail(&e))?;
    let dshape = ints(&mut g, &[-1, ki, h]);
    let down = op(
        &mut g,
        "Reshape",
        vec![Some(down), Some(dshape)],
        DataType::Float32,
        vec![t, Dim::Static(k), Dim::Static(*hidden)],
    );
    let axes = ints(&mut g, &[2]);
    let weights = op(
        &mut g,
        "Unsqueeze",
        vec![Some(top_values), Some(axes)],
        DataType::Float32,
        vec![t, Dim::Static(k), Dim::Static(1)],
    );
    let weighted = op(
        &mut g,
        "Mul",
        vec![Some(down), Some(weights)],
        DataType::Float32,
        vec![t, Dim::Static(k), Dim::Static(*hidden)],
    );
    let axes = ints(&mut g, &[1]);
    let result = g.create_value(DataType::Float32, vec![t, Dim::Static(*hidden)]);
    let mut sum = Node::new(
        NodeId(0),
        "ReduceSum",
        vec![Some(weighted), Some(axes)],
        vec![result],
    );
    sum.version = Some(29);
    sum.attributes.insert("keepdims".into(), Attribute::Int(0));
    g.insert_node(sum);
    g.add_output(result);
    g.validate()
        .map_err(|e| fail(&format!("expanded source is invalid: {e:?}")))?;
    Ok(Expansion {
        graph: g,
        bindings,
        tokens: *tokens,
        token_symbol,
        route_symbol,
    })
}
impl OptimizationPass for Expand {
    fn name(&self) -> &str {
        "SoftmaxFirstMoeExpansion"
    }
    fn run(&self, g: &mut Graph, _ctx: &PassContext) -> Result<()> {
        let order = g.topological_order().map_err(|e| vec![e])?;
        for id in order {
            let node = g.node(id);
            if node.op_type != OP {
                continue;
            }
            let Ok(expansion) = prepare(g, node) else {
                continue;
            };
            let original_output = node.outputs()[0].unwrap();
            let original_name = node.name.clone();
            let original_doc = node.doc_string.clone();
            let Expansion {
                graph,
                bindings,
                tokens,
                token_symbol,
                route_symbol,
            } = expansion;
            let r = Dim::Symbolic(g.create_symbol(None));
            if let (Dim::Symbolic(derived), Dim::Symbolic(source)) = (r, tokens) {
                g.symbol_derivations.push((derived, source));
            }
            let mut values: HashMap<_, _> = bindings.into_iter().collect();
            values.insert(graph.outputs()[0], original_output);
            for (old, value) in graph.values().iter() {
                if values.contains_key(&old) {
                    continue;
                }
                let dims = value
                    .shape()
                    .iter()
                    .map(|&dim| {
                        if dim == token_symbol {
                            tokens
                        } else if dim == route_symbol {
                            r
                        } else {
                            dim
                        }
                    })
                    .collect();
                let new = g.create_value(value.dtype(), dims);
                values.insert(old, new);
                if let Some(weight) = graph.initializers().get(&old) {
                    g.set_initializer(new, weight.clone());
                }
            }
            let generated = graph.topological_order().map_err(|e| vec![e])?;
            for generated_id in generated {
                let mut n = graph.node(generated_id).clone();
                n.set_inputs(n.inputs().iter().map(|v| v.map(|v| values[&v])).collect());
                n.set_outputs(n.outputs().iter().map(|v| v.map(|v| values[&v])).collect());
                if n.outputs().contains(&Some(original_output)) {
                    n.name = original_name.clone();
                    n.doc_string = original_doc.clone();
                    g.replace_node(id, n);
                } else {
                    g.insert_node(n);
                }
            }
        }
        Ok(())
    }
}
/// Source proof only: target support and resources remain provider decisions.
pub fn explain_at(g: &Graph, _ctx: &PassContext, id: NodeId) -> Result<String> {
    let node = g.try_node(id).ok_or_else(|| {
        OptimizerError::Fusion(format!(
            "SoftmaxFirst expansion anchor {id:?} is not live; select a source node"
        ))
    })?;
    Ok(match prepare(g, node) {
        Ok(_) => format!(
            "SoftmaxFirst node {id:?}: eligible for occurrence-preserving projection expansion"
        ),
        Err(e) => format!("{e}; retain the original native source"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::dequantize_packed::{Format, Metadata};
    fn fixture(tokens: Option<usize>, packed: [bool; 2]) -> (Graph, NodeId) {
        let mut g = Graph::new();
        g.set_opset_import(RUNTIME_DOMAIN, 1);
        g.set_opset_import(String::new(), 29);
        let t = tokens
            .map(Dim::Static)
            .unwrap_or_else(|| Dim::Symbolic(g.intern_symbol("batch")));
        let x = g.create_value(DataType::Float32, vec![t, Dim::Static(32)]);
        g.add_input(x);
        let router = g.create_value(DataType::Float32, vec![t, Dim::Static(3)]);
        g.add_input(router);
        let y = g.create_named_value("result", DataType::Float32, vec![t, Dim::Static(32)]);
        g.add_output(y);
        let mut node = Node::new(NodeId(0), OP, vec![Some(x), Some(router)], vec![y]);
        node.set_domain(RUNTIME_DOMAIN);
        node.version = Some(1);
        node.attributes.insert("k".into(), Attribute::Int(2));
        for ((prefix, width), packed) in [("first", 64), ("down", 32)].into_iter().zip(packed) {
            if packed {
                let mut descriptor = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
                descriptor.attributes.insert(
                    "format".into(),
                    Attribute::String(Format::Q4_0.name().into()),
                );
                descriptor
                    .attributes
                    .insert("shape".into(), Attribute::Ints(vec![3, width as i64, 32]));
                let metadata = Metadata::from_node(&descriptor).unwrap();
                let value =
                    g.create_value(DataType::Uint8, static_shape([metadata.packed_bytes()]));
                g.add_input(value);
                node.extend_inputs([Some(value), None, None]);
                BankEncoding::Packed(metadata)
                    .write_attributes(&mut node, prefix)
                    .unwrap();
            } else {
                for (dtype, shape) in [
                    (DataType::Uint8, vec![3, width, 16]),
                    (DataType::Float32, vec![3, width, 2]),
                    (DataType::Uint8, vec![3, width, 1]),
                ] {
                    let value = g.create_value(dtype, static_shape(shape));
                    g.add_input(value);
                    node.push_input(Some(value));
                }
                BankEncoding::Affine { block: 16, zero: 8 }
                    .write_attributes(&mut node, prefix)
                    .unwrap();
            }
        }
        let id = g.insert_node(node);
        (g, id)
    }
    #[test]
    fn expansion_preserves_full_occurrence_axis_and_original_banks_for_all_encodings() {
        for packed in [[false, false], [true, true], [false, true], [true, false]] {
            for tokens in [Some(0), Some(3), None] {
                let (mut g, id) = fixture(tokens, packed);
                g.node_mut(id).set_name("authored_source");
                g.node_mut(id)
                    .set_doc_string(Some("original source description".into()));
                let before = g.node(id).clone();
                let outputs = g.outputs().to_vec();
                let imports = g.opset_imports().clone();
                assert!(prepare(&g, &before).is_ok());
                Expand.run(&mut g, &PassContext::default()).unwrap();
                assert_eq!(g.node(id).op_type, "ReduceSum");
                assert_eq!(g.node(id).outputs(), before.outputs());
                assert_eq!(g.node(id).name, before.name);
                assert_eq!(g.node(id).doc_string, before.doc_string);
                assert_eq!(g.outputs(), outputs);
                assert_eq!(g.opset_imports(), &imports);
                let order = g.topological_order().unwrap();
                let nodes = order.iter().map(|&id| g.node(id)).collect::<Vec<_>>();
                assert!(
                    !nodes.iter().any(|n| n.op_type == "Softmax"
                        || n.op_type == OP
                        || n.op_type == "Sigmoid")
                );
                let exp = nodes.iter().find(|n| n.op_type == "Exp").unwrap();
                let shape = g.value(exp.outputs()[0].unwrap()).tensor_shape().unwrap();
                assert_eq!(&shape[1..], &[Dim::Static(2), Dim::Static(32)]);
                assert_eq!(shape[0].as_static(), tokens);
                let split = nodes.iter().find(|n| n.op_type == "Split").unwrap();
                assert_eq!(split.attr("axis").and_then(Attribute::as_int), Some(-1));
                let projections = nodes
                    .iter()
                    .filter(|n| n.domain() == RUNTIME_DOMAIN)
                    .collect::<Vec<_>>();
                assert_eq!(projections.len(), 2);
                assert_eq!(projections[0].inputs()[1], before.inputs()[2]);
                assert_eq!(projections[1].inputs()[1], before.inputs()[5]);
                assert!(
                    nodes
                        .iter()
                        .all(|n| n.version
                            == Some(if n.domain() == RUNTIME_DOMAIN { 1 } else { 29 }))
                );
                let count = g.num_nodes();
                Expand.run(&mut g, &PassContext::default()).unwrap();
                assert_eq!(g.num_nodes(), count);
                g.validate().unwrap();
                let encoded =
                    onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&g))
                        .unwrap();
                let reloaded = onnx_runtime_loader::load_model_ir_bytes(
                    &encoded,
                    &onnx_runtime_loader::OnnxLoadLimits::default(),
                )
                .unwrap();
                assert_eq!(reloaded.num_nodes(), g.num_nodes());
                assert_eq!(
                    reloaded.value(reloaded.outputs()[0]).name.as_deref(),
                    Some("result")
                );
            }
        }
    }
    #[test]
    fn unsupported_authored_geometry_declines_without_mutation_and_recovers() {
        for change in 0..7 {
            let (mut g, id) = fixture(Some(2), [false, false]);
            let original = g.node(id).clone();
            match change {
                0 => {
                    g.node_mut(id)
                        .attributes_mut()
                        .insert("alpha".into(), Attribute::Float(1.0));
                }
                1 => {
                    let v = original.inputs()[1].unwrap();
                    g.value_mut(v).set_dtype(DataType::Float16);
                }
                2 => {
                    let v = original.inputs()[5].unwrap();
                    g.value_mut(v).set_dim(0, Dim::Static(4));
                }
                3 => {
                    let v = original.inputs()[0].unwrap();
                    let mut shape = g.value(v).shape().to_vec();
                    shape.push(Dim::Static(1));
                    g.value_mut(v).set_shape(shape);
                }
                4 => {
                    g.replace_input(id, 3, None);
                }
                5 => {
                    g.remove_opset_import("");
                }
                _ => {
                    g.set_opset_import(String::new(), 21);
                }
            }
            let before = g.node(id).clone();
            let count = g.num_nodes();
            let values = g.values().len();
            let imports = g.opset_imports().clone();
            assert!(prepare(&g, &before).is_err());
            Expand.run(&mut g, &PassContext::default()).unwrap();
            assert_eq!(g.num_nodes(), count);
            assert_eq!(g.values().len(), values);
            assert_eq!(g.opset_imports(), &imports);
            assert_eq!(g.node(id).inputs(), before.inputs());
            assert_eq!(g.node(id).op_type, OP);
        }
        let (mut g, id) = fixture(Some(2), [false, false]);
        Expand.run(&mut g, &PassContext::default()).unwrap();
        assert_eq!(g.node(id).op_type, "ReduceSum");
    }
    #[test]
    fn expansion_keeps_original_output_identity_for_lexical_captures() {
        let (mut g, id) = fixture(None, [false, false]);
        let y = g.node(id).outputs()[0].unwrap();
        let condition = g.create_value(DataType::Bool, static_shape([]));
        g.add_input(condition);
        let out = g.create_value(DataType::Float32, g.value(y).shape().to_vec());
        let owner = g.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![out]));
        g.add_output(out);
        let mut body = Graph::new();
        let capture =
            body.create_named_value("result", DataType::Float32, g.value(y).shape().to_vec());
        body.add_output(capture);
        g.set_subgraph(owner, "then_branch", body);
        let captured = g.captured_inputs_by_node();
        Expand.run(&mut g, &PassContext::default()).unwrap();
        assert_eq!(g.captured_inputs_by_node(), captured);
        assert_eq!(g.value(y).producer(), Some(id));
    }
}
