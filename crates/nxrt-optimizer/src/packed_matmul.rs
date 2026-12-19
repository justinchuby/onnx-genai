//! Provider-selected dense projections over packed and half-precision weights.

use std::collections::BTreeMap;

use nxrt_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, RUNTIME_DOMAIN, ValueId, WeightRef,
    dequantize_packed::{Format, Metadata},
    graph_rewrite::ClosedReplacement,
    packed_matmul,
    pattern::MatchSession,
};

use crate::{OptimizationPass, PassContext, Result};
use nxrt_ir::packed_arithmetic::ActivationArithmetic;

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

    fn closed_replacements(&self, graph: &Graph) -> Result<Vec<ClosedReplacement>> {
        let captured = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let mut proposals = Vec::new();
        for source in graph.nodes().values() {
            if !((source.is_default_domain() && source.op_type == "MatMul")
                || packed_matmul::is_transposed_gemm(graph, source))
            {
                continue;
            }
            let Some((mut removed, replacement)) = projection(graph, source, &captured) else {
                continue;
            };
            if !(self.accepts)(&replacement) {
                continue;
            }
            removed.push(source.id());
            proposals.push(ClosedReplacement {
                source_nodes: removed,
                replacement,
            });
        }
        Ok(proposals)
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let captured = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let anchors: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                (node.is_default_domain() && node.op_type == "MatMul"
                    || packed_matmul::is_transposed_gemm(graph, node))
                .then_some(id)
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
            graph.ensure_opset_import(RUNTIME_DOMAIN, 1);
        }
        Ok(())
    }
}

pub(crate) fn projection(
    graph: &Graph,
    source: &Node,
    captured: &std::collections::HashSet<nxrt_ir::ValueId>,
) -> Option<(Vec<NodeId>, Node)> {
    let (removed, replacement) = if let Ok(pattern) =
        packed_matmul::PackedMatMul::recognize_dynamic(graph, source, captured, |name| {
            Format::parse(name).map(Format::block)
        }) {
        let decode = graph.node(*pattern.removed.last().expect("recognizer includes decode"));
        // Runtime PackedMatMul kernels implement float32 activations only;
        // leave a declared integer arithmetic unfused so placement refuses it.
        if pattern
            .declared_arithmetic
            .is_some_and(|declared| declared != ActivationArithmetic::Float32)
        {
            return None;
        }
        let mut replacement = source.clone();
        replacement.set_domain(RUNTIME_DOMAIN);
        replacement.op_type = packed_matmul::OP.into();
        replacement.version = Some(1);
        replacement.set_inputs(vec![Some(pattern.activation), Some(pattern.weight)]);
        replacement.attributes = decode.attributes.clone();
        replacement
            .attributes
            .retain(|name, _| !nxrt_ir::packed_arithmetic::is_attribute(name));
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
    let view = graph.node(graph.value(matrix).producer()?);
    if !view.is_default_domain()
        || view.op_type != "Reshape"
        || !view.overload.is_empty()
        || view.has_runtime_artifact()
        || view.outputs() != [Some(matrix)]
        || !view
            .attributes
            .iter()
            .all(|(key, value)| key == "allowzero" && matches!(value.as_int(), Some(0 | 1)))
    {
        return None;
    }
    let [Some(vector), Some(shape)] = view.inputs() else {
        return None;
    };
    let value = graph.value(*vector);
    if value.dtype() != DataType::Float32
        || value.tensor_shape()?.as_slice() != [Dim::Static(depth)]
        || !graph.is_constant_initializer(*shape)
    {
        return None;
    }
    let WeightRef::Inline(target) = graph.initializers().get(shape)? else {
        return None;
    };
    if target.dtype != DataType::Int64
        || target.dims != [2]
        || nxrt_ir::read_vec_le::<i64>(&target.data).ok()? != [1, i64::try_from(depth).ok()?]
    {
        return None;
    }
    Some((view.id(), *vector))
}

fn is_unit_swish(graph: &Graph, node: &Node) -> bool {
    node.is_default_domain()
        && node.op_type == "Swish"
        && graph.effective_opset(node).is_some_and(|opset| opset >= 24)
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
        && node.attributes.iter().all(|(name, attr)| {
            name == "alpha" && matches!(attr, Attribute::Float(value) if *value == 1.0)
        })
}

fn projection_geometry(node: &Node) -> Option<([usize; 2], DataType)> {
    if node.op_type == packed_matmul::HALF_OP {
        return packed_matmul::half_metadata(node).ok();
    }
    let metadata = Metadata::from_node(node).ok()?;
    let &[width, depth] = metadata.shape() else {
        return None;
    };
    (metadata.format() == Format::Q8_0 && metadata.dtype() == DataType::Float32)
        .then_some(([width, depth], DataType::Uint8))
}

fn sigmoid_product_mean(
    graph: &Graph,
    projected: ValueId,
    activation: ValueId,
    width: i64,
) -> Option<([NodeId; 4], ValueId, i64)> {
    let next = |value, name, since| {
        let users = graph.consumers(value);
        let [id] = users.as_slice() else { return None };
        let node = graph.node(*id);
        (node.is_default_domain()
            && node.op_type == name
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && graph
                .effective_opset(node)
                .is_some_and(|opset| opset >= since))
        .then_some(node)
    };
    let sigmoid = next(projected, "Sigmoid", 13)?;
    let [Some(gates)] = sigmoid.outputs() else {
        return None;
    };
    if sigmoid.inputs() != [Some(projected)] || !sigmoid.attributes.is_empty() {
        return None;
    }
    let mul = next(*gates, "Mul", 13)?;
    let [Some(product)] = mul.outputs() else {
        return None;
    };
    if !mul.attributes.is_empty()
        || ![
            [Some(*gates), Some(activation)],
            [Some(activation), Some(*gates)],
        ]
        .iter()
        .any(|inputs| mul.inputs() == inputs)
        || graph.value(projected).tensor_shape()? != graph.value(activation).tensor_shape()?
    {
        return None;
    }
    let reshape = next(*product, "Reshape", 14)?;
    let [Some(input), Some(shape)] = reshape.inputs() else {
        return None;
    };
    let [Some(grouped)] = reshape.outputs() else {
        return None;
    };
    if input != product
        || !reshape
            .attributes
            .iter()
            .all(|(name, attr)| name == "allowzero" && attr.as_int() == Some(0))
    {
        return None;
    }
    let literal = |value| {
        if !graph.is_constant_initializer(value) {
            return None;
        }
        let WeightRef::Inline(data) = graph.initializers().get(&value)? else {
            return None;
        };
        if data.dtype != DataType::Int64 || data.dims.len() != 1 {
            return None;
        }
        let values = nxrt_ir::read_vec_le::<i64>(&data.data).ok()?;
        (data.dims == [values.len()]).then_some(values)
    };
    let target = literal(*shape)?;
    let [prefix @ .., groups, channels] = target.as_slice() else {
        return None;
    };
    if *groups <= 1
        || *channels <= 0
        || groups.checked_mul(*channels)? != width
        || prefix.len() + 1 != graph.value(activation).tensor_shape()?.len()
        || prefix.iter().any(|&extent| extent != 0)
    {
        return None;
    }
    let mean = next(*grouped, "ReduceMean", 18)?;
    let [Some(input), Some(axes)] = mean.inputs() else {
        return None;
    };
    let [Some(output)] = mean.outputs() else {
        return None;
    };
    let axes = literal(*axes)?;
    if input != grouped
        || !(axes == [-2] || axes == [prefix.len() as i64])
        || mean.attr("keepdims").and_then(Attribute::as_int) != Some(0)
        || !mean.attributes.iter().all(|(name, attr)| {
            name == "keepdims"
                || name == "noop_with_empty_axes" && matches!(attr.as_int(), Some(0 | 1))
        })
        || [*gates, *product, *grouped, *output]
            .iter()
            .any(|&id| graph.value(id).dtype() != DataType::Float32)
    {
        return None;
    }
    Some((
        [sigmoid.id(), mul.id(), reshape.id(), mean.id()],
        *output,
        *groups,
    ))
}

fn slice_swish_chain(
    graph: &Graph,
    captured: &std::collections::HashSet<ValueId>,
    second: &Node,
) -> Option<ClosedReplacement> {
    let producer = |value| graph.value(value).producer().map(|id| graph.node(id));
    let standard = |node: &Node, op| {
        node.is_default_domain()
            && node.op_type == op
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && node.attributes.is_empty()
    };
    let (second_nodes, second_packed) = projection(graph, second, captured)?;
    let ([Some(activated), Some(second_bank)], [Some(output)]) =
        (second_packed.inputs(), second_packed.outputs())
    else {
        return None;
    };
    let swish = producer(*activated)?;
    let [Some(divided)] = swish.inputs() else {
        return None;
    };
    if !is_unit_swish(graph, swish) || swish.outputs() != [Some(*activated)] {
        return None;
    }
    let divide = producer(*divided)?;
    let [Some(sliced), Some(divisor)] = divide.inputs() else {
        return None;
    };
    if !standard(divide, "Div")
        || divide.outputs() != [Some(*divided)]
        || !graph.is_constant_initializer(*divisor)
    {
        return None;
    }
    let WeightRef::Inline(divisor) = graph.initializers().get(divisor)? else {
        return None;
    };
    let [divisor_value]: [f32; 1] = nxrt_ir::read_vec_le::<f32>(&divisor.data)
        .ok()?
        .try_into()
        .ok()?;
    if divisor.dtype != DataType::Float32
        || !matches!(divisor.dims.as_slice(), [] | [1])
        || !divisor_value.is_finite()
        || divisor_value <= 0.0
    {
        return None;
    }
    let slice = producer(*sliced)?;
    let [
        Some(projected),
        Some(start),
        Some(end),
        Some(axis),
        steps @ ..,
    ] = slice.inputs()
    else {
        return None;
    };
    if !standard(slice, "Slice")
        || slice.outputs() != [Some(*sliced)]
        || graph.effective_opset(slice).is_none_or(|opset| opset < 10)
    {
        return None;
    }
    let literal = |value| {
        let info = graph.value(value);
        if !matches!(info.dtype(), DataType::Int64 | DataType::Int32)
            || info.tensor_shape()?.as_slice() != [Dim::Static(1)]
        {
            return None;
        }
        crate::quantized_grouped::literal(graph, &PassContext::new(), value)
    };
    let [start]: [i64; 1] = literal(*start)?.try_into().ok()?;
    let [end]: [i64; 1] = literal(*end)?.try_into().ok()?;
    let [axis]: [i64; 1] = literal(*axis)?.try_into().ok()?;
    let rank = i64::try_from(graph.value(*projected).tensor_shape()?.len()).ok()?;
    if !matches!(steps, [] | [None] | [Some(_)])
        || matches!(steps, [Some(step)] if literal(*step).as_deref() != Some(&[1]))
        || (axis != -1 && axis != rank - 1)
        || start < 0
        || end <= start
    {
        return None;
    }
    let first = producer(*projected)?;
    let (first_nodes, first_packed) = projection(graph, first, captured)?;
    let [Some(activation), Some(first_bank)] = first_packed.inputs() else {
        return None;
    };
    let ([first_width, depth], first_dtype) = projection_geometry(&first_packed)?;
    let ([down_width, middle], down_dtype) = projection_geometry(&second_packed)?;
    let (first_width, depth, middle, down_width) = (
        i64::try_from(first_width).ok()?,
        i64::try_from(depth).ok()?,
        i64::try_from(middle).ok()?,
        i64::try_from(down_width).ok()?,
    );
    if end > first_width
        || end - start != middle
        || [*first_bank, *second_bank]
            .iter()
            .any(|&id| graph.value(id).producer().is_some())
        || [*projected, *sliced, *divided, *activated]
            .iter()
            .any(|&id| graph.value(id).dtype() != DataType::Float32)
    {
        return None;
    }
    let mut fused = Node::new(
        second.id(),
        packed_matmul::PARALLEL_OP,
        vec![Some(*activation), Some(*first_bank), Some(*second_bank)],
        vec![*projected, *output],
    );
    fused.set_domain(RUNTIME_DOMAIN);
    fused.version = Some(1);
    fused
        .attributes
        .insert("depth".into(), Attribute::Int(depth));
    fused
        .attributes
        .insert("widths".into(), Attribute::Ints(vec![first_width]));
    fused.attributes.insert(
        "weight_dtypes".into(),
        Attribute::Ints(vec![first_dtype as i64]),
    );
    fused.attributes.insert(
        "slice_swish".into(),
        Attribute::Ints(vec![start, middle, down_width, down_dtype as i64]),
    );
    fused
        .attributes
        .insert("divisor".into(), Attribute::Float(divisor_value));
    let mut source_nodes = first_nodes;
    source_nodes.extend(second_nodes);
    source_nodes.extend([first.id(), slice.id(), divide.id(), swish.id(), second.id()]);
    source_nodes.sort_unstable();
    source_nodes.dedup();
    Some(ClosedReplacement {
        source_nodes,
        replacement: fused,
    })
}

type Sibling = (Vec<NodeId>, ValueId, ValueId, usize, DataType);

#[allow(clippy::too_many_arguments)]
fn extend_swiglu(
    graph: &Graph,
    captured: &std::collections::HashSet<ValueId>,
    siblings: &[Sibling],
    proposal: &ClosedReplacement,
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
            let [Some(activated)] = swish.outputs() else {
                continue;
            };
            if !swish.is_default_domain()
                || swish.op_type != "Swish"
                || swish.inputs() != [Some(*gate_value)]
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
                let ([Some(left), Some(right)], [Some(product)]) = (mul.inputs(), mul.outputs())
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
                        (packed.inputs(), packed.outputs())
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
                        || graph.value(*bank).producer().is_some()
                    {
                        continue;
                    }
                    let mut fused = proposal.replacement.clone();
                    fused.set_id(down.id());
                    fused.push_input(Some(*bank));
                    fused.set_outputs(
                        siblings
                            .iter()
                            .enumerate()
                            .filter(|(index, _)| *index != gate && *index != up)
                            .map(|(_, (_, _, value, _, _))| Some(*value))
                            .chain([Some(*output)])
                            .collect(),
                    );
                    fused.attributes.insert(
                        "swiglu".into(),
                        Attribute::Ints(vec![
                            i64::try_from(gate).ok()?,
                            i64::try_from(up).ok()?,
                            i64::try_from(down_width).ok()?,
                        ]),
                    );
                    let mut source_nodes = proposal.source_nodes.clone();
                    source_nodes.extend(down_nodes);
                    source_nodes.extend([swish.id(), mul.id(), down.id()]);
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

/// Extend each closed Slice-Swish mean with a projection using that exact
/// result. Keep the producer's outputs available to other consumers.
fn compose_parallel_projections(
    graph: &Graph,
    proposals: Vec<ClosedReplacement>,
    accepts: impl Fn(&Node) -> bool,
) -> Vec<ClosedReplacement> {
    let by_activation = proposals.iter().enumerate().fold(
        BTreeMap::<_, Vec<_>>::new(),
        |mut index, (slot, proposal)| {
            index
                .entry(proposal.replacement.inputs()[0])
                .or_default()
                .push(slot);
            index
        },
    );
    let mut composed = BTreeMap::new();
    let mut used = std::collections::HashSet::new();
    for (index, producer) in proposals.iter().enumerate() {
        if used.contains(&index) {
            continue;
        }
        let Ok(metadata) = packed_matmul::parallel_metadata(&producer.replacement) else {
            continue;
        };
        let Some(packed_matmul::ProjectionStage::SliceSwish(stage)) = metadata.stage else {
            continue;
        };
        if stage.mean_groups <= 1 {
            continue;
        }
        let Some(consumers) = by_activation.get(&producer.replacement.outputs()[1]) else {
            continue;
        };
        for &consumer_index in consumers {
            let consumer = &proposals[consumer_index];
            if consumer_index == index
                || used.contains(&consumer_index)
                || consumer
                    .replacement
                    .input_values()
                    .skip(1)
                    .any(|weight| graph.value(weight).producer().is_some())
            {
                continue;
            }
            let mut replacement = producer.replacement.clone();
            replacement.extend_inputs(consumer.replacement.inputs()[1..].iter().copied());
            replacement.extend_outputs(consumer.replacement.outputs().iter().copied());
            replacement.attributes.extend(
                consumer
                    .replacement
                    .attributes
                    .iter()
                    .map(|(name, value)| (format!("successor_{name}"), value.clone())),
            );
            if !accepts(&replacement) {
                continue;
            }
            let mut source_nodes = producer.source_nodes.clone();
            source_nodes.extend_from_slice(&consumer.source_nodes);
            used.extend([index, consumer_index]);
            composed.insert(
                index,
                ClosedReplacement {
                    source_nodes,
                    replacement,
                },
            );
            break;
        }
    }
    proposals
        .into_iter()
        .enumerate()
        .filter_map(|(index, proposal)| {
            composed
                .remove(&index)
                .or_else(|| (!used.contains(&index)).then_some(proposal))
        })
        .collect()
}

impl ParallelPackedMatMulFusion {
    pub(crate) fn independent_replacements(&self, graph: &Graph) -> Result<Vec<ClosedReplacement>> {
        let matcher = MatchSession::new(graph)?;
        let captured = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let mut by_activation = BTreeMap::<_, Vec<_>>::new();
        for source in graph.nodes().values() {
            let lowered = if source.domain() == RUNTIME_DOMAIN
                && matches!(
                    source.op_type.as_str(),
                    packed_matmul::OP | packed_matmul::HALF_OP
                ) {
                Some((Vec::new(), source.clone()))
            } else if source.is_default_domain() && source.op_type == "MatMul"
                || packed_matmul::is_transposed_gemm(graph, source)
            {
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
                (members, packed.inputs().to_vec(), width, depth, dtype)
            } else {
                let Some(matched) = crate::transpose_matmul::recognize(graph, source) else {
                    continue;
                };
                let (activation, weight) = (matched.left, matched.right);
                let Some([Dim::Static(width), Dim::Static(depth)]) =
                    graph.value(weight).tensor_shape().map(Vec::as_slice)
                else {
                    continue;
                };
                if graph
                    .value(activation)
                    .tensor_shape()
                    .and_then(|shape| shape.last())
                    != Some(&Dim::Static(*depth))
                {
                    continue;
                }
                (
                    vec![matched.transpose],
                    vec![Some(activation), Some(weight)],
                    *width,
                    *depth,
                    DataType::Float32,
                )
            };
            let [Some(activation), Some(weight)] = ports.as_slice() else {
                continue;
            };
            let [Some(output)] = source.outputs() else {
                continue;
            };
            let mut weight = *weight;
            if dtype == DataType::Float32
                && let Some((view, vector)) = single_row_weight_view(graph, weight, width, depth)
            {
                members.push(view);
                weight = vector;
            }
            if graph.value(weight).producer().is_some() || source.has_runtime_artifact() {
                continue;
            }
            members.push(source.id());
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
                fused.set_domain(RUNTIME_DOMAIN);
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
                let proposal = ClosedReplacement {
                    source_nodes: members,
                    replacement: fused,
                };
                if let Some(chain) = extend_swiglu(
                    graph,
                    &captured,
                    siblings,
                    &proposal,
                    &matcher,
                    self.accepts,
                    &parallel_inputs,
                ) {
                    return Some(chain);
                }
                (matcher
                    .first_escaping_use(&proposal.source_nodes, &outputs)
                    .is_none()
                    && (self.accepts)(&proposal.replacement))
                .then_some(proposal)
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
        let mut taken: std::collections::HashSet<_> = proposals
            .iter()
            .flat_map(|proposal| proposal.source_nodes.iter().copied())
            .collect();
        for node in graph.nodes().values().filter(|node| {
            node.is_default_domain() && node.op_type == "MatMul"
                || packed_matmul::is_transposed_gemm(graph, node)
        }) {
            if taken.contains(&node.id()) {
                continue;
            }
            let Some(mut chain) = slice_swish_chain(graph, &captured, node) else {
                continue;
            };
            let node = &chain.replacement;
            if let (Some(projected), Some(activation), Some([_, _, width, _])) = (
                node.outputs()[1],
                node.inputs()[0],
                node.attr("slice_swish").and_then(Attribute::as_ints),
            ) && let Some((tail, output, groups)) =
                sigmoid_product_mean(graph, projected, activation, *width)
            {
                let mut extended = ClosedReplacement {
                    source_nodes: chain.source_nodes.clone(),
                    replacement: node.clone(),
                };
                extended.source_nodes.extend(tail);
                extended.replacement.set_id(tail[3]);
                extended.replacement.set_output(1, Some(output));
                extended
                    .replacement
                    .attributes
                    .insert("sigmoid_mean_groups".into(), Attribute::Int(groups));
                let visible: Vec<_> = extended.replacement.output_values().collect();
                if extended.source_nodes.iter().all(|id| !taken.contains(id))
                    && matcher
                        .first_escaping_use(&extended.source_nodes, &visible)
                        .is_none()
                    && (self.accepts)(&extended.replacement)
                {
                    chain = extended;
                }
            }
            let visible: Vec<_> = chain.replacement.output_values().collect();
            if chain.source_nodes.iter().all(|id| !taken.contains(id))
                && matcher
                    .first_escaping_use(&chain.source_nodes, &visible)
                    .is_none()
                && (self.accepts)(&chain.replacement)
            {
                taken.extend(chain.source_nodes.iter().copied());
                proposals.push(chain);
            }
        }
        Ok(proposals)
    }
}

impl OptimizationPass for ParallelPackedMatMulFusion {
    fn name(&self) -> &str {
        "ParallelPackedMatMulFusion"
    }

    fn closed_replacements(&self, graph: &Graph) -> Result<Vec<ClosedReplacement>> {
        Ok(compose_parallel_projections(
            graph,
            self.independent_replacements(graph)?,
            self.accepts,
        ))
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        for ClosedReplacement {
            source_nodes,
            replacement,
        } in self.closed_replacements(graph)?
        {
            let root = replacement.id();
            graph.replace_node(root, replacement);
            graph.remove_nodes(
                &source_nodes
                    .into_iter()
                    .filter(|&id| id != root)
                    .collect::<Vec<_>>(),
            );
            graph.ensure_opset_import(RUNTIME_DOMAIN, 1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, DataType, Dim};

    fn projection(escaped: Option<&str>, extra_consumer: bool) -> Graph {
        let shape = |dims: &[usize]| dims.iter().copied().map(Dim::Static).collect();
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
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
    fn parallel_projection_keeps_the_transpose_that_supplies_its_activation() {
        use nxrt_ir::static_shape;
        let mut graph = projection(None, false);
        let [activation, packed] = graph.inputs().try_into().unwrap();
        let packed_output = graph.outputs()[0];
        let square = static_shape([32, 32]);
        let dense = graph.create_named_value("dense", DataType::Float32, square.clone());
        graph.set_inputs(vec![dense, packed]);
        graph.value_mut(activation).set_shape(square.clone());
        graph
            .value_mut(packed_output)
            .set_shape(static_shape([32, 2]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(dense)],
            vec![activation],
        ));
        let output = graph.create_named_value("dense_y", DataType::Float32, square);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(activation), Some(activation)],
            vec![output],
        ));
        graph.validate().unwrap();

        // Both siblings read the transpose. Removing it would leave the
        // parallel projection with an input whose producer no longer exists.
        let pass = ParallelPackedMatMulFusion::selecting(|_| true);
        assert!(pass.closed_replacements(&graph).unwrap().is_empty());
    }

    #[test]
    fn parallel_projection_pairs_packed_and_dense_transposed_weights() {
        use nxrt_ir::static_shape;
        let mut graph = projection(None, false);
        let [activation, packed] = graph.inputs().try_into().unwrap();
        let packed_output = graph.outputs()[0];

        let dense = graph.create_named_value("dense", DataType::Float32, static_shape([3, 32]));
        graph.add_input(dense);
        let transposed = graph.create_value(DataType::Float32, static_shape([32, 3]));
        let output = graph.create_named_value("dense_y", DataType::Float32, static_shape([1, 3]));
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(dense)],
            vec![transposed],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(activation), Some(transposed)],
            vec![output],
        ));

        let pass = ParallelPackedMatMulFusion::selecting(|_| true);
        let proposals = pass.closed_replacements(&graph).unwrap();
        let [proposal] = proposals.as_slice() else {
            panic!("expected one mixed packed/dense projection");
        };
        assert_eq!(proposal.source_nodes.len(), 5);
        let fused = &proposal.replacement;
        assert_eq!(
            fused.inputs(),
            [Some(activation), Some(packed), Some(dense)]
        );
        assert_eq!(fused.outputs(), [Some(packed_output), Some(output)]);
        let metadata = packed_matmul::parallel_metadata(fused).unwrap();
        assert_eq!(metadata.output_widths().collect::<Vec<_>>(), [2, 3]);

        graph.add_output(transposed);
        assert!(pass.closed_replacements(&graph).unwrap().is_empty());
    }

    #[test]
    fn slice_swish_chain_preserves_the_first_projection_output() {
        use nxrt_ir::{TensorData, static_shape};
        use std::sync::Arc;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let input = graph.create_value(DataType::Float32, static_shape([1, 64]));
        graph.add_input(input);
        let add_projection = |graph: &mut Graph, input, width: usize, dtype| {
            let depth = graph.value(input).tensor_shape().unwrap()[1]
                .as_static()
                .unwrap();
            let packed = dtype == DataType::Uint8;
            let wire = if packed {
                static_shape([width * (depth / 32) * 34])
            } else {
                static_shape([width, depth])
            };
            let weight = graph.create_value(dtype, wire);
            graph.add_input(weight);
            let decoded = graph.create_value(DataType::Float32, static_shape([width, depth]));
            let rhs = graph.create_value(DataType::Float32, static_shape([depth, width]));
            let output = graph.create_value(DataType::Float32, static_shape([1, width]));
            let op = if packed { "DequantizePacked" } else { "Cast" };
            let mut decode = Node::new(NodeId(0), op, vec![Some(weight)], vec![decoded]);
            if packed {
                decode
                    .attributes
                    .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
                decode.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(vec![width as i64, depth as i64]),
                );
            } else {
                decode
                    .attributes
                    .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
            }
            graph.insert_node(decode);
            graph.insert_node(Node::new(
                NodeId(0),
                "Transpose",
                vec![Some(decoded)],
                vec![rhs],
            ));
            graph.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(input), Some(rhs)],
                vec![output],
            ));
            output
        };
        let first = add_projection(&mut graph, input, 64, DataType::Uint8);
        let axis = |graph: &mut Graph, value: i64| {
            let id = graph.create_value(DataType::Int64, static_shape([1]));
            graph.set_initializer(
                id,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    value.to_le_bytes().to_vec(),
                ))),
            );
            id
        };
        let start = axis(&mut graph, 16);
        let end = axis(&mut graph, 48);
        let last = axis(&mut graph, -1);
        let slice = graph.create_value(DataType::Float32, static_shape([1, 32]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Slice",
            vec![Some(first), Some(start), Some(end), Some(last)],
            vec![slice],
        ));
        let divisor = graph.create_value(DataType::Float32, static_shape([]));
        graph.set_initializer(
            divisor,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![],
                3.0f32.to_le_bytes().to_vec(),
            ))),
        );
        let divided = graph.create_value(DataType::Float32, static_shape([1, 32]));
        let activated = graph.create_value(DataType::Float32, static_shape([1, 32]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Div",
            vec![Some(slice), Some(divisor)],
            vec![divided],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Swish",
            vec![Some(divided)],
            vec![activated],
        ));
        let second = add_projection(&mut graph, activated, 64, DataType::BFloat16);
        graph.set_outputs(vec![first, second]);
        let pass = ParallelPackedMatMulFusion::selecting(|_| true);
        let proposals = pass.closed_replacements(&graph).unwrap();
        assert_eq!(proposals.len(), 1);
        assert_eq!(proposals[0].source_nodes.len(), 9);
        let fused = &proposals[0].replacement;
        let metadata = packed_matmul::parallel_metadata(fused).unwrap();
        assert_eq!(metadata.output_widths().collect::<Vec<_>>(), [64, 64]);
        assert_eq!(metadata.stage.unwrap().down_dtype(), DataType::BFloat16);
        assert_eq!(fused.output_values().collect::<Vec<_>>(), [first, second]);

        let gate = graph.create_value(DataType::Float32, static_shape([1, 64]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Sigmoid",
            vec![Some(second)],
            vec![gate],
        ));
        let product = graph.create_value(DataType::Float32, static_shape([1, 64]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(gate), Some(input)],
            vec![product],
        ));
        let shape = graph.create_value(DataType::Int64, static_shape([3]));
        graph.set_initializer(
            shape,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![3],
                [0i64, 2, 32]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            ))),
        );
        let groups = graph.create_value(DataType::Float32, static_shape([1, 2, 32]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(product), Some(shape)],
            vec![groups],
        ));
        let axis = axis(&mut graph, -2);
        let output = graph.create_value(DataType::Float32, static_shape([1, 32]));
        let mut mean = Node::new(
            NodeId(0),
            "ReduceMean",
            vec![Some(groups), Some(axis)],
            vec![output],
        );
        mean.attributes.insert("keepdims".into(), Attribute::Int(0));
        graph.insert_node(mean);
        graph.set_outputs(vec![first, output]);
        let proposals = pass.closed_replacements(&graph).unwrap();
        assert_eq!(proposals.len(), 1);
        assert_eq!(proposals[0].source_nodes.len(), 13);
        let fused = &proposals[0].replacement;
        let metadata = packed_matmul::parallel_metadata(fused).unwrap();
        assert_eq!(metadata.output_widths().collect::<Vec<_>>(), [64, 32]);
        assert_eq!(fused.output_values().collect::<Vec<_>>(), [first, output]);

        let mut escaped = graph.clone();
        escaped.add_output(activated);
        assert!(pass.closed_replacements(&escaped).unwrap().is_empty());

        let left = add_projection(&mut graph, output, 64, DataType::Uint8);
        let right = add_projection(&mut graph, output, 32, DataType::BFloat16);
        graph.set_outputs(vec![first, output, left, right]);
        let claims = pass.closed_replacements(&graph).unwrap();
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].source_nodes.len(), graph.num_nodes());
        pass.run(&mut graph, &PassContext::new()).unwrap();
        let order = graph.topological_order().unwrap();
        assert_eq!(order.len(), 1);
        let fused = graph.node(order[0]);
        assert_eq!(
            fused.output_values().collect::<Vec<_>>(),
            [first, output, left, right]
        );
        let metadata = packed_matmul::parallel_metadata(fused).unwrap();
        let successor = packed_matmul::parallel_successor(fused, &metadata)
            .unwrap()
            .unwrap();
        assert_eq!(successor.depth, 32);
        assert_eq!(successor.output_widths().collect::<Vec<_>>(), [64, 32]);
    }

    #[test]
    fn parallel_projection_combines_the_tail_only_when_admitted() {
        let mut graph = Graph::new();
        graph.set_opset_import(RUNTIME_DOMAIN, 1);
        use nxrt_ir::static_shape as shape;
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
            op.set_domain(RUNTIME_DOMAIN);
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
        assert_eq!(full[0].replacement.outputs().len(), 5);

        let limited = ParallelPackedMatMulFusion::selecting(|op| op.outputs().len() <= 4)
            .closed_replacements(&graph)
            .unwrap();
        assert_eq!(limited.len(), 1);
        assert_eq!(limited[0].source_nodes.len(), 4);
        assert_eq!(limited[0].replacement.outputs().len(), 4);
    }

    #[test]
    fn packed_projection_accepts_gemm_with_transposed_rhs() {
        for escaped in [None, Some("decoded")] {
            let mut graph = projection(escaped, false);
            let matmul = graph
                .nodes()
                .values()
                .find(|node| node.op_type == "MatMul")
                .unwrap();
            let mut gemm = matmul.clone();
            let transpose = graph.value(matmul.inputs()[1].unwrap()).producer().unwrap();
            gemm.op_type = "Gemm".into();
            gemm.set_input(1, graph.node(transpose).inputs()[0]);
            gemm.attributes.insert("transB".into(), Attribute::Int(1));
            graph.replace_node(gemm.id(), gemm);
            graph.remove_node(transpose);
            PackedMatMulFusion::selecting(|_| true)
                .run(&mut graph, &PassContext::new())
                .unwrap();
            graph.validate().unwrap();
            let fused = graph
                .nodes()
                .values()
                .find(|node| node.op_type == packed_matmul::OP);
            assert_eq!(fused.is_some(), escaped.is_none());
            if let Some(fused) = fused {
                assert!(fused.attr("transB").is_none());
                assert_eq!(graph.nodes().len(), 1);
            }
        }
    }

    #[test]
    fn selected_packed_matmul_rewrites_dynamic_weights_only_when_private() {
        let mut graph = projection(None, false);
        let matmul = graph
            .nodes()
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
        let boundary = (graph.inputs().to_vec(), graph.outputs().to_vec());
        PackedMatMulFusion::selecting(|_| true)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(
            (graph.inputs().to_vec(), graph.outputs().to_vec()),
            boundary
        );
        assert_eq!(graph.nodes().len(), 1);
        assert_eq!(
            graph.nodes().values().next().unwrap().op_type,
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
                    .nodes()
                    .values()
                    .any(|node| node.op_type == "DequantizePacked")
            );
            assert!(
                !graph
                    .nodes()
                    .values()
                    .any(|node| node.op_type == packed_matmul::OP)
            );
        }

        for op in ["DequantizePacked", "Transpose", "MatMul"] {
            let mut graph = projection(None, false);
            let id = graph
                .nodes()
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
                    .nodes()
                    .values()
                    .any(|node| node.op_type == packed_matmul::OP)
            );
        }
    }

    #[test]
    fn packed_matmul_declines_declared_integer_arithmetic_and_strips_float32() {
        for (arithmetic, layout, fused) in [("float32", 1, true), ("q8_0", 2, false)] {
            let mut graph = projection(None, false);
            let decode = graph
                .nodes()
                .iter()
                .find_map(|(id, node)| (node.op_type == "DequantizePacked").then_some(id))
                .unwrap();
            let mut decode_node = graph.node_mut(decode);
            let attributes = decode_node.attributes_mut();
            attributes.insert(
                "activation_arithmetic".into(),
                Attribute::String(arithmetic.as_bytes().to_vec()),
            );
            attributes.insert("block_layout_version".into(), Attribute::Int(layout));
            PackedMatMulFusion::selecting(|_| true)
                .run(&mut graph, &PassContext::new())
                .unwrap();
            let replacement = graph
                .nodes()
                .values()
                .find(|node| node.op_type == packed_matmul::OP);
            assert_eq!(replacement.is_some(), fused, "{arithmetic}");
            if let Some(node) = replacement {
                assert!(
                    !node
                        .attributes
                        .keys()
                        .any(|name| nxrt_ir::packed_arithmetic::is_attribute(name)),
                    "runtime PackedMatMul must not carry projection arithmetic tags"
                );
            } else {
                assert!(
                    graph
                        .nodes()
                        .values()
                        .any(|node| node.op_type == "DequantizePacked")
                );
            }
        }
    }
}
