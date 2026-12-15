//! Bias-free FLOAT split-bank expert dispatch from standard opset-29 grouped projections.
//! Keep the standard full-axis Softmax materialized: TopK must rank its rounded
//! probabilities, not its logits (distinct logits can round to the same probability).

use super::*;

use onnx_runtime_ir::routed_moe::softmax_first::{DispatchGeometry, OP};

pub struct Fusion {
    admit: fn(DispatchGeometry<Dim>, [&BankEncoding; 2]) -> bool,
    preserve_placeable_projections: bool,
}
impl Fusion {
    /// Targets declare physical resource/launch admission; the shared matcher
    /// always validates logical geometry before consulting this capability.
    /// Symbolic tokens require an explicit backend capability; accepting them
    /// qualifies the topology, never a whole-batch workspace capacity.
    pub fn new(admit: fn(DispatchGeometry<Dim>, [&BankEncoding; 2]) -> bool) -> Self {
        Self {
            admit,
            preserve_placeable_projections: false,
        }
    }

    /// Keep a fully matched standard region when both original projections
    /// export exact no-routing expert programs. This preserves the full-axis
    /// activation and ordered combine for independently configured placement;
    /// it does not certify target support or reserve execution resources.
    pub fn preserve_placeable_projections(mut self) -> Self {
        self.preserve_placeable_projections = true;
        self
    }
}

impl OptimizationPass for Fusion {
    fn name(&self) -> &str {
        "SoftmaxFirstMoeFusion"
    }

    fn run(&self, g: &mut Graph, ctx: &PassContext) -> Result<()> {
        if g.opset_imports()
            .get("")
            .or_else(|| g.opset_imports().get("ai.onnx"))
            != Some(&29)
        {
            return Ok(());
        }
        let order = g.topological_order().map_err(|error| vec![error])?;
        for &id in order.iter().rev() {
            let Some(root) = g.try_node(id).filter(|n| n.op_type == "ReduceSum") else {
                continue;
            };
            let Ok(Candidate {
                region,
                replacement,
                out,
                projections,
            }) = candidate(g, ctx, root, self.admit)
            else {
                continue;
            };
            let mut closed: Vec<_> = order
                .iter()
                .rev()
                .copied()
                .filter(|n| region.contains(n))
                .collect();
            if MatchSession::new(g)?
                .first_escaping_use(&closed, &[out])
                .is_some()
            {
                continue;
            }
            if self.preserve_placeable_projections {
                use onnx_runtime_ir::routed_moe::expert_body::ExpertTensorProgram;
                let placeable = |id| {
                    let projection = g.node(id);
                    match projection.op_type.as_str() {
                        onnx_runtime_ir::quantized_grouped::OP => {
                            ExpertTensorProgram::from_affine_projection(g, projection).is_ok()
                        }
                        onnx_runtime_ir::quantized_grouped::PACKED_OP => {
                            ExpertTensorProgram::from_packed_projection(g, projection).is_ok()
                        }
                        _ => false,
                    }
                };
                // Rejection keeps the existing native fusion; no weaker
                // approximation of source geometry is used for placement.
                let first_placeable = placeable(projections[0]);
                let down_placeable = placeable(projections[1]);
                if first_placeable && down_placeable {
                    continue;
                }
            }
            closed.retain(|&n| n != id);
            g.replace_node(id, replacement);
            g.remove_nodes(&closed);
        }
        Ok(())
    }
}

fn producer<'a>(g: &'a Graph, v: ValueId, op: &str) -> std::result::Result<&'a Node, &'static str> {
    let n = g
        .value(v)
        .producer()
        .and_then(|id| g.try_node(id))
        .ok_or("missing producer")?;
    if n.op_type != op
        || !n.is_default_domain()
        || !n.overload.is_empty()
        || n.version.is_some_and(|v| v != 29)
    {
        return Err("unexpected operator, domain or version");
    }
    Ok(n)
}

fn axis(n: &Node, rank: i64, target: i64, default: Option<i64>) -> bool {
    let value = match n.attr("axis") {
        Some(a) => a.as_int(),
        None => default,
    };
    matches!(value, Some(a) if a == target || a == target - rank)
}

struct Candidate {
    region: HashSet<NodeId>,
    replacement: Node,
    out: ValueId,
    projections: [NodeId; 2],
}

fn candidate(
    g: &Graph,
    ctx: &PassContext,
    root: &Node,
    admit: fn(DispatchGeometry<Dim>, [&BankEncoding; 2]) -> bool,
) -> std::result::Result<Candidate, &'static str> {
    require(root, "ReduceSum", &[("keepdims", 0)])?;
    let [Some(out)] = root.outputs() else {
        return Err("expected one combined output");
    };
    let [weighted, sum_axis] = inputs(root)?;
    let dims = |v| g.value(v).tensor_shape().and_then(|s| as_static_shape(s));
    let eq = |v, expected: &[i64]| {
        g.value(v).dtype() == DataType::Int64
            && dims(v).as_deref() == Some(&[expected.len()])
            && literal(g, ctx, v).as_deref() == Some(expected)
    };
    let float = |v| g.value(v).dtype() == DataType::Float32;
    let mut region = HashSet::from([root.id()]);
    let mut get = |v, op| {
        let n = producer(g, v, op)?;
        region.insert(n.id());
        Ok::<_, &'static str>(n)
    };
    let [down, routing3] = inputs(get(weighted, "Mul")?)?;
    let expand = get(routing3, "Unsqueeze")?;
    require(expand, "Unsqueeze", &[])?;
    let [routing, route_axis] = inputs(expand)?;
    let strip_cast = |v, n: &Node| {
        require(n, "Cast", &[("to", 1)])?;
        let [source] = inputs(n)?;
        if !float(v)
            || !float(source)
            || g.value(v).tensor_shape() != g.value(source).tensor_shape()
        {
            return Err("routing and activation casts must preserve FLOAT");
        }
        Ok(source)
    };
    let without_cast = |v| {
        if g.value(v)
            .producer()
            .and_then(|id| g.try_node(id))
            .is_some_and(|n| n.op_type == "Cast")
        {
            strip_cast(v, producer(g, v, "Cast")?)
        } else {
            Ok(v)
        }
    };
    let routing = if without_cast(routing)? != routing {
        strip_cast(routing, get(routing, "Cast")?)?
    } else {
        routing
    };
    let top = get(routing, "TopK")?;
    let [Some(weights), Some(selected)] = top.outputs() else {
        return Err("expected TopK values and indices");
    };
    let default_one = |key| top.attr(key).is_none_or(|a| a.as_int() == Some(1));
    if *weights != routing
        || !axis(top, 2, 1, Some(-1))
        || !default_one("sorted")
        || !default_one("largest")
        || top
            .attributes
            .keys()
            .any(|key| !matches!(key.as_str(), "axis" | "sorted" | "largest"))
    {
        return Err("expected largest, sorted TopK over the full expert axis");
    }
    let [probabilities, kv] = inputs(top)?;
    let [tokens, Dim::Static(experts)] = g
        .value(probabilities)
        .tensor_shape()
        .ok_or("expected known router rank")?
        .as_slice()
    else {
        return Err("TopK probabilities must be [tokens, static experts]");
    };
    let (tokens, experts) = (*tokens, *experts);
    let e = i64::try_from(experts).map_err(|_| "expert count exceeds INT64")?;
    // Expert-axis-preserving router reshapes may be surrounded by identity FLOAT casts.
    // These nodes remain live, preserving the exact values read by the standard TopK.
    let prob_source = without_cast(probabilities)?;
    let source = if let Ok(reshape) = producer(g, prob_source, "Reshape") {
        require(reshape, "Reshape", &[])?;
        let [source, shape] = inputs(reshape)?;
        if !eq(shape, &[-1, e]) {
            return Err("router reshape must preserve the expert axis");
        }
        without_cast(source)?
    } else {
        prob_source
    };
    let softmax = producer(g, source, "Softmax")?;
    let [logits] = inputs(softmax)?;
    let sd = g
        .value(source)
        .tensor_shape()
        .ok_or("expected known Softmax rank")?;
    let Some((&axis_width, leading)) = sd.split_last() else {
        return Err("missing Softmax expert axis");
    };
    if !(1..=2).contains(&leading.len())
        || axis_width != Dim::Static(experts)
        || row_product(leading) != Some(tokens)
        || !axis(softmax, sd.len() as i64, sd.len() as i64 - 1, Some(-1))
        || softmax.attributes.keys().any(|key| key != "axis")
        || g.value(logits).tensor_shape() != Some(sd)
        || !float(logits)
        || !float(source)
        || !float(probabilities)
    {
        return Err("router must use FLOAT Softmax over all experts before selection");
    }
    let down_reshape = get(down, "Reshape")?;
    require(down_reshape, "Reshape", &[])?;
    let [down_proj, down_shape] = inputs(down_reshape)?;
    let p2 = projection(g, down_proj)?;
    let act_reshape = get(p2.activation, "Reshape")?;
    require(act_reshape, "Reshape", &[])?;
    let [act, act_shape] = inputs(act_reshape)?;
    let select_reshape = get(p2.routes, "Reshape")?;
    require(select_reshape, "Reshape", &[])?;
    let [down_ids, select_shape] = inputs(select_reshape)?;

    // Match the explicit FLOAT SiLU arithmetic, including its rounding points.
    let activation = get(act, "Mul")?;
    require(activation, "Mul", &[])?;
    let [silu, up] = inputs(activation)?;
    let silu = if without_cast(silu)? != silu {
        strip_cast(silu, get(silu, "Cast")?)?
    } else {
        silu
    };
    let div = get(silu, "Div")?;
    require(div, "Div", &[])?;
    let [gate32, denom] = inputs(div)?;
    let add = get(denom, "Add")?;
    require(add, "Add", &[])?;
    let [one, exp] = inputs(add)?;
    let exponent = get(exp, "Exp")?;
    require(exponent, "Exp", &[])?;
    let [neg] = inputs(exponent)?;
    let negate = get(neg, "Neg")?;
    require(negate, "Neg", &[])?;
    let [neg_gate] = inputs(negate)?;
    let gate = if without_cast(gate32)? != gate32 {
        strip_cast(gate32, get(gate32, "Cast")?)?
    } else {
        gate32
    };
    let split = get(gate, "Split")?;
    let [Some(gate_out), Some(up_out)] = split.outputs() else {
        return Err("expected two Split outputs");
    };
    let [first_proj, split_sizes] = inputs(split)?;
    let p1 = projection(g, first_proj)?;
    let x = p1.activation;
    let h = p1.depth;
    let i = p2.depth;
    let inter2 = i.checked_mul(2).ok_or("split width overflows")?;
    let k = literal(g, ctx, kv)
        .and_then(|v| usize::try_from(*v.first()?).ok())
        .ok_or("expected static TopK K")?;
    let geometry = DispatchGeometry {
        tokens,
        k,
        experts,
        hidden: h,
        intermediate: i,
    };
    geometry
        .with_tokens(tokens.as_static().unwrap_or(1))
        .checked_routes()
        .ok_or("invalid logical expert geometry")?;
    if !admit(geometry, [&p1.encoding, &p2.encoding]) {
        return Err("target does not admit this token extent, resource layout or launch geometry");
    }
    let (kh, hh, ih) = (
        i64::try_from(k).map_err(|_| "TopK K exceeds INT64")?,
        i64::try_from(h).map_err(|_| "hidden exceeds INT64")?,
        i64::try_from(i).map_err(|_| "intermediate exceeds INT64")?,
    );
    if !eq(kv, &[kh])
        || !eq(sum_axis, &[1])
        || !eq(route_axis, &[2])
        || !eq(split_sizes, &[ih, ih])
        || !axis(split, 3, 2, None)
        || split.attributes.len() != 1
        || !eq(down_shape, &[-1, kh, hh])
        || !eq(act_shape, &[-1, ih])
        || !eq(select_shape, &[-1, 1])
        || down_ids != *selected
        || p1.routes != *selected
        || *gate_out != gate
        || *up_out != up
        || neg_gate != gate32
        || scalar(g, ctx, one) != Some(1.0)
    {
        return Err("expert dispatch, activation or unmasked combine topology differs");
    }
    // The reshape constants above prove flattened route count T*k. With
    // symbolic T, require a shared symbolic annotation on all flattened rows;
    // do not pretend that an arbitrary static count equals a symbolic product.
    let routes = match tokens {
        Dim::Static(t) => Dim::Static(t.checked_mul(k).ok_or("route count overflows")?),
        _ if k == 1 => tokens,
        _ => match g
            .value(down_proj)
            .tensor_shape()
            .and_then(|s| s.first())
            .copied()
        {
            Some(dim @ Dim::Symbolic(_)) if dim != tokens => dim,
            _ => return Err("dynamic routes require a shared symbolic flattened row count"),
        },
    };
    for (v, expected) in [
        (x, vec![tokens, Dim::Static(h)]),
        (*out, vec![tokens, Dim::Static(h)]),
        (routing, vec![tokens, Dim::Static(k)]),
        (
            first_proj,
            vec![tokens, Dim::Static(k), Dim::Static(inter2)],
        ),
        (down_proj, vec![routes, Dim::Static(1), Dim::Static(h)]),
        (p2.activation, vec![routes, Dim::Static(i)]),
        (gate, vec![tokens, Dim::Static(k), Dim::Static(i)]),
        (up, vec![tokens, Dim::Static(k), Dim::Static(i)]),
        (act, vec![tokens, Dim::Static(k), Dim::Static(i)]),
    ] {
        if !float(v) || g.value(v).tensor_shape() != Some(&expected) {
            return Err("incompatible FLOAT geometry in expert dispatch");
        }
    }
    if g.value(*selected).dtype() != DataType::Int64
        || g.value(*selected).tensor_shape() != Some(&vec![tokens, Dim::Static(k)])
        || g.value(p2.routes).tensor_shape() != Some(&vec![routes, Dim::Static(1)])
    {
        return Err("incompatible TopK or flattened expert IDs");
    }
    for (p, width) in [(&p1, inter2), (&p2, h)] {
        match &p.encoding {
            BankEncoding::Affine { block, .. } => {
                let blocks = p.depth / block;
                let scale = p.slots[1].ok_or("affine expert bank is missing scales")?;
                if dims(p.codes).as_deref() != Some(&[experts, width, p.depth.div_ceil(2)])
                    || !float(scale)
                    || dims(scale).as_deref() != Some(&[experts, width, blocks])
                    || p.slots[2].is_some_and(|z| {
                        g.value(z).dtype() != DataType::Uint8
                            || dims(z).as_deref() != Some(&[experts, width, blocks.div_ceil(2)])
                    })
                {
                    return Err("incompatible affine bank, scales or zero points");
                }
            }
            BankEncoding::Packed(metadata) => {
                if metadata.dtype() != DataType::Float32
                    || metadata.shape() != [experts, width, p.depth]
                    || dims(p.codes).as_deref() != Some(&[metadata.packed_bytes()])
                    || p.slots[1..].iter().any(Option::is_some)
                {
                    return Err(
                        "packed banks require canonical FLOAT decoding and absent affine slots",
                    );
                }
            }
        }
    }
    region.extend([p1.node.id(), p2.node.id()]);
    let mut node = root.clone();
    node.op_type = OP.into();
    node.set_domain(RUNTIME_DOMAIN);
    node.version = Some(1);
    node.set_inputs(
        [Some(x), Some(probabilities)]
            .into_iter()
            .chain(p1.slots)
            .chain(p2.slots)
            .collect(),
    );
    onnx_runtime_ir::routed_moe::softmax_first::Attributes {
        k: k.try_into().map_err(|_| "TopK k must be positive")?,
        first: p1.encoding,
        down: p2.encoding,
    }
    .write_attributes(&mut node)
    .map_err(|_| "expert bank attributes exceed canonical FLOAT/INT64 contract")?;
    if node.inputs().iter().flatten().any(|v| {
        g.value(*v)
            .producer()
            .is_some_and(|id| region.contains(&id))
    }) {
        return Err("fused input is produced by a removed node");
    }
    Ok(Candidate {
        region,
        replacement: node,
        out: *out,
        projections: [p1.node.id(), p2.node.id()],
    })
}
