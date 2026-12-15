//! One MoE topology over affine or canonical packed grouped projections.

use onnx_runtime_ir::pattern::MatchSession;
use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, RUNTIME_DOMAIN, ValueId, as_static_shape,
};

use crate::{OptimizationPass, PassContext, Result, quantized_grouped::literal};

use onnx_runtime_ir::routed_moe::{BankEncoding, OP, THRESHOLD};

pub mod softmax_first;
pub mod softmax_first_expand;

pub struct RoutedMoeFusion;

impl OptimizationPass for RoutedMoeFusion {
    fn name(&self) -> &str {
        "RoutedMoeFusion"
    }

    fn run(&self, g: &mut Graph, ctx: &PassContext) -> Result<()> {
        if g.opset_imports
            .get("")
            .or_else(|| g.opset_imports.get("ai.onnx"))
            != Some(&29)
        {
            return Ok(());
        }
        let order = g.topological_order().map_err(|error| vec![error])?;
        // Reverse traversal keeps the original topological removal order valid.
        // Rebuild the boundary index only after a structural candidate matches.
        for &id in order.iter().rev() {
            let Some(root) = g.try_node(id) else { continue };
            if root.op_type != "Reshape" {
                continue;
            }
            let Ok((region, replacement)) = candidate(g, ctx, root) else {
                continue;
            };
            let out = root.outputs[0].expect("candidate verified its output");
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
            closed.retain(|&n| n != id);
            g.replace_node(id, replacement);
            g.remove_nodes(&closed);
        }
        Ok(())
    }
}

use std::collections::HashSet;

fn candidate(
    g: &Graph,
    ctx: &PassContext,
    root: &Node,
) -> std::result::Result<(HashSet<NodeId>, Node), &'static str> {
    let mut region = HashSet::from([root.id]);
    let mut get = |v, op, attrs: &[(&str, i64)]| {
        let n = g
            .value(v)
            .producer()
            .and_then(|id| g.try_node(id))
            .ok_or("missing producer")?;
        require(n, op, attrs)?;
        region.insert(n.id);
        Ok(n)
    };
    let require = |n: &Node, attrs: &[(&str, i64)]| require(n, "Reshape", attrs);
    require(root, &[("allowzero", 1)])?;
    let [Some(out)] = root.outputs.as_slice() else {
        return Err("expected one MoE output");
    };
    let [sum, shape] = inputs(root)?;
    let [masked, reduce_axis] = inputs(get(sum, "ReduceSum", &[("keepdims", 0)])?)?;
    let [active, weighted, zero] = inputs(get(masked, "Where", &[])?)?;
    let [down, routing3] = inputs(get(weighted, "Mul", &[])?)?;
    let [routing, axis3] = inputs(get(routing3, "Unsqueeze", &[])?)?;
    let [active2, mask_axis] = inputs(get(active, "Unsqueeze", &[])?)?;
    let [mask_routing, threshold] = inputs(get(active2, "Greater", &[])?)?;
    let [logits] = inputs(get(routing, "Softmax", &[("axis", 1)])?)?;
    let top = get(logits, "TopK", &[("axis", 1), ("sorted", 1)])?;
    let [Some(vals), Some(indices)] = top.outputs.as_slice() else {
        return Err("missing TopK outputs");
    };
    let [reversed, k_value] = inputs(top)?;
    let [router, rstart, rend, raxis, rstep] = inputs(get(reversed, "Slice", &[])?)?;
    let [proj2, down_shape] = inputs(get(down, "Reshape", &[])?)?;
    let p2 = projection(g, proj2)?;
    let [activated, act_shape] = inputs(get(p2.activation, "Reshape", &[])?)?;
    let [selected, selection_shape] = inputs(get(p2.routes, "Reshape", &[])?)?;
    let [last_expert, top_indices] = inputs(get(selected, "Sub", &[])?)?;
    let activation = g
        .value(activated)
        .producer()
        .and_then(|id| g.try_node(id))
        .ok_or("missing SwiGLU")?;
    let Some(Attribute::Float(alpha)) = activation.attr("alpha") else {
        return Err("expected explicit SwiGLU alpha");
    };
    if !alpha.is_finite()
        || activation.attributes.len() != 1
        || activation.op_type != "SwiGLU"
        || !activation.is_default_domain()
        || !activation.overload.is_empty()
        || g.effective_opset(activation) != Some(29)
    {
        return Err("expected standard SwiGLU-29 with finite alpha");
    }
    let [clamped_gate, up_plus_beta] = inputs(activation)?;
    let [gate, max] = inputs(get(clamped_gate, "Min", &[])?)?;
    let [clamped_up, beta] = inputs(get(up_plus_beta, "Add", &[])?)?;
    let [up, min, upper] = inputs(get(clamped_up, "Clip", &[])?)?;
    let [proj1, gstart, gend, gaxis, gstep] = inputs(get(gate, "Slice", &[])?)?;
    let [up_proj, ustart, uend, uaxis, ustep] = inputs(get(up, "Slice", &[])?)?;
    let p1 = projection(g, proj1)?;
    let [x, flat_shape] = inputs(get(p1.activation, "Reshape", &[])?)?;
    let shape_source = g.value(shape).producer().and_then(|id| g.try_node(id));
    if shape_source.is_some_and(|n| n.op_type == "Shape") {
        let [shape_x] = inputs(get(shape, "Shape", &[])?)?;
        if shape_x != x {
            return Err("result shape must come from the input activation");
        }
    }
    region.extend([activation.id, p1.node.id, p2.node.id]);

    let dims = |v| g.value(v).tensor_shape().and_then(|s| as_static_shape(s));
    let xd = g
        .value(x)
        .tensor_shape()
        .ok_or("expected known activation rank")?;
    let rd = g
        .value(router)
        .tensor_shape()
        .ok_or("expected known router rank")?;
    let [router_tokens, Dim::Static(experts)] = rd.as_slice() else {
        return Err("router must be [tokens, static experts]");
    };
    let experts = *experts;
    let hidden = p1.depth;
    let intermediate = p2.depth;
    let inter2 = intermediate
        .checked_mul(2)
        .ok_or("intermediate width overflows")?;
    let k = literal(g, ctx, k_value)
        .and_then(|v| usize::try_from(*v.first()?).ok())
        .ok_or("expected static top-k")?;
    // Flatten leading axes only when their product is provable: concrete
    // multiplication or elimination of static unit axes around one symbol.
    let token_dimension = xd.split_last().and_then(|(width, leading)| {
        if !(1..=2).contains(&leading.len()) || *width != Dim::Static(hidden) {
            return None;
        }
        row_product(leading)
    });
    if token_dimension.as_ref() != Some(router_tokens)
        || !(1..=experts).contains(&k)
        || g.value(*out).tensor_shape() != Some(xd)
        || [x, router, *out]
            .iter()
            .any(|&v| g.value(v).dtype() != DataType::Float32)
    {
        return Err("incompatible FLOAT activation, router or affine expert shapes");
    }
    let eq = |v, expected: &[i64]| {
        g.value(v).dtype() == DataType::Int64
            && dims(v).as_deref() == Some(&[expected.len()])
            && literal(g, ctx, v).as_deref() == Some(expected)
    };
    let e = i64::try_from(experts).map_err(|_| "expert count exceeds INT64")?;
    let k = i64::try_from(k).map_err(|_| "top-k exceeds INT64")?;
    let h = i64::try_from(hidden).map_err(|_| "hidden width exceeds INT64")?;
    let i = i64::try_from(intermediate).map_err(|_| "intermediate width exceeds INT64")?;
    let i2 = i64::try_from(inter2).map_err(|_| "interleaved width exceeds INT64")?;
    // A symbolic axis does not exempt concrete axes from ONNX INT64 bounds.
    let expected_shape = xd
        .iter()
        .map(|dim| dim.as_static().map(i64::try_from).transpose())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| "input dimension exceeds INT64")?
        .into_iter()
        .collect::<Option<Vec<_>>>();
    if *vals != logits
        || *indices != top_indices
        || mask_routing != routing
        || p1.routes != selected
        || up_proj != proj1
        || (!shape_source.is_some_and(|n| n.op_type == "Shape")
            && !expected_shape
                .as_deref()
                .is_some_and(|expected| eq(shape, expected)))
        || ![
            (reduce_axis, &[1][..]),
            (axis3, &[2]),
            (mask_axis, &[2]),
            (k_value, &[k]),
            (rstart, &[e - 1]),
            (rend, &[-e - 1]),
            (raxis, &[1]),
            (rstep, &[-1]),
            (last_expert, &[e - 1]),
            (down_shape, &[-1, k, h]),
            (act_shape, &[-1, i]),
            (selection_shape, &[-1, 1]),
            (gstart, &[0]),
            (gend, &[i2]),
            (gaxis, &[2]),
            (gstep, &[2]),
            (ustart, &[1]),
            (uend, &[i2]),
            (uaxis, &[2]),
            (ustep, &[2]),
            (flat_shape, &[-1, h]),
        ]
        .iter()
        .all(|(v, a)| eq(*v, a))
    {
        return Err("routing, interleaving or flattening do not match the quantized MoE region");
    }
    let float = |v| scalar(g, ctx, v);
    let limit = float(max)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or("expected positive finite gate limit")?;
    let beta = float(beta)
        .filter(|v| v.is_finite())
        .ok_or("expected finite SwiGLU beta")?;
    if float(min) != Some(-limit)
        || float(upper) != Some(limit)
        || float(zero).map(f32::to_bits) != Some(0)
        || float(threshold) != Some(THRESHOLD)
    {
        return Err("activation clip or inactive-route masking differs");
    }
    for (p, width) in [(&p1, inter2), (&p2, hidden)] {
        match &p.encoding {
            BankEncoding::Affine { block, .. } => {
                let blocks = p.depth / block;
                let scale = p.slots[1].expect("recognized affine scale");
                if dims(p.codes).as_deref() != Some(&[experts, width, p.depth.div_ceil(2)])
                    || g.value(scale).dtype() != DataType::Float32
                    || dims(scale).as_deref() != Some(&[experts, width, blocks])
                    || p.slots[2].is_some_and(|z| {
                        g.value(z).dtype() != DataType::Uint8
                            || dims(z).as_deref() != Some(&[experts, width, blocks.div_ceil(2)])
                    })
                {
                    return Err("incompatible affine expert geometry");
                }
            }
            BankEncoding::Packed(metadata) => {
                if metadata.dtype() != DataType::Float32
                    || metadata.shape() != [experts, width, p.depth]
                    || dims(p.codes).as_deref() != Some(&[metadata.packed_bytes()])
                {
                    return Err("incompatible canonical FLOAT packed expert geometry");
                }
            }
        }
    }
    let mut n = root.clone();
    n.op_type = OP.into();
    n.domain = RUNTIME_DOMAIN.into();
    n.version = Some(1);
    n.inputs = [Some(x), Some(router)]
        .into_iter()
        .chain(p1.slots)
        .chain(p2.slots)
        .collect();
    n.attributes = [
        ("k", Attribute::Int(k)),
        ("alpha", Attribute::Float(*alpha)),
        ("beta", Attribute::Float(beta)),
        ("limit", Attribute::Float(limit)),
    ]
    .into_iter()
    .map(|(key, attr)| (key.into(), attr))
    .collect();
    p1.encoding
        .write_attributes(&mut n, "first")
        .map_err(|_| "first bank attributes exceed INT64")?;
    p2.encoding
        .write_attributes(&mut n, "down")
        .map_err(|_| "down bank attributes exceed INT64")?;
    if n.inputs
        .iter()
        .flatten()
        .any(|v| g.value(*v).producer().is_some_and(|id| region.contains(&id)))
    {
        return Err("fused input is produced by a removed node");
    }
    Ok((region, n))
}

/// A flattened row count is known only for checked static products or removal
/// of static unit axes around one shared symbol. No symbolic algebra is guessed.
fn row_product(leading: &[Dim]) -> Option<Dim> {
    leading
        .iter()
        .try_fold(Dim::Static(1), |product, &dim| match (product, dim) {
            (Dim::Static(a), Dim::Static(b)) => a.checked_mul(b).map(Dim::Static),
            (Dim::Static(1), dim) | (dim, Dim::Static(1)) => Some(dim),
            _ => None,
        })
}

fn require(n: &Node, op: &str, attrs: &[(&str, i64)]) -> std::result::Result<(), &'static str> {
    if n.op_type != op
        || !n.is_default_domain()
        || !n.overload.is_empty()
        || n.version.is_some_and(|v| v != 29)
        || n.attributes.len() != attrs.len()
        || attrs
            .iter()
            .any(|(key, val)| n.attr(key).and_then(Attribute::as_int) != Some(*val))
    {
        return Err("unexpected operator, version or attribute in quantized MoE");
    }
    Ok(())
}

fn inputs<const N: usize>(n: &Node) -> std::result::Result<[ValueId; N], &'static str> {
    let slots: &[Option<ValueId>; N] = n
        .inputs
        .as_slice()
        .try_into()
        .map_err(|_| "wrong input count")?;
    if slots.iter().any(Option::is_none) {
        return Err("missing input");
    }
    Ok(slots.map(|v| v.expect("all slots present")))
}

struct Projection<'a> {
    node: &'a Node,
    activation: ValueId,
    routes: ValueId,
    codes: ValueId,
    slots: [Option<ValueId>; 3],
    depth: usize,
    encoding: BankEncoding,
}

fn projection(g: &Graph, v: ValueId) -> std::result::Result<Projection<'_>, &'static str> {
    let node = g
        .value(v)
        .producer()
        .and_then(|id| g.try_node(id))
        .ok_or("expected grouped expert projection")?;
    if node.domain != RUNTIME_DOMAIN
        || !node.overload.is_empty()
        || g.effective_opset(node) != Some(1)
        || node.outputs.as_slice() != [Some(v)]
    {
        return Err("expected a recognized private grouped projection");
    }
    let (activation, codes, routes, slots, depth, encoding) = match node.op_type.as_str() {
        onnx_runtime_ir::quantized_grouped::OP => {
            if node.attributes.len() != 3 {
                return Err("unexpected affine projection attributes");
            }
            let (a, c, r, s, z) = match node.inputs.as_slice() {
                [Some(a), Some(c), Some(r), Some(s)] => (*a, *c, *r, *s, None),
                [Some(a), Some(c), Some(r), Some(s), Some(z)] => (*a, *c, *r, *s, Some(*z)),
                _ => return Err("malformed affine projection inputs"),
            };
            let attr = |name| node.attr(name).and_then(Attribute::as_int);
            let size = |name| {
                attr(name)
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&v| v != 0)
            };
            let depth = size("depth").ok_or("invalid affine depth")?;
            let block = size("block_size")
                .filter(|b| depth.is_multiple_of(*b))
                .ok_or("invalid affine block")?;
            let zero = attr("zero")
                .and_then(|z| u8::try_from(z).ok())
                .filter(|&z| z <= 15)
                .ok_or("invalid affine zero")?;
            (
                a,
                c,
                r,
                [Some(c), Some(s), z],
                depth,
                BankEncoding::Affine { block, zero },
            )
        }
        onnx_runtime_ir::quantized_grouped::PACKED_OP => {
            if !node
                .attributes
                .keys()
                .all(|name| matches!(name.as_str(), "format" | "shape" | "output_dtype"))
            {
                return Err("unexpected packed projection attributes");
            }
            let [a, c, r] = inputs(node)?;
            let m = onnx_runtime_ir::dequantize_packed::Metadata::from_node(node)
                .map_err(|_| "invalid packed projection metadata")?;
            let [_, _, depth] = *m.shape() else {
                return Err("packed projection must have three logical dimensions");
            };
            if m.dtype() != DataType::Float32 {
                return Err("whole MoE requires canonical FLOAT packed decoding");
            }
            (
                a,
                c,
                r,
                [Some(c), None, None],
                depth,
                BankEncoding::Packed(m),
            )
        }
        _ => return Err("expected affine or packed grouped projection"),
    };
    if g.value(codes).dtype() != DataType::Uint8
        || g.value(routes).dtype() != DataType::Int64
        || [activation, v]
            .iter()
            .any(|&id| g.value(id).dtype() != DataType::Float32)
    {
        return Err("unsupported grouped projection dtypes");
    }
    Ok(Projection {
        node,
        activation,
        routes,
        codes,
        slots,
        depth,
        encoding,
    })
}

fn scalar(g: &Graph, ctx: &PassContext, v: ValueId) -> Option<f32> {
    let value = g.value(v);
    if value.dtype() != DataType::Float32 || value.rank() != Some(0) {
        return None;
    }
    if g.is_constant_initializer(v) {
        return Some(f32::from_le_bytes(
            ctx.initializer_bytes(g.initializers().get(&v)?)?
                .try_into()
                .ok()?,
        ));
    }
    let node = g.node(value.producer()?);
    if node.op_type == "Constant"
        && node.is_default_domain()
        && node.overload.is_empty()
        && node.attributes.len() == 1
        && node.inputs.is_empty()
    {
        match node.attr("value_float") {
            Some(Attribute::Float(f)) => return Some(*f),
            _ => {
                if let Some(Attribute::Tensor(t)) = node.attr("value")
                    && t.dtype == DataType::Float32
                    && t.dims.is_empty()
                {
                    return Some(f32::from_le_bytes(t.data.as_slice().try_into().ok()?));
                }
            }
        }
    }
    None
}
