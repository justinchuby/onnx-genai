use super::{
    arithmetic,
    normalization::{Kind, Normalization},
    portable_body::Body,
};
use crate::{Attribute, DataType, Graph, Node, ValueId};
use DataType::{Float32, Float64};

pub fn expand(graph: &mut Graph, node: &Node) -> Option<Node> {
    let spec = Normalization::from_node(node).ok()?;
    let ([Some(first), rest @ ..], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return None;
    };
    let dtype = graph.value(*first).dtype();
    let dims = arithmetic::shape(graph, *first, "normalization input").ok()?;
    let width = *dims.last()?;
    let weights = if spec.kind == Kind::RmsNormMul {
        let [Some(w)] = rest else { return None };
        let weight_dims = arithmetic::shape(graph, *w, "normalization weights").ok()?;
        Some((*w, weight_dims))
    } else {
        None
    };
    let mut body = Body(graph);
    let first = if dtype == Float32 {
        *first
    } else {
        body.cast(*first, Float32)
    };
    let epsilon = body.float(spec.epsilon);
    let y = match spec.kind {
        Kind::RmsNormBack => {
            let [Some(x)] = rest else { return None };
            let width = body.float(width as f32);
            let square = body.binary("Mul", *x, *x, Float32);
            let square = body.sum_double(square, &[-1], true);
            let square = body.cast(square, Float32);
            let mean = body.binary("Div", square, width, Float32);
            let mean_eps = body.binary("Add", mean, epsilon, Float32);
            let scale = inverse_sqrt(&mut body, mean_eps);
            let correction = body.binary("Mul", epsilon, width, Float32);
            let sum_eps = body.binary("Add", square, correction, Float32);
            let cross = body.binary("Mul", *x, first, Float32);
            let dot = body.sum_double(cross, &[-1], true);
            let dot = body.cast(dot, Float32);
            let dot = body.unary("Neg", dot, Float32);
            let coeff = body.binary("Div", dot, sum_eps, Float32);
            let correction = body.binary("Mul", *x, coeff, Float32);
            let gradient = body.binary("Add", first, correction, Float32);
            body.binary("Mul", gradient, scale, Float32)
        }
        Kind::GroupNorm => {
            let mut padded = [1; 4];
            padded[4 - dims.len()..].copy_from_slice(&dims);
            let [batch, channels, height, width] = padded;
            let per_group = channels.div_ceil(spec.groups);
            let complete = channels / per_group;
            let tail = channels % per_group;
            let x = body.reshape(
                first,
                &[batch as i64, channels as i64, (height * width) as i64],
                Float32,
            );
            let axis = body.vector(&[1]);
            let mut outputs = Vec::with_capacity(2);
            for (start, count, group_width) in [
                (0, complete, per_group),
                (complete * per_group, usize::from(tail > 0), tail),
            ] {
                if count == 0 {
                    continue;
                }
                let starts = body.vector(&[start as i64]);
                let ends = body.vector(&[(start + count * group_width) as i64]);
                let split = body.op("Slice", &[x, starts, ends, axis], Float32, []);
                let size = group_width * height * width;
                let split =
                    body.reshape(split, &[batch as i64, count as i64, size as i64], Float32);
                let centered = center(&mut body, split, size, false);
                let normalized = normalize(&mut body, centered, size, epsilon, false);
                let normalized = body.reshape(
                    normalized,
                    &[
                        batch as i64,
                        (count * group_width) as i64,
                        (height * width) as i64,
                    ],
                    Float32,
                );
                outputs.push(normalized);
            }
            let output = body.op("Concat", &outputs, Float32, [("axis", Attribute::Int(1))]);
            body.reshape(
                output,
                &dims.iter().map(|&x| x as i64).collect::<Vec<_>>(),
                Float32,
            )
        }
        kind => {
            let first = if kind == Kind::Norm {
                center(&mut body, first, width, true)
            } else {
                first
            };
            let normalized = normalize(&mut body, first, width, epsilon, kind == Kind::L2Norm);
            if let Some((weights, weight_dims)) = weights {
                let mut repeats = vec![1; dims.len().max(weight_dims.len())];
                for ((repeat, &x), &w) in repeats
                    .iter_mut()
                    .rev()
                    .zip(dims.iter().rev())
                    .zip(weight_dims.iter().rev())
                {
                    *repeat = (x / w) as i64;
                }
                let weights = if repeats.iter().any(|&n| n != 1) {
                    let shape = weight_dims.iter().map(|&n| n as i64).collect::<Vec<_>>();
                    let mut aligned = vec![1; repeats.len() - shape.len()];
                    aligned.extend(shape);
                    let weights = body.reshape(weights, &aligned, Float32);
                    let repeats = body.vector(&repeats);
                    body.binary("Tile", weights, repeats, Float32)
                } else {
                    weights
                };
                body.binary("Mul", normalized, weights, Float32)
            } else {
                normalized
            }
        }
    };
    let mut result = Node::new(
        node.id,
        if dtype == Float32 { "Identity" } else { "Cast" },
        vec![Some(y)],
        vec![*output],
    );
    if dtype != Float32 {
        result
            .attributes
            .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
    }
    result.version = Some(29);
    Some(result)
}

fn center(body: &mut Body<'_>, input: ValueId, width: usize, narrow_sum: bool) -> ValueId {
    let sum = body.sum_double(input, &[-1], true);
    let mean = if narrow_sum {
        let sum = body.cast(sum, Float32);
        let width = body.float(width as f32);
        body.binary("Div", sum, width, Float32)
    } else {
        divide_double(body, sum, width)
    };
    body.binary("Sub", input, mean, Float32)
}

fn normalize(body: &mut Body<'_>, input: ValueId, width: usize, eps: ValueId, l2: bool) -> ValueId {
    let squares = body.binary("Mul", input, input, Float32);
    let sum = body.sum_double(squares, &[-1], true);
    let inverse = if l2 {
        let energy = body.cast(sum, Float32);
        let root = body.unary("Sqrt", energy, Float32);
        let denom = body.binary("Max", root, eps, Float32);
        let one = body.float(1.);
        body.binary("Div", one, denom, Float32)
    } else {
        let mean = divide_double(body, sum, width);
        let denom = body.binary("Add", mean, eps, Float32);
        inverse_sqrt(body, denom)
    };
    body.binary("Mul", input, inverse, Float32)
}

fn divide_double(body: &mut Body<'_>, double: ValueId, width: usize) -> ValueId {
    let width = body.int(width as i64);
    let width = body.cast(width, Float64);
    let quotient = body.binary("Div", double, width, Float64);
    body.cast(quotient, Float32)
}

fn inverse_sqrt(body: &mut Body<'_>, input: ValueId) -> ValueId {
    let root = body.unary("Sqrt", input, Float32);
    let one = body.float(1.);
    body.binary("Div", one, root, Float32)
}
