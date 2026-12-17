use super::{
    arithmetic,
    geometry::{Mode, Upscale, cubic_weights},
    inline_constant,
    portable_body::Body,
};
use crate::{Attribute, DataType, Graph, Node};
use DataType::{Bool, Float32, Int64};

pub fn expand(graph: &mut Graph, node: &Node) -> Option<Node> {
    let ([Some(input)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return None;
    };
    let spec = Upscale::from_node(node).ok()?;
    let dims = arithmetic::shape(graph, *input, "Upscale input").ok()?;
    let mut body = Body(graph);
    let mut value = *input;
    let spatial = dims.len().saturating_sub(2);
    for (axis, (&from, &to)) in dims.iter().zip(&spec.dims).enumerate() {
        let scale = spec.scale(axis, from);
        if axis < spatial {
            if from != to {
                let indices = body.vector(
                    &(0..to)
                        .map(|i| ((i as f32 / scale) as usize).min(from - 1) as i64)
                        .collect::<Vec<_>>(),
                );
                value = body.op(
                    "Gather",
                    &[value, indices],
                    Float32,
                    [("axis", Attribute::Int(axis as i64))],
                );
            }
            continue;
        }
        let offset = if spec.align_corners { 0. } else { 0.5 };
        let rows: Vec<_> = (0..to)
            .map(|i| taps(&spec, from, (i as f32 + offset) / scale, scale, offset))
            .collect();
        let count = rows.iter().map(Vec::len).max()?.max(1);
        let entries = to.checked_mul(count)?;
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        indices.try_reserve_exact(entries.checked_mul(8)?).ok()?;
        weights.try_reserve_exact(entries.checked_mul(4)?).ok()?;
        for row in rows {
            let sum = row.iter().map(|&(_, weight)| weight).sum::<f32>();
            let used = row.len();
            for (index, mut weight) in row {
                if spec.antialias && sum > 0. {
                    weight /= sum;
                }
                indices.extend_from_slice(&index.to_le_bytes());
                weights.extend_from_slice(&weight.to_le_bytes());
            }
            indices.extend(std::iter::repeat_n(0, (count - used) * 8));
            weights.extend(std::iter::repeat_n(0, (count - used) * 4));
        }
        let indices = inline_constant(body.0, Int64, vec![to, count], indices);
        let mut broadcast = vec![1; dims.len() + 1];
        broadcast[axis] = to;
        broadcast[axis + 1] = count;
        let weights = inline_constant(body.0, Float32, broadcast, weights);
        let pixels = body.op(
            "Gather",
            &[value, indices],
            Float32,
            [("axis", Attribute::Int(axis as i64))],
        );
        let pixels = if spec.antialias {
            let zero = body.float(0.);
            let skip = body.binary("Equal", weights, zero, Bool);
            body.ternary("Where", [skip, zero, pixels], Float32)
        } else {
            pixels
        };
        let samples = body.binary("Mul", pixels, weights, Float32);
        value = body.reduce("ReduceSum", samples, &[(axis + 1) as i64], Float32, false);
    }
    let mut result = Node::new(node.id, "Identity", vec![Some(value)], vec![*output]);
    result.version = Some(29);
    Some(result)
}

fn taps(spec: &Upscale, size: usize, center: f32, scale: f32, offset: f32) -> Vec<(i64, f32)> {
    let last = size as i64 - 1;
    if spec.antialias {
        let radius = scale.recip().max(1.);
        let start = ((center - radius + offset) as i64).max(0);
        let stop = ((center + radius + offset) as i64).min(size as i64);
        return (start..stop)
            .filter_map(|i| {
                let weight = 1. - ((i as f32 - center + offset) * radius.recip()).abs();
                (weight > 0.).then_some((i, weight))
            })
            .collect();
    }
    let position = center - offset;
    let base = position.floor() as i64;
    let index = |delta: i64| (base + delta).clamp(0, last);
    if spec.mode == Mode::Bicubic {
        return [-1, 0, 1, 2]
            .into_iter()
            .map(index)
            .zip(cubic_weights(position - base as f32))
            .collect();
    }
    let fraction = (position - index(0) as f32).clamp(0., 1.);
    vec![(index(0), 1. - fraction), (index(1), fraction)]
}
