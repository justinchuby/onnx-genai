use super::{arithmetic, inline_constant, pooling, portable_body::Body};
use crate::{Attribute, DataType, Graph, Node, ValueId, checked_numel};
use DataType::{Bool, Float32, Int64};

pub fn expand(graph: &mut Graph, node: &Node) -> Option<Node> {
    let ([Some(upstream), Some(x)], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return None;
    };
    let input = arithmetic::shape(graph, *x, "Pool2dBack X").ok()?;
    let (window, gradient) = pooling::backward_window(node, &input).ok()?;
    let [prefix @ .., height, width] = input.as_slice() else {
        return None;
    };
    let [.., oh, ow] = gradient.as_slice() else {
        return None;
    };
    let planes = checked_numel(prefix)? as i64;
    let lane_count = height.checked_mul(*width)? as i64;
    let windows = oh.checked_mul(*ow)? as i64;
    let taps = i64::from(window.kernel[0]) * i64::from(window.kernel[1]);
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(usize::try_from(windows.checked_mul(taps)?.checked_mul(8)?).ok()?)
        .ok()?;
    for row in 0..*oh as i64 {
        for col in 0..*ow as i64 {
            let top = row * i64::from(window.strides[0]) - i64::from(window.pads[0]);
            let left = col * i64::from(window.strides[1]) - i64::from(window.pads[1]);
            for dy in 0..i64::from(window.kernel[0]) {
                for dx in 0..i64::from(window.kernel[1]) {
                    let y = top + dy;
                    let x = left + dx;
                    let lane =
                        if (0..*height as i64).contains(&y) && (0..*width as i64).contains(&x) {
                            y * *width as i64 + x
                        } else {
                            lane_count
                        };
                    indices.extend_from_slice(&lane.to_le_bytes());
                }
            }
        }
    }
    let mut body = Body(graph);
    let table = inline_constant(
        body.0,
        Int64,
        vec![windows as usize, taps as usize],
        indices,
    );
    let dy = body.reshape(*upstream, &[planes, windows], Float32);
    let zero = body.float(0.);
    let scratch_shape = body.vector(&[planes, lane_count + 1]);
    let scratch = body.binary("Expand", zero, scratch_shape, Float32);

    let (indices, updates) = if window.max {
        let x = body.reshape(*x, &[planes, lane_count], Float32);
        let pad = body.vector(&[0, 0, 0, 1]);
        let x = body.binary("Pad", x, pad, Float32);
        let pixels = body.op(
            "Gather",
            &[x, table],
            Float32,
            [("axis", Attribute::Int(1))],
        );
        let winner = max_winner(&mut body, pixels, table, taps, lane_count);
        let table = body.unsqueeze(table, &[0], Int64);
        let shape = body.vector(&[planes, windows, taps]);
        let table = body.binary("Expand", table, shape, Int64);
        let pad = body.vector(&[0, 0, 0, 0, 0, 1]);
        let sentinel = body.int(lane_count);
        let table = body.op("Pad", &[table, pad, sentinel], Int64, []);
        let indices = body.op(
            "GatherElements",
            &[table, winner],
            Int64,
            [("axis", Attribute::Int(2))],
        );
        (body.reshape(indices, &[planes, windows], Int64), dy)
    } else {
        let area = body.float(taps as f32);
        let updates = body.binary("Div", dy, area, Float32);
        let updates = body.unsqueeze(updates, &[-1], Float32);
        let shape = body.vector(&[planes, windows, taps]);
        let updates = body.binary("Expand", updates, shape, Float32);
        let indices = body.unsqueeze(table, &[0], Int64);
        let indices = body.binary("Expand", indices, shape, Int64);
        (
            body.reshape(indices, &[planes, windows * taps], Int64),
            body.reshape(updates, &[planes, windows * taps], Float32),
        )
    };
    let scattered = body.op(
        "ScatterElements",
        &[scratch, indices, updates],
        Float32,
        [
            ("axis", Attribute::Int(1)),
            ("reduction", Attribute::String(b"add".to_vec())),
        ],
    );
    let start = body.vector(&[0]);
    let end = body.vector(&[lane_count]);
    let axis = body.vector(&[1]);
    let sliced = body.op("Slice", &[scattered, start, end, axis], Float32, []);
    let dims = body.vector(&input.into_iter().map(|x| x as i64).collect::<Vec<_>>());
    let mut result = Node::new(
        node.id,
        "Reshape",
        vec![Some(sliced), Some(dims)],
        vec![*output],
    );
    result.version = Some(29);
    Some(result)
}

fn max_winner(
    body: &mut Body<'_>,
    pixels: ValueId,
    lanes: ValueId,
    taps: i64,
    sentinel: i64,
) -> ValueId {
    let positions = body.vector(&(0..taps).collect::<Vec<_>>());
    let sentinel = body.int(sentinel);
    let valid = body.binary("Less", lanes, sentinel, Bool);
    let nan = body.unary("IsNaN", pixels, Bool);
    let nan = body.binary("And", nan, valid, Bool);
    let unset = body.int(-1);
    let nan_lanes = body.ternary("Where", [nan, positions, unset], Int64);
    let last_nan = body.reduce("ReduceMax", nan_lanes, &[-1], Int64, true);
    let after = body.binary("Greater", positions, last_nan, Bool);
    let valid = body.binary("And", after, valid, Bool);
    let floor = body.float(-f32::MAX);
    let higher = body.binary("Greater", pixels, floor, Bool);
    let has_nan = body.binary("Greater", last_nan, unset, Bool);
    let eligible = body.binary("Or", higher, has_nan, Bool);
    let eligible = body.binary("And", eligible, valid, Bool);
    let low = body.float(f32::NEG_INFINITY);
    let eligible_values = body.ternary("Where", [eligible, pixels, low], Float32);
    let max = body.reduce("ReduceMax", eligible_values, &[-1], Float32, true);
    let tie = body.binary("Equal", eligible_values, max, Bool);
    let tie = body.binary("And", tie, eligible, Bool);
    let out = body.int(taps);
    let candidates = body.ternary("Where", [tie, positions, out], Int64);
    let winner = body.reduce("ReduceMin", candidates, &[-1], Int64, true);
    let no_winner = body.binary("Equal", winner, out, Bool);
    let keep_nan = body.binary("And", no_winner, has_nan, Bool);
    body.ternary("Where", [keep_nan, last_nan, winner], Int64)
}
