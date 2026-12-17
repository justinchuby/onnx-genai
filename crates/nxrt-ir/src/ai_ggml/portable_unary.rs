use super::{
    portable_body::Body,
    unary::{Kind, Unary},
};
use crate::{Attribute, DataType, Graph, Node, ValueId};
use DataType::{Bool, Float16, Float32};

pub fn expand(graph: &mut Graph, node: &Node) -> Option<Node> {
    let spec = Unary::from_node(node).ok()?;
    let ([Some(input)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return None;
    };
    let dtype = graph.value(*input).dtype();
    let mut body = Body(graph);
    let x = if dtype == Float32 {
        *input
    } else {
        body.cast(*input, Float32)
    };
    let zero = body.float(0.);
    let one = body.float(1.);
    let result = match spec.kind {
        Kind::Sgn => {
            let positive = body.binary("Greater", x, zero, Bool);
            let negative = body.binary("Less", x, zero, Bool);
            let minus_one = body.float(-1.);
            let nonpositive = body.ternary("Where", [negative, minus_one, zero], Float32);
            body.ternary("Where", [positive, one, nonpositive], Float32)
        }
        Kind::Step => {
            let mask = body.binary("Greater", x, zero, Bool);
            body.cast(mask, Float32)
        }
        Kind::Relu => {
            let mask = body.binary("Greater", x, zero, Bool);
            body.ternary("Where", [mask, x, zero], Float32)
        }
        Kind::Elu => {
            let mask = body.binary("Greater", x, zero, Bool);
            let y = expm1(&mut body, x);
            body.ternary("Where", [mask, x, y], Float32)
        }
        Kind::Sigmoid => body.unary("Sigmoid", x, Float32),
        Kind::Gelu if dtype == Float32 => {
            let half = body.cast(x, Float16);
            let lane = body.cast(half, Float32);
            let gelu = gelu_tanh(&mut body, lane);
            let gelu = body.cast(gelu, Float16);
            let gelu = body.cast(gelu, Float32);
            let min = body.float(-10.);
            let max = body.float(10.);
            let below = body.binary("LessOrEqual", x, min, Bool);
            let above = body.binary("GreaterOrEqual", x, max, Bool);
            let gelu = body.ternary("Where", [below, zero, gelu], Float32);
            body.ternary("Where", [above, x, gelu], Float32)
        }
        Kind::Gelu => gelu_tanh(&mut body, x),
        Kind::GeluErf => body.unary("Gelu", x, Float32),
        Kind::GeluQuick => {
            let alpha = body.float(1.702);
            let scaled = body.binary("Mul", alpha, x, Float32);
            let sigmoid = body.unary("Sigmoid", scaled, Float32);
            body.binary("Mul", x, sigmoid, Float32)
        }
        Kind::Silu => {
            let neg = body.unary("Neg", x, Float32);
            let exp = body.unary("Exp", neg, Float32);
            let denominator = body.binary("Add", one, exp, Float32);
            body.binary("Div", x, denominator, Float32)
        }
        Kind::HardSigmoid | Kind::HardSwish => {
            let bias = body.float(3.);
            let divisor = body.float(6.);
            let shifted = body.binary("Add", x, bias, Float32);
            let scaled = body.binary("Div", shifted, divisor, Float32);
            let nan = body.unary("IsNaN", x, Bool);
            let scaled = body.ternary("Where", [nan, zero, scaled], Float32);
            let gate = body.op("Clip", &[scaled, zero, one], Float32, []);
            if spec.kind == Kind::HardSwish {
                body.binary("Mul", x, gate, Float32)
            } else {
                gate
            }
        }
        Kind::Softplus => body.unary("Softplus", x, Float32),
        Kind::Expm1 => {
            let exp = body.unary("Exp", x, Float32);
            body.binary("Sub", exp, one, Float32)
        }
        Kind::Round => body.round_away(x),
        Kind::Trunc => {
            let negative = body.binary("Less", x, zero, Bool);
            let ceil = body.unary("Ceil", x, Float32);
            let floor = body.unary("Floor", x, Float32);
            body.ternary("Where", [negative, ceil, floor], Float32)
        }
        Kind::Xielu => {
            let [n, p, beta, eps] = spec.xielu?;
            let n = body.float(beta + softplus(n));
            let p = body.float(softplus(p));
            let beta = body.float(beta);
            let eps = body.float(eps);
            let positive = body.binary("Greater", x, zero, Bool);
            let linear = body.binary("Mul", beta, x, Float32);
            let px = body.binary("Mul", p, x, Float32);
            let quadratic = body.binary("Mul", px, x, Float32);
            let lower = body.binary("Less", x, eps, Bool);
            let clipped = body.ternary("Where", [lower, x, eps], Float32);
            let exponential = expm1(&mut body, clipped);
            let difference = body.binary("Sub", exponential, x, Float32);
            let curved = body.binary("Mul", difference, n, Float32);
            let branch = body.ternary("Where", [positive, quadratic, curved], Float32);
            body.binary("Add", branch, linear, Float32)
        }
        _ => return None,
    };
    let mut result_node = if dtype == Float32 {
        Node::new(node.id, "Identity", vec![Some(result)], vec![*output])
    } else {
        let mut cast = Node::new(node.id, "Cast", vec![Some(result)], vec![*output]);
        cast.attributes
            .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
        cast
    };
    result_node.version = Some(29);
    Some(result_node)
}

fn softplus(x: f32) -> f32 {
    if x > 20. { x } else { x.exp().ln_1p() }
}

fn gelu_tanh(body: &mut Body<'_>, x: ValueId) -> ValueId {
    let half = body.float(0.5);
    let one = body.float(1.);
    let cubic = body.float(0.044715);
    let scale = body.float(0.797_884_6);
    let cubic = body.binary("Mul", cubic, x, Float32);
    let cubic = body.binary("Mul", cubic, x, Float32);
    let cubic = body.binary("Add", one, cubic, Float32);
    let linear = body.binary("Mul", scale, x, Float32);
    let scaled = body.binary("Mul", linear, cubic, Float32);
    let tanh = body.unary("Tanh", scaled, Float32);
    let gate = body.binary("Add", one, tanh, Float32);
    let half = body.binary("Mul", half, x, Float32);
    body.binary("Mul", half, gate, Float32)
}

fn expm1(body: &mut Body<'_>, x: ValueId) -> ValueId {
    // Keep relative precision near zero, where subtraction loses low bits.
    let one = body.float(1.);
    let half = body.float(0.5);
    let sixth = body.float(1. / 6.);
    let cutoff = body.float(0.002);
    let abs = body.unary("Abs", x, Float32);
    let small = body.binary("Less", abs, cutoff, Bool);
    let exp = body.unary("Exp", x, Float32);
    let difference = body.binary("Sub", exp, one, Float32);
    let series = body.binary("Mul", sixth, x, Float32);
    let series = body.binary("Add", half, series, Float32);
    let series = body.binary("Mul", series, x, Float32);
    let series = body.binary("Add", one, series, Float32);
    let series = body.binary("Mul", x, series, Float32);
    body.ternary("Where", [small, series, difference], Float32)
}
