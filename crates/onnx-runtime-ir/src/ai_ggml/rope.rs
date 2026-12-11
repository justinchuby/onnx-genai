use super::{emit_float_node, emit_node, glu_scalar, inline_constant, int64_vector};
use crate::{Attribute, DataType, Graph, Node, ValueId};

fn shape(graph: &Graph, id: ValueId, name: &str) -> Result<Vec<usize>, String> {
    graph
        .value(id)
        .tensor_shape()
        .and_then(|dims| {
            dims.iter()
                .map(|d| d.as_static().filter(|&n| n > 0 && n <= i32::MAX as usize))
                .collect()
        })
        .ok_or_else(|| format!("declare Rope {name} with positive static INT32 extents"))
}

fn binary(graph: &mut Graph, op: &str, lhs: ValueId, rhs: ValueId) -> ValueId {
    emit_float_node(graph, op, 14, vec![Some(lhs), Some(rhs)])
}

fn reshape(graph: &mut Graph, x: ValueId, dims: &[i64]) -> ValueId {
    let dims = int64_vector(graph, dims);
    emit_float_node(graph, "Reshape", 14, vec![Some(x), Some(dims)])
}

fn cast(graph: &mut Graph, x: ValueId, dtype: DataType) -> ValueId {
    emit_node(
        graph,
        "Cast",
        13,
        vec![Some(x)],
        dtype,
        [("to", Attribute::Int(i64::from(dtype.to_onnx())))],
    )
}

fn gather(graph: &mut Graph, x: ValueId, indices: &[i64]) -> ValueId {
    let indices = int64_vector(graph, indices);
    emit_node(
        graph,
        "Gather",
        13,
        vec![Some(x), Some(indices)],
        DataType::Float32,
        [("axis", Attribute::Int(-1))],
    )
}

fn float_vector(
    graph: &mut Graph,
    dims: Vec<usize>,
    data: impl IntoIterator<Item = f32>,
) -> ValueId {
    inline_constant(
        graph,
        DataType::Float32,
        dims,
        data.into_iter().flat_map(f32::to_le_bytes).collect(),
    )
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(x), Some(positions), options @ ..], [Some(y)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err("provide Rope X, positions, optional frequency factors, and one output".into());
    };
    let factors = match options {
        [] => None,
        [factors] => *factors,
        _ => return Err("Rope takes at most three input slots".into()),
    };
    let dtype = graph.value(*x).dtype;
    let target = graph.value(*y);
    if !matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || (target.dtype != dtype && target.dtype != DataType::Undefined)
        || graph.value(*positions).dtype != DataType::Int32
    {
        return Err(
            "Rope requires matching FLOAT, FLOAT16, or BFLOAT16 X and output, with INT32 positions"
                .into(),
        );
    }
    let dims = shape(graph, *x, "X")?;
    let position_shape = shape(graph, *positions, "positions")?;
    let ([leading @ .., tokens, _, width], [position_count]) =
        (dims.as_slice(), position_shape.as_slice())
    else {
        return Err("Rope expects X [T,H,D] or [B,T,H,D] and positions [T]".into());
    };
    if leading.len() > 1
        || tokens != position_count
        || width % 2 != 0
        || crate::checked_numel(&dims).is_none_or(|n| n > i32::MAX as usize - 3)
    {
        return Err("Rope input must have one position per token, an even head width, and a representable INT32 element count".into());
    }
    if target.tensor_shape().is_some_and(|shape| {
        shape.len() != dims.len()
            || shape
                .iter()
                .zip(&dims)
                .any(|(d, &n)| d.as_static().is_some_and(|a| a != n))
    }) {
        return Err(format!("declare Rope output to match X shape {dims:?}"));
    }
    for name in node.attributes.keys() {
        if !matches!(
            name.as_str(),
            "mode"
                | "rotary_dim"
                | "offset"
                | "freq_base"
                | "freq_scale"
                | "ext_factor"
                | "attn_factor"
                | "n_ctx_orig"
                | "beta_fast"
                | "beta_slow"
                | "truncate"
        ) {
            return Err(format!("remove unsupported Rope attribute {name:?}"));
        }
    }
    let adjacent = match node.attr("mode").and_then(Attribute::as_str) {
        Some("normal") => true,
        Some("neox") => false,
        _ => return Err("declare Rope mode as normal or neox".into()),
    };
    let integer = |name, default| {
        node.attr(name)
            .map_or(default, Attribute::as_int)
            .filter(|&n| (0..=i64::from(i32::MAX)).contains(&n))
            .ok_or_else(|| format!("declare Rope {name} as a nonnegative INT32"))
    };
    let rotary = integer("rotary_dim", None)? as usize;
    let offset = integer("offset", Some(0))? as usize;
    if rotary == 0 || rotary % 2 != 0 || offset % 2 != 0 || offset + rotary > *width {
        return Err(format!(
            "Rope rotary_dim must be positive and even, with an even offset and a range inside head width {width}"
        ));
    }
    let float = |name, default| match node.attr(name) {
        None => Ok(default),
        Some(Attribute::Float(v)) if v.is_finite() => Ok(*v),
        _ => Err(format!("set Rope {name} to a finite FLOAT")),
    };
    let base = float("freq_base", 10000.)?;
    let scale = float("freq_scale", 1.)?;
    let ext = float("ext_factor", 0.)?;
    let mut gain = float("attn_factor", 1.)?;
    let ctx = integer("n_ctx_orig", Some(0))?;
    let fast = float("beta_fast", 0.)?;
    let slow = float("beta_slow", 0.)?;
    let truncate = integer("truncate", Some(1))?;
    if base <= 0.
        || scale <= 0.
        || truncate > 1
        || (ext != 0. && (base <= 1. || ctx == 0 || fast <= 0. || slow <= 0.))
    {
        return Err("Rope requires positive freq_base and freq_scale, truncate 0 or 1, and positive context and beta values with freq_base > 1 for YaRN".into());
    }
    let half = rotary / 2;
    let factor_len = if let Some(id) = factors {
        let shape = shape(graph, id, "frequency factors")?;
        match shape.as_slice() {
            &[len] if len >= half && graph.value(id).dtype == DataType::Float32 => len,
            _ => {
                return Err(format!(
                    "Rope frequency factors must be a FLOAT vector with at least {half} elements"
                ));
            }
        }
    } else {
        0
    };

    let step = base.powf(-2. / rotary as f32);
    let freq = float_vector(
        graph,
        vec![half],
        (0..half).scan(1., |f, _| {
            let next = *f;
            *f *= step;
            Some(next)
        }),
    );
    let positions = cast(graph, *positions, DataType::Float32);
    let positions = reshape(graph, positions, &[*tokens as i64, 1]);
    let mut angles = binary(graph, "Mul", positions, freq);
    if let Some(factors) = factors {
        let factors = if factor_len == half {
            factors
        } else {
            gather(graph, factors, &(0..half as i64).collect::<Vec<_>>())
        };
        angles = binary(graph, "Div", angles, factors);
    }
    let scale_value = glu_scalar(graph, scale);
    let mut phase = binary(graph, "Mul", angles, scale_value);
    if ext != 0. {
        let correction = |beta: f32| {
            rotary as f32 * (ctx as f32 / (beta * 2. * std::f32::consts::PI)).ln()
                / (2. * base.ln())
        };
        let (mut low, mut high) = (correction(fast), correction(slow));
        if truncate != 0 {
            low = low.floor();
            high = high.ceil();
        }
        low = low.max(0.);
        high = high.min((rotary - 1) as f32);
        let mix = (0..half)
            .map(|i| ext * (1. - ((i as f32 - low) / (high - low).max(0.001)).clamp(0., 1.)));
        let weight_interp = float_vector(graph, vec![half], mix.clone().map(|r| 1. - r));
        let weight_extrap = float_vector(graph, vec![half], mix);
        let interp = binary(graph, "Mul", phase, weight_interp);
        let extrap = binary(graph, "Mul", angles, weight_extrap);
        phase = binary(graph, "Add", interp, extrap);
        gain *= 1. + 0.1 * (1. / scale).ln();
    }
    let phase = reshape(graph, phase, &[*tokens as i64, 1, half as i64]);
    let mut cosine = emit_float_node(graph, "Cos", 7, vec![Some(phase)]);
    let mut sine = emit_float_node(graph, "Sin", 7, vec![Some(phase)]);
    if gain != 1. {
        let scale = glu_scalar(graph, gain);
        cosine = binary(graph, "Mul", cosine, scale);
        sine = binary(graph, "Mul", sine, scale);
    }
    let x = if dtype == DataType::Float32 {
        *x
    } else {
        cast(graph, *x, DataType::Float32)
    };
    let a_indices: Vec<_> = (0..half)
        .map(|i| (offset + if adjacent { 2 * i } else { i }) as i64)
        .collect();
    let b_indices: Vec<_> = (0..half)
        .map(|i| (offset + if adjacent { 2 * i + 1 } else { half + i }) as i64)
        .collect();
    let a = gather(graph, x, &a_indices);
    let b = gather(graph, x, &b_indices);
    let ac = binary(graph, "Mul", a, cosine);
    let bs = binary(graph, "Mul", b, sine);
    let as_ = binary(graph, "Mul", a, sine);
    let bc = binary(graph, "Mul", b, cosine);
    let first = binary(graph, "Sub", ac, bs);
    let second = binary(graph, "Add", as_, bc);
    let concat = |graph: &mut Graph, values| {
        emit_node(
            graph,
            "Concat",
            13,
            values,
            DataType::Float32,
            [("axis", Attribute::Int(-1))],
        )
    };
    let pairs = concat(graph, vec![Some(first), Some(second)]);
    let pairs = if adjacent {
        let indices: Vec<_> = (0..half as i64)
            .flat_map(|i| [i, i + half as i64])
            .collect();
        gather(graph, pairs, &indices)
    } else {
        pairs
    };
    let mut parts = Vec::new();
    if offset > 0 {
        parts.push(Some(gather(
            graph,
            x,
            &(0..offset as i64).collect::<Vec<_>>(),
        )));
    }
    parts.push(Some(pairs));
    if offset + rotary < *width {
        parts.push(Some(gather(
            graph,
            x,
            &((offset + rotary) as i64..*width as i64).collect::<Vec<_>>(),
        )));
    }
    let data = if parts.len() == 1 {
        pairs
    } else {
        concat(graph, parts)
    };
    let mut result = if dtype == DataType::Float32 {
        Node::new(node.id, "Identity", vec![Some(data)], vec![*y])
    } else {
        let mut cast = Node::new(node.id, "Cast", vec![Some(data)], vec![*y]);
        cast.attributes
            .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
        cast
    };
    result.version = Some(13);
    result.name.clone_from(&node.name);
    Ok(result)
}
