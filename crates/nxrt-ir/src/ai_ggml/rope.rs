use super::{ROPE_BACK, emit_float_node, emit_node, glu_scalar, inline_constant, int64_vector};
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Normal,
    Neox,
    Multi,
    Interleaved,
    Vision,
}

impl Mode {
    fn parse(node: &Node) -> Result<Self, String> {
        match node.attr("mode").and_then(Attribute::as_str) {
            Some("normal") => Ok(Self::Normal),
            Some("neox") => Ok(Self::Neox),
            Some("mrope") => Ok(Self::Multi),
            Some("imrope") => Ok(Self::Interleaved),
            Some("vision") => Ok(Self::Vision),
            _ => Err("declare Rope mode as normal, neox, mrope, imrope, or vision".into()),
        }
    }

    fn multistream(self) -> bool {
        matches!(self, Self::Multi | Self::Interleaved | Self::Vision)
    }

    fn frequency_plan(self, sections: [usize; 4], count: usize, step: f32) -> (Vec<i64>, Vec<f32>) {
        let mut stream_ids = Vec::with_capacity(count);
        let mut frequencies = Vec::with_capacity(count);
        let [t, h, w, e] = sections;
        let period = t + h + w + e;
        let starts = [0, t, t + h, t + h + w];
        let mut theta = [1.; 4];
        for i in 0..count {
            let sector = if self.multistream() { i % period } else { 0 };
            if self == Self::Vision
                && let Some(reset) = starts.iter().position(|&start| start == sector)
            {
                theta[reset] = 1.;
            }
            let stream = match self {
                Self::Normal | Self::Neox => 0,
                Self::Interleaved => {
                    let axis = sector % 3;
                    if sector < 3 * sections[axis] { axis } else { 3 }
                }
                Self::Multi | Self::Vision => starts
                    .iter()
                    .rposition(|&start| sector >= start)
                    .unwrap_or(0),
            };
            stream_ids.push(stream as i64);
            frequencies.push(theta[stream]);
            for value in &mut theta {
                *value *= step;
            }
        }
        (stream_ids, frequencies)
    }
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
    let dtype = graph.value(*x).dtype();
    let target = graph.value(*y);
    if !matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || (target.dtype() != dtype && target.dtype() != DataType::Undefined)
        || graph.value(*positions).dtype() != DataType::Int32
    {
        return Err(
            "Rope requires matching FLOAT, FLOAT16, or BFLOAT16 X and output, with INT32 positions"
                .into(),
        );
    }
    let mode = Mode::parse(node)?;
    let adjacent = mode == Mode::Normal;
    let inverse = node.op_type == ROPE_BACK;
    let dims = shape(graph, *x, "X")?;
    let position_shape = shape(graph, *positions, "positions")?;
    let [leading @ .., tokens, _, width] = dims.as_slice() else {
        return Err("Rope expects X [T,H,D] or [B,T,H,D]".into());
    };
    let positions_match = if mode.multistream() {
        position_shape == [4, *tokens]
    } else {
        position_shape == [*tokens]
    };
    if leading.len() > 1
        || !positions_match
        || width % 2 != 0
        || crate::checked_numel(&dims).is_none_or(|n| n > i32::MAX as usize - 3)
    {
        return Err("Rope needs X [T,H,D] or [B,T,H,D] with even D and INT32 positions [T] or [4,T] for multistream modes".into());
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
                | "sections"
        ) {
            return Err(format!("remove unsupported Rope attribute {name:?}"));
        }
    }
    let integer = |name, default| {
        node.attr(name)
            .map_or(default, Attribute::as_int)
            .filter(|&n| (0..=i64::from(i32::MAX)).contains(&n))
            .ok_or_else(|| format!("declare Rope {name} as a nonnegative INT32"))
    };
    let rotary = integer("rotary_dim", None)? as usize;
    let offset = integer("offset", Some(0))? as usize;
    if rotary == 0
        || !rotary.is_multiple_of(2)
        || !offset.is_multiple_of(2)
        || offset + rotary > *width
    {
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
    let sections = if mode.multistream() {
        match node.attr("sections").and_then(Attribute::as_ints) {
            Some(&[t, h, w, e]) if [t, h, w, e].iter().all(|&n| n >= 0 && n <= *width as i64)
                && t + h + w > 0 && t + h + w + e <= *width as i64 => [t, h, w, e].map(|n| n as usize),
            _ => return Err("multistream Rope requires four nonnegative sections, a nonempty time/height/width group, and total sections no larger than head width".into()),
        }
    } else if node.attr("sections").is_some() {
        return Err("remove sections for scalar-position Rope".into());
    } else {
        [0; 4]
    };
    let span = if mode == Mode::Vision {
        if offset != 0 || rotary != width / 2 {
            return Err(
                "vision Rope requires offset=0 and rotary_dim equal to half the head width".into(),
            );
        }
        *width
    } else {
        rotary
    };
    let half = span / 2;
    let factor_len = if let Some(id) = factors {
        let shape = shape(graph, id, "frequency factors")?;
        match shape.as_slice() {
            &[len] if len >= half && graph.value(id).dtype() == DataType::Float32 => len,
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
    let (streams, frequencies) = mode.frequency_plan(sections, half, step);
    let freq = float_vector(graph, vec![half], frequencies);
    let positions = cast(graph, *positions, DataType::Float32);
    let positions = if mode.multistream() {
        let positions = emit_node(
            graph,
            "Transpose",
            13,
            vec![Some(positions)],
            DataType::Float32,
            [("perm", Attribute::Ints(vec![1, 0]))],
        );
        gather(graph, positions, &streams)
    } else {
        reshape(graph, positions, &[*tokens as i64, 1])
    };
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
    if inverse {
        sine = emit_float_node(graph, "Neg", 13, vec![Some(sine)]);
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
    if offset + span < *width {
        parts.push(Some(gather(
            graph,
            x,
            &((offset + span) as i64..*width as i64).collect::<Vec<_>>(),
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
