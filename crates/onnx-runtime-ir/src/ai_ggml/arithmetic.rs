use super::{
    ADD, ADD_CAST, CLAMP, LEAKY_RELU, PACKED_ADD, REPEAT, SCALE, SQR, emit_float_node, emit_node,
    glu_scalar, inline_constant,
};
use crate::{
    Attribute, DataType, Graph, Node, NodeId, ValueId, checked_numel,
    dequantize_packed::{Format, Metadata},
    static_shape,
};

pub(super) fn validate_shape(dims: Vec<usize>, label: &str) -> Result<Vec<usize>, String> {
    if (1..=4).contains(&dims.len())
        && !dims.contains(&0)
        && checked_numel(&dims).is_some_and(|n| n <= i32::MAX as usize - 3)
    {
        Ok(dims)
    } else {
        Err(format!(
            "declare {label} with one through four positive dimensions and an INT32 element count"
        ))
    }
}

pub(super) fn shape(graph: &Graph, id: ValueId, label: &str) -> Result<Vec<usize>, String> {
    let shape = graph
        .value(id)
        .tensor_shape()
        .and_then(|dims| dims.iter().map(|dim| dim.as_static()).collect())
        .ok_or_else(|| format!("declare {label} with static dimensions"))?;
    validate_shape(shape, label)
}

pub(super) fn validate_output(
    graph: &Graph,
    output: ValueId,
    op: &str,
    dtype: DataType,
    expected: &[usize],
) -> Result<(), String> {
    let target = graph.value(output);
    if (target.dtype() != dtype && target.dtype() != DataType::Undefined)
        || target.tensor_shape().is_some_and(|actual| {
            actual.len() != expected.len()
                || actual
                    .iter()
                    .zip(expected)
                    .any(|(d, &n)| d.as_static().is_some_and(|a| a != n))
        })
    {
        return Err(format!(
            "declare {op} output as {dtype:?} with shape {expected:?}"
        ));
    }
    Ok(())
}

fn gather_indices(
    graph: &mut Graph,
    axis: usize,
    period: usize,
    extents: &[usize],
) -> Result<ValueId, String> {
    let count = extents.iter().product::<usize>();
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(count * size_of::<i32>())
        .map_err(|_| {
            format!(
                "cannot allocate ggml repeat indices for axis {axis}; reduce the destination extent"
            )
        })?;
    for i in 0..count {
        // The first gather can introduce leading axes. Each such slice
        // starts its source traversal at the same element.
        let index = (i % extents[extents.len() - 1] % period) as i32;
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    Ok(inline_constant(
        graph,
        DataType::Int32,
        extents.to_vec(),
        bytes,
    ))
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let [Some(output)] = node.outputs.as_slice() else {
        return Err(format!("provide {} exactly one output", node.op_type));
    };
    let mut packed = None;
    let add_cast = node.op_type == ADD_CAST;
    let (data, source, dtype, expected) = if node.op_type == REPEAT {
        let [Some(x)] = node.inputs.as_slice() else {
            return Err("provide Repeat one input X".into());
        };
        let dtype = graph.value(*x).dtype();
        if !matches!(
            dtype,
            DataType::Float32
                | DataType::Float16
                | DataType::BFloat16
                | DataType::Int16
                | DataType::Int32
        ) {
            return Err("Repeat requires FLOAT, FLOAT16, BFLOAT16, INT16 or INT32 input".into());
        }
        let target = match (
            node.attributes.len(),
            node.attr("shape").and_then(Attribute::as_ints),
        ) {
            (1, Some(dims)) => dims
                .iter()
                .map(|&d| usize::try_from(d).ok())
                .collect::<Option<Vec<_>>>(),
            _ => None,
        }
        .ok_or("declare Repeat integer attribute shape with the destination dimensions")?;
        (None, *x, dtype, validate_shape(target, "Repeat output")?)
    } else {
        let [Some(a), Some(b)] = node.inputs.as_slice() else {
            return Err(format!("provide {} two operands A and B", node.op_type));
        };
        let lhs = graph.value(*a).dtype();
        let rhs = graph.value(*b).dtype();
        let low_precision = matches!(lhs, DataType::Float16 | DataType::BFloat16);
        let dims = if (add_cast || node.op_type == ADD)
            && lhs == DataType::Uint8
            && rhs == DataType::Float32
        {
            if node.attributes.len() != 2 {
                return Err(
                    "packed Add and AddCast require only 'format' and logical 'shape' attributes"
                        .into(),
                );
            }
            let meta = Metadata::from_node(node)?;
            // The ggml Add kernel excludes dot-product intermediate encodings.
            if matches!(meta.format(), Format::Q8_1 | Format::Q8K) {
                return Err(format!(
                    "AddCast does not support {} A; use a GGUF weight encoding",
                    meta.format().name()
                ));
            }
            if shape(graph, *a, "packed AddCast A")? != [meta.packed_bytes()] {
                return Err(format!(
                    "declare packed AddCast A as a UINT8 vector of {} bytes",
                    meta.packed_bytes()
                ));
            }
            if !add_cast {
                if !super::packed_add_can_encode(meta.format()) {
                    return Err(format!(
                        "packed Add has no registered encoder for {}; use AddCast for FLOAT output",
                        meta.format().name()
                    ));
                }
                let dims = validate_shape(meta.shape().to_vec(), "packed Add logical A")?;
                if shape(graph, *b, "packed Add B")? != dims {
                    return Err(format!("packed Add B must have A's logical shape {dims:?}"));
                }
                let target = graph.value(*output);
                if !matches!(target.dtype(), DataType::Undefined | DataType::Uint8)
                    || target.tensor_shape().is_some_and(|shape| {
                        shape.len() != 1
                            || shape[0]
                                .as_static()
                                .is_some_and(|n| n != meta.packed_bytes())
                    })
                {
                    return Err(format!(
                        "declare packed Add output as a UINT8 vector of {} bytes",
                        meta.packed_bytes()
                    ));
                }
                let mut lowered = node.clone();
                lowered.domain = crate::RUNTIME_DOMAIN.into();
                lowered.version = Some(1);
                lowered.op_type = PACKED_ADD.into();
                return Ok(lowered);
            }
            let dims = validate_shape(meta.shape().to_vec(), "AddCast A")?;
            packed = Some(meta);
            dims
        } else {
            let supported = if add_cast {
                low_precision && rhs == DataType::Float32
            } else {
                (lhs == DataType::Float32 && rhs == lhs)
                    || (low_precision && (rhs == lhs || rhs == DataType::Float32))
            };
            if !supported || !node.attributes.is_empty() {
                return Err(format!(
                    "{} does not accept {lhs:?} A and {rhs:?} B with these attributes; use supported dense types with no attributes or packed AddCast with FLOAT B",
                    node.op_type
                ));
            }
            shape(graph, *a, "arithmetic A")?
        };
        (
            Some(*a),
            *b,
            if add_cast { DataType::Float32 } else { lhs },
            dims,
        )
    };

    validate_output(graph, *output, &node.op_type, dtype, &expected)?;
    let source_shape = shape(graph, source, "repeat source")?;
    if source_shape.len() > expected.len() {
        return Err(format!(
            "ggml repeat input rank exceeds destination rank: {source_shape:?} into {expected:?}"
        ));
    }
    if packed.is_some() && source_shape != expected {
        return Err(format!(
            "packed AddCast B must match logical A shape {expected:?}, got {source_shape:?}"
        ));
    }
    if add_cast && source_shape.last() != expected.last() {
        return Err("AddCast requires the same innermost row width in A and B".into());
    }
    let leading = expected.len() - source_shape.len();
    if source_shape
        .iter()
        .zip(&expected[leading..])
        .any(|(&src, &dst)| dst % src != 0)
    {
        return Err(format!(
            "ggml repeat destination {expected:?} must be whole multiples of right-aligned input {source_shape:?}"
        ));
    }

    let mut steps = Vec::new();
    if data.is_none() && leading > 0 {
        steps.push((0, source_shape[0], &expected[..=leading]));
    }
    for (axis, (&period, &extent)) in source_shape.iter().zip(&expected[leading..]).enumerate() {
        if period == extent
            || (data.is_some() && period == 1)
            || (data.is_none() && leading > 0 && axis == 0)
        {
            continue;
        }
        let dst_axis = axis + leading;
        let output_axis = if data.is_some() { axis } else { dst_axis };
        steps.push((output_axis, period, &expected[dst_axis..=dst_axis]));
    }
    if data.is_none() && steps.is_empty() {
        steps.push((0, source_shape[0], &expected[..1]));
    }

    let cast_attrs = |to: DataType| [("to", Attribute::Int(i64::from(to.to_onnx())))];
    let to_float = |graph: &mut Graph, id| {
        if graph.value(id).dtype() == DataType::Float32 {
            id
        } else {
            emit_node(
                graph,
                "Cast",
                13,
                vec![Some(id)],
                DataType::Float32,
                cast_attrs(DataType::Float32),
            )
        }
    };
    let mut repeated = if data.is_some() {
        to_float(graph, source)
    } else {
        source
    };
    let repeated_dtype = if data.is_some() {
        DataType::Float32
    } else {
        dtype
    };
    let mut steps = steps.into_iter().peekable();
    while let Some((axis, period, extents)) = steps.next() {
        let indices = gather_indices(graph, axis, period, extents)?;
        let inputs = vec![Some(repeated), Some(indices)];
        let attr = Attribute::Int(axis as i64);
        if data.is_none() && steps.peek().is_none() {
            let mut gather = Node::new(node.id, "Gather", inputs, vec![*output]);
            gather.version = Some(13);
            gather.attributes.insert("axis".into(), attr);
            gather.name.clone_from(&node.name);
            return Ok(gather);
        }
        repeated = emit_node(
            graph,
            "Gather",
            13,
            inputs,
            repeated_dtype,
            [("axis", attr)],
        );
    }
    let a = data.ok_or("Repeat requires a valid gather step; check its static shape")?;
    let a = if let Some(meta) = packed {
        let decoded = graph.create_value(
            DataType::Float32,
            static_shape(meta.shape().iter().copied()),
        );
        let mut decode = Node::new(NodeId(0), "DequantizePacked", vec![Some(a)], vec![decoded]);
        decode.version = Some(29);
        decode.attributes.clone_from(&node.attributes);
        graph.insert_node(decode);
        decoded
    } else {
        to_float(graph, a)
    };
    let op = if add_cast { "Add" } else { &node.op_type };
    let inputs = vec![Some(a), Some(repeated)];
    let mut lowered = if dtype == DataType::Float32 {
        Node::new(node.id, op, inputs, vec![*output])
    } else {
        let result = emit_float_node(graph, op, 13, inputs);
        let mut cast = Node::new(node.id, "Cast", vec![Some(result)], vec![*output]);
        cast.attributes
            .extend(cast_attrs(dtype).map(|(name, value)| (name.into(), value)));
        cast
    };
    lowered.version = Some(13);
    lowered.name.clone_from(&node.name);
    Ok(lowered)
}

pub(super) fn lower_scalar(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(x)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err(format!(
            "provide {} one input X and one output",
            node.op_type
        ));
    };
    let dtype = graph.value(*x).dtype();
    if !matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        return Err(format!(
            "{} requires FLOAT, FLOAT16 or BFLOAT16 X",
            node.op_type
        ));
    }
    let expected = shape(graph, *x, "X")?;
    validate_output(graph, *output, &node.op_type, dtype, &expected)?;
    enum Operation {
        Scale(f32, f32),
        Clamp(f32, f32),
        LeakyRelu(f32),
        Unary,
    }
    let attr = |key| node.attr(key).and_then(Attribute::as_float);
    let op = match node.op_type.as_str() {
        SCALE => match (node.attributes.len(), attr("scale"), attr("bias")) {
            (1, Some(scale), None) => Operation::Scale(scale, 0.0),
            (2, Some(scale), Some(bias)) => Operation::Scale(scale, bias),
            _ => return Err("Scale requires FLOAT attribute scale and optional FLOAT bias".into()),
        },
        CLAMP => match (node.attributes.len(), attr("min"), attr("max")) {
            (2, Some(min), Some(max)) => Operation::Clamp(min, max),
            _ => return Err("Clamp requires FLOAT attributes min and max".into()),
        },
        LEAKY_RELU => match (node.attributes.len(), attr("negative_slope")) {
            (1, Some(slope)) => Operation::LeakyRelu(slope),
            _ => return Err("LeakyRelu requires FLOAT attribute negative_slope".into()),
        },
        _ if node.attributes.is_empty() => Operation::Unary,
        _ => return Err(format!("remove attributes from {}", node.op_type)),
    };

    let cast_attr = |to: DataType| ("to", Attribute::Int(i64::from(to.to_onnx())));
    let narrow = dtype != DataType::Float32;
    let x = if narrow {
        emit_node(
            graph,
            "Cast",
            13,
            vec![Some(*x)],
            DataType::Float32,
            [cast_attr(DataType::Float32)],
        )
    } else {
        *x
    };

    let (op, version, inputs) = match op {
        Operation::Scale(scale, bias) => {
            let scale = glu_scalar(graph, scale);
            let mul = vec![Some(x), Some(scale)];
            if bias == 0.0 && !narrow {
                ("Mul", 13, mul)
            } else {
                let product = emit_float_node(graph, "Mul", 13, mul);
                let bias = glu_scalar(graph, bias);
                ("Add", 13, vec![Some(product), Some(bias)])
            }
        }
        Operation::Clamp(min, max) => {
            // Equal or unordered operands select the right-hand value.
            let min = glu_scalar(graph, min);
            let max = glu_scalar(graph, max);
            let less = emit_node(
                graph,
                "Less",
                13,
                vec![Some(x), Some(max)],
                DataType::Bool,
                [],
            );
            let upper = emit_float_node(graph, "Where", 9, vec![Some(less), Some(x), Some(max)]);
            let greater = emit_node(
                graph,
                "Greater",
                13,
                vec![Some(upper), Some(min)],
                DataType::Bool,
                [],
            );
            ("Where", 9, vec![Some(greater), Some(upper), Some(min)])
        }
        Operation::LeakyRelu(slope) => {
            // Use the two ordered masks from ggml. NaN selects zero in
            // both masks, and zero passes through the full expression.
            let zero = glu_scalar(graph, 0.0);
            let positive = emit_node(
                graph,
                "Greater",
                13,
                vec![Some(x), Some(zero)],
                DataType::Bool,
                [],
            );
            let positive =
                emit_float_node(graph, "Where", 9, vec![Some(positive), Some(x), Some(zero)]);
            let negative = emit_node(
                graph,
                "Less",
                13,
                vec![Some(x), Some(zero)],
                DataType::Bool,
                [],
            );
            let negative =
                emit_float_node(graph, "Where", 9, vec![Some(negative), Some(x), Some(zero)]);
            let slope = glu_scalar(graph, slope);
            let product = emit_float_node(graph, "Mul", 13, vec![Some(slope), Some(negative)]);
            ("Add", 13, vec![Some(positive), Some(product)])
        }
        Operation::Unary if node.op_type == "Tanh" => {
            // Preserve ggml's signed zero even on vector kernels that
            // implement tanh with a zero-normalizing approximation.
            let zero = glu_scalar(graph, 0.0);
            let is_zero = emit_node(
                graph,
                "Equal",
                13,
                vec![Some(x), Some(zero)],
                DataType::Bool,
                [],
            );
            let tanh = emit_float_node(graph, "Tanh", 13, vec![Some(x)]);
            ("Where", 9, vec![Some(is_zero), Some(x), Some(tanh)])
        }
        Operation::Unary if node.op_type == SQR => ("Mul", 13, vec![Some(x), Some(x)]),
        Operation::Unary => (node.op_type.as_str(), 13, vec![Some(x)]),
    };
    let mut result = if narrow {
        let value = emit_float_node(graph, op, version, inputs);
        let mut cast = Node::new(node.id, "Cast", vec![Some(value)], vec![*output]);
        let (name, attr) = cast_attr(dtype);
        cast.attributes.insert(name.into(), attr);
        cast.version = Some(13);
        cast
    } else {
        let mut result = Node::new(node.id, op, inputs, vec![*output]);
        result.version = Some(version);
        result
    };
    result.name.clone_from(&node.name);
    Ok(result)
}

pub(super) fn lower_activation_back(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let op = &node.op_type;
    let ([Some(dy), Some(x)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err(format!("provide {op} two inputs DY, X and one output"));
    };
    if !node.attributes.is_empty() {
        return Err(format!("remove attributes from {op}"));
    }
    let dtype = graph.value(*x).dtype();
    let dims = shape(graph, *x, "X")?;
    if !matches!(dtype, DataType::Float32 | DataType::Float16)
        || graph.value(*dy).dtype() != dtype
        || shape(graph, *dy, "DY")? != dims
    {
        return Err(format!(
            "{op} requires DY and X with identical shape and FLOAT or FLOAT16 dtype"
        ));
    }
    validate_output(graph, *output, op, dtype, &dims)?;

    let cast_attr = |to: DataType| ("to", Attribute::Int(i64::from(to.to_onnx())));
    let [dy, x] = [*dy, *x].map(|id| {
        if dtype == DataType::Float32 {
            id
        } else {
            emit_node(
                graph,
                "Cast",
                13,
                vec![Some(id)],
                DataType::Float32,
                [cast_attr(DataType::Float32)],
            )
        }
    });
    let binary =
        |graph: &mut Graph, op, a, b| emit_float_node(graph, op, 13, vec![Some(a), Some(b)]);
    let one = glu_scalar(graph, 1.0);
    let neg_x = emit_float_node(graph, "Neg", 13, vec![Some(x)]);
    let exp = emit_float_node(graph, "Exp", 13, vec![Some(neg_x)]);
    let denominator = binary(graph, "Add", one, exp);
    let sigmoid = binary(graph, "Div", one, denominator);
    let complement = binary(graph, "Sub", one, sigmoid);
    let scaled_grad = binary(graph, "Mul", dy, sigmoid);
    let factor = if op == super::SILU_BACK {
        let correction = binary(graph, "Mul", x, complement);
        binary(graph, "Add", one, correction)
    } else {
        complement
    };
    let mut result = if dtype == DataType::Float16 {
        let dx = binary(graph, "Mul", scaled_grad, factor);
        let mut cast = Node::new(node.id, "Cast", vec![Some(dx)], vec![*output]);
        let (name, attr) = cast_attr(dtype);
        cast.attributes.insert(name.into(), attr);
        cast
    } else {
        Node::new(
            node.id,
            "Mul",
            vec![Some(scaled_grad), Some(factor)],
            vec![*output],
        )
    };
    result.version = Some(13);
    result.name.clone_from(&node.name);
    Ok(result)
}
