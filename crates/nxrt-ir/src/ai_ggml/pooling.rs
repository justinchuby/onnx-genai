use super::{POOL_1D, emit_float_node, emit_node, glu_scalar, inline_constant, int64_vector};
use crate::{Attribute, DataType, Graph, Node, pooling::Window2d};

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(input)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err(format!("provide {} one input and one output", node.op_type));
    };
    let x = graph.value(*input);
    let dtype = x.dtype();
    if !matches!(dtype, DataType::Float32 | DataType::Float16)
        || !matches!(
            graph.value(*output).dtype(),
            DataType::Float32 | DataType::Undefined
        )
    {
        return Err(format!(
            "{} requires FLOAT or FLOAT16 input and FLOAT output",
            node.op_type
        ));
    }
    let one_dimensional = node.op_type == POOL_1D;
    let spatial_rank = if one_dimensional { 1 } else { 2 };
    let shape: Vec<usize> = x.tensor_shape()
        .filter(|dims| (spatial_rank..=4).contains(&dims.len()))
        .and_then(|dims| dims.iter().map(|dim| {
            dim.as_static().filter(|&n| n > 0 && n <= i32::MAX as usize)
        }).collect())
        .ok_or_else(|| format!("declare {} input with positive static INT32 dimensions and rank {spatial_rank} through four", node.op_type))?;
    let outer = shape.len() - spatial_rank;
    let planes = crate::checked_numel(&shape[..outer])
        .filter(|&n| n <= i32::MAX as usize)
        .ok_or("ggml pooling leading extent exceeds INT32")?;
    let height = if one_dimensional { 1 } else { shape[outer] };
    let width = shape[shape.len() - 1];
    let input_shape = [planes, 1, height, width];

    let mut pool = window_node(node, one_dimensional)?;
    let window = Window2d::parse(&pool)?;
    let max = window.max;
    let pw = i64::from(window.pads[1]);
    let kernel = window.kernel.map(i64::from);
    let strides = window.strides.map(i64::from);
    let [_, _, oh, ow] = window.output_shape(&input_shape)?;
    if oh == 0 || ow == 0 || oh > i32::MAX as usize || ow > i32::MAX as usize {
        return Err(format!(
            "{} output spatial shape [{oh},{ow}] must have positive INT32 extents",
            node.op_type
        ));
    }
    let mut expected = shape[..outer].to_vec();
    if !one_dimensional {
        expected.push(oh);
    }
    expected.push(ow);
    if graph.value(*output).tensor_shape().is_some_and(|dims| {
        dims.len() != expected.len()
            || dims
                .iter()
                .zip(&expected)
                .any(|(dim, &n)| dim.as_static().is_some_and(|actual| actual != n))
    }) {
        return Err(format!(
            "declare {} output with shape {expected:?}",
            node.op_type
        ));
    }
    let input = if dtype == DataType::Float16 {
        emit_node(
            graph,
            "Cast",
            13,
            vec![Some(*input)],
            DataType::Float32,
            [("to", Attribute::Int(i64::from(DataType::Float32.to_onnx())))],
        )
    } else {
        *input
    };
    let dims = int64_vector(graph, &input_shape.map(|n| n as i64));
    let input = emit_float_node(graph, "Reshape", 14, vec![Some(input), Some(dims)]);
    let pooled = graph.create_value(DataType::Float32, crate::static_shape([planes, 1, oh, ow]));
    pool.inputs = vec![Some(input)];
    pool.outputs = vec![Some(pooled)];
    graph.insert_node(pool);
    let normalized = if max {
        let floor = glu_scalar(graph, -f32::MAX);
        emit_float_node(graph, "Max", 13, vec![Some(pooled), Some(floor)])
    } else if one_dimensional && pw >= kernel[1].min(width as i64) {
        // ggml produces zero for a window with no in-bounds samples.
        let valid = (0..ow)
            .map(|i| {
                let start = i as i64 * strides[1] - pw;
                u8::from(start < width as i64 && start + kernel[1] > 0)
            })
            .collect();
        let valid = inline_constant(graph, DataType::Bool, vec![ow], valid);
        let zero = glu_scalar(graph, 0.);
        emit_float_node(
            graph,
            "Where",
            16,
            vec![Some(valid), Some(pooled), Some(zero)],
        )
    } else {
        pooled
    };
    let dims = int64_vector(
        graph,
        &expected.iter().map(|&n| n as i64).collect::<Vec<_>>(),
    );
    let mut finish = Node::new(
        node.id,
        "Reshape",
        vec![Some(normalized), Some(dims)],
        vec![*output],
    );
    finish.version = Some(14);
    finish.name.clone_from(&node.name);
    Ok(finish)
}

fn window_node(node: &Node, one_dimensional: bool) -> Result<Node, String> {
    let spatial_rank = if one_dimensional { 1 } else { 2 };
    for key in node.attributes.keys() {
        if !matches!(key.as_str(), "mode" | "kernel_shape" | "strides" | "pads") {
            return Err(format!(
                "remove unsupported {} attribute {key:?}",
                node.op_type
            ));
        }
    }
    let max = match node.attr("mode").and_then(Attribute::as_str) {
        Some("max") => true,
        Some("average") => false,
        _ => return Err(format!("{} mode must be 'max' or 'average'", node.op_type)),
    };
    let pair = |name, default, min| {
        let values = match node.attr(name) {
            None if name != "kernel_shape" => vec![default; spatial_rank],
            Some(Attribute::Ints(values))
                if values.len() == spatial_rank
                    && values.iter().all(|&n| n >= min && i32::try_from(n).is_ok()) =>
            {
                values.clone()
            }
            _ => {
                return Err(format!(
                    "declare {} {name} with {spatial_rank} INT32 spatial values >= {min}",
                    node.op_type
                ));
            }
        };
        Ok(if one_dimensional {
            [default, values[0]]
        } else {
            [values[0], values[1]]
        })
    };
    let kernel = pair("kernel_shape", 1, 1)?;
    let strides = pair("strides", 1, 1)?;
    let [ph, pw] = pair("pads", 0, 0)?;
    let mut pool = Node::new(
        node.id,
        if max { "MaxPool" } else { "AveragePool" },
        vec![],
        vec![],
    );
    pool.version = Some(11);
    pool.attributes.extend([
        ("kernel_shape".into(), Attribute::Ints(kernel.to_vec())),
        ("strides".into(), Attribute::Ints(strides.to_vec())),
        ("pads".into(), Attribute::Ints(vec![ph, pw, ph, pw])),
    ]);
    if !max && !one_dimensional {
        pool.attributes
            .insert("count_include_pad".into(), Attribute::Int(1));
    }
    Ok(pool)
}

pub fn backward_window(node: &Node, shape: &[usize]) -> Result<(Window2d, Vec<usize>), String> {
    super::arithmetic::validate_shape(shape.to_vec(), "Pool2dBack X")?;
    if shape.len() < 2 {
        return Err("Pool2dBack X must have two spatial axes".into());
    }
    let pool = window_node(node, false)?;
    let window = Window2d::parse(&pool)?;
    window.kernel[0]
        .checked_mul(window.kernel[1])
        .ok_or("Pool2dBack kernel area must fit INT32")?;
    let spatial = shape.len() - 2;
    let [_, _, height, width] = window.output_shape(&[1, 1, shape[spatial], shape[spatial + 1]])?;
    let mut gradient = shape[..spatial].to_vec();
    gradient.extend([height, width]);
    super::arithmetic::validate_shape(gradient.clone(), "Pool2dBack DY")?;
    Ok((window, gradient))
}

pub(super) fn lower_back(graph: &Graph, node: &Node) -> Result<Node, String> {
    let ([Some(dy), Some(x)], [Some(dx)]) = (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err("bind Pool2dBack inputs DY and X and one output DX".into());
    };
    if graph.value(*dy).dtype() != DataType::Float32 || graph.value(*x).dtype() != DataType::Float32
    {
        return Err("Pool2dBack requires FLOAT DY and X".into());
    }
    let x_shape = super::arithmetic::shape(graph, *x, "Pool2dBack X")?;
    let (_, expected) = backward_window(node, &x_shape)?;
    let grad_shape = super::arithmetic::shape(graph, *dy, "Pool2dBack DY")?;
    if grad_shape != expected {
        return Err(format!(
            "Pool2dBack DY has shape {grad_shape:?}; expected {expected:?}"
        ));
    }
    super::arithmetic::validate_output(
        graph,
        *dx,
        super::POOL_2D_BACK,
        DataType::Float32,
        &x_shape,
    )?;
    let mut result = node.clone();
    result.domain = crate::RUNTIME_DOMAIN.into();
    result.version = Some(1);
    Ok(result)
}
