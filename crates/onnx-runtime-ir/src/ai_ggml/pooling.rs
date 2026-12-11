use super::{POOL_1D, emit_float_node, emit_node, glu_scalar, inline_constant, int64_vector};
use crate::{Attribute, DataType, Graph, Node, NodeId, pooling::Window2d};

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(input)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err(format!("provide {} one input and one output", node.op_type));
    };
    let x = graph.value(*input);
    let dtype = x.dtype;
    if !matches!(dtype, DataType::Float32 | DataType::Float16)
        || !matches!(
            graph.value(*output).dtype,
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
    let outer = shape.len() - spatial_rank;
    let planes = crate::checked_numel(&shape[..outer])
        .filter(|&n| n <= i32::MAX as usize)
        .ok_or("ggml pooling leading extent exceeds INT32")?;
    let height = if one_dimensional { 1 } else { shape[outer] };
    let width = shape[shape.len() - 1];
    let input_shape = [planes, 1, height, width];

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
    let [_, _, oh, ow] = Window2d::parse(&pool)?.output_shape(&input_shape)?;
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
