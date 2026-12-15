use super::{emit_float_node, emit_node, int64_vector};
use crate::{
    Attribute, DataType, Graph, Node, NodeId, ValueId,
    dequantize_packed::{Format, Metadata},
    static_shape,
};

fn shape(graph: &Graph, id: ValueId, label: &str) -> Result<Vec<usize>, String> {
    graph
        .value(id)
        .tensor_shape()
        .and_then(|dims| dims.iter().map(|dim| dim.as_static()).collect())
        .ok_or_else(|| format!("declare OutProd {label} with static dimensions"))
}

fn geometry(dims: &[usize], label: &str) -> Result<[usize; 4], String> {
    if !(2..=4).contains(&dims.len())
        || dims.contains(&0)
        || crate::checked_numel(dims).is_none_or(|count| count > i32::MAX as usize - 3)
    {
        return Err(format!(
            "OutProd {label} requires rank two through four and positive dimensions with an INT32 element count, got {dims:?}"
        ));
    }
    let mut padded = [1; 4];
    padded[4 - dims.len()..].copy_from_slice(dims);
    Ok(padded)
}

fn reshape(graph: &mut Graph, id: ValueId, dims: &[usize]) -> ValueId {
    let shape = int64_vector(graph, &dims.iter().map(|&d| d as i64).collect::<Vec<_>>());
    emit_float_node(graph, "Reshape", 14, vec![Some(id), Some(shape)])
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(a), Some(b)], [Some(out)]) = (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err("provide OutProd A, B, and one output".into());
    };
    let dtype = graph.value(*a).dtype();
    if graph.value(*b).dtype() != DataType::Float32
        || !matches!(
            graph.value(*out).dtype(),
            DataType::Float32 | DataType::Undefined
        )
    {
        return Err("OutProd B and output must be FLOAT".into());
    }
    let packed = if dtype == DataType::Uint8 {
        if node.attributes.len() != 2
            || node.attr("format").is_none()
            || node.attr("shape").is_none()
        {
            return Err("OutProd packed A requires 'format' and logical 'shape' attributes".into());
        }
        let meta = Metadata::from_node(node)?;
        // These intermediate dot-product encodings have no ggml OutProd kernel.
        if matches!(meta.format(), Format::Q8_1 | Format::Q8K) {
            return Err(format!(
                "OutProd does not support {} A; use FLOAT or a supported GGUF weight format",
                meta.format().name()
            ));
        }
        if shape(graph, *a, "packed A")? != [meta.packed_bytes()] {
            return Err(format!(
                "declare packed OutProd A as a UINT8 vector of {} bytes",
                meta.packed_bytes()
            ));
        }
        Some(meta)
    } else {
        if !matches!(dtype, DataType::Float32 | DataType::Float16) || !node.attributes.is_empty() {
            return Err("OutProd dense A must be FLOAT or FLOAT16 and uses no attributes".into());
        }
        None
    };
    let a_dims = match &packed {
        Some(meta) => meta.shape().to_vec(),
        None => shape(graph, *a, "A")?,
    };
    let b_dims = shape(graph, *b, "B")?;
    let [a0, a1, ak, m] = geometry(&a_dims, "A")?;
    let [b0, b1, bk, n] = geometry(&b_dims, "B")?;
    if ak != bk || b0 % a0 != 0 || b1 % a1 != 0 {
        return Err(format!(
            "OutProd A {a_dims:?} and B {b_dims:?} must share their contraction extent and each B batch axis must be a multiple of A"
        ));
    }
    let repeated = [a0, a1] != [b0, b1];
    if repeated && dtype != DataType::Float32 {
        return Err("OutProd with FLOAT16 or packed A requires matching batch axes; use FLOAT A for grouped broadcast".into());
    }
    let padded_output = [b0, b1, n, m];
    geometry(&padded_output, "output")?;
    let output_shape = &padded_output[4 - a_dims.len().max(b_dims.len())..];
    if graph.value(*out).tensor_shape().is_some_and(|dims| {
        dims.len() != output_shape.len()
            || dims
                .iter()
                .zip(output_shape)
                .any(|(d, &n)| d.as_static().is_some_and(|v| v != n))
    }) {
        return Err(format!(
            "declare OutProd output with shape {output_shape:?}"
        ));
    }

    let a = if let Some(meta) = packed {
        let decoded = graph.create_value(
            DataType::Float32,
            static_shape(meta.shape().iter().copied()),
        );
        let mut decode = Node::new(NodeId(0), "DequantizePacked", vec![Some(*a)], vec![decoded]);
        decode.version = Some(29);
        decode.attributes.clone_from(&node.attributes);
        graph.insert_node(decode);
        decoded
    } else if dtype == DataType::Float16 {
        emit_node(
            graph,
            "Cast",
            13,
            vec![Some(*a)],
            DataType::Float32,
            [("to", Attribute::Int(i64::from(DataType::Float32.to_onnx())))],
        )
    } else {
        *a
    };
    let b = reshape(graph, *b, &[b0 * b1, bk, n]);
    let b = emit_node(
        graph,
        "Transpose",
        13,
        vec![Some(b)],
        DataType::Float32,
        [("perm", Attribute::Ints(vec![0, 2, 1]))],
    );
    let a = if a0 * a1 == 1 {
        reshape(graph, a, &[ak, m])
    } else {
        let a = reshape(graph, a, &[a0 * a1, ak, m]);
        if repeated {
            geometry(&[b0, b1, ak, m], "broadcast A")?;
            // ggml repeats each input batch as a contiguous group.
            let mut batches = Vec::new();
            batches
                .try_reserve_exact(b0 * b1)
                .map_err(|_| "cannot allocate OutProd broadcast indices; reduce the batch size")?;
            for i in 0..b0 {
                for j in 0..b1 {
                    batches.push(((i / (b0 / a0)) * a1 + j / (b1 / a1)) as i64);
                }
            }
            let ids = int64_vector(graph, &batches);
            emit_node(
                graph,
                "Gather",
                13,
                vec![Some(a), Some(ids)],
                DataType::Float32,
                [("axis", Attribute::Int(0))],
            )
        } else {
            a
        }
    };
    let y = emit_float_node(graph, "MatMul", 13, vec![Some(b), Some(a)]);
    let shape = int64_vector(
        graph,
        &output_shape.iter().map(|&d| d as i64).collect::<Vec<_>>(),
    );
    let mut lowered = Node::new(node.id, "Reshape", vec![Some(y), Some(shape)], vec![*out]);
    lowered.version = Some(14);
    lowered.name.clone_from(&node.name);
    Ok(lowered)
}
