use super::{arithmetic, emit_node, int64_vector};
use crate::{Attribute, DataType, Graph, Node, ValueId, checked_numel, dequantize_packed::Format};

pub const DUP: &str = "Dup";
pub const CONT: &str = "Cont";
pub const RESHAPE: &str = "Reshape";
pub const PERMUTE: &str = "Permute";
pub const TRANSPOSE: &str = "Transpose";
pub const CONCAT: &str = "Concat";

fn declared_shape(node: &Node, attr: &str) -> Result<Vec<usize>, String> {
    let dims = node
        .attr(attr)
        .and_then(Attribute::as_ints)
        .and_then(|dims| {
            dims.iter()
                .map(|&n| usize::try_from(n).ok())
                .collect::<Option<Vec<_>>>()
        })
        .ok_or_else(|| format!("{} requires an integer {attr} shape", node.op_type))?;
    arithmetic::validate_shape(dims, attr)
}

fn byte_shape(dims: &[usize], format: Format) -> Result<Vec<usize>, String> {
    let (lanes, bytes) = format.block();
    let mut physical = dims.to_vec();
    let inner = physical
        .last_mut()
        .ok_or("declare at least one packed dimension")?;
    if *inner % lanes != 0 {
        return Err(format!(
            "packed row width {inner} must be a multiple of {lanes} for {}",
            format.name()
        ));
    }
    *inner = (*inner / lanes) * bytes;
    arithmetic::validate_shape(physical, "packed byte shape")
}

fn reshape_inputs(graph: &mut Graph, x: ValueId, dims: &[usize]) -> Vec<Option<ValueId>> {
    let shape = int64_vector(graph, &dims.iter().map(|&n| n as i64).collect::<Vec<_>>());
    vec![Some(x), Some(shape)]
}

fn shape_reshape(graph: &mut Graph, x: ValueId, dims: &[usize]) -> ValueId {
    let inputs = reshape_inputs(graph, x, dims);
    emit_node(graph, "Reshape", 14, inputs, DataType::Uint8, [])
}

fn concat_shape(node: &Node, a: &[usize], b: &[usize]) -> Result<(usize, Vec<usize>), String> {
    let axis = node
        .attr("axis")
        .and_then(Attribute::as_int)
        .and_then(|axis| usize::try_from(axis).ok())
        .filter(|&i| i < a.len())
        .ok_or("Concat axis must be a nonnegative index in ONNX axis order")?;
    if a.len() != b.len()
        || a.iter()
            .zip(b)
            .enumerate()
            .any(|(i, (a, b))| i != axis && a != b)
    {
        return Err(
            "Concat inputs must have equal ranks and match on every non-concatenation axis".into(),
        );
    }
    let mut dims = a.to_vec();
    dims[axis] += b[axis];
    Ok((axis, arithmetic::validate_shape(dims, "Concat output")?))
}

fn bytes(graph: &Graph, id: ValueId, dims: &[usize], format: Format) -> Result<Vec<usize>, String> {
    let bytes = byte_shape(dims, format)?;
    let count = bytes.iter().product::<usize>();
    if graph.value(id).dtype != DataType::Uint8
        || arithmetic::shape(graph, id, "packed input")? != [count]
    {
        return Err(format!(
            "bind packed {} input as a UINT8 vector of {count} bytes",
            format.name()
        ));
    }
    Ok(bytes)
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let [Some(out)] = node.outputs.as_slice() else {
        return Err(format!("declare one {} output", node.op_type));
    };
    let (x, other) = match (node.op_type.as_str(), node.inputs.as_slice()) {
        (CONCAT, [Some(a), Some(b)]) => (*a, Some(*b)),
        (op, [Some(a)]) if op != CONCAT => (*a, None),
        _ => {
            return Err(format!(
                "bind {} input X, and B when concatenating",
                node.op_type
            ));
        }
    };
    let dtype = graph.value(x).dtype;
    let mut lowered = if dtype == DataType::Uint8 {
        lower_packed(graph, node, x, other, *out)?
    } else {
        lower_dense(graph, node, x, other, *out, dtype)?
    };
    lowered.name.clone_from(&node.name);
    Ok(lowered)
}

fn lower_packed(
    graph: &mut Graph,
    node: &Node,
    x: ValueId,
    other: Option<ValueId>,
    out: ValueId,
) -> Result<Node, String> {
    let format = node
        .attr("format")
        .and_then(Attribute::as_str)
        .and_then(Format::parse)
        .ok_or("packed movement requires a recognized GGUF format")?;
    let dims = declared_shape(node, "shape")?;
    let a = bytes(graph, x, &dims, format)?;
    let count = a.iter().product::<usize>();
    let shape_param = node.attr("target_shape").is_some();
    let mut lower = match node.op_type.as_str() {
        CONCAT if node.attributes.len() == 4 => {
            let b = other.ok_or("packed Concat requires B")?;
            let b_dims = declared_shape(node, "b_shape")?;
            let (axis, output) = concat_shape(node, &dims, &b_dims)?;
            let b_bytes = bytes(graph, b, &b_dims, format)?;
            let output = byte_shape(&output, format)?;
            let total = output.iter().product::<usize>();
            arithmetic::validate_output(graph, out, CONCAT, DataType::Uint8, &[total])?;
            let a = shape_reshape(graph, x, &a);
            let b = shape_reshape(graph, b, &b_bytes);
            let merged = emit_node(graph, CONCAT, 13, vec![Some(a), Some(b)], DataType::Uint8, [("axis", Attribute::Int(axis as i64))]);
            let inputs = reshape_inputs(graph, merged, &[total]);
            Node::new(node.id, RESHAPE, inputs, vec![out])
        }
        DUP | CONT | RESHAPE
            if node.attributes.len() == 2 + usize::from(shape_param)
                && (node.op_type == CONT || shape_param == (node.op_type == RESHAPE)) =>
        {
            if shape_param {
                let target = declared_shape(node, "target_shape")?;
                let target_bytes = byte_shape(&target, format)?;
                if target_bytes.iter().product::<usize>() != count {
                    return Err("packed target_shape must preserve the number of complete GGUF blocks".into());
                }
            }
            arithmetic::validate_output(graph, out, &node.op_type, DataType::Uint8, &[count])?;
            Node::new(node.id, "Identity", vec![Some(x)], vec![out])
        }
        _ => return Err("packed movement supports Dup, Cont, Reshape and Concat with GGUF row shapes; preserve the block-coded axis".into()),
    };
    lower.version = Some(14);
    Ok(lower)
}

fn lower_dense(
    graph: &mut Graph,
    node: &Node,
    x: ValueId,
    other: Option<ValueId>,
    out: ValueId,
    dtype: DataType,
) -> Result<Node, String> {
    if !matches!(
        dtype,
        DataType::Float32
            | DataType::Float16
            | DataType::BFloat16
            | DataType::Float64
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
    ) {
        return Err(
            "dense movement requires a ggml fixed-width float or signed integer dtype".into(),
        );
    }
    let dims = arithmetic::shape(graph, x, "movement input")?;
    let (op, inputs, output, attr) = match node.op_type.as_str() {
        CONCAT if node.attributes.len() == 1 => {
            let b = other.ok_or("Concat requires B")?;
            if graph.value(b).dtype != dtype {
                return Err("Concat A and B must have the same dtype".into());
            }
            let b_dims = arithmetic::shape(graph, b, "Concat B")?;
            let (axis, output) = concat_shape(node, &dims, &b_dims)?;
            (
                CONCAT,
                vec![Some(x), Some(b)],
                output,
                Some(("axis", Attribute::Int(axis as i64))),
            )
        }
        DUP | CONT if node.attributes.is_empty() => ("Identity", vec![Some(x)], dims, None),
        RESHAPE | CONT if node.attributes.len() == 1 => {
            let output = declared_shape(node, "shape")?;
            if checked_numel(&output) != checked_numel(&dims) {
                return Err("Reshape or Cont shape must preserve element count".into());
            }
            let inputs = reshape_inputs(graph, x, &output);
            (RESHAPE, inputs, output, None)
        }
        PERMUTE | TRANSPOSE => {
            let mut perm: Vec<_> = (0..dims.len()).collect();
            if node.op_type == TRANSPOSE && node.attributes.is_empty() && dims.len() >= 2 {
                perm.swap(dims.len() - 2, dims.len() - 1);
            } else if node.op_type == PERMUTE && node.attributes.len() == 1 {
                let axes = node
                    .attr("axes")
                    .and_then(Attribute::as_ints)
                    .filter(|axes| axes.len() == dims.len())
                    .ok_or("Permute axes must map each input axis to an output axis")?;
                let mut seen = [false; 4];
                for (src, &dst) in axes.iter().enumerate() {
                    let dst = usize::try_from(dst)
                        .ok()
                        .filter(|&i| i < dims.len())
                        .ok_or("Permute axes must be in the input rank")?;
                    if std::mem::replace(&mut seen[dst], true) {
                        return Err("Permute axes must contain each destination axis once".into());
                    }
                    perm[dst] = src;
                }
            } else {
                return Err("Transpose requires rank two through four and no attributes".into());
            }
            let shape = perm.iter().map(|&i| dims[i]).collect();
            let perm = Attribute::Ints(perm.into_iter().map(|i| i as i64).collect());
            (TRANSPOSE, vec![Some(x)], shape, Some(("perm", perm)))
        }
        _ => {
            return Err(format!(
                "invalid {} attributes; use its ai.ggml-1 signature",
                node.op_type
            ));
        }
    };
    arithmetic::validate_output(graph, out, &node.op_type, dtype, &output)?;
    let mut lower = Node::new(node.id, op, inputs, vec![out]);
    lower.version = Some(14);
    if let Some((name, value)) = attr {
        lower.attributes.insert(name.into(), value);
    }
    Ok(lower)
}
