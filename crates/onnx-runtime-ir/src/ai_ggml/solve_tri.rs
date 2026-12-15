use super::{emit_float_node, emit_node, glu_scalar, inline_constant, int64_vector};
use crate::{Attribute, DataType, Graph, Node, NodeId, ValueId, static_shape};

fn shape(graph: &Graph, id: ValueId, name: &str) -> Result<Vec<usize>, String> {
    let value = graph.value(id);
    if value.dtype() != DataType::Float32 {
        return Err(format!("SolveTri {name} must be FLOAT"));
    }
    value
        .tensor_shape()
        .filter(|dims| (2..=4).contains(&dims.len()))
        .and_then(|dims| {
            dims.iter()
                .map(|dim| dim.as_static())
                .collect::<Option<Vec<_>>>()
        })
        .filter(|dims| dims.iter().all(|&dim| dim > 0 && dim <= i32::MAX as usize))
        .ok_or_else(|| {
            format!(
                "declare SolveTri {name} with positive static dimensions and at most two batch axes"
            )
        })
}

fn reshape(graph: &mut Graph, input: ValueId, dims: &[usize]) -> ValueId {
    let dims = int64_vector(graph, &dims.iter().map(|&d| d as i64).collect::<Vec<_>>());
    emit_float_node(graph, "Reshape", 14, vec![Some(input), Some(dims)])
}

fn unsqueeze(graph: &mut Graph, value: ValueId, dims: &[i64]) -> ValueId {
    let axes = int64_vector(graph, dims);
    emit_float_node(graph, "Unsqueeze", 13, vec![Some(value), Some(axes)])
}

fn binary(graph: &mut Graph, op: &str, a: ValueId, b: ValueId) -> ValueId {
    emit_float_node(graph, op, 14, vec![Some(a), Some(b)])
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(a), Some(b)], [Some(out)]) = (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err(
            "provide SolveTri coefficient matrix A, right hand side B, and output X".into(),
        );
    };
    for (key, value) in &node.attributes {
        let supported = match key.as_str() {
            "left" | "lower" => Some(1),
            "unit_diagonal" => Some(0),
            _ => None,
        };
        if supported.is_none() || value.as_int() != supported {
            return Err(format!(
                "SolveTri does not support {key}={value:?}; use left=1, lower=1, unit_diagonal=0"
            ));
        }
    }
    let ashape = shape(graph, *a, "A")?;
    let bshape = shape(graph, *b, "B")?;
    let [abatch @ .., n, width] = ashape.as_slice() else {
        unreachable!("shape checked")
    };
    let [bbatch @ .., rows, columns] = bshape.as_slice() else {
        unreachable!("shape checked")
    };
    if n != width || n != rows || abatch != bbatch {
        return Err(format!(
            "SolveTri requires square A and matching B batch and row dimensions, got {ashape:?} and {bshape:?}"
        ));
    }
    let output = graph.value(*out);
    if !matches!(output.dtype(), DataType::Float32 | DataType::Undefined) {
        return Err("SolveTri output X must be FLOAT".into());
    }
    if output.tensor_shape().is_some_and(|shape| {
        shape.len() != bshape.len()
            || shape
                .iter()
                .zip(&bshape)
                .any(|(dim, &size)| dim.as_static().is_some_and(|actual| actual != size))
    }) {
        return Err(format!(
            "declare SolveTri output X with shape {bshape:?}, matching B"
        ));
    }
    let batch = abatch
        .iter()
        .try_fold(1usize, |b, d| b.checked_mul(*d))
        .filter(|&b| b <= i32::MAX as usize)
        .ok_or("SolveTri batch extent exceeds INT32")?;
    let squared = n
        .checked_mul(*n)
        .filter(|&s| s <= i64::MAX as usize)
        .ok_or("SolveTri matrix extent exceeds INT64")?;
    let (n, m) = (*n, *columns);
    let source = reshape(graph, *a, &[batch, n, n]);
    let rhs = reshape(graph, *b, &[batch, n, m]);
    let offset = inline_constant(
        graph,
        DataType::Int64,
        vec![],
        (-1i64).to_le_bytes().to_vec(),
    );
    let lower = emit_node(
        graph,
        "Trilu",
        14,
        vec![Some(source), Some(offset)],
        DataType::Float32,
        [("upper", Attribute::Int(0))],
    );
    let flat = reshape(graph, source, &[batch, squared]);
    let positions = int64_vector(
        graph,
        &(0..n).map(|i| (i * (n + 1)) as i64).collect::<Vec<_>>(),
    );
    let diag = emit_node(
        graph,
        "Gather",
        13,
        vec![Some(flat), Some(positions)],
        DataType::Float32,
        [("axis", Attribute::Int(1))],
    );

    // A checked lookup turns a singular diagonal into a runtime error on
    // both providers. The valid lookup contributes zero to each diagonal.
    let zero = glu_scalar(graph, 0.);
    let zero_diag = emit_node(
        graph,
        "Equal",
        13,
        vec![Some(diag), Some(zero)],
        DataType::Bool,
        [],
    );
    let index = |graph: &mut Graph, n: i32| {
        inline_constant(graph, DataType::Int32, vec![], n.to_le_bytes().to_vec())
    };
    let good = index(graph, 0);
    let bad = index(graph, 1);
    let choice = emit_node(
        graph,
        "Where",
        16,
        vec![Some(zero_diag), Some(bad), Some(good)],
        DataType::Int32,
        [],
    );
    let table = inline_constant(
        graph,
        DataType::Float32,
        vec![1],
        0f32.to_le_bytes().to_vec(),
    );
    let check = emit_float_node(graph, "Gather", 13, vec![Some(table), Some(choice)]);
    if let Some(id) = graph.value(check).producer {
        graph.node_mut(id).name =
            "SolveTri A diagonal is zero; use a nonsingular lower triangular matrix".into();
    }
    let diag = binary(graph, "Add", diag, check);
    // Derive the zero state from a runtime tensor so the plugin can bind it
    // as a Scan input regardless of its immutable initializer copy budget.
    let empty_triangle = inline_constant(
        graph,
        DataType::Int64,
        vec![],
        (-(n as i64)).to_le_bytes().to_vec(),
    );
    let initial = emit_node(
        graph,
        "Trilu",
        14,
        vec![Some(rhs), Some(empty_triangle)],
        DataType::Float32,
        [("upper", Attribute::Int(0))],
    );
    // TopK orders equal entries by increasing index. This gives Scan a
    // runtime row sequence without a size-dependent initializer.
    let reduction_axes = int64_vector(graph, &[0, 2]);
    let zeros = emit_node(
        graph,
        "ReduceSum",
        13,
        vec![Some(initial), Some(reduction_axes)],
        DataType::Float32,
        [("keepdims", Attribute::Int(0))],
    );
    let count = int64_vector(graph, &[n as i64]);
    let values = graph.create_value(DataType::Float32, static_shape([n]));
    let rows = graph.create_value(DataType::Int64, static_shape([n]));
    let mut order = Node::new(
        NodeId(0),
        "TopK",
        vec![Some(zeros), Some(count)],
        vec![values, rows],
    );
    order.version = Some(11);
    graph.insert_node(order);
    let transpose = |graph: &mut Graph, input| {
        emit_node(
            graph,
            "Transpose",
            13,
            vec![Some(input)],
            DataType::Float32,
            [("perm", Attribute::Ints(vec![1, 0, 2]))],
        )
    };
    let initial = transpose(graph, initial);

    let mut body = Graph::new();
    body.opset_imports.insert(String::new(), 18);
    let mut input = |name, dtype, dims: &[usize]| {
        let id = body.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        body.add_input(id);
        id
    };
    let state = input("state", DataType::Float32, &[n, batch, m]);
    let a = input("lower_row", DataType::Float32, &[batch, n]);
    let b = input("rhs_row", DataType::Float32, &[batch, m]);
    let diag_row = input("diagonal", DataType::Float32, &[batch]);
    let row = input("row_index", DataType::Int64, &[]);
    let solution = transpose(&mut body, state);
    let a = unsqueeze(&mut body, a, &[-1]);
    let product = binary(&mut body, "Mul", a, solution);
    let axis = int64_vector(&mut body, &[1]);
    let total = emit_node(
        &mut body,
        "ReduceSum",
        13,
        vec![Some(product), Some(axis)],
        DataType::Float32,
        [("keepdims", Attribute::Int(0))],
    );
    let numerator = binary(&mut body, "Sub", b, total);
    let diag_row = unsqueeze(&mut body, diag_row, &[-1]);
    let row_value = binary(&mut body, "Div", numerator, diag_row);
    let row_value = unsqueeze(&mut body, row_value, &[0]);
    let axes = int64_vector(&mut body, &[0, 1]);
    let row_indices = emit_node(
        &mut body,
        "Unsqueeze",
        13,
        vec![Some(row), Some(axes)],
        DataType::Int64,
        [],
    );
    let result = emit_float_node(
        &mut body,
        "ScatterND",
        13,
        vec![Some(state), Some(row_indices), Some(row_value)],
    );
    body.add_output(result);
    let solved = graph.create_value(DataType::Float32, static_shape([n, batch, m]));
    let mut scan = Node::new(
        NodeId(0),
        "Scan",
        vec![
            Some(initial),
            Some(lower),
            Some(rhs),
            Some(diag),
            Some(rows),
        ],
        vec![solved],
    );
    scan.version = Some(18);
    scan.attributes
        .insert("num_scan_inputs".into(), Attribute::Int(4));
    scan.attributes
        .insert("scan_input_axes".into(), Attribute::Ints(vec![1, 1, 1, 0]));
    let owner = graph.insert_node(scan);
    graph.subgraphs.insert((owner, "body".into()), body);
    let solved = transpose(graph, solved);
    let original = int64_vector(graph, &bshape.iter().map(|&d| d as i64).collect::<Vec<_>>());
    let mut result = Node::new(
        node.id,
        "Reshape",
        vec![Some(solved), Some(original)],
        vec![*out],
    );
    result.version = Some(14);
    result.name.clone_from(&node.name);
    Ok(result)
}
