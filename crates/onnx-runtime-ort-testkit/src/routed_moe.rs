//! Shared standard-ONNX routed-MoE graphs for native and real-plugin tests.
use onnx_runtime_ir::dequantize_packed::Format;
use onnx_runtime_ir::{
    Attribute as A, DataType as D, Graph, Node, NodeId, TensorData, ValueId, static_shape,
};

pub struct Fixture {
    pub graph: Graph,
    pub selected: ValueId,
    pub banks: [ValueId; 2],
    pub top: NodeId,
}

pub fn op(
    g: &mut Graph,
    name: &str,
    inputs: &[ValueId],
    dtype: D,
    shape: &[usize],
    attrs: &[(&str, A)],
) -> ValueId {
    let v = g.create_value(dtype, static_shape(shape.iter().copied()));
    let mut node = Node::new(
        NodeId(0),
        name,
        inputs.iter().copied().map(Some).collect(),
        vec![v],
    );
    node.attributes
        .extend(attrs.iter().map(|(k, a)| ((*k).into(), a.clone())));
    g.insert_node(node);
    v
}

pub fn ints(g: &mut Graph, v: &[i64]) -> ValueId {
    op(
        g,
        "Constant",
        &[],
        D::Int64,
        &[v.len()],
        &[("value_ints", A::Ints(v.to_vec()))],
    )
}

pub fn f32_const(g: &mut Graph, v: f32) -> ValueId {
    op(
        g,
        "Constant",
        &[],
        D::Float32,
        &[],
        &[("value_float", A::Float(v))],
    )
}

pub fn input(g: &mut Graph, name: &str, dtype: D, shape: &[usize]) -> ValueId {
    let v = g.create_named_value(name, dtype, static_shape(shape.iter().copied()));
    g.add_input(v);
    v
}

pub fn unpack(g: &mut Graph, x: ValueId, e: usize, n: usize, b: usize, final_dim: i64) -> ValueId {
    let byte = |g: &mut Graph, v| {
        op(
            g,
            "Constant",
            &[],
            D::Uint8,
            &[],
            &[(
                "value",
                A::Tensor(TensorData::from_raw(D::Uint8, vec![], vec![v])),
            )],
        )
    };
    let mask = byte(g, 15);
    let shift = byte(g, 4);
    let axis = ints(g, &[-1]);
    let flat = ints(g, &[e as i64, n as i64, final_dim]);
    let low = op(g, "BitwiseAnd", &[x, mask], D::Uint8, &[e, n, b], &[]);
    let high = op(
        g,
        "BitShift",
        &[x, shift],
        D::Uint8,
        &[e, n, b],
        &[("direction", A::String("RIGHT".into()))],
    );
    let lo = op(g, "Unsqueeze", &[low, axis], D::Uint8, &[e, n, b, 1], &[]);
    let hi = op(g, "Unsqueeze", &[high, axis], D::Uint8, &[e, n, b, 1], &[]);
    let pairs = op(
        g,
        "Concat",
        &[lo, hi],
        D::Uint8,
        &[e, n, b, 2],
        &[("axis", A::Int(-1))],
    );
    op(g, "Reshape", &[pairs, flat], D::Uint8, &[e, n, 2 * b], &[])
}

pub fn bank(g: &mut Graph, names: [&str; 3], n: usize, d: usize, block: usize) -> ValueId {
    let blocks = d / block;
    let w = input(g, names[0], D::Uint8, &[3, n, d.div_ceil(2)]);
    let s = input(g, names[1], D::Float32, &[3, n, blocks]);
    let zero_bytes = blocks.div_ceil(2);
    let z = input(g, names[2], D::Uint8, &[3, n, zero_bytes]);
    let codes = if d.is_multiple_of(2) {
        unpack(g, w, 3, n, d / 2, d as i64)
    } else {
        let count = op(
            g,
            "Constant",
            &[],
            D::Int64,
            &[],
            &[(
                "value",
                A::Tensor(TensorData::from_raw(
                    D::Int64,
                    vec![],
                    (d as i64).to_le_bytes().to_vec(),
                )),
            )],
        );
        op(
            g,
            "Unpack",
            &[w, count],
            D::Uint8,
            &[3, n, d],
            &[("bits", A::Int(4)), ("axis", A::Int(2))],
        )
    };
    let zero = unpack(g, z, 3, n, zero_bytes, -1);
    let zero_axis = ints(g, &[2]);
    let zero_start = ints(g, &[0]);
    let zero_end = ints(g, &[blocks as i64]);
    let zero = op(
        g,
        "Slice",
        &[zero, zero_start, zero_end, zero_axis],
        D::Uint8,
        &[3, n, blocks],
        &[],
    );
    let attr = [("to", A::Int(21))];
    let codes = op(g, "Cast", &[codes], D::Uint4, &[3, n, d], &attr);
    let zero = op(g, "Cast", &[zero], D::Uint4, &[3, n, blocks], &attr);
    op(
        g,
        "DequantizeLinear",
        &[codes, s, zero],
        D::Float32,
        &[3, n, d],
        &[("axis", A::Int(2)), ("block_size", A::Int(block as i64))],
    )
}

pub fn encoded_bank(
    g: &mut Graph,
    names: [&str; 3],
    n: usize,
    d: usize,
    format: Option<Format>,
) -> ValueId {
    let Some(format) = format else {
        return bank(g, names, n, d, 16);
    };
    let (width, bytes) = format.block();
    let codes = input(g, names[0], D::Uint8, &[3 * n * (d / width) * bytes]);
    op(
        g,
        "DequantizePacked",
        &[codes],
        D::Float32,
        &[3, n, d],
        &[
            ("format", A::String(format.name().into())),
            ("shape", A::Ints(vec![3, n as i64, d as i64])),
        ],
    )
}

// Selected-logit Softmax and clipped interleaved SwiGLU over quantized grouped projections.
pub fn fixture(t: usize) -> Fixture {
    fixture_banks(t, 16, 32, [None, None])
}
pub fn fixture_banks(t: usize, h: usize, i: usize, formats: [Option<Format>; 2]) -> Fixture {
    let mut g = Graph::new();
    g.opset_imports.insert(String::new(), 29);
    let x = input(&mut g, "x", D::Float32, &[1, t, h]);
    let router = input(&mut g, "router", D::Float32, &[t, 3]);
    let w1 = encoded_bank(&mut g, ["w1", "s1", "z1"], 2 * i, h, formats[0]);
    let w2 = encoded_bank(&mut g, ["w2", "s2", "z2"], h, i, formats[1]);
    let start = ints(&mut g, &[2]);
    let end = ints(&mut g, &[-4]);
    let axis1 = ints(&mut g, &[1]);
    let step = ints(&mut g, &[-1]);
    let reversed = op(
        &mut g,
        "Slice",
        &[router, start, end, axis1, step],
        D::Float32,
        &[t, 3],
        &[],
    );
    let k = ints(&mut g, &[2]);
    let logits = g.create_value(D::Float32, static_shape([t, 2]));
    let indices = g.create_value(D::Int64, static_shape([t, 2]));
    let mut top = Node::new(
        NodeId(0),
        "TopK",
        vec![Some(reversed), Some(k)],
        vec![logits, indices],
    );
    top.attributes
        .extend([("axis".into(), A::Int(1)), ("sorted".into(), A::Int(1))]);
    let top = g.insert_node(top);
    let selected = op(&mut g, "Sub", &[start, indices], D::Int64, &[t, 2], &[]);
    let routing = op(
        &mut g,
        "Softmax",
        &[logits],
        D::Float32,
        &[t, 2],
        &[("axis", A::Int(1))],
    );
    let threshold = f32_const(&mut g, 1e-8);
    let active = op(
        &mut g,
        "Greater",
        &[routing, threshold],
        D::Bool,
        &[t, 2],
        &[],
    );
    let flat_shape = ints(&mut g, &[-1, h as i64]);
    let flat = op(
        &mut g,
        "Reshape",
        &[x, flat_shape],
        D::Float32,
        &[t, h],
        &[],
    );
    let trans = [("transB", A::Int(1))];
    let proj1 = op(
        &mut g,
        "GroupedMatMul",
        &[flat, w1, selected],
        D::Float32,
        &[t, 2, 2 * i],
        &trans,
    );
    let gate_start = ints(&mut g, &[0]);
    let up_start = ints(&mut g, &[1]);
    let axis2 = ints(&mut g, &[2]);
    let end = ints(&mut g, &[(2 * i) as i64]);
    let gate = op(
        &mut g,
        "Slice",
        &[proj1, gate_start, end, axis2, axis2],
        D::Float32,
        &[t, 2, i],
        &[],
    );
    let up = op(
        &mut g,
        "Slice",
        &[proj1, up_start, end, axis2, axis2],
        D::Float32,
        &[t, 2, i],
        &[],
    );
    let max = f32_const(&mut g, 0.75);
    let min = f32_const(&mut g, -0.75);
    let beta = f32_const(&mut g, 0.125);
    let gate = op(&mut g, "Min", &[gate, max], D::Float32, &[t, 2, i], &[]);
    let up = op(&mut g, "Clip", &[up, min, max], D::Float32, &[t, 2, i], &[]);
    let up = op(&mut g, "Add", &[up, beta], D::Float32, &[t, 2, i], &[]);
    let act = op(
        &mut g,
        "SwiGLU",
        &[gate, up],
        D::Float32,
        &[t, 2, i],
        &[("alpha", A::Float(1.702))],
    );
    let act_shape = ints(&mut g, &[-1, i as i64]);
    let selected_shape = ints(&mut g, &[-1, 1]);
    let act = op(
        &mut g,
        "Reshape",
        &[act, act_shape],
        D::Float32,
        &[t * 2, i],
        &[],
    );
    let selected_flat = op(
        &mut g,
        "Reshape",
        &[selected, selected_shape],
        D::Int64,
        &[t * 2, 1],
        &[],
    );
    let proj2 = op(
        &mut g,
        "GroupedMatMul",
        &[act, w2, selected_flat],
        D::Float32,
        &[t * 2, 1, h],
        &trans,
    );
    let down_shape = ints(&mut g, &[-1, 2, h as i64]);
    let down = op(
        &mut g,
        "Reshape",
        &[proj2, down_shape],
        D::Float32,
        &[t, 2, h],
        &[],
    );
    let routing = op(
        &mut g,
        "Unsqueeze",
        &[routing, axis2],
        D::Float32,
        &[t, 2, 1],
        &[],
    );
    let active = op(
        &mut g,
        "Unsqueeze",
        &[active, axis2],
        D::Bool,
        &[t, 2, 1],
        &[],
    );
    let weighted = op(&mut g, "Mul", &[down, routing], D::Float32, &[t, 2, h], &[]);
    let zero = f32_const(&mut g, 0.0);
    let masked = op(
        &mut g,
        "Where",
        &[active, weighted, zero],
        D::Float32,
        &[t, 2, h],
        &[],
    );
    let sum = op(
        &mut g,
        "ReduceSum",
        &[masked, axis1],
        D::Float32,
        &[t, h],
        &[("keepdims", A::Int(0))],
    );
    let shape = op(&mut g, "Shape", &[x], D::Int64, &[3], &[]);
    let result = op(
        &mut g,
        "Reshape",
        &[sum, shape],
        D::Float32,
        &[1, t, h],
        &[("allowzero", A::Int(1))],
    );
    g.add_output(result);
    Fixture {
        graph: g,
        selected,
        banks: [w1, w2],
        top,
    }
}

pub fn unfused_reference(graph: &Graph, banks: [ValueId; 2]) -> Graph {
    let mut reference = graph.clone();
    for bank in banks {
        let dq = reference.value(bank).producer().unwrap();
        if reference.node(dq).op_type == "DequantizePacked" {
            reference.add_output(bank);
            continue;
        }
        assert_eq!(reference.node(dq).op_type, "DequantizeLinear");
        // Standalone Cast cannot write UINT4. The fixture's nibble unpack
        // bounds both codes and zero points to 0..=15 before the Casts. Keeping
        // both as UINT8 preserves the values and the blocked affine DQ math.
        for index in [0, 2] {
            let packed = reference.node(dq).inputs[index].unwrap();
            let cast = reference.value(packed).producer().unwrap();
            assert_eq!(reference.node(cast).op_type, "Cast");
            let lanes = reference.node(cast).inputs[0].unwrap();
            assert_eq!(reference.value(packed).dtype(), D::Uint4);
            assert_eq!(reference.value(lanes).dtype(), D::Uint8);
            reference.replace_input(dq, index, Some(lanes));
            reference.remove_node(cast);
        }
        // Keep both separate DQ and standard GroupedMatMul on the oracle path.
        reference.add_output(bank);
    }
    reference
}

/// Full-axis Softmax followed by two standard expert projections and ordered combine.
pub fn softmax_first_fixture(
    t: usize,
    k: usize,
    h: usize,
    i: usize,
    block: usize,
    formats: [Option<Format>; 2],
) -> Fixture {
    let mut g = Graph::new();
    g.opset_imports.insert(String::new(), 29);
    let x = input(&mut g, "x", D::Float32, &[t, h]);
    let logits = input(&mut g, "router", D::Float32, &[1, t, 3]);
    let last = [("axis", A::Int(-1))];
    let probability = op(&mut g, "Softmax", &[logits], D::Float32, &[1, t, 3], &last);
    let flat_router = ints(&mut g, &[-1, 3]);
    let flat_probability = op(
        &mut g,
        "Reshape",
        &[probability, flat_router],
        D::Float32,
        &[t, 3],
        &[],
    );
    let cast_float = [("to", A::Int(1))];
    let probability = op(
        &mut g,
        "Cast",
        &[flat_probability],
        D::Float32,
        &[t, 3],
        &cast_float,
    );
    let k_value = ints(&mut g, &[k as i64]);
    let routing = g.create_value(D::Float32, static_shape([t, k]));
    let selected = g.create_value(D::Int64, static_shape([t, k]));
    let mut node = Node::new(
        NodeId(0),
        "TopK",
        vec![Some(probability), Some(k_value)],
        vec![routing, selected],
    );
    node.attributes.insert("axis".into(), A::Int(-1));
    let top = g.insert_node(node);
    let routing = op(&mut g, "Cast", &[routing], D::Float32, &[t, k], &cast_float);
    let [w1, w2] = [
        (["w1", "s1", "z1"], 2 * i, h, formats[0]),
        (["w2", "s2", "z2"], h, i, formats[1]),
    ]
    .map(|(names, width, depth, format)| {
        if format.is_some() {
            encoded_bank(&mut g, names, width, depth, format)
        } else {
            bank(&mut g, names, width, depth, block)
        }
    });
    let trans = [("transB", A::Int(1))];
    let first = op(
        &mut g,
        "GroupedMatMul",
        &[x, w1, selected],
        D::Float32,
        &[t, k, 2 * i],
        &trans,
    );
    let split = ints(&mut g, &[i as i64, i as i64]);
    let gate = g.create_value(D::Float32, static_shape([t, k, i]));
    let up = g.create_value(D::Float32, static_shape([t, k, i]));
    let mut node = Node::new(
        NodeId(0),
        "Split",
        vec![Some(first), Some(split)],
        vec![gate, up],
    );
    node.attributes.insert("axis".into(), A::Int(-1));
    g.insert_node(node);
    let f =
        |g: &mut Graph, name, inputs: &[ValueId]| op(g, name, inputs, D::Float32, &[t, k, i], &[]);
    let neg = f(&mut g, "Neg", &[gate]);
    let exp = f(&mut g, "Exp", &[neg]);
    let one = f32_const(&mut g, 1.0);
    let denom = f(&mut g, "Add", &[one, exp]);
    let silu = f(&mut g, "Div", &[gate, denom]);
    let act = f(&mut g, "Mul", &[silu, up]);
    let act_shape = ints(&mut g, &[-1, i as i64]);
    let id_shape = ints(&mut g, &[-1, 1]);
    let act = op(
        &mut g,
        "Reshape",
        &[act, act_shape],
        D::Float32,
        &[t * k, i],
        &[],
    );
    let ids = op(
        &mut g,
        "Reshape",
        &[selected, id_shape],
        D::Int64,
        &[t * k, 1],
        &[],
    );
    let down = op(
        &mut g,
        "GroupedMatMul",
        &[act, w2, ids],
        D::Float32,
        &[t * k, 1, h],
        &trans,
    );
    let down_shape = ints(&mut g, &[-1, k as i64, h as i64]);
    let down = op(
        &mut g,
        "Reshape",
        &[down, down_shape],
        D::Float32,
        &[t, k, h],
        &[],
    );
    let axis = ints(&mut g, &[2]);
    let routing = op(
        &mut g,
        "Unsqueeze",
        &[routing, axis],
        D::Float32,
        &[t, k, 1],
        &[],
    );
    let weighted = op(&mut g, "Mul", &[down, routing], D::Float32, &[t, k, h], &[]);
    let axis = ints(&mut g, &[1]);
    let output = op(
        &mut g,
        "ReduceSum",
        &[weighted, axis],
        D::Float32,
        &[t, h],
        &[("keepdims", A::Int(0))],
    );
    g.value_mut(output).name = Some("output".into());
    g.add_output(output);
    Fixture {
        graph: g,
        selected,
        banks: [w1, w2],
        top,
    }
}
