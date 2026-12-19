use super::*;
use nxrt_ir::{Attribute, NodeId, static_shape};

fn weight<T: bytemuck::Pod>(
    g: &mut Graph,
    dtype: DataType,
    shape: &[usize],
    data: &[T],
) -> ValueId {
    let id = g.create_value(dtype, static_shape(shape.iter().copied()));
    g.set_initializer(
        id,
        WeightRef::Inline(
            TensorData::from_raw(dtype, shape.to_vec(), bytemuck::cast_slice(data).to_vec()).into(),
        ),
    );
    id
}
fn op(
    g: &mut Graph,
    kind: &str,
    args: &[ValueId],
    shape: &[usize],
    attrs: &[(&str, Attribute)],
) -> ValueId {
    let y = g.create_value(DataType::Float32, static_shape(shape.iter().copied()));
    let mut n = Node::new(
        NodeId(0),
        kind,
        args.iter().copied().map(Some).collect(),
        vec![y],
    );
    for (name, a) in attrs {
        n.attributes.insert((*name).into(), a.clone());
    }
    g.insert_node(n);
    y
}

fn frames(offsets: &[i64]) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_value(DataType::Float32, static_shape([1, 16]));
    g.add_input(x);
    let groups = weight(&mut g, DataType::Int64, &[3], &[1i64, 8, 2]);
    let split = op(&mut g, "Reshape", &[x, groups], &[1, 8, 2], &[]);
    let ids = weight(&mut g, DataType::Int64, &[3, 4], offsets);
    let gathered = op(
        &mut g,
        "Gather",
        &[split, ids],
        &[1, 3, 4, 2],
        &[("axis", Attribute::Int(1))],
    );
    let flat = weight(&mut g, DataType::Int64, &[3], &[1i64, 3, 8]);
    let samples = op(&mut g, "Reshape", &[gathered, flat], &[1, 3, 8], &[]);
    let window = weight(&mut g, DataType::Float32, &[8], &[1f32; 8]);
    let windowed = op(&mut g, "Mul", &[samples, window], &[1, 3, 8], &[]);
    let basis = weight(&mut g, DataType::Float32, &[8, 5], &[0.25f32; 40]);
    let bins = op(&mut g, "MatMul", &[windowed, basis], &[1, 3, 5], &[]);
    let projection = weight(&mut g, DataType::Float32, &[5, 2], &[0.1f32; 10]);
    let result = op(&mut g, "MatMul", &[bins, projection], &[1, 3, 2], &[]);
    g.add_output(result);
    (g, ids)
}

#[test]
fn frame_projection_checks_every_index_and_never_rewrites_the_source() {
    let (mut g, ids) = frames(&[0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7]);
    let plan = build(&g).unwrap();
    assert_eq!(plan.outputs[0].shape(), [1, 3, 2]);
    assert_eq!(g.num_nodes(), 6);
    assert_eq!(
        plan.graph
            .program(&plan.outputs, &[Float32])
            .unwrap()
            .feed_tensors()
            .len(),
        1
    );
    g.add_input(ids);
    assert!(
        build(&g)
            .err()
            .unwrap()
            .to_string()
            .contains("FP32 runtime inputs")
    );
    let (g, _) = frames(&[0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 5, 7]);
    assert!(build(&g).err().unwrap().to_string().contains("consecutive"));
}

#[test]
fn grouped_projection_checks_axes_and_retains_other_consumers() {
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 3, 8]));
    g.add_input(x);
    let w = weight(&mut g, DataType::Float32, &[8, 12], &[0.25f32; 96]);
    let y = op(&mut g, "MatMul", &[x, w], &[1, 2, 3, 12], &[]);
    let dims = weight(&mut g, DataType::Int64, &[5], &[1i64, 2, 3, 4, 3]);
    let r = op(&mut g, "Reshape", &[y, dims], &[1, 2, 3, 4, 3], &[]);
    let axes = weight(&mut g, DataType::Int64, &[2], &[1i64, 2]);
    let z = op(
        &mut g,
        "ReduceMax",
        &[r, axes],
        &[1, 4, 3],
        &[("keepdims", Attribute::Int(0))],
    );
    g.add_output(z);
    g.add_output(y);
    let plan = build(&g).unwrap();
    assert_eq!(plan.outputs[0].shape(), [1, 4, 3]);
    assert_eq!(plan.outputs[1].shape(), [1, 2, 3, 12]);
    g.add_input(w);
    assert!(build(&g).err().unwrap().to_string().contains("immutable"));
}

fn spectrum(identity: bool) -> Graph {
    use nxrt_ir::Attribute::{Int, Ints};
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_value(DataType::Float32, static_shape([1, 16]));
    g.add_input(x);
    let reshape = |g: &mut Graph, x, shape: &[usize]| {
        let data = shape.iter().map(|&d| d as i64).collect::<Vec<_>>();
        let id = weight(g, DataType::Int64, &[shape.len()], &data);
        op(g, "Reshape", &[x, id], shape, &[])
    };
    let input = reshape(&mut g, x, &[1, 1, 16, 1]);
    let mut bank = [0f32; 64];
    for i in 0..8 {
        bank[9 * i] = 1.;
    }
    if !identity {
        bank[5] = 0.5;
    }
    let kernel = weight(&mut g, DataType::Float32, &[8, 1, 8, 1], &bank);
    let frames = op(
        &mut g,
        "Conv",
        &[input, kernel],
        &[1, 8, 4, 1],
        &[
            ("strides", Ints(vec![4, 1])),
            ("pads", Ints(vec![2, 0, 2, 0])),
        ],
    );
    let tr = op(
        &mut g,
        "Transpose",
        &[frames],
        &[1, 4, 1, 8],
        &[("perm", Ints(vec![0, 2, 3, 1]))],
    );
    let samples = reshape(&mut g, tr, &[1, 4, 8]);
    let window = weight(&mut g, DataType::Float32, &[1, 1, 8], &[0.125f32; 8]);
    let y = op(&mut g, "Mul", &[window, samples], &[1, 4, 8], &[]);
    let pads = weight(&mut g, DataType::Int64, &[6], &[0i64, 0, 0, 0, 0, 8]);
    let padded = op(&mut g, "Pad", &[y, pads], &[1, 4, 16], &[]);
    let real = reshape(&mut g, padded, &[1, 4, 16, 1]);
    let len = weight(&mut g, DataType::Int64, &[], &[16i64]);
    let pairs = op(
        &mut g,
        "DFT",
        &[real, len],
        &[1, 4, 9, 2],
        &[("axis", Int(-2)), ("onesided", Int(1))],
    );
    let axes = weight(&mut g, DataType::Int64, &[1], &[-1i64]);
    let mag = op(
        &mut g,
        "ReduceL2",
        &[pairs, axes],
        &[1, 4, 9],
        &[("keepdims", Int(0))],
    );
    let matrix = weight(&mut g, DataType::Float32, &[9, 3], &[0.1f32; 27]);
    let bands = op(&mut g, "MatMul", &[mag, matrix], &[1, 4, 3], &[]);
    let floor = weight(&mut g, DataType::Float32, &[], &[1e-5f32]);
    let clipped = op(&mut g, "Max", &[bands, floor], &[1, 4, 3], &[]);
    let log = op(&mut g, "Log", &[clipped], &[1, 4, 3], &[]);
    g.add_output(log);
    g
}

#[test]
fn one_sided_spectrum_requires_an_identity_frame_bank() {
    let plan = build(&spectrum(true)).unwrap();
    assert_eq!(plan.outputs[0].shape(), [1, 4, 3]);
    assert_eq!(
        plan.graph
            .program(&plan.outputs, &[Float32])
            .unwrap()
            .feed_tensors()
            .len(),
        1
    );
    assert!(
        build(&spectrum(false))
            .err()
            .unwrap()
            .to_string()
            .contains("identity frames")
    );
}
