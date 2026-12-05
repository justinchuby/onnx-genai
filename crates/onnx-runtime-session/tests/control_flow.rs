//! Integration tests for the control-flow operators `If`, `Loop`, and `Scan`.
//!
//! Each test hand-builds a small parent [`Graph`] plus one or more nested body
//! subgraphs via the IR API, registers the bodies in `graph.subgraphs` keyed by
//! `(control_flow_node_id, attribute_name)` exactly as the loader would, then
//! runs the model through the public [`InferenceSession`] surface and checks the
//! numeric result against a reference computed here in the test.

use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, Shape, TensorData, ValueId, WeightRef,
    static_shape,
};
use onnx_runtime_session::{InferenceSession, Tensor};

// --- construction helpers ---------------------------------------------------

/// A rank-0 (scalar) static shape.
fn scalar() -> Shape {
    static_shape(std::iter::empty::<usize>())
}

fn f32_bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i64_bytes(data: &[i64]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Add a named graph input, returning its value id.
fn input(g: &mut Graph, name: &str, dtype: DataType, dims: &[usize]) -> ValueId {
    let vid = g.create_named_value(name, dtype, static_shape(dims.iter().copied()));
    g.add_input(vid);
    vid
}

/// Add an inline initializer of the given dtype, returning its value id.
fn init(g: &mut Graph, name: &str, dtype: DataType, dims: &[usize], bytes: Vec<u8>) -> ValueId {
    let vid = g.create_named_value(name, dtype, static_shape(dims.iter().copied()));
    g.set_initializer(
        vid,
        WeightRef::Inline(TensorData::from_raw(dtype, dims.to_vec(), bytes).into()),
    );
    vid
}

/// A producer-less named value with no source: a *capture* to be bound from the
/// enclosing scope when the body runs. Must match an outer value by name.
fn capture(g: &mut Graph, name: &str, dtype: DataType, dims: &[usize]) -> ValueId {
    g.create_named_value(name, dtype, static_shape(dims.iter().copied()))
}

/// Insert an op node producing a single output value, returning that value id.
fn op(
    g: &mut Graph,
    op_type: &str,
    inputs: &[ValueId],
    out_name: Option<&str>,
    out_dtype: DataType,
    out_dims: &[usize],
    attrs: &[(&str, Attribute)],
) -> ValueId {
    let out = match out_name {
        Some(n) => g.create_named_value(n, out_dtype, static_shape(out_dims.iter().copied())),
        None => g.create_value(out_dtype, static_shape(out_dims.iter().copied())),
    };
    let mut node = Node::new(
        NodeId(0),
        op_type,
        inputs.iter().map(|&v| Some(v)).collect(),
        vec![out],
    );
    for (k, v) in attrs {
        node.attributes.insert((*k).to_string(), v.clone());
    }
    g.insert_node(node);
    out
}

/// Insert a control-flow node (variadic inputs, some possibly `None`) with the
/// given output value ids, returning its assigned [`NodeId`].
fn control_flow_node(
    g: &mut Graph,
    op_type: &str,
    inputs: Vec<Option<ValueId>>,
    outputs: Vec<ValueId>,
    attrs: &[(&str, Attribute)],
) -> NodeId {
    let mut node = Node::new(NodeId(0), op_type, inputs, outputs);
    for (k, v) in attrs {
        node.attributes.insert((*k).to_string(), v.clone());
    }
    g.insert_node(node)
}

/// Register a body subgraph under `(node_id, attr_key)` — the key the executor
/// looks up when it runs the control-flow node.
fn register(parent: &mut Graph, node_id: NodeId, attr_key: &str, mut body: Graph) {
    body.opset_imports.entry(String::new()).or_insert(17);
    parent.subgraphs.insert((node_id, attr_key.into()), body);
}

fn new_parent() -> Graph {
    new_parent_at_opset(17)
}

fn new_parent_at_opset(opset: u64) -> Graph {
    let mut g = Graph::new();
    g.opset_imports.insert(String::new(), opset);
    g
}

// --- If ---------------------------------------------------------------------

/// Build an `If` branch body: `out = X <op> ones`, capturing outer value `X`
/// and using an inline `ones` initializer. Zero formal inputs (per ONNX `If`).
fn if_branch(bin_op: &str) -> Graph {
    let mut b = Graph::new();
    let x = capture(&mut b, "X", DataType::Float32, &[2]);
    let ones = init(
        &mut b,
        "ones",
        DataType::Float32,
        &[2],
        f32_bytes(&[1.0, 1.0]),
    );
    let out = op(
        &mut b,
        bin_op,
        &[x, ones],
        Some("branch_out"),
        DataType::Float32,
        &[2],
        &[],
    );
    b.add_output(out);
    b
}

fn if_matmul_nbits_bias_branch(bias: [f32; 2]) -> Graph {
    let mut b = Graph::new();
    b.opset_imports.insert("com.microsoft".to_string(), 1);
    let x = capture(&mut b, "X", DataType::Float32, &[1, 16]);
    let weight = init(
        &mut b,
        "weight",
        DataType::Uint8,
        &[2, 1, 8],
        vec![0x88; 16],
    );
    let scales = init(
        &mut b,
        "scales",
        DataType::Float32,
        &[2, 1],
        f32_bytes(&[1.0, 1.0]),
    );
    let bias = init(&mut b, "bias", DataType::Float32, &[2], f32_bytes(&bias));
    let mm = b.create_named_value("mm", DataType::Float32, static_shape([1, 2]));
    let mut matmul = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(x), Some(weight), Some(scales)],
        vec![mm],
    );
    matmul.domain = "com.microsoft".to_string();
    matmul.attributes.insert("K".into(), Attribute::Int(16));
    matmul.attributes.insert("N".into(), Attribute::Int(2));
    matmul.attributes.insert("bits".into(), Attribute::Int(4));
    matmul
        .attributes
        .insert("block_size".into(), Attribute::Int(16));
    b.insert_node(matmul);
    let out = op(
        &mut b,
        "Add",
        &[mm, bias],
        Some("branch_out"),
        DataType::Float32,
        &[1, 2],
        &[],
    );
    b.add_output(out);
    b
}

#[test]
fn if_executes_selected_branch_with_capture_and_inline_initializer() {
    let mut g = new_parent();
    let cond = input(&mut g, "cond", DataType::Bool, &[1]);
    let _x = input(&mut g, "X", DataType::Float32, &[2]);
    let y = g.create_named_value("Y", DataType::Float32, static_shape([2]));

    let node = control_flow_node(&mut g, "If", vec![Some(cond)], vec![y], &[]);
    // then: X + 1, else: X - 1.
    register(&mut g, node, "then_branch", if_branch("Add"));
    register(&mut g, node, "else_branch", if_branch("Sub"));
    g.add_output(y);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    for (run, (cond_val, expected)) in [
        (true, [3.0f32, 4.0]),
        (false, [1.0f32, 2.0]),
        (true, [3.0f32, 4.0]),
        (false, [1.0f32, 2.0]),
    ]
    .into_iter()
    .enumerate()
    {
        let cond_t = Tensor::from_raw(DataType::Bool, vec![1], &[cond_val as u8]).unwrap();
        let x_t = Tensor::from_f32(&[2], &[2.0, 3.0]).unwrap();
        let outs = session.run(&[("cond", &cond_t), ("X", &x_t)]).expect("run");
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].to_vec_f32(), expected.to_vec(), "cond={cond_val}");
        let stats = session.control_flow_stats();
        assert_eq!(stats.subgraph_builds, ((run + 1).min(2)) as u64);
        assert_eq!(stats.subgraph_runs, (run + 1) as u64);
    }
}

#[test]
fn optimized_if_preserves_a_computed_outer_capture() {
    let mut graph = new_parent();
    let condition = input(&mut graph, "cond", DataType::Bool, &[1]);
    let raw = input(&mut graph, "raw", DataType::Float32, &[2]);
    op(
        &mut graph,
        "Neg",
        &[raw],
        Some("X"),
        DataType::Float32,
        &[2],
        &[],
    );
    let out = graph.create_named_value("Y", DataType::Float32, static_shape([2]));
    let owner = control_flow_node(&mut graph, "If", vec![Some(condition)], vec![out], &[]);
    register(&mut graph, owner, "then_branch", if_branch("Add"));
    register(&mut graph, owner, "else_branch", if_branch("Sub"));
    graph.add_output(out);
    let passes: Vec<Box<dyn onnx_runtime_ir::graph_rewrite::OptimizationPass>> = vec![
        Box::new(onnx_runtime_optimizer::ConstantFolding),
        Box::new(onnx_runtime_optimizer::DeadNodeElimination),
    ];
    onnx_runtime_optimizer::run_passes(
        &mut graph,
        &passes,
        &onnx_runtime_ir::graph_rewrite::PassContext::new(),
    )
    .unwrap();
    let mut session = InferenceSession::from_graph(graph).expect("compile optimized capture graph");
    for (cond, values, expected) in [
        (true, [2., 3.], [-1., -2.]),
        (false, [4., -5.], [-5., 4.]),
        (true, [-3., 7.], [4., -6.]),
    ] {
        let condition = Tensor::from_raw(DataType::Bool, vec![1], &[u8::from(cond)]).unwrap();
        let raw = Tensor::from_f32(&[2], &values).unwrap();
        let outputs = session
            .run(&[("cond", &condition), ("raw", &raw)])
            .expect("execute computed lexical capture");
        assert_eq!(outputs[0].to_vec_f32(), expected, "cond={cond}");
    }
}

/// A loop-invariant `If` branch body: `out = a + zero` where both operands are
/// inline initializers. It captures **no** outer values, so its output depends
/// only on its own constants and is identical every time the branch is taken —
/// the shape the LongRoPE cos/sin cache selector has (two `Constant`s).
fn invariant_if_branch(value: f32) -> Graph {
    let mut b = Graph::new();
    let a = init(
        &mut b,
        "a",
        DataType::Float32,
        &[2],
        f32_bytes(&[value, value]),
    );
    let zero = init(
        &mut b,
        "zero",
        DataType::Float32,
        &[2],
        f32_bytes(&[0.0, 0.0]),
    );
    let out = op(
        &mut b,
        "Add",
        &[a, zero],
        Some("branch_out"),
        DataType::Float32,
        &[2],
        &[],
    );
    b.add_output(out);
    b
}

/// The loop-invariant control-flow specialization skips re-running an `If` whose
/// (capture-free) branch was already taken with the same predicate, but still
/// re-runs — with the correct output — the moment the predicate flips.
#[test]
fn if_memoizes_invariant_branch_but_reruns_on_predicate_flip() {
    let mut g = new_parent();
    let cond = input(&mut g, "cond", DataType::Bool, &[1]);
    let y = g.create_named_value("Y", DataType::Float32, static_shape([2]));
    let node = control_flow_node(&mut g, "If", vec![Some(cond)], vec![y], &[]);
    register(&mut g, node, "then_branch", invariant_if_branch(10.0));
    register(&mut g, node, "else_branch", invariant_if_branch(20.0));
    g.add_output(y);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    // (cond, expected output, expected cumulative subgraph_runs). Repeats of the
    // same predicate must be served from the resident buffer (runs unchanged);
    // every flip must re-run the branch.
    let steps = [
        (true, [10.0f32, 10.0], 1u64),
        (true, [10.0, 10.0], 1),
        (false, [20.0, 20.0], 2),
        (false, [20.0, 20.0], 2),
        (true, [10.0, 10.0], 3),
    ];
    for (cond_val, expected, expected_runs) in steps {
        let cond_t = Tensor::from_raw(DataType::Bool, vec![1], &[cond_val as u8]).unwrap();
        let outs = session.run(&[("cond", &cond_t)]).expect("run");
        assert_eq!(outs[0].to_vec_f32(), expected.to_vec(), "cond={cond_val}");
        assert_eq!(
            session.control_flow_stats().subgraph_runs,
            expected_runs,
            "memoized invariant branch should skip only on repeated predicate (cond={cond_val})"
        );
    }
}

/// A branch that captures a loop-varying outer value must **never** be memoized:
/// even when the predicate repeats, a changed capture has to re-run the branch
/// so the output is never stale.
#[test]
fn if_never_memoizes_branch_that_reads_changing_captures() {
    let mut g = new_parent();
    let cond = input(&mut g, "cond", DataType::Bool, &[1]);
    let _x = input(&mut g, "X", DataType::Float32, &[2]);
    let y = g.create_named_value("Y", DataType::Float32, static_shape([2]));
    let node = control_flow_node(&mut g, "If", vec![Some(cond)], vec![y], &[]);
    register(&mut g, node, "then_branch", if_branch("Add"));
    register(&mut g, node, "else_branch", if_branch("Sub"));
    g.add_output(y);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    // Predicate is held constant (true) while the captured X changes: the branch
    // reads X, so it must re-run every step and reflect the latest X.
    let steps = [
        ([2.0f32, 3.0], [3.0f32, 4.0]),
        ([5.0, 6.0], [6.0, 7.0]),
        ([9.0, 1.0], [10.0, 2.0]),
    ];
    for (run, (x_vals, expected)) in steps.into_iter().enumerate() {
        let cond_t = Tensor::from_raw(DataType::Bool, vec![1], &[1u8]).unwrap();
        let x_t = Tensor::from_f32(&[2], &x_vals).unwrap();
        let outs = session.run(&[("cond", &cond_t), ("X", &x_t)]).expect("run");
        assert_eq!(outs[0].to_vec_f32(), expected.to_vec(), "run={run}");
        assert_eq!(
            session.control_flow_stats().subgraph_runs,
            (run + 1) as u64,
            "capturing branch must re-run every step (run={run})"
        );
    }
}

#[test]
fn if_materializes_outer_capture_from_persistent_device_input() {
    let mut g = new_parent();
    let cond = input(&mut g, "cond", DataType::Bool, &[1]);
    let _state = input(&mut g, "X", DataType::Float32, &[2]);
    let y = g.create_named_value("Y", DataType::Float32, static_shape([2]));
    let node = control_flow_node(&mut g, "If", vec![Some(cond)], vec![y], &[]);
    register(&mut g, node, "then_branch", if_branch("Add"));
    register(&mut g, node, "else_branch", if_branch("Sub"));
    g.add_output(y);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let mut state = session
        .allocate_device_binding("X", Some("Y"), DataType::Float32, vec![2], vec![2])
        .expect("state binding");
    state
        .write_bytes(0, &f32_bytes(&[5.0, 9.0]))
        .expect("seed state");
    let cond_t = Tensor::from_raw(DataType::Bool, vec![1], &[1]).unwrap();
    for expected in [[6.0, 10.0], [7.0, 11.0]] {
        let outputs = session
            .run_with_device_bindings(&[("cond", &cond_t)], std::slice::from_mut(&mut state))
            .expect("run with captured persistent state");
        assert!(outputs[0].is_none(), "bound output must stay on device");
        let values = state
            .read_bytes()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect::<Vec<_>>();
        assert_eq!(values, expected);
    }
}

#[test]
fn if_rejects_mismatched_branch_output_counts_before_running_selected_branch() {
    let mut g = new_parent();
    let cond = input(&mut g, "cond", DataType::Bool, &[]);
    let _x = input(&mut g, "X", DataType::Float32, &[2]);
    let y = g.create_named_value("Y", DataType::Float32, static_shape([2]));
    let node = control_flow_node(&mut g, "If", vec![Some(cond)], vec![y], &[]);

    let then_branch = if_branch("Add");
    let mut else_branch = if_branch("Sub");
    let extra = capture(&mut else_branch, "X", DataType::Float32, &[2]);
    else_branch.add_output(extra);
    register(&mut g, node, "then_branch", then_branch);
    register(&mut g, node, "else_branch", else_branch);
    g.add_output(y);

    let err = InferenceSession::from_graph(g)
        .err()
        .expect("mismatched branches must fail before optimization");
    assert!(
        err.to_string().contains(
            "control-flow op If: branches declare different output counts: then_branch has 1, \
             else_branch has 2"
        ),
        "unexpected error: {err}"
    );
}

#[test]
fn if_rejects_mismatched_branch_output_dtypes() {
    let mut g = new_parent();
    let cond = input(&mut g, "cond", DataType::Bool, &[]);
    let _x = input(&mut g, "X", DataType::Float32, &[2]);
    let y = g.create_named_value("Y", DataType::Float32, static_shape([2]));
    let node = control_flow_node(&mut g, "If", vec![Some(cond)], vec![y], &[]);

    let then_branch = if_branch("Add");
    let mut else_branch = Graph::new();
    let x = capture(&mut else_branch, "X", DataType::Float32, &[2]);
    let out = op(
        &mut else_branch,
        "Cast",
        &[x],
        Some("branch_out"),
        DataType::Int64,
        &[2],
        &[("to", Attribute::Int(DataType::Int64 as i64))],
    );
    else_branch.add_output(out);
    register(&mut g, node, "then_branch", then_branch);
    register(&mut g, node, "else_branch", else_branch);
    g.add_output(y);

    let err = InferenceSession::from_graph(g)
        .err()
        .expect("mismatched branch dtypes must fail before optimization");
    assert!(
        err.to_string().contains(
            "control-flow op If: branches declare different dtypes for output 0: \
             then_branch is Float32, else_branch is Int64"
        ),
        "unexpected error: {err}"
    );
}

#[test]
fn if_runs_fuseable_matmul_nbits_bias_branches() {
    let mut g = new_parent();
    g.opset_imports.insert("com.microsoft".to_string(), 1);
    let cond = input(&mut g, "cond", DataType::Bool, &[]);
    let _x = input(&mut g, "X", DataType::Float32, &[1, 16]);
    let y = g.create_named_value("Y", DataType::Float32, static_shape([1, 2]));
    let node = control_flow_node(&mut g, "If", vec![Some(cond)], vec![y], &[]);
    register(
        &mut g,
        node,
        "then_branch",
        if_matmul_nbits_bias_branch([1.25, -2.5]),
    );
    register(
        &mut g,
        node,
        "else_branch",
        if_matmul_nbits_bias_branch([-3.0, 4.5]),
    );
    g.add_output(y);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let x_t = Tensor::from_f32(&[1, 16], &[1.0; 16]).unwrap();
    for (cond, expected) in [(true, [1.25, -2.5]), (false, [-3.0, 4.5])] {
        let cond_t = Tensor::from_raw(DataType::Bool, vec![], &[cond as u8]).unwrap();
        let outputs = session
            .run(&[("cond", &cond_t), ("X", &x_t)])
            .expect("run fuseable branch");
        assert_eq!(outputs[0].to_vec_f32(), expected);
    }
    let stats = session.control_flow_stats();
    assert_eq!(stats.subgraph_builds, 2);
    assert_eq!(stats.subgraph_runs, 2);
}

#[test]
fn if_rejects_non_bool_and_multi_element_conditions() {
    let build = |cond_dtype: DataType, cond_dims: &[usize]| {
        let mut g = new_parent();
        let cond = input(&mut g, "cond", cond_dtype, cond_dims);
        let _x = input(&mut g, "X", DataType::Float32, &[2]);
        let y = g.create_named_value("Y", DataType::Float32, static_shape([2]));
        let node = control_flow_node(&mut g, "If", vec![Some(cond)], vec![y], &[]);
        register(&mut g, node, "then_branch", if_branch("Add"));
        register(&mut g, node, "else_branch", if_branch("Sub"));
        g.add_output(y);
        InferenceSession::from_graph(g).expect("build session")
    };

    let x_t = Tensor::from_f32(&[2], &[2.0, 3.0]).unwrap();
    let mut wrong_dtype = build(DataType::Float32, &[]);
    let float_cond = Tensor::from_f32(&[], &[1.0]).unwrap();
    let err = wrong_dtype
        .run(&[("cond", &float_cond), ("X", &x_t)])
        .expect_err("non-bool If cond must fail");
    assert!(
        err.to_string()
            .contains("input If cond: dtype mismatch (expected Bool, got Float32)"),
        "unexpected error: {err}"
    );

    let mut wrong_shape = build(DataType::Bool, &[2]);
    let vector_cond = Tensor::from_raw(DataType::Bool, vec![2], &[1, 0]).unwrap();
    let err = wrong_shape
        .run(&[("cond", &vector_cond), ("X", &x_t)])
        .expect_err("multi-element If cond must fail");
    assert!(
        err.to_string().contains(
            "control-flow op If: 'cond' must be a BOOL scalar or single-element tensor, \
             got shape [2]"
        ),
        "unexpected error: {err}"
    );
}

#[test]
fn if_rebuilds_subgraph_for_shape_varying_capture() {
    // Consecutive runs bind this captured value to distinct concrete shapes.
    let mut g = new_parent();
    let batch = g.intern_symbol("batch");
    let shape = vec![Dim::Symbolic(batch)];
    let cond = input(&mut g, "cond", DataType::Bool, &[]);
    let x = g.create_named_value("X", DataType::Float32, shape.clone());
    g.add_input(x);
    let y = g.create_named_value("Y", DataType::Float32, shape);
    let node = control_flow_node(&mut g, "If", vec![Some(cond)], vec![y], &[]);

    let mut branch = Graph::new();
    let x = capture(&mut branch, "X", DataType::Float32, &[1]);
    let out = op(
        &mut branch,
        "Identity",
        &[x],
        Some("branch_out"),
        DataType::Float32,
        &[1],
        &[],
    );
    branch.add_output(out);
    register(&mut g, node, "then_branch", branch);
    register(&mut g, node, "else_branch", if_branch("Identity"));
    g.add_output(y);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let cond_t = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    for (values, expected_shape) in [(&[1.0, 2.0][..], vec![2]), (&[3.0, 4.0, 5.0][..], vec![3])] {
        let x_t = Tensor::from_f32(&expected_shape, values).unwrap();
        let outs = session.run(&[("cond", &cond_t), ("X", &x_t)]).expect("run");
        assert_eq!(outs[0].shape, expected_shape);
        assert_eq!(outs[0].to_vec_f32(), values);
    }

    let stats = session.control_flow_stats();
    assert!(
        stats.subgraph_builds > 1,
        "shape changes must rebuild the subgraph executor"
    );
    assert_eq!(stats.subgraph_builds, 2);
    assert_eq!(stats.subgraph_runs, 2);
}

// --- Loop -------------------------------------------------------------------

/// Loop body accumulating `iter_num` into a running f32 sum and emitting the
/// updated sum as a per-iteration scan output.
///
/// `(iter_num i64, cond_in bool, acc f32) -> (cond_out bool, acc_out f32, scan f32)`
fn loop_sum_body() -> Graph {
    let mut b = Graph::new();
    let iter = capture(&mut b, "iter_num", DataType::Int64, &[]);
    let cond_in = capture(&mut b, "cond_in", DataType::Bool, &[]);
    let acc = capture(&mut b, "acc", DataType::Float32, &[]);
    b.add_input(iter);
    b.add_input(cond_in);
    b.add_input(acc);

    let iter_f = op(
        &mut b,
        "Cast",
        &[iter],
        Some("iter_f"),
        DataType::Float32,
        &[],
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    let acc_out = op(
        &mut b,
        "Add",
        &[acc, iter_f],
        Some("acc_out"),
        DataType::Float32,
        &[],
        &[],
    );
    let cond_out = op(
        &mut b,
        "Identity",
        &[cond_in],
        Some("cond_out"),
        DataType::Bool,
        &[],
        &[],
    );
    let scan = op(
        &mut b,
        "Identity",
        &[acc_out],
        Some("scan_out"),
        DataType::Float32,
        &[],
        &[],
    );
    b.add_output(cond_out);
    b.add_output(acc_out);
    b.add_output(scan);
    b
}

#[test]
fn loop_fixed_trip_count_accumulates_and_stacks_scan_outputs() {
    let n = 4i64;
    let mut g = new_parent();
    let m = init(&mut g, "M", DataType::Int64, &[], i64_bytes(&[n]));
    let cond = init(&mut g, "cond", DataType::Bool, &[], vec![1u8]);
    let acc0 = init(&mut g, "acc0", DataType::Float32, &[], f32_bytes(&[0.0]));
    let acc_final = g.create_named_value("acc_final", DataType::Float32, scalar());
    let scan = g.create_named_value("scan", DataType::Float32, static_shape([n as usize]));

    let node = control_flow_node(
        &mut g,
        "Loop",
        vec![Some(m), Some(cond), Some(acc0)],
        vec![acc_final, scan],
        &[],
    );
    register(&mut g, node, "body", loop_sum_body());
    g.add_output(acc_final);
    g.add_output(scan);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let outs = session.run(&[]).expect("run");
    assert_eq!(outs.len(), 2);
    // acc after each iter: 0, 1, 3, 6  → final 6.
    assert_eq!(outs[0].to_vec_f32(), vec![6.0]);
    assert_eq!(outs[1].dtype, DataType::Float32);
    assert_eq!(outs[1].shape, vec![n as usize]);
    assert_eq!(outs[1].to_vec_f32(), vec![0.0, 1.0, 3.0, 6.0]);
    assert_eq!(session.control_flow_stats().subgraph_builds, 1);
    assert_eq!(session.control_flow_stats().subgraph_runs, n as u64);
}

/// Loop body decrementing a counter and driving `cond_out` from it via a
/// float→bool Cast (nonzero → keep looping). Tests cond-driven early exit and
/// an omitted (unbounded) `M` input.
///
/// `(iter i64, cond_in bool, rem f32) -> (cond_out bool, rem_out f32)`
fn loop_countdown_body() -> Graph {
    let mut b = Graph::new();
    let iter = capture(&mut b, "iter", DataType::Int64, &[]);
    let cond_in = capture(&mut b, "cond_in", DataType::Bool, &[]);
    let rem = capture(&mut b, "rem", DataType::Float32, &[]);
    b.add_input(iter);
    b.add_input(cond_in);
    b.add_input(rem);

    let one = init(&mut b, "one", DataType::Float32, &[], f32_bytes(&[1.0]));
    let rem_out = op(
        &mut b,
        "Sub",
        &[rem, one],
        Some("rem_out"),
        DataType::Float32,
        &[],
        &[],
    );
    let cond_out = op(
        &mut b,
        "Cast",
        &[rem_out],
        Some("cond_out"),
        DataType::Bool,
        &[],
        &[("to", Attribute::Int(DataType::Bool as i64))],
    );
    b.add_output(cond_out);
    b.add_output(rem_out);
    b
}

#[test]
fn loop_cond_driven_early_exit_with_unbounded_trip_count() {
    let mut g = new_parent();
    let cond = init(&mut g, "cond", DataType::Bool, &[], vec![1u8]);
    let rem0 = init(&mut g, "rem0", DataType::Float32, &[], f32_bytes(&[3.0]));
    let rem_final = g.create_named_value("rem_final", DataType::Float32, scalar());

    // M omitted (None) → unbounded; loop stops when body's cond_out goes false.
    let node = control_flow_node(
        &mut g,
        "Loop",
        vec![None, Some(cond), Some(rem0)],
        vec![rem_final],
        &[],
    );
    register(&mut g, node, "body", loop_countdown_body());
    g.add_output(rem_final);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let outs = session.run(&[]).expect("run");
    assert_eq!(outs.len(), 1);
    // rem after each iter: 2, 1, 0 → cond false at 0, three iterations, final 0.
    assert_eq!(outs[0].to_vec_f32(), vec![0.0]);
}

fn loop_zero_iteration_body() -> Graph {
    let mut b = Graph::new();
    let iter = capture(&mut b, "iter", DataType::Int64, &[]);
    let cond_in = capture(&mut b, "cond_in", DataType::Bool, &[]);
    let carried = capture(&mut b, "carried", DataType::Float32, &[]);
    b.add_input(iter);
    b.add_input(cond_in);
    b.add_input(carried);

    let cond_out = op(
        &mut b,
        "Identity",
        &[cond_in],
        Some("cond_out"),
        DataType::Bool,
        &[],
        &[],
    );
    let carried_out = op(
        &mut b,
        "Identity",
        &[carried],
        Some("carried_out"),
        DataType::Float32,
        &[],
        &[],
    );
    let pair = init(&mut b, "pair", DataType::Int64, &[2], i64_bytes(&[7, 9]));
    let scan = op(
        &mut b,
        "Identity",
        &[pair],
        Some("scan_out"),
        DataType::Int64,
        &[2],
        &[],
    );
    b.add_output(cond_out);
    b.add_output(carried_out);
    b.add_output(scan);
    b
}

#[test]
fn loop_zero_iterations_preserves_carried_and_types_empty_scan_output() {
    let mut g = new_parent();
    let m = init(&mut g, "M", DataType::Int64, &[], i64_bytes(&[0]));
    let carried0 = init(
        &mut g,
        "carried0",
        DataType::Float32,
        &[],
        f32_bytes(&[42.0]),
    );
    let carried_final = g.create_named_value("carried_final", DataType::Float32, scalar());
    let scan = g.create_named_value("scan", DataType::Int64, static_shape([0, 2]));

    let node = control_flow_node(
        &mut g,
        "Loop",
        vec![Some(m), None, Some(carried0)],
        vec![carried_final, scan],
        &[],
    );
    register(&mut g, node, "body", loop_zero_iteration_body());
    g.add_output(carried_final);
    g.add_output(scan);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let outs = session.run(&[]).expect("run");
    assert_eq!(outs[0].to_vec_f32(), vec![42.0]);
    assert_eq!(outs[1].dtype, DataType::Int64);
    assert_eq!(outs[1].shape, vec![0, 2]);
    assert!(outs[1].to_vec_i64().is_empty());
    assert_eq!(session.control_flow_stats().subgraph_builds, 0);
    assert_eq!(session.control_flow_stats().subgraph_runs, 0);
}

fn loop_capture_body() -> Graph {
    let mut b = Graph::new();
    let iter = capture(&mut b, "iter", DataType::Int64, &[]);
    let cond_in = capture(&mut b, "cond_in", DataType::Bool, &[]);
    let acc = capture(&mut b, "acc", DataType::Float32, &[]);
    let step = capture(&mut b, "step", DataType::Float32, &[]);
    b.add_input(iter);
    b.add_input(cond_in);
    b.add_input(acc);

    let acc_out = op(
        &mut b,
        "Add",
        &[acc, step],
        Some("acc_out"),
        DataType::Float32,
        &[],
        &[],
    );
    let cond_out = op(
        &mut b,
        "Identity",
        &[cond_in],
        Some("cond_out"),
        DataType::Bool,
        &[],
        &[],
    );
    let scan = op(
        &mut b,
        "Identity",
        &[acc_out],
        Some("scan_out"),
        DataType::Float32,
        &[],
        &[],
    );
    b.add_output(cond_out);
    b.add_output(acc_out);
    b.add_output(scan);
    b
}

#[test]
fn loop_body_captures_outer_value_and_reuses_child_executor() {
    let n = 3i64;
    let mut g = new_parent();
    let m = init(&mut g, "M", DataType::Int64, &[], i64_bytes(&[n]));
    let acc0 = init(&mut g, "acc0", DataType::Float32, &[], f32_bytes(&[1.0]));
    let _step = input(&mut g, "step", DataType::Float32, &[]);
    let acc_final = g.create_named_value("acc_final", DataType::Float32, scalar());
    let scan = g.create_named_value("scan", DataType::Float32, static_shape([n as usize]));

    let node = control_flow_node(
        &mut g,
        "Loop",
        vec![Some(m), None, Some(acc0)],
        vec![acc_final, scan],
        &[],
    );
    register(&mut g, node, "body", loop_capture_body());
    g.add_output(acc_final);
    g.add_output(scan);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let step = Tensor::from_f32(&[], &[2.0]).unwrap();
    let outs = session.run(&[("step", &step)]).expect("run");
    assert_eq!(outs[0].to_vec_f32(), vec![7.0]);
    assert_eq!(outs[1].shape, vec![n as usize]);
    assert_eq!(outs[1].to_vec_f32(), vec![3.0, 5.0, 7.0]);
    assert_eq!(session.control_flow_stats().subgraph_builds, 1);
    assert_eq!(session.control_flow_stats().subgraph_runs, n as u64);
}

#[test]
fn loop_many_iterations_accumulates_correctly() {
    // Efficiency-oriented: the child body executor is compiled once and reused
    // across every iteration. A large trip count must still produce the exact
    // arithmetic-series sum.
    let n = 1000i64;
    let mut g = new_parent();
    let m = init(&mut g, "M", DataType::Int64, &[], i64_bytes(&[n]));
    let cond = init(&mut g, "cond", DataType::Bool, &[], vec![1u8]);
    let acc0 = init(&mut g, "acc0", DataType::Float32, &[], f32_bytes(&[0.0]));
    let acc_final = g.create_named_value("acc_final", DataType::Float32, scalar());
    let scan = g.create_named_value("scan", DataType::Float32, static_shape([n as usize]));

    let node = control_flow_node(
        &mut g,
        "Loop",
        vec![Some(m), Some(cond), Some(acc0)],
        vec![acc_final, scan],
        &[],
    );
    register(&mut g, node, "body", loop_sum_body());
    g.add_output(acc_final);
    g.add_output(scan);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let outs = session.run(&[]).expect("run");
    // sum_{k=0}^{999} k = 999 * 1000 / 2 = 499500.
    assert_eq!(outs[0].to_vec_f32(), vec![499_500.0]);
    let scan_vals = outs[1].to_vec_f32();
    assert_eq!(scan_vals.len(), n as usize);
    assert_eq!(scan_vals[n as usize - 1], 499_500.0);
    assert_eq!(session.control_flow_stats().subgraph_builds, 1);
    assert_eq!(session.control_flow_stats().subgraph_runs, n as u64);
}

fn loop_single_scan_then_stop_body() -> Graph {
    let mut b = Graph::new();
    let iter = capture(&mut b, "iter", DataType::Int64, &[]);
    let cond_in = capture(&mut b, "cond_in", DataType::Bool, &[]);
    b.add_input(iter);
    b.add_input(cond_in);

    let cond_out = init(&mut b, "cond_out", DataType::Bool, &[], vec![0]);
    let scan_out = init(
        &mut b,
        "scan_out",
        DataType::Float32,
        &[2],
        f32_bytes(&[3.0, 5.0]),
    );
    b.add_output(cond_out);
    b.add_output(scan_out);
    b
}

#[test]
fn loop_huge_trip_count_with_early_exit_stacks_one_scan_slice() {
    let mut g = new_parent();
    let m = init(&mut g, "M", DataType::Int64, &[], i64_bytes(&[i64::MAX]));
    let cond = init(&mut g, "cond", DataType::Bool, &[], vec![1]);
    let scan = g.create_named_value("scan", DataType::Float32, static_shape([1, 2]));

    let node = control_flow_node(&mut g, "Loop", vec![Some(m), Some(cond)], vec![scan], &[]);
    register(&mut g, node, "body", loop_single_scan_then_stop_body());
    g.add_output(scan);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let outs = session.run(&[]).expect("huge M must not reserve eagerly");
    assert_eq!(outs[0].shape, vec![1, 2]);
    assert_eq!(outs[0].to_vec_f32(), vec![3.0, 5.0]);
    assert_eq!(session.control_flow_stats().subgraph_runs, 1);
}

fn loop_shape_changing_carried_body() -> Graph {
    let mut b = Graph::new();
    let iter = capture(&mut b, "iter", DataType::Int64, &[]);
    let cond_in = capture(&mut b, "cond_in", DataType::Bool, &[]);
    let carried = capture(&mut b, "carried", DataType::Float32, &[2]);
    b.add_input(iter);
    b.add_input(cond_in);
    b.add_input(carried);

    let axes0 = init(&mut b, "axes0", DataType::Int64, &[1], i64_bytes(&[0]));
    let iter_vec = op(
        &mut b,
        "Unsqueeze",
        &[iter, axes0],
        Some("iter_vec"),
        DataType::Int64,
        &[1],
        &[],
    );
    let two = init(&mut b, "two", DataType::Int64, &[1], i64_bytes(&[2]));
    let end = op(
        &mut b,
        "Sub",
        &[two, iter_vec],
        Some("end"),
        DataType::Int64,
        &[1],
        &[],
    );
    let start = init(&mut b, "start", DataType::Int64, &[1], i64_bytes(&[0]));
    let axis = init(&mut b, "axis", DataType::Int64, &[1], i64_bytes(&[0]));
    let step = init(&mut b, "step", DataType::Int64, &[1], i64_bytes(&[1]));
    let dynamic = b.intern_symbol("dynamic_carried");
    let carried_out = b.create_named_value(
        "carried_out",
        DataType::Float32,
        vec![Dim::Symbolic(dynamic)],
    );
    b.insert_node(Node::new(
        NodeId(0),
        "Slice",
        vec![
            Some(carried),
            Some(start),
            Some(end),
            Some(axis),
            Some(step),
        ],
        vec![carried_out],
    ));
    let cond_out = op(
        &mut b,
        "Identity",
        &[cond_in],
        Some("cond_out"),
        DataType::Bool,
        &[],
        &[],
    );
    b.add_output(cond_out);
    b.add_output(carried_out);
    b
}

#[test]
fn loop_rejects_carried_shape_change_on_second_iteration() {
    let mut g = new_parent();
    let m = init(&mut g, "M", DataType::Int64, &[], i64_bytes(&[2]));
    let cond = init(&mut g, "cond", DataType::Bool, &[], vec![1]);
    let carried0 = init(
        &mut g,
        "carried0",
        DataType::Float32,
        &[2],
        f32_bytes(&[7.0, 11.0]),
    );
    let carried_final = g.create_named_value("carried_final", DataType::Float32, static_shape([2]));

    let node = control_flow_node(
        &mut g,
        "Loop",
        vec![Some(m), Some(cond), Some(carried0)],
        vec![carried_final],
        &[],
    );
    register(&mut g, node, "body", loop_shape_changing_carried_body());
    g.add_output(carried_final);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let err = session
        .run(&[])
        .expect_err("Loop must reject a carried shape change");
    assert!(
        err.to_string().contains(
            "control-flow op Loop: loop-carried output 0 shape mismatch: expected [2], got [1]"
        ),
        "unexpected error: {err}"
    );
    assert_eq!(session.control_flow_stats().subgraph_runs, 2);
}

// --- Scan -------------------------------------------------------------------

fn scan_sum_body(shape: &[usize]) -> Graph {
    let mut b = Graph::new();
    let state = capture(&mut b, "state", DataType::Float32, shape);
    let x = capture(&mut b, "x", DataType::Float32, shape);
    b.add_input(state);
    b.add_input(x);
    let state_out = op(
        &mut b,
        "Add",
        &[state, x],
        Some("state_out"),
        DataType::Float32,
        shape,
        &[],
    );
    let scan_out = op(
        &mut b,
        "Identity",
        &[state_out],
        Some("scan_out"),
        DataType::Float32,
        shape,
        &[],
    );
    b.add_output(state_out);
    b.add_output(scan_out);
    b
}

#[test]
fn scan_cumulative_sum_supports_opsets_9_11_16() {
    for opset in [9, 11, 16] {
        let mut g = new_parent_at_opset(opset);
        let s0 = init(&mut g, "s0", DataType::Float32, &[], f32_bytes(&[0.0]));
        let x = input(&mut g, "X", DataType::Float32, &[4]);
        let s_final = g.create_named_value("s_final", DataType::Float32, scalar());
        let y = g.create_named_value("Y", DataType::Float32, static_shape([4]));
        let node = control_flow_node(
            &mut g,
            "Scan",
            vec![Some(s0), Some(x)],
            vec![s_final, y],
            &[("num_scan_inputs", Attribute::Int(1))],
        );
        register(&mut g, node, "body", scan_sum_body(&[]));
        g.add_output(s_final);
        g.add_output(y);

        let mut session = InferenceSession::from_graph(g).expect("build session");
        let x = Tensor::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let outputs = session.run(&[("X", &x)]).expect("run");
        assert_eq!(outputs[0].to_vec_f32(), vec![10.0], "opset {opset}");
        assert_eq!(outputs[1].to_vec_f32(), vec![1.0, 3.0, 6.0, 10.0]);
        assert_eq!(session.control_flow_stats().subgraph_builds, 1);
        assert_eq!(session.control_flow_stats().subgraph_runs, 4);
    }
}

fn scan_two_input_body() -> Graph {
    let mut b = Graph::new();
    let state = capture(&mut b, "state", DataType::Float32, &[2]);
    let x = capture(&mut b, "x", DataType::Float32, &[2]);
    let y = capture(&mut b, "y", DataType::Float32, &[2]);
    b.add_input(state);
    b.add_input(x);
    b.add_input(y);
    let state_x = op(
        &mut b,
        "Add",
        &[state, x],
        Some("state_x"),
        DataType::Float32,
        &[2],
        &[],
    );
    let state_out = op(
        &mut b,
        "Add",
        &[state_x, y],
        Some("state_out"),
        DataType::Float32,
        &[2],
        &[],
    );
    let scan_out = op(
        &mut b,
        "Identity",
        &[state_out],
        Some("scan_out"),
        DataType::Float32,
        &[2],
        &[],
    );
    b.add_output(state_out);
    b.add_output(scan_out);
    b
}

#[test]
fn scan_multiple_inputs_and_negative_axes() {
    let mut g = new_parent_at_opset(16);
    let s0 = init(
        &mut g,
        "s0",
        DataType::Float32,
        &[2],
        f32_bytes(&[0.0, 0.0]),
    );
    let x = input(&mut g, "X", DataType::Float32, &[3, 2]);
    let y = input(&mut g, "Y", DataType::Float32, &[2, 3]);
    let s_final = g.create_named_value("s_final", DataType::Float32, static_shape([2]));
    let z = g.create_named_value("Z", DataType::Float32, static_shape([3, 2]));
    let node = control_flow_node(
        &mut g,
        "Scan",
        vec![Some(s0), Some(x), Some(y)],
        vec![s_final, z],
        &[
            ("num_scan_inputs", Attribute::Int(2)),
            ("scan_input_axes", Attribute::Ints(vec![0, -1])),
        ],
    );
    register(&mut g, node, "body", scan_two_input_body());
    g.add_output(s_final);
    g.add_output(z);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let x = Tensor::from_f32(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let y = Tensor::from_f32(&[2, 3], &[10.0, 30.0, 50.0, 20.0, 40.0, 60.0]).unwrap();
    let outputs = session.run(&[("X", &x), ("Y", &y)]).expect("run");
    assert_eq!(outputs[0].to_vec_f32(), vec![99.0, 132.0]);
    assert_eq!(
        outputs[1].to_vec_f32(),
        vec![11.0, 22.0, 44.0, 66.0, 99.0, 132.0]
    );
}

#[test]
fn scan_reverse_input_direction() {
    let mut g = new_parent_at_opset(16);
    let s0 = init(&mut g, "s0", DataType::Float32, &[], f32_bytes(&[0.0]));
    let x = input(&mut g, "X", DataType::Float32, &[3]);
    let s_final = g.create_named_value("s_final", DataType::Float32, scalar());
    let y = g.create_named_value("Y", DataType::Float32, static_shape([3]));
    let node = control_flow_node(
        &mut g,
        "Scan",
        vec![Some(s0), Some(x)],
        vec![s_final, y],
        &[
            ("num_scan_inputs", Attribute::Int(1)),
            ("scan_input_directions", Attribute::Ints(vec![1])),
        ],
    );
    register(&mut g, node, "body", scan_sum_body(&[]));
    g.add_output(s_final);
    g.add_output(y);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let x = Tensor::from_f32(&[3], &[1.0, 2.0, 3.0]).unwrap();
    let outputs = session.run(&[("X", &x)]).expect("run");
    assert_eq!(outputs[0].to_vec_f32(), vec![6.0]);
    assert_eq!(outputs[1].to_vec_f32(), vec![3.0, 5.0, 6.0]);
}

#[test]
fn scan_stacks_output_on_nonzero_axis_in_reverse_direction() {
    let mut g = new_parent_at_opset(16);
    let s0 = init(
        &mut g,
        "s0",
        DataType::Float32,
        &[2],
        f32_bytes(&[0.0, 0.0]),
    );
    let x = input(&mut g, "X", DataType::Float32, &[3, 2]);
    let s_final = g.create_named_value("s_final", DataType::Float32, static_shape([2]));
    let y = g.create_named_value("Y", DataType::Float32, static_shape([2, 3]));
    let node = control_flow_node(
        &mut g,
        "Scan",
        vec![Some(s0), Some(x)],
        vec![s_final, y],
        &[
            ("num_scan_inputs", Attribute::Int(1)),
            ("scan_output_axes", Attribute::Ints(vec![-1])),
            ("scan_output_directions", Attribute::Ints(vec![1])),
        ],
    );
    register(&mut g, node, "body", scan_sum_body(&[2]));
    g.add_output(s_final);
    g.add_output(y);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let x = Tensor::from_f32(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let outputs = session.run(&[("X", &x)]).expect("run");
    assert_eq!(outputs[0].to_vec_f32(), vec![9.0, 12.0]);
    assert_eq!(outputs[1].shape, vec![2, 3]);
    assert_eq!(outputs[1].to_vec_f32(), vec![9.0, 4.0, 1.0, 12.0, 6.0, 2.0]);
}

#[test]
fn scan_zero_trip_preserves_state_and_builds_typed_empty_output() {
    let mut g = new_parent_at_opset(16);
    let s0 = init(
        &mut g,
        "s0",
        DataType::Float32,
        &[2],
        f32_bytes(&[42.0, 7.0]),
    );
    let x = input(&mut g, "X", DataType::Float32, &[0, 2]);
    let s_final = g.create_named_value("s_final", DataType::Float32, static_shape([2]));
    let y = g.create_named_value("Y", DataType::Float32, static_shape([2, 0]));
    let node = control_flow_node(
        &mut g,
        "Scan",
        vec![Some(s0), Some(x)],
        vec![s_final, y],
        &[
            ("num_scan_inputs", Attribute::Int(1)),
            ("scan_output_axes", Attribute::Ints(vec![1])),
        ],
    );
    register(&mut g, node, "body", scan_sum_body(&[2]));
    g.add_output(s_final);
    g.add_output(y);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let x = Tensor::from_f32(&[0, 2], &[]).unwrap();
    let outputs = session.run(&[("X", &x)]).expect("run");
    assert_eq!(outputs[0].to_vec_f32(), vec![42.0, 7.0]);
    assert_eq!(outputs[1].dtype, DataType::Float32);
    assert_eq!(outputs[1].shape, vec![2, 0]);
    assert!(outputs[1].to_vec_f32().is_empty());
    assert_eq!(session.control_flow_stats().subgraph_builds, 0);
    assert_eq!(session.control_flow_stats().subgraph_runs, 0);
}

fn packed_transport_cases() -> [(DataType, &'static [u8], &'static [u8]); 7] {
    [
        (DataType::Int2, &[0xf9], &[0x79, 0x0e]),
        (DataType::Uint2, &[0xf9], &[0x79, 0x0e]),
        (DataType::Int4, &[0x21, 0xf3], &[0x21, 0x13, 0x32]),
        (DataType::Uint4, &[0x21, 0xf3], &[0x21, 0x13, 0x32]),
        (DataType::Float4E2M1, &[0x21, 0xf3], &[0x21, 0x13, 0x32]),
        (
            DataType::Float6E2M3,
            &[0x81, 0x30, 0xfc],
            &[0x81, 0x30, 0x04, 0xc2, 0x00],
        ),
        (
            DataType::Float6E3M2,
            &[0x81, 0x30, 0xfc],
            &[0x81, 0x30, 0x04, 0xc2, 0x00],
        ),
    ]
}

fn packed_if_branch(opset: u64, dtype: DataType) -> Graph {
    let mut branch = new_parent_at_opset(opset);
    let x = capture(&mut branch, "X", dtype, &[3]);
    let output = op(
        &mut branch,
        "Identity",
        &[x],
        Some("branch_output"),
        dtype,
        &[3],
        &[],
    );
    branch.add_output(output);
    branch
}

#[test]
fn packed_if_transports_exact_bytes_before_dtype_schema_opsets() {
    const OPSET: u64 = 18;
    for (dtype, input_bytes, _) in packed_transport_cases() {
        let mut graph = new_parent_at_opset(OPSET);
        let condition = input(&mut graph, "condition", DataType::Bool, &[]);
        input(&mut graph, "X", dtype, &[3]);
        let output = graph.create_named_value("Y", dtype, static_shape([3]));
        let node = control_flow_node(&mut graph, "If", vec![Some(condition)], vec![output], &[]);
        register(
            &mut graph,
            node,
            "then_branch",
            packed_if_branch(OPSET, dtype),
        );
        register(
            &mut graph,
            node,
            "else_branch",
            packed_if_branch(OPSET, dtype),
        );
        graph.add_output(output);

        let mut session = InferenceSession::from_graph(graph)
            .unwrap_or_else(|error| panic!("build If-{OPSET} for {dtype:?}: {error}"));
        let x = Tensor::from_raw(dtype, vec![3], input_bytes).unwrap();
        for predicate in [false, true] {
            let condition = Tensor::from_raw(DataType::Bool, vec![], &[predicate as u8]).unwrap();
            let outputs = session
                .run(&[("condition", &condition), ("X", &x)])
                .unwrap_or_else(|error| panic!("run If-{OPSET} for {dtype:?}: {error}"));
            assert_eq!(outputs[0].dtype, dtype);
            assert_eq!(outputs[0].shape, [3]);
            assert_eq!(outputs[0].as_bytes(), input_bytes);
        }
    }
}

fn packed_loop_transport_body(opset: u64, dtype: DataType) -> Graph {
    let mut body = new_parent_at_opset(opset);
    input(&mut body, "iter", DataType::Int64, &[]);
    let condition = input(&mut body, "condition", DataType::Bool, &[]);
    let carried = input(&mut body, "carried", dtype, &[3]);
    let condition_out = op(
        &mut body,
        "Identity",
        &[condition],
        Some("condition_out"),
        DataType::Bool,
        &[],
        &[],
    );
    let carried_out = op(
        &mut body,
        "Identity",
        &[carried],
        Some("carried_out"),
        dtype,
        &[3],
        &[],
    );
    let scan_out = op(
        &mut body,
        "Identity",
        &[carried],
        Some("scan_out"),
        dtype,
        &[3],
        &[],
    );
    body.add_output(condition_out);
    body.add_output(carried_out);
    body.add_output(scan_out);
    body
}

#[test]
fn packed_loop_carry_and_scan_transport_exact_bytes_before_dtype_schema_opsets() {
    const OPSET: u64 = 18;
    for (dtype, input_bytes, stacked_bytes) in packed_transport_cases() {
        let mut graph = new_parent_at_opset(OPSET);
        let trips = init(&mut graph, "trips", DataType::Int64, &[], i64_bytes(&[2]));
        let condition = init(&mut graph, "condition", DataType::Bool, &[], vec![1]);
        let initial = input(&mut graph, "X", dtype, &[3]);
        let carried = graph.create_named_value("carried", dtype, static_shape([3]));
        let scan = graph.create_named_value("scan", dtype, static_shape([2, 3]));
        let node = control_flow_node(
            &mut graph,
            "Loop",
            vec![Some(trips), Some(condition), Some(initial)],
            vec![carried, scan],
            &[],
        );
        register(
            &mut graph,
            node,
            "body",
            packed_loop_transport_body(OPSET, dtype),
        );
        graph.add_output(carried);
        graph.add_output(scan);

        let mut session = InferenceSession::from_graph(graph)
            .unwrap_or_else(|error| panic!("build Loop-{OPSET} for {dtype:?}: {error}"));
        let x = Tensor::from_raw(dtype, vec![3], input_bytes).unwrap();
        let outputs = session
            .run(&[("X", &x)])
            .unwrap_or_else(|error| panic!("run Loop-{OPSET} for {dtype:?}: {error}"));
        assert_eq!(outputs[0].dtype, dtype);
        assert_eq!(outputs[0].shape, [3]);
        assert_eq!(outputs[0].as_bytes(), input_bytes);
        assert_eq!(outputs[1].dtype, dtype);
        assert_eq!(outputs[1].shape, [2, 3]);
        assert_eq!(outputs[1].as_bytes(), stacked_bytes);
    }
}

fn packed_scan_transport_body(opset: u64, dtype: DataType) -> Graph {
    let mut body = new_parent_at_opset(opset);
    let state = input(&mut body, "state", dtype, &[3]);
    let slice = input(&mut body, "slice", dtype, &[3]);
    let state_out = op(
        &mut body,
        "Identity",
        &[state],
        Some("state_out"),
        dtype,
        &[3],
        &[],
    );
    let scan_out = op(
        &mut body,
        "Identity",
        &[slice],
        Some("scan_out"),
        dtype,
        &[3],
        &[],
    );
    body.add_output(state_out);
    body.add_output(scan_out);
    body
}

#[test]
fn packed_scan_state_and_slices_transport_exact_bytes_before_dtype_schema_opsets() {
    const OPSET: u64 = 18;
    for (dtype, state_bytes, scan_bytes) in packed_transport_cases() {
        let mut graph = new_parent_at_opset(OPSET);
        let state = input(&mut graph, "state", dtype, &[3]);
        let scan_input = input(&mut graph, "scan_input", dtype, &[2, 3]);
        let final_state = graph.create_named_value("final_state", dtype, static_shape([3]));
        let scan_output = graph.create_named_value("scan_output", dtype, static_shape([2, 3]));
        let node = control_flow_node(
            &mut graph,
            "Scan",
            vec![Some(state), Some(scan_input)],
            vec![final_state, scan_output],
            &[("num_scan_inputs", Attribute::Int(1))],
        );
        register(
            &mut graph,
            node,
            "body",
            packed_scan_transport_body(OPSET, dtype),
        );
        graph.add_output(final_state);
        graph.add_output(scan_output);

        let mut session = InferenceSession::from_graph(graph)
            .unwrap_or_else(|error| panic!("build Scan-{OPSET} for {dtype:?}: {error}"));
        let state = Tensor::from_raw(dtype, vec![3], state_bytes).unwrap();
        let scan_input = Tensor::from_raw(dtype, vec![2, 3], scan_bytes).unwrap();
        let outputs = session
            .run(&[("state", &state), ("scan_input", &scan_input)])
            .unwrap_or_else(|error| panic!("run Scan-{OPSET} for {dtype:?}: {error}"));
        assert_eq!(outputs[0].dtype, dtype);
        assert_eq!(outputs[0].shape, [3]);
        assert_eq!(outputs[0].as_bytes(), state_bytes);
        assert_eq!(outputs[1].dtype, dtype);
        assert_eq!(outputs[1].shape, [2, 3]);
        assert_eq!(outputs[1].as_bytes(), scan_bytes);
    }
}

#[test]
fn packed_loop_stacks_logical_elements_without_slice_padding() {
    for (dtype, slice_bytes, stacked_bytes) in [
        (DataType::Int2, &[0xf9][..], &[0x79, 0x0e][..]),
        (DataType::Uint2, &[0xf9][..], &[0x79, 0x0e][..]),
        (DataType::Int4, &[0x21, 0xf3][..], &[0x21, 0x13, 0x32][..]),
        (DataType::Uint4, &[0x21, 0xf3][..], &[0x21, 0x13, 0x32][..]),
        (
            DataType::Float4E2M1,
            &[0x21, 0xf3][..],
            &[0x21, 0x13, 0x32][..],
        ),
    ] {
        let mut body = new_parent_at_opset(25);
        input(&mut body, "i", DataType::Int64, &[]);
        let cond = input(&mut body, "cond_in", DataType::Bool, &[]);
        let cond_next = op(
            &mut body,
            "Identity",
            &[cond],
            Some("cond_out"),
            DataType::Bool,
            &[],
            &[],
        );
        let captured = capture(&mut body, "X", dtype, &[3]);
        let slice = op(
            &mut body,
            "Identity",
            &[captured],
            Some("slice"),
            dtype,
            &[3],
            &[],
        );
        body.add_output(cond_next);
        body.add_output(slice);

        let mut g = new_parent_at_opset(25);
        let trips = input(&mut g, "trips", DataType::Int64, &[]);
        let cond = init(&mut g, "cond", DataType::Bool, &[], vec![1]);
        input(&mut g, "X", dtype, &[3]);
        let trips_out = g.intern_symbol("trips_out");
        let y = g.create_named_value("Y", dtype, vec![Dim::Symbolic(trips_out), Dim::Static(3)]);
        let node = control_flow_node(&mut g, "Loop", vec![Some(trips), Some(cond)], vec![y], &[]);
        register(&mut g, node, "body", body);
        g.add_output(y);
        let mut session = InferenceSession::from_graph(g).expect("build packed Loop");
        let x = Tensor::from_raw(dtype, vec![3], slice_bytes).unwrap();
        for (n, expected) in [(2i64, stacked_bytes), (0, &[][..])] {
            let trips = Tensor::from_raw(DataType::Int64, vec![], &n.to_le_bytes()).unwrap();
            let y = session
                .run(&[("trips", &trips), ("X", &x)])
                .expect("run packed Loop");
            assert_eq!(y[0].dtype, dtype);
            assert_eq!(y[0].shape, [n as usize, 3]);
            assert_eq!(y[0].as_bytes(), expected);
        }
    }
}

fn packed_scan_graph(steps: usize, width: usize) -> Graph {
    let dtype = DataType::Uint4;
    let mut body = new_parent_at_opset(25);
    let x = input(&mut body, "slice", dtype, &[3, width]);
    for name in ["leading_slice", "trailing_slice"] {
        let y = op(
            &mut body,
            "Identity",
            &[x],
            Some(name),
            dtype,
            &[3, width],
            &[],
        );
        body.add_output(y);
    }

    let mut g = new_parent_at_opset(25);
    let x = input(&mut g, "X", dtype, &[3, steps, width]);
    let leading = g.create_named_value("leading", dtype, static_shape([steps, 3, width]));
    let trailing = g.create_named_value("trailing", dtype, static_shape([3, width, steps]));
    let node = control_flow_node(
        &mut g,
        "Scan",
        vec![Some(x)],
        vec![leading, trailing],
        &[
            ("num_scan_inputs", Attribute::Int(1)),
            ("scan_input_axes", Attribute::Ints(vec![-2])),
            ("scan_input_directions", Attribute::Ints(vec![1])),
            ("scan_output_axes", Attribute::Ints(vec![0, -1])),
            ("scan_output_directions", Attribute::Ints(vec![0, 1])),
        ],
    );
    register(&mut g, node, "body", body);
    g.add_output(leading);
    g.add_output(trailing);
    g
}

#[test]
fn packed_scan_slices_cross_byte_boundaries_and_stacks_both_directions() {
    let mut session =
        InferenceSession::from_graph(packed_scan_graph(2, 3)).expect("build packed Scan");
    // Row-major lanes 0..15, 0, 1. Slicing axis 1 at index 1 yields
    // [3,4,5, 9,10,11, 15,0,1] and is executed first.
    let x = Tensor::from_raw(
        DataType::Uint4,
        vec![3, 2, 3],
        &[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0x10],
    )
    .unwrap();
    let y = session.run(&[("X", &x)]).expect("run packed Scan");
    assert_eq!(y[0].dtype, DataType::Uint4);
    assert_eq!(y[0].shape, [2, 3, 3]);
    assert_eq!(
        y[0].as_bytes(),
        &[0x43, 0x95, 0xba, 0x0f, 0x01, 0x21, 0x76, 0xc8, 0xed]
    );
    assert_eq!(y[1].dtype, DataType::Uint4);
    assert_eq!(y[1].shape, [3, 3, 2]);
    assert_eq!(
        y[1].as_bytes(),
        &[0x30, 0x41, 0x52, 0x96, 0xa7, 0xb8, 0xfc, 0x0d, 0x1e]
    );
}

#[test]
fn packed_scan_preserves_empty_outputs() {
    for (steps, width) in [(0, 3), (2, 0)] {
        let mut session = InferenceSession::from_graph(packed_scan_graph(steps, width))
            .expect("build empty packed Scan");
        let x = Tensor::from_raw(DataType::Uint4, vec![3, steps, width], &[]).unwrap();
        let y = session.run(&[("X", &x)]).expect("run empty packed Scan");
        assert_eq!(y[0].shape, [steps, 3, width]);
        assert_eq!(y[1].shape, [3, width, steps]);
        for t in y {
            assert_eq!(t.dtype, DataType::Uint4);
            assert!(t.as_bytes().is_empty());
        }
    }
}

fn scan_shape_changing_body() -> Graph {
    let mut b = Graph::new();
    let state = capture(&mut b, "state", DataType::Float32, &[2]);
    let end = capture(&mut b, "end", DataType::Int64, &[]);
    b.add_input(state);
    b.add_input(end);
    let axes = init(&mut b, "axes", DataType::Int64, &[1], i64_bytes(&[0]));
    let end_vec = op(
        &mut b,
        "Unsqueeze",
        &[end, axes],
        Some("end_vec"),
        DataType::Int64,
        &[1],
        &[],
    );
    let starts = init(&mut b, "starts", DataType::Int64, &[1], i64_bytes(&[0]));
    let steps = init(&mut b, "steps", DataType::Int64, &[1], i64_bytes(&[1]));
    let dynamic = b.intern_symbol("dynamic_state");
    let state_out =
        b.create_named_value("state_out", DataType::Float32, vec![Dim::Symbolic(dynamic)]);
    b.insert_node(Node::new(
        NodeId(0),
        "Slice",
        vec![
            Some(state),
            Some(starts),
            Some(end_vec),
            Some(axes),
            Some(steps),
        ],
        vec![state_out],
    ));
    b.add_output(state_out);
    b
}

#[test]
fn scan_rejects_state_shape_change() {
    let mut g = new_parent_at_opset(16);
    let s0 = init(
        &mut g,
        "s0",
        DataType::Float32,
        &[2],
        f32_bytes(&[7.0, 11.0]),
    );
    let ends = input(&mut g, "ends", DataType::Int64, &[2]);
    let s_final = g.create_named_value("s_final", DataType::Float32, static_shape([2]));
    let node = control_flow_node(
        &mut g,
        "Scan",
        vec![Some(s0), Some(ends)],
        vec![s_final],
        &[("num_scan_inputs", Attribute::Int(1))],
    );
    register(&mut g, node, "body", scan_shape_changing_body());
    g.add_output(s_final);

    let mut session = InferenceSession::from_graph(g).expect("build session");
    let ends = Tensor::from_i64(&[2], &[2, 1]).unwrap();
    let err = session
        .run(&[("ends", &ends)])
        .expect_err("Scan must reject a state shape change");
    assert!(
        err.to_string()
            .contains("control-flow op Scan: state output 0 shape mismatch: expected [2], got [1]"),
        "unexpected error: {err}"
    );
    assert_eq!(session.control_flow_stats().subgraph_runs, 2);
}
