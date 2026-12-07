use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node, NodeId};
use onnx_runtime_session::{InferenceSession, Tensor};

fn matrix_graph(op: &str, metric: Option<&str>) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert("com.microsoft".into(), 1);
    let mut dim = |name| Dim::Symbolic(graph.intern_symbol(name));
    let (input, output, second) = if op == "CDist" {
        let (m, k, d) = (dim("m"), dim("k"), dim("d"));
        (vec![m, d], vec![m, k], Some(vec![k, d]))
    } else {
        let (b, n) = (dim("batch"), dim("n"));
        let shape = vec![b, n, n];
        (shape.clone(), shape, None)
    };
    let x = graph.create_named_value("x", DataType::Float64, input);
    let y = graph.create_named_value("y", DataType::Float64, output);
    graph.add_input(x);
    graph.add_output(y);
    let mut inputs = vec![Some(x)];
    if let Some(shape) = second {
        let b = graph.create_named_value("b", DataType::Float64, shape);
        graph.add_input(b);
        inputs.push(Some(b));
    }
    let mut node = Node::new(NodeId(0), op, inputs, vec![y]);
    node.domain = "com.microsoft".into();
    if let Some(metric) = metric {
        node.attributes
            .insert("metric".into(), Attribute::String(metric.into()));
    }
    graph.insert_node(node);
    graph
}

fn f64_tensor(shape: &[usize], data: &[f64]) -> Tensor {
    let bytes: Vec<_> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    Tensor::from_raw(DataType::Float64, shape.to_vec(), &bytes).unwrap()
}

fn f64_values(tensor: &Tensor) -> Vec<f64> {
    assert_eq!(tensor.dtype, DataType::Float64);
    tensor
        .as_bytes()
        .chunks_exact(8)
        .map(|word| f64::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

#[test]
fn cdist_cpu_session_preserves_double_and_handles_empty_and_ieee_values() {
    let large = 2f64.powi(40);
    for (metric, distance) in [
        (None, 0.015625),
        (Some("sqeuclidean"), 0.015625),
        (Some("euclidean"), 0.125),
    ] {
        let mut session = InferenceSession::from_graph(matrix_graph("CDist", metric)).unwrap();
        let a = f64_tensor(&[1, 1], &[large]);
        let b = f64_tensor(&[1, 1], &[large + 0.125]);
        let result = session.run(&[("x", &a), ("b", &b)]).unwrap();
        assert_eq!(result[0].shape, [1, 1]);
        assert_eq!(f64_values(&result[0]), [distance]);

        let a = f64_tensor(&[2, 0], &[]);
        let b = f64_tensor(&[3, 0], &[]);
        let result = session.run(&[("x", &a), ("b", &b)]).unwrap();
        assert_eq!(result[0].shape, [2, 3]);
        assert_eq!(f64_values(&result[0]), [0.0; 6]);

        let a = f64_tensor(&[0, 1], &[]);
        let b = f64_tensor(&[1, 1], &[1.0]);
        let result = session.run(&[("x", &a), ("b", &b)]).unwrap();
        assert_eq!(result[0].shape, [0, 1]);
        assert!(result[0].as_bytes().is_empty());

        let a = f64_tensor(&[3, 1], &[f64::INFINITY, f64::MAX, f64::NAN]);
        let b = f64_tensor(&[1, 1], &[f64::INFINITY]);
        let result = session.run(&[("x", &a), ("b", &b)]).unwrap();
        let values = f64_values(&result[0]);
        assert!(values[0].is_nan() && values[2].is_nan());
        assert_eq!(values[1], f64::INFINITY);
    }
}

#[test]
fn inverse_cpu_session_handles_pivots_precision_batches_and_empty_shapes() {
    let mut session = InferenceSession::from_graph(matrix_graph("Inverse", None)).unwrap();
    let fine = 1.0 + 2f64.powi(-35);
    let x = f64_tensor(&[2, 2, 2], &[0.0, 2.0, 4.0, 1.0, fine, 0.0, 0.0, 1e-100]);
    let result = session.run(&[("x", &x)]).unwrap();
    assert_eq!(result[0].shape, [2, 2, 2]);
    assert_eq!(
        f64_values(&result[0]),
        [-0.125, 0.25, 0.5, 0.0, fine.recip(), 0.0, 0.0, 1e100]
    );
    assert_ne!(f64_values(&result[0])[4], 1.0);

    for shape in [[0, 2, 2], [2, 0, 0]] {
        let x = f64_tensor(&shape, &[]);
        let result = session.run(&[("x", &x)]).unwrap();
        assert_eq!(result[0].shape, shape);
        assert!(result[0].as_bytes().is_empty());
    }
}

#[test]
fn inverse_cpu_session_reports_singular_and_nonfinite_matrix_locations() {
    for (tail, message) in [
        ([1., 2., 2., 4.], "matrix 1 is singular at pivot 1"),
        (
            [1., f64::NAN, 0., 1.],
            "matrix 1 has non-finite input at row 0, column 1",
        ),
        (
            [1., 0., f64::INFINITY, 1.],
            "matrix 1 has non-finite input at row 1, column 0",
        ),
    ] {
        let mut session = InferenceSession::from_graph(matrix_graph("Inverse", None)).unwrap();
        let input: Vec<_> = [1., 0., 0., 1.].into_iter().chain(tail).collect();
        let x = f64_tensor(&[2, 2, 2], &input);
        let error = session.run(&[("x", &x)]).unwrap_err();
        assert!(format!("{error:#}").contains(message), "{error:#}");
    }
}

#[test]
fn cdist_cpu_session_rejects_an_unknown_metric() {
    let error = match InferenceSession::from_graph(matrix_graph("CDist", Some("cosine"))) {
        Err(error) => error,
        Ok(mut session) => {
            let data = f64_tensor(&[1, 1], &[1.0]);
            session.run(&[("x", &data), ("b", &data)]).unwrap_err()
        }
    };
    assert!(
        format!("{error:#}").contains("metric must be sqeuclidean or euclidean"),
        "{error:#}"
    );
}
