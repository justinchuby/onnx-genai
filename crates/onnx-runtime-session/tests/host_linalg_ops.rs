//! End-to-end `InferenceSession` integration tests for `com.microsoft` opset-1
//! linear-algebra operators (`Inverse`, `Cholesky`, `TriangularSolve`,
//! `LuFactor`, `LuSolve`, `Qr`, `Svd`, `Eigh`).

use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node, NodeId};
use onnx_runtime_session::{InferenceSession, Tensor};

fn f32_tensor(shape: &[usize], data: &[f32]) -> Tensor {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    Tensor::from_raw(DataType::Float32, shape.to_vec(), &bytes).unwrap()
}

fn f32_values(t: &Tensor) -> Vec<f32> {
    assert_eq!(t.dtype, DataType::Float32);
    t.as_bytes()
        .chunks_exact(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn f64_tensor(shape: &[usize], data: &[f64]) -> Tensor {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    Tensor::from_raw(DataType::Float64, shape.to_vec(), &bytes).unwrap()
}

fn f64_values(t: &Tensor) -> Vec<f64> {
    assert_eq!(t.dtype, DataType::Float64);
    t.as_bytes()
        .chunks_exact(8)
        .map(|w| f64::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn i32_values(t: &Tensor) -> Vec<i32> {
    assert_eq!(t.dtype, DataType::Int32);
    t.as_bytes()
        .chunks_exact(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

#[test]
fn session_inverse_supports_f32_and_bf16_end_to_end() {
    for dtype in [DataType::Float32, DataType::BFloat16] {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let b = Dim::Symbolic(graph.intern_symbol("b"));
        let n = Dim::Symbolic(graph.intern_symbol("n"));
        let x = graph.create_named_value("x", dtype, vec![b, n, n]);
        let y = graph.create_named_value("y", dtype, vec![b, n, n]);
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "Inverse", vec![Some(x)], vec![y]);
        node.set_domain("com.microsoft");
        graph.insert_node(node);

        let mut session = InferenceSession::from_graph(graph).unwrap();
        let data = [4.0f32, 7.0, 2.0, 6.0]; // det = 10, inv = [0.6, -0.7, -0.2, 0.4]
        let input = if dtype == DataType::Float32 {
            f32_tensor(&[1, 2, 2], &data)
        } else {
            let bytes: Vec<u8> = data
                .iter()
                .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                .collect();
            Tensor::from_raw(DataType::BFloat16, vec![1, 2, 2], &bytes).unwrap()
        };
        let out = session.run(&[("x", &input)]).unwrap();
        assert_eq!(out[0].shape, [1, 2, 2]);
        assert_eq!(out[0].dtype, dtype);
        let got: Vec<f32> = if dtype == DataType::Float32 {
            f32_values(&out[0])
        } else {
            out[0]
                .as_bytes()
                .chunks_exact(2)
                .map(|w| half::bf16::from_le_bytes(w.try_into().unwrap()).to_f32())
                .collect()
        };
        for (&g, &w) in got.iter().zip(&[0.6f32, -0.7, -0.2, 0.4]) {
            assert!((g - w).abs() < 1e-2, "{dtype:?}: got {g}, want {w}");
        }
    }
}

#[test]
fn session_cholesky_and_lu_solve_chained_graph() {
    // Build a graph: LuFactor(A) -> (LU, piv, info) -> LuSolve(LU, piv, B) -> X.
    let mut graph = Graph::new();
    graph.set_opset_import("com.microsoft", 1);
    let n = Dim::Symbolic(graph.intern_symbol("n"));
    let k = Dim::Symbolic(graph.intern_symbol("k"));
    let a = graph.create_named_value("a", DataType::Float64, vec![n, n]);
    let b = graph.create_named_value("b", DataType::Float64, vec![n, k]);
    let lu = graph.create_named_value("lu", DataType::Float64, vec![n, n]);
    let piv = graph.create_named_value("piv", DataType::Int32, vec![n]);
    let info = graph.create_named_value("info", DataType::Int32, vec![]);
    let x = graph.create_named_value("x", DataType::Float64, vec![n, k]);
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(x);
    graph.add_output(info);

    let mut lu_node = Node::new(NodeId(0), "LuFactor", vec![Some(a)], vec![lu, piv, info]);
    lu_node.set_domain("com.microsoft");
    graph.insert_node(lu_node);

    let mut solve_node = Node::new(
        NodeId(1),
        "LuSolve",
        vec![Some(lu), Some(piv), Some(b)],
        vec![x],
    );
    solve_node.set_domain("com.microsoft");
    graph.insert_node(solve_node);

    let mut session = InferenceSession::from_graph(graph).unwrap();
    // Solve [[3, 1], [1, 2]] X = [[9, 4], [8, 3]]  =>  X = [[2, 1], [3, 1]].
    let a_in = f64_tensor(&[2, 2], &[3.0, 1.0, 1.0, 2.0]);
    let b_in = f64_tensor(&[2, 2], &[9.0, 4.0, 8.0, 3.0]);
    let outs = session.run(&[("a", &a_in), ("b", &b_in)]).unwrap();
    assert_eq!(i32_values(&outs[1]), [0]);
    let x_vals = f64_values(&outs[0]);
    for (&g, &w) in x_vals.iter().zip(&[2.0, 1.0, 3.0, 1.0]) {
        assert!((g - w).abs() < 1e-12, "got {g}, want {w}");
    }
}

#[test]
fn session_cholesky_qr_svd_eigh_end_to_end() {
    // 1. Cholesky -> TriangularSolve (solve L L^T X = B via L Y = B).
    {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let a =
            graph.create_named_value("a", DataType::Float64, vec![Dim::Static(3), Dim::Static(3)]);
        let b =
            graph.create_named_value("b", DataType::Float64, vec![Dim::Static(3), Dim::Static(2)]);
        let l =
            graph.create_named_value("l", DataType::Float64, vec![Dim::Static(3), Dim::Static(3)]);
        let info = graph.create_named_value("info", DataType::Int32, vec![]);
        let y =
            graph.create_named_value("y", DataType::Float64, vec![Dim::Static(3), Dim::Static(2)]);
        graph.add_input(a);
        graph.add_input(b);
        graph.add_output(y);
        graph.add_output(info);

        let mut chol = Node::new(NodeId(0), "Cholesky", vec![Some(a)], vec![l, info]);
        chol.set_domain("com.microsoft");
        graph.insert_node(chol);

        let mut trsm = Node::new(
            NodeId(1),
            "TriangularSolve",
            vec![Some(l), Some(b)],
            vec![y],
        );
        trsm.set_domain("com.microsoft");
        graph.insert_node(trsm);

        let mut session = InferenceSession::from_graph(graph).unwrap();
        let a_in = f64_tensor(&[3, 3], &[4., 2., 0., 2., 5., 1., 0., 1., 6.]);
        let b_in = f64_tensor(&[3, 2], &[2., 4., 3., 5., 1., 7.]);
        let outs = session.run(&[("a", &a_in), ("b", &b_in)]).unwrap();
        assert_eq!(i32_values(&outs[1]), [0]);
        assert_eq!(outs[0].shape, [3, 2]);
    }

    // 2. Qr, Svd, Eigh sessions.
    for op in ["Qr", "Svd", "Eigh"] {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let a =
            graph.create_named_value("a", DataType::Float32, vec![Dim::Static(4), Dim::Static(4)]);
        graph.add_input(a);
        let mut outs = Vec::new();
        match op {
            "Qr" => {
                let q = graph.create_named_value(
                    "q",
                    DataType::Float32,
                    vec![Dim::Static(4), Dim::Static(4)],
                );
                let r = graph.create_named_value(
                    "r",
                    DataType::Float32,
                    vec![Dim::Static(4), Dim::Static(4)],
                );
                outs.extend([q, r]);
            }
            "Svd" => {
                let u = graph.create_named_value(
                    "u",
                    DataType::Float32,
                    vec![Dim::Static(4), Dim::Static(4)],
                );
                let s = graph.create_named_value("s", DataType::Float32, vec![Dim::Static(4)]);
                let vh = graph.create_named_value(
                    "vh",
                    DataType::Float32,
                    vec![Dim::Static(4), Dim::Static(4)],
                );
                outs.extend([u, s, vh]);
            }
            "Eigh" => {
                let w = graph.create_named_value("w", DataType::Float32, vec![Dim::Static(4)]);
                let v = graph.create_named_value(
                    "v",
                    DataType::Float32,
                    vec![Dim::Static(4), Dim::Static(4)],
                );
                outs.extend([w, v]);
            }
            _ => unreachable!(),
        }
        for &o in &outs {
            graph.add_output(o);
        }
        let mut node = Node::new(NodeId(0), op, vec![Some(a)], outs);
        node.set_domain("com.microsoft");
        if op == "Eigh" {
            node.attributes
                .insert("uplo".into(), Attribute::String("L".into()));
        }
        graph.insert_node(node);

        let mut session = InferenceSession::from_graph(graph).unwrap();
        let sym = f32_tensor(
            &[4, 4],
            &[
                5., 1., 0., 0., 1., 4., 1., 0., 0., 1., 3., 1., 0., 0., 1., 2.,
            ],
        );
        let result = session.run(&[("a", &sym)]).unwrap();
        if op == "Svd" {
            let s = f32_values(&result[1]);
            assert!(s.windows(2).all(|w| w[0] >= w[1] && w[1] > 0.0), "{s:?}");
        } else if op == "Eigh" {
            let w = f32_values(&result[0]);
            assert!(w.windows(2).all(|pair| pair[0] <= pair[1]), "{w:?}");
            // Trace of matrix = 5+4+3+2 = 14.
            let trace: f32 = w.iter().sum();
            assert!((trace - 14.0).abs() < 1e-4, "trace={trace}");
        } else {
            assert_eq!(result[0].shape, [4, 4]);
            assert_eq!(result[1].shape, [4, 4]);
        }
    }
}
