//! Actual CPU fusions preserve the intermediate dtype of each original ONNX op.
use onnx_runtime_ir::{
    DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};
use onnx_runtime_session::{InferenceSession, Tensor};
use std::sync::Arc;
fn initializer(
    graph: &mut Graph,
    name: &str,
    dtype: DataType,
    shape: &[usize],
    bytes: &[u8],
) -> ValueId {
    let value = graph.create_named_value(name, dtype, static_shape(shape.iter().copied()));
    graph.set_initializer(
        value,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            dtype,
            shape.to_vec(),
            bytes.to_vec(),
        ))),
    );
    value
}
fn graph(dtype: DataType, weight: &[u8], bias_dtype: DataType, bias: &[u8], relu: bool) -> Graph {
    let mut graph = Graph::new();
    graph.ir_version = Some(10);
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", dtype, static_shape([1, 1]));
    graph.add_input(x);
    let w = initializer(&mut graph, "w", dtype, &[1, 1], weight);
    let b = initializer(&mut graph, "b", bias_dtype, &[1], bias);
    let m = graph.create_named_value("m", dtype, static_shape([1, 1]));
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![m],
    ));
    let a = graph.create_named_value("a", bias_dtype, static_shape([1, 1]));
    graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(m), Some(b)], vec![a]));
    let output = if relu {
        let y = graph.create_named_value("y", bias_dtype, static_shape([1, 1]));
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(a)], vec![y]));
        y
    } else {
        a
    };
    graph.add_output(output);
    graph
}
fn run_half(dtype: DataType, x: u16, weight: u16, bias: u16, expected: u16) {
    for relu in [false, true] {
        let mut session = InferenceSession::from_graph(graph(
            dtype,
            &weight.to_le_bytes(),
            dtype,
            &bias.to_le_bytes(),
            relu,
        ))
        .unwrap();
        let fused = if relu { "FusedGemm" } else { "FusedMatMulBias" };
        assert_eq!(
            session
                .graph()
                .nodes()
                .values()
                .filter(|node| node.domain() == "com.microsoft" && node.op_type == fused)
                .count(),
            1,
            "actual EP fusion must remain enabled"
        );
        let input = Tensor::from_raw(dtype, vec![1, 1], &x.to_le_bytes()).unwrap();
        let result = session.run(&[("x", &input)]).unwrap();
        assert_eq!(
            result[0].as_bytes(),
            expected.to_le_bytes(),
            "{dtype:?} {fused}: preserve typed intermediate, not wider fused arithmetic"
        );
    }
}
#[test]
fn cpu_projection_f16_preserves_matmul_add_rounding_with_fusion_enabled() {
    // Exact F16 values: x=w=0.333251953125, b=0.00003057718276977539.
    // A wider single expression gives 0x2f1c; the ONNX MatMul boundary makes
    // the subsequent Add produce 0x2f1d. The oracle is independent raw bits.
    run_half(DataType::Float16, 0x3555, 0x3555, 0x0201, 0x2f1d);
}
#[test]
fn cpu_projection_bf16_preserves_the_opposite_rounding_direction() {
    // x=w=0.333984375; b=0.00002682209014892578.
    // Wider fused arithmetic gives 0x3de5, while the two ONNX ops give 0x3de4.
    run_half(DataType::BFloat16, 0x3eab, 0x3eab, 0x37e1, 0x3de4);
}
#[test]
fn cpu_projection_f16_preserves_intermediate_overflow_before_bias_and_relu() {
    // Half MatMul overflows: 65504*2 -> +inf. Adding -65504 cannot recover a
    // finite result; a wider fused expression incorrectly returns 65504.
    run_half(DataType::Float16, 0x7bff, 0x4000, 0xfbff, 0x7c00);
}
#[test]
fn cpu_projection_f64_keeps_wide_arithmetic_and_actual_fusion() {
    for relu in [false, true] {
        let mut session = InferenceSession::from_graph(graph(
            DataType::Float64,
            &1e200f64.to_le_bytes(),
            DataType::Float64,
            &0.25f64.to_le_bytes(),
            relu,
        ))
        .unwrap();
        let fused = if relu { "FusedGemm" } else { "FusedMatMulBias" };
        assert!(
            session
                .graph()
                .nodes()
                .values()
                .any(|node| node.domain() == "com.microsoft" && node.op_type == fused)
        );
        let input =
            Tensor::from_raw(DataType::Float64, vec![1, 1], &1e-200f64.to_le_bytes()).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].as_bytes(),
            1.25f64.to_le_bytes()
        );
    }
}
