//! Required operand presence is not the same as known shape information.
use onnx_runtime_ir::{DataType, Node, NodeId, ValueId};
use onnx_runtime_shape_inference::{
    DimExpr, InferenceRegistry, MergePolicy, NodeIo, ShapeInferError, SymbolInterner, TypeInfo,
};
use std::collections::HashMap;
fn typed(shape: &[i64]) -> NodeIo {
    NodeIo::typed(TypeInfo::new(
        DataType::Float32,
        shape.iter().copied().map(DimExpr::constant).collect(),
    ))
}
fn node(op: &str, inputs: Vec<Option<ValueId>>) -> Node {
    Node::new(NodeId(0), op, inputs, vec![ValueId(2)])
}
fn infer(
    reg: &InferenceRegistry,
    interner: &mut SymbolInterner,
    n: &Node,
    inputs: Vec<NodeIo>,
) -> Result<Vec<NodeIo>, ShapeInferError> {
    reg.infer_node(
        n,
        &HashMap::from([(String::new(), 18)]),
        inputs,
        MergePolicy::Strict,
        interner,
    )
}
#[test]
fn convolution_present_unknown_weights_and_inputs_remain_legal() {
    for op in ["Conv", "ConvTranspose"] {
        let reg = InferenceRegistry::default_registry();
        let mut symbols = SymbolInterner::new(0x8000_0000);
        let present = node(op, vec![Some(ValueId(0)), Some(ValueId(1))]);
        let result = infer(
            &reg,
            &mut symbols,
            &present,
            vec![typed(&[1, 2, 5]), NodeIo::default()],
        )
        .unwrap();
        assert_eq!(result.len(), 1);
        let ty = result[0]
            .type_info
            .as_ref()
            .expect("known X preserves output rank with present unknown W");
        assert_eq!(ty.dtype, DataType::Float32);
        assert_eq!(ty.shape.len(), 3);
        let result = infer(
            &reg,
            &mut symbols,
            &present,
            vec![NodeIo::default(), NodeIo::default()],
        )
        .unwrap();
        assert_eq!(result.len(), 1);
        assert!(result[0].type_info.is_none());
    }
}
#[test]
fn convolution_missing_required_slots_refuse_before_symbols_and_same_issuer_retries() {
    for op in ["Conv", "ConvTranspose"] {
        let reg = InferenceRegistry::default_registry();
        let mut symbols = SymbolInterner::new(0x8000_0000);
        for (inputs, missing) in [
            (vec![], "X"),
            (vec![None, Some(ValueId(1))], "X"),
            (vec![Some(ValueId(0))], "W"),
            (vec![Some(ValueId(0)), None], "W"),
        ] {
            let n = node(op, inputs);
            // Facts deliberately supplied cannot manufacture an omitted edge.
            let count = symbols.fresh_symbols().len();
            let error = infer(
                &reg,
                &mut symbols,
                &n,
                vec![typed(&[1, 2, 5]), typed(&[3, 2, 2])],
            )
            .unwrap_err();
            match error {
                ShapeInferError::Invalid { op: actual, detail } => {
                    assert_eq!(actual, op);
                    assert!(detail.contains(&format!("input {missing}")), "{detail}");
                    assert!(detail.contains("unknown shape is allowed"), "{detail}");
                }
                other => panic!("unexpected error: {other}"),
            }
            assert_eq!(
                symbols.fresh_symbols().len(),
                count,
                "missing input must not consume inference symbols"
            );
        }
        let n = node(op, vec![Some(ValueId(0)), Some(ValueId(1))]);
        let weights = if op == "Conv" {
            vec![3, 2, 2]
        } else {
            vec![2, 3, 2]
        };
        let result = infer(
            &reg,
            &mut symbols,
            &n,
            vec![typed(&[1, 2, 5]), typed(&weights)],
        )
        .unwrap();
        let expected = if op == "Conv" {
            vec![1, 3, 4]
        } else {
            vec![1, 3, 6]
        };
        assert_eq!(
            result[0].type_info.as_ref().unwrap().shape,
            expected
                .into_iter()
                .map(DimExpr::constant)
                .collect::<Vec<_>>()
        );
    }
}
#[test]
fn convolution_bias_may_be_omitted_or_explicitly_absent() {
    for op in ["Conv", "ConvTranspose"] {
        let reg = InferenceRegistry::default_registry();
        let mut symbols = SymbolInterner::new(0x8000_0000);
        let weights = if op == "Conv" {
            vec![3, 2, 2]
        } else {
            vec![2, 3, 2]
        };
        let omitted = node(op, vec![Some(ValueId(0)), Some(ValueId(1))]);
        let absent = node(op, vec![Some(ValueId(0)), Some(ValueId(1)), None]);
        let a = infer(
            &reg,
            &mut symbols,
            &omitted,
            vec![typed(&[1, 2, 5]), typed(&weights)],
        )
        .unwrap();
        let b = infer(
            &reg,
            &mut symbols,
            &absent,
            vec![typed(&[1, 2, 5]), typed(&weights), NodeIo::default()],
        )
        .unwrap();
        assert_eq!(
            a[0].type_info.as_ref().unwrap().shape,
            b[0].type_info.as_ref().unwrap().shape
        );
    }
}
