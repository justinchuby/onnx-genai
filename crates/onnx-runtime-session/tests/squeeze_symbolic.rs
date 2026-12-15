//! Legal serialized ONNX graphs omit intermediate value_info. An explicit
//! Squeeze axis still fixes output rank when its extent is symbolic.
use onnx_runtime_ir::DataType;
use onnx_runtime_session::{InferenceSession, Tensor};

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;
const IF: &str = include_str!("fixtures/squeeze-symbolic/if.textproto");
const LOOP: &str = include_str!("fixtures/squeeze-symbolic/loop.textproto");
const ZERO: &str = include_str!("fixtures/squeeze-symbolic/zero.textproto");
const RANDOM_IF: &str = include_str!("fixtures/squeeze-symbolic/random-if.textproto");
fn session(source: &str) -> Result<InferenceSession> {
    let bytes = onnx_runtime_loader::proto::textproto_to_binary(
        source,
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )?;
    let graph = onnx_runtime_loader::load_model_bytes(
        &bytes,
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )?;
    Ok(InferenceSession::from_graph(graph)?)
}
fn boolean(values: &[u8]) -> Result<Tensor> {
    Ok(Tensor::from_raw(
        DataType::Bool,
        vec![values.len()],
        values,
    )?)
}
fn scalar_condition(session: &InferenceSession, name: &str) {
    let (_, value) = session
        .graph()
        .values()
        .iter()
        .find(|(_, v)| v.name.as_deref() == Some(name))
        .unwrap();
    assert_eq!(value.dtype(), DataType::Bool);
    assert!(
        value.shape().is_empty(),
        "ONNX If/Loop condition is Bool scalar [], never a fabricated [1]"
    );
}
#[test]
fn symbolic_squeeze_if_executes_without_intermediate_or_capture_types() -> Result {
    let mut session = session(IF)?;
    let x = Tensor::from_f32(&[2], &[5., 7.])?;
    for (active, expected) in [(1, [6., 8.]), (0, [4., 6.])] {
        let active = boolean(&[active])?;
        let out = session.run(&[("active", &active), ("x", &x)])?;
        assert_eq!(out[0].to_vec_f32(), expected);
        scalar_condition(&session, "condition");
    }
    let invalid = boolean(&[1, 0])?;
    let error = session
        .run(&[("active", &invalid), ("x", &x)])
        .expect_err("nonunit squeezed axis must refuse");
    let message = error.to_string();
    assert!(
        message.contains("axis 0") && message.contains("extent 2"),
        "{message}"
    );
    Ok(())
}
#[test]
fn symbolic_squeeze_loop_executes_without_intermediate_types() -> Result {
    let mut session = session(LOOP)?;
    let x = Tensor::from_f32(&[2], &[5., 7.])?;
    for (active, expected) in [(1, [8., 10.]), (0, [5., 7.])] {
        let active = boolean(&[active])?;
        let out = session.run(&[("active", &active), ("x", &x)])?;
        assert_eq!(out[0].to_vec_f32(), expected);
        scalar_condition(&session, "condition");
    }
    Ok(())
}
#[test]
fn symbolic_squeeze_rejects_nonunit_axis_despite_zero_retained_dimension() -> Result {
    let mut session = session(ZERO)?;
    let valid = Tensor::from_f32(&[1, 0], &[])?;
    let out = session.run(&[("x", &valid)])?;
    assert_eq!(out[0].shape, [0]);
    let invalid = Tensor::from_f32(&[2, 0], &[])?;
    let error = session
        .run(&[("x", &invalid)])
        .expect_err("equal zero element counts do not certify a unit axis");
    let message = error.to_string();
    assert!(
        message.contains("axis 0") && message.contains("extent 2"),
        "{message}"
    );
    // A rejected turn must leave this ordinary session retryable.
    assert_eq!(session.run(&[("x", &valid)])?[0].shape, [0]);
    Ok(())
}
#[test]
fn symbolic_squeeze_original_random_if_runs_without_added_value_info() -> Result {
    let mut left = session(RANDOM_IF)?;
    let mut right = session(RANDOM_IF)?;
    for active in [1, 0, 1, 0] {
        let inputs = [
            ("temperature", Tensor::from_f32(&[1], &[1.])?),
            ("top_k", Tensor::from_i64(&[1], &[0])?),
            ("top_p", Tensor::from_f32(&[1], &[1.])?),
            ("min_p", Tensor::from_f32(&[1], &[0.])?),
            ("seed", Tensor::from_i64(&[1], &[7])?),
            ("counter", Tensor::from_i64(&[1], &[11])?),
            ("active", boolean(&[active])?),
            ("done", boolean(&[0])?),
            ("logits", Tensor::from_f32(&[1, 2], &[0., 0.])?),
        ];
        let views: Vec<_> = inputs.iter().map(|(name, value)| (*name, value)).collect();
        let a = left.run(&views)?;
        let b = right.run(&views)?;
        assert_eq!(a[0].to_vec_i64(), b[0].to_vec_i64());
        assert!(a[0].to_vec_i64().iter().all(|token| (0..2).contains(token)));
        assert_eq!(a[1].to_vec_i64(), [11]);
        scalar_condition(&left, "portable_condition");
    }
    Ok(())
}
