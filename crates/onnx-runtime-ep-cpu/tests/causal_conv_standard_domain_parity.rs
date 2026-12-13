//! `CausalConvWithState` under the standard `ai.onnx` spelling.
//!
//! We already implemented this as a `com.microsoft` contrib op for Qwen3.5 /
//! Gated DeltaNet. ONNX standardized the same operation in opset 27, and this
//! checks that the claim is justified: the existing kernel is exercised through
//! the standard-domain registration and compared against golden values taken
//! from `onnx.reference.ReferenceEvaluator` running a real opset-27 node —
//! not against a re-derivation of the spec text.

#[path = "../benches/common/mod.rs"]
mod common;

use common::{FloatDType, Tensor, assert_close, make_kernel};
use onnx_runtime_ir::Attribute;

/// `(batch=1, channels=2, length=4)` with a width-3 depthwise kernel, so the
/// carry state is two positions wide.
const INPUT_SHAPE: [usize; 3] = [1, 2, 4];
const WEIGHT_SHAPE: [usize; 3] = [2, 1, 3];
const STATE_SHAPE: [usize; 3] = [1, 2, 2];

fn input() -> Tensor {
    Tensor::floats(
        FloatDType::F32,
        &INPUT_SHAPE,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    )
}

/// Powers of ten per tap so a misordered or misaligned tap shows up as an
/// obviously wrong digit rather than a plausible near-miss.
fn weight() -> Tensor {
    Tensor::floats(
        FloatDType::F32,
        &WEIGHT_SHAPE,
        &[1.0, 10.0, 100.0, 2.0, 20.0, 200.0],
    )
}

fn run(
    activation: Option<&str>,
    bias: Option<&Tensor>,
    past_state: Option<&Tensor>,
) -> (Vec<f32>, Vec<f32>) {
    let input = input();
    let weight = weight();
    let mut output = Tensor::zeros(FloatDType::F32, &INPUT_SHAPE);
    let mut present = Tensor::zeros(FloatDType::F32, &STATE_SHAPE);

    let mut views = vec![input.view(), weight.view()];
    let mut shapes = vec![INPUT_SHAPE.to_vec(), WEIGHT_SHAPE.to_vec()];
    if let Some(bias) = bias {
        views.push(bias.view());
        shapes.push(vec![INPUT_SHAPE[1]]);
    }
    if let Some(past) = past_state {
        if bias.is_none() {
            panic!("use `run_with_absent_bias` for the omitted-bias form");
        }
        views.push(past.view());
        shapes.push(STATE_SHAPE.to_vec());
    }

    let attrs: Vec<(&str, Attribute)> = match activation {
        Some(name) => vec![("activation", Attribute::String(name.as_bytes().to_vec()))],
        None => vec![],
    };

    make_kernel("CausalConvWithState", attrs, &shapes, 27)
        .execute(&views, &mut [output.view_mut(), present.view_mut()])
        .expect("CausalConvWithState executes under the ai.onnx domain");
    (output.to_f32(), present.to_f32())
}

#[test]
fn prefill_treats_an_absent_past_state_as_zeros() {
    // Golden values from the ONNX reference implementation.
    let (output, present) = run(None, None, None);
    assert_close(
        &output,
        &[100.0, 210.0, 321.0, 432.0, 1000.0, 1300.0, 1530.0, 1752.0],
        0.0,
    );
    // The carry is the tail of concat(past, input) — here the last two input
    // positions of each channel.
    assert_close(&present, &[3.0, 4.0, 7.0, 8.0], 0.0);
}

#[test]
fn a_past_state_extends_the_convolution_backwards() {
    let bias = Tensor::floats(FloatDType::F32, &[2], &[0.0, 0.0]);
    let past = Tensor::floats(FloatDType::F32, &STATE_SHAPE, &[7.0, 8.0, 9.0, 11.0]);
    let (output, present) = run(None, Some(&bias), Some(&past));
    // Only the first two positions of each channel can see the carry, so the
    // tail is unchanged from the prefill case — that contrast is the causality
    // check: the state reaches backwards and never forwards.
    assert_close(
        &output,
        &[187.0, 218.0, 321.0, 432.0, 1238.0, 1322.0, 1530.0, 1752.0],
        0.0,
    );
    assert_close(&present, &[3.0, 4.0, 7.0, 8.0], 0.0);
}

#[test]
fn bias_is_added_per_channel() {
    let bias = Tensor::floats(FloatDType::F32, &[2], &[0.5, -0.5]);
    let past = Tensor::floats(FloatDType::F32, &STATE_SHAPE, &[7.0, 8.0, 9.0, 11.0]);
    let (output, _) = run(None, Some(&bias), Some(&past));
    assert_close(
        &output,
        &[187.5, 218.5, 321.5, 432.5, 1237.5, 1321.5, 1529.5, 1751.5],
        0.0,
    );
}

#[test]
fn silu_is_applied_after_the_bias() {
    // Deliberately small magnitudes. An earlier version of this check used the
    // values above, where sigmoid saturates to 1.0 and SiLU is
    // indistinguishable from the identity — the test would have passed against
    // a kernel that ignored the attribute entirely.
    let input = Tensor::floats(FloatDType::F32, &[1, 1, 4], &[0.5, -1.0, 2.0, -0.25]);
    let weight = Tensor::floats(FloatDType::F32, &[1, 1, 3], &[0.5, 0.25, 1.0]);
    let mut output = Tensor::zeros(FloatDType::F32, &[1, 1, 4]);
    let mut present = Tensor::zeros(FloatDType::F32, &[1, 1, 2]);

    make_kernel(
        "CausalConvWithState",
        vec![("activation", Attribute::String(b"silu".to_vec()))],
        &[vec![1, 1, 4], vec![1, 1, 3]],
        27,
    )
    .execute(
        &[input.view(), weight.view()],
        &mut [output.view_mut(), present.view_mut()],
    )
    .expect("CausalConvWithState executes");

    // Reference output without activation is [0.5, -0.875, 2.0, -0.25]; these
    // are its SiLU, from the ONNX reference implementation.
    assert_close(
        &output.to_f32(),
        &[0.31123, -0.257438, 1.761594, -0.109456],
        1e-5,
    );
}

#[test]
fn narrow_silu_rounds_the_preactivation_before_activating() {
    let shape = [1, 1, 1];
    let kernel = make_kernel(
        "CausalConvWithState",
        [("activation", Attribute::String(b"silu".to_vec()))],
        &[shape.to_vec(), shape.to_vec()],
        27,
    );
    // Both dtypes produce a different final value if SiLU sees the unrounded
    // f32 product instead of the convolution result rounded to the input dtype.
    for (dtype, expected) in [(FloatDType::F16, 0.721_679_7), (FloatDType::Bf16, 0.71875)] {
        let input = Tensor::floats(dtype, &shape, &[0.9]);
        let weight = Tensor::floats(dtype, &shape, &[1.1]);
        let mut output = Tensor::zeros(dtype, &shape);
        kernel
            .execute(&[input.view(), weight.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_f32(), [expected], "{}", dtype.name());
    }
}

#[test]
fn swish_is_the_same_function_as_silu() {
    // The spec names both spellings for one function, so a model using either
    // must decode identically.
    let input = Tensor::floats(FloatDType::F32, &[1, 1, 4], &[0.5, -1.0, 2.0, -0.25]);
    let weight = Tensor::floats(FloatDType::F32, &[1, 1, 3], &[0.5, 0.25, 1.0]);
    let mut outputs = Vec::new();
    for name in ["silu", "swish"] {
        let mut output = Tensor::zeros(FloatDType::F32, &[1, 1, 4]);
        let mut present = Tensor::zeros(FloatDType::F32, &[1, 1, 2]);
        make_kernel(
            "CausalConvWithState",
            vec![("activation", Attribute::String(name.as_bytes().to_vec()))],
            &[vec![1, 1, 4], vec![1, 1, 3]],
            27,
        )
        .execute(
            &[input.view(), weight.view()],
            &mut [output.view_mut(), present.view_mut()],
        )
        .expect("CausalConvWithState executes");
        outputs.push(output.to_f32());
    }
    assert_eq!(outputs[0], outputs[1]);
}

#[test]
fn an_omitted_bias_before_a_present_past_state_is_not_read_as_the_bias() {
    // The standard opset-27 decode form is `(input, weight, "", past_state)`:
    // bias omitted, past state present. Optional inputs are positional, so the
    // omitted bias arrives as a null-backed placeholder in slot 2 rather than
    // shortening the list. A kernel that detects optionals by arity alone reads
    // that placeholder as the bias and fails — this is the case that check
    // exists for, and the harness above deliberately refuses to build it.
    use onnx_runtime_ep_api::TensorView;
    use onnx_runtime_ir::DataType;

    let input = input();
    let weight = weight();
    let past = Tensor::floats(FloatDType::F32, &STATE_SHAPE, &[7.0, 8.0, 9.0, 11.0]);
    let mut output = Tensor::zeros(FloatDType::F32, &INPUT_SHAPE);
    let mut present = Tensor::zeros(FloatDType::F32, &STATE_SHAPE);

    let absent_bias = TensorView::absent(DataType::Undefined);
    make_kernel(
        "CausalConvWithState",
        Vec::<(&'static str, Attribute)>::new(),
        &[
            INPUT_SHAPE.to_vec(),
            WEIGHT_SHAPE.to_vec(),
            vec![],
            STATE_SHAPE.to_vec(),
        ],
        27,
    )
    .execute(
        &[input.view(), weight.view(), absent_bias, past.view()],
        &mut [output.view_mut(), present.view_mut()],
    )
    .expect("an omitted bias must not be mistaken for the past state slot");

    // Identical to the zero-bias golden values: omitting the bias must mean
    // "no bias", not "read the placeholder".
    assert_close(
        &output.to_f32(),
        &[187.0, 218.0, 321.0, 432.0, 1238.0, 1322.0, 1530.0, 1752.0],
        0.0,
    );
    assert_close(&present.to_f32(), &[3.0, 4.0, 7.0, 8.0], 0.0);
}

#[test]
fn causal_conv_opset29_keeps_raw_history_across_short_empty_and_long_chunks() {
    use onnx_runtime_ep_api::TensorView;
    use onnx_runtime_ir::DataType;

    let weight = Tensor::floats(FloatDType::F32, &[1, 1, 3], &[1.0, 10.0, 100.0]);
    let run_chunk = |x: &[f32], state: Option<&[f32]>| {
        let x_shape = [1, 1, x.len()];
        let state_shape = [1, 1, 4];
        let x = Tensor::floats(FloatDType::F32, &x_shape, x);
        let past = state.map(|s| Tensor::floats(FloatDType::F32, &state_shape, s));
        let mut inputs = vec![x.view(), weight.view()];
        let mut shapes = vec![x_shape.to_vec(), vec![1, 1, 3]];
        if let Some(past) = &past {
            inputs.extend([TensorView::absent(DataType::Undefined), past.view()]);
            shapes.extend([vec![], state_shape.to_vec()]);
        }
        let mut output = Tensor::zeros(FloatDType::F32, &x_shape);
        let mut present = Tensor::floats(FloatDType::F32, &state_shape, &[99.0; 4]);
        make_kernel(
            "CausalConvWithState",
            [("dilation", Attribute::Int(2))],
            &shapes,
            29,
        )
        .execute(&inputs, &mut [output.view_mut(), present.view_mut()])
        .unwrap();
        (output.to_f32(), present.to_f32())
    };
    assert_eq!(run_chunk(&[], None), (vec![], vec![0.0; 4]));
    let (a, state) = run_chunk(&[1.0, 2.0], None);
    assert_eq!(a, [100.0, 200.0]);
    assert_eq!(state, [0.0, 0.0, 1.0, 2.0]);
    let (empty, copied) = run_chunk(&[], Some(&state));
    assert!(empty.is_empty());
    assert_eq!(copied, state);
    let (b, state) = run_chunk(&[3.0], Some(&copied));
    assert_eq!(b, [310.0]);
    assert_eq!(state, [0.0, 1.0, 2.0, 3.0]);
    let (c, state) = run_chunk(&[4.0, 5.0, 6.0], Some(&state));
    assert_eq!(c, [420.0, 531.0, 642.0]);
    assert_eq!(state, [3.0, 4.0, 5.0, 6.0]);
    assert_eq!(
        run_chunk(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], None),
        ([a, b, c].concat(), state)
    );
}

#[test]
fn causal_conv_rejects_dilation_in_older_schemas_and_invalid_opset29_values() {
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_ep_cpu::CpuExecutionProvider;
    use onnx_runtime_ir::{Node, NodeId};

    let ep = CpuExecutionProvider::new().unwrap();
    for (domain, opset, attr, message) in [
        ("", 27, Attribute::Int(1), "opset 29"),
        ("", 28, Attribute::Int(2), "opset 29"),
        ("com.microsoft", 1, Attribute::Int(2), "opset 29"),
        ("", 29, Attribute::Int(0), "integer >= 1"),
        ("", 29, Attribute::Int(-1), "integer >= 1"),
        ("", 29, Attribute::Float(2.0), "integer >= 1"),
    ] {
        let mut node = Node::new(NodeId(0), "CausalConvWithState", vec![], vec![]);
        node.domain = domain.into();
        node.attributes.insert("dilation".into(), attr);
        let error = ep.get_kernel(&node, &[], opset).err().unwrap().to_string();
        assert!(error.contains(message), "opset {opset}: {error}");
    }
}

#[test]
fn causal_conv_opset29_requires_one_dtype_for_all_inputs() {
    let shape = [1, 1, 1];
    let input = Tensor::floats(FloatDType::F32, &shape, &[1.0]);
    let weight = Tensor::floats(FloatDType::F16, &shape, &[1.0]);
    let mut output = Tensor::zeros(FloatDType::F32, &shape);
    let mut present = Tensor::zeros(FloatDType::F32, &[1, 1, 0]);
    let kernel = make_kernel(
        "CausalConvWithState",
        [],
        &[shape.to_vec(), shape.to_vec()],
        29,
    );
    let error = kernel
        .execute(
            &[input.view(), weight.view()],
            &mut [output.view_mut(), present.view_mut()],
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("weight dtype Float16 must match input dtype Float32"),
        "{error}"
    );
}
