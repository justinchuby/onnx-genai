//! Shared pure-ONNX decision head builders for prefill-only non-generative
//! decision models (`KevPointer` and `LogitLabels`).
use crate::{
    MobiusError, Result,
    builder::{Input, OpBuilder, Value},
};
use onnx_runtime_ir::{Attribute, DataType, Graph};

/// Compiled pure-ONNX decision graph paired with its external source bindings.
pub struct BuiltDecisionModel {
    pub graph: Graph,
    pub source_bindings: Vec<crate::component::TensorBinding>,
    pub input_vocab: usize,
    pub max_sequence_length: usize,
    pub needs_option_count: bool,
}

/// Concrete scoring head emitted on top of a prefill-only causal backbone.
#[derive(Clone, Debug)]
pub enum DecisionHeadSpec {
    /// Pointer head (`ggml-org/Kev-4B-GGUF`): backbone projects every token
    /// through `cls.output.weight` (`[2 * d_ptr, hidden]`) + `cls.output.bias`;
    /// each option score is `dot(embd[last][0..d_ptr], embd[marker_j][d_ptr..2*d_ptr]) / (sqrt(d_ptr) * temperature)`.
    KevPointer {
        marker_token_id: i64,
        temperature: f32,
    },
    /// Next-token label-logit head (`openjev`, `vllm-d3`, `granite-switch`,
    /// `pplx-decider`, `lev`): backbone projects the final token through
    /// `lm_head`, gathers `label_token_ids[0..option_count]`, scales by
    /// `1 / temperature`, and applies softmax.
    LogitLabels {
        label_token_ids: Vec<i64>,
        temperature: f32,
    },
}

impl DecisionHeadSpec {
    pub fn needs_option_count(&self) -> bool {
        true
    }
}

/// Derive `(seq_len_1d, last_idx_1d, positions_2d)` from `input_ids: int64 [1, seq_len]`.
pub(crate) fn build_prefill_positions(
    op: &mut OpBuilder<'_>,
    input_ids: &Value,
    pos_dtype: DataType,
) -> Result<(Value, Value, Value)> {
    let shape = op.onnx("Shape", &[Input::Value(input_ids)], &[])?;
    let seq_len_1d = op.onnx(
        "Slice",
        &[
            Input::Value(&shape),
            Input::Ints(&[1]),
            Input::Ints(&[2]),
            Input::Ints(&[0]),
        ],
        &[],
    )?;
    let last_idx_1d = op.onnx("Sub", &[Input::Value(&seq_len_1d), Input::Ints(&[1])], &[])?;
    let seq_len_scalar = op.onnx(
        "Squeeze",
        &[Input::Value(&seq_len_1d), Input::Ints(&[0])],
        &[],
    )?;
    let range_1d = op.onnx(
        "Range",
        &[Input::I64(0), Input::Value(&seq_len_scalar), Input::I64(1)],
        &[],
    )?;
    // Reshape directly to `Shape(input_ids)` so shape inference preserves the
    // exact symbolic `[1, tokens]` dimension required by `DenseDecoder` history checks.
    let range_2d = op.onnx(
        "Reshape",
        &[Input::Value(&range_1d), Input::Value(&shape)],
        &[],
    )?;
    let positions = if pos_dtype == DataType::Int64 {
        range_2d
    } else {
        op.cast(&range_2d, pos_dtype)?
    };
    Ok((seq_len_1d, last_idx_1d, positions))
}

/// Emit a zero-filled tensor of static `shape` and `dtype` using `ConstantOfShape`
/// so initial prefill-only KV/recurrent carries occupy negligible graph bytes.
pub(crate) fn zero_tensor(op: &mut OpBuilder<'_>, shape: &[i64], dtype: DataType) -> Result<Value> {
    let zeros_f32 = op.onnx("ConstantOfShape", &[Input::Ints(shape)], &[])?;
    if dtype == DataType::Float32 {
        Ok(zeros_f32)
    } else {
        op.cast(&zeros_f32, dtype)
    }
}

/// Apply the configured decision scoring head and return calibrated
/// `probabilities: float32 [options]`.
pub(crate) fn apply_decision_head(
    op: &mut OpBuilder<'_>,
    input_ids: &Value,
    last_idx_1d: &Value,
    raw_output: &Value,
    option_count: Option<&Value>,
    head: &DecisionHeadSpec,
) -> Result<Value> {
    op.with_scope("decision_head", |op| match head {
        DecisionHeadSpec::KevPointer {
            marker_token_id,
            temperature,
        } => {
            if !temperature.is_finite() || *temperature <= 0.0 {
                return Err(MobiusError::InvalidArgument(format!(
                    "decision temperature must be finite and positive, got {temperature}"
                )));
            }
            let ty = op.type_info(raw_output)?.ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "Kev decision head requires known projection output width".into(),
                )
            })?;
            let out_width = ty.shape.last().and_then(|d| d.as_const()).ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "Kev decision head requires static last dimension 2 * d_ptr".into(),
                )
            })?;
            if out_width <= 0 || out_width % 2 != 0 {
                return Err(MobiusError::InvalidArgument(format!(
                    "Kev pointer head requires even positive output width, got {out_width}"
                )));
            }
            let d_ptr = out_width / 2;

            let option_count = option_count.ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "Kev pointer decision head requires an option_count input".into(),
                )
            })?;
            let embd_2d = op.onnx(
                "Squeeze",
                &[Input::Value(raw_output), Input::Ints(&[0])],
                &[],
            )?;
            let ids_1d = op.onnx(
                "Squeeze",
                &[Input::Value(input_ids), Input::Ints(&[0])],
                &[],
            )?;

            // Query vector: final token, first `d_ptr` channels -> [1, d_ptr].
            let q_full = op.onnx(
                "Gather",
                &[Input::Value(&embd_2d), Input::Value(last_idx_1d)],
                &[("axis", Attribute::Int(0))],
            )?;
            let q_row = op.onnx(
                "Slice",
                &[
                    Input::Value(&q_full),
                    Input::Ints(&[0]),
                    Input::Ints(&[d_ptr]),
                    Input::Ints(&[1]),
                ],
                &[],
            )?;

            // All token key vectors: second `d_ptr` channels -> [seq_len, d_ptr],
            // then dot with `q_row` -> [seq_len].
            let k_all = op.onnx(
                "Slice",
                &[
                    Input::Value(&embd_2d),
                    Input::Ints(&[d_ptr]),
                    Input::Ints(&[out_width]),
                    Input::Ints(&[1]),
                ],
                &[],
            )?;
            let prod = op.onnx("Mul", &[Input::Value(&q_row), Input::Value(&k_all)], &[])?;
            let all_dots = op.onnx(
                "ReduceSum",
                &[Input::Value(&prod), Input::Ints(&[1])],
                &[("keepdims", Attribute::Int(0))],
            )?;

            // Statically-shaped marker compaction (no data-dependent `NonZero`):
            // assign rank `0..option_count` to each `<|box_end|>` token via CumSum,
            // route non-markers into scratch slot `option_count`, scatter into
            // `[option_count + 1]`, and slice `[0..option_count]`.
            let is_marker = op.onnx(
                "Equal",
                &[Input::Value(&ids_1d), Input::I64(*marker_token_id)],
                &[],
            )?;
            let is_marker_i64 = op.cast(&is_marker, DataType::Int64)?;
            let cumsum = op.onnx(
                "CumSum",
                &[Input::Value(&is_marker_i64), Input::I64(0)],
                &[],
            )?;
            let rank = op.onnx("Sub", &[Input::Value(&cumsum), Input::I64(1)], &[])?;
            let rank_clamped = op.onnx(
                "Min",
                &[Input::Value(&rank), Input::Value(option_count)],
                &[],
            )?;
            let dst_idx = op.onnx(
                "Where",
                &[
                    Input::Value(&is_marker),
                    Input::Value(&rank_clamped),
                    Input::Value(option_count),
                ],
                &[],
            )?;
            let masked_dots = op.onnx(
                "Where",
                &[
                    Input::Value(&is_marker),
                    Input::Value(&all_dots),
                    Input::F32(0.0),
                ],
                &[],
            )?;
            let buf_len = op.onnx("Add", &[Input::Value(option_count), Input::Ints(&[1])], &[])?;
            let zeros = op.onnx("ConstantOfShape", &[Input::Value(&buf_len)], &[])?;
            let scattered = op.onnx(
                "ScatterElements",
                &[
                    Input::Value(&zeros),
                    Input::Value(&dst_idx),
                    Input::Value(&masked_dots),
                ],
                &[
                    ("axis", Attribute::Int(0)),
                    ("reduction", Attribute::String("add".into())),
                ],
            )?;
            let dots = op.onnx(
                "Slice",
                &[
                    Input::Value(&scattered),
                    Input::Ints(&[0]),
                    Input::Value(option_count),
                    Input::Ints(&[0]),
                ],
                &[],
            )?;
            let inv_scale = (1.0 / ((d_ptr as f64).sqrt() * f64::from(*temperature))) as f32;
            let logits = op.onnx("Mul", &[Input::Value(&dots), Input::F32(inv_scale)], &[])?;
            let probs = op.onnx(
                "Softmax",
                &[Input::Value(&logits)],
                &[("axis", Attribute::Int(0))],
            )?;
            let total_markers = op.onnx(
                "Gather",
                &[Input::Value(&cumsum), Input::Value(last_idx_1d)],
                &[("axis", Attribute::Int(0))],
            )?;
            let count_ok = op.onnx(
                "Equal",
                &[Input::Value(&total_markers), Input::Value(option_count)],
                &[],
            )?;
            op.onnx(
                "Where",
                &[
                    Input::Value(&count_ok),
                    Input::Value(&probs),
                    Input::F32(f32::NAN),
                ],
                &[],
            )
        }
        DecisionHeadSpec::LogitLabels {
            label_token_ids,
            temperature,
        } => {
            if label_token_ids.is_empty() {
                return Err(MobiusError::InvalidArgument(
                    "logit-label decision head requires at least one resolved label token ID"
                        .into(),
                ));
            }
            if !temperature.is_finite() || *temperature <= 0.0 {
                return Err(MobiusError::InvalidArgument(format!(
                    "decision temperature must be finite and positive, got {temperature}"
                )));
            }
            let option_count = option_count.ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "logit-label decision head requires an option_count input".into(),
                )
            })?;
            let logits_1d = op.reshape_to(raw_output, &[-1])?;
            let gathered = op.onnx(
                "Gather",
                &[Input::Value(&logits_1d), Input::Ints(label_token_ids)],
                &[("axis", Attribute::Int(0))],
            )?;
            let active = op.onnx(
                "Slice",
                &[
                    Input::Value(&gathered),
                    Input::Ints(&[0]),
                    Input::Value(option_count),
                    Input::Ints(&[0]),
                ],
                &[],
            )?;
            let scaled = if (*temperature - 1.0).abs() > 1e-7 {
                let inv_t = (1.0 / f64::from(*temperature)) as f32;
                op.onnx("Mul", &[Input::Value(&active), Input::F32(inv_t)], &[])?
            } else {
                active
            };
            op.onnx(
                "Softmax",
                &[Input::Value(&scaled)],
                &[("axis", Attribute::Int(0))],
            )
        }
    })
}
