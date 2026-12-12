//! Position-ordered causality and head-specific linear distance bias.
//! Int32 coordinates widen before subtraction; the distance never overflows Int64.
use crate::{
    MobiusError, Result,
    builder::{Input, Module, OpBuilder, Value},
};
use onnx_runtime_ir::{DataType, TensorData};

pub struct PositionBiasInputs {
    pub query_positions: Value,
    pub key_positions: Value,
}
#[derive(Clone)]
pub struct LinearDistanceBias {
    slopes: TensorData,
}
/// Typed ONNX Attention input-mask value; composition preserves mask semantics.
pub struct PositionMaskValue {
    kind: PositionMaskKind,
}
enum PositionMaskKind {
    Boolean(Value),
    Additive(Value),
}
impl PositionMaskValue {
    pub fn into_value(self) -> Value {
        match self.kind {
            PositionMaskKind::Boolean(value) | PositionMaskKind::Additive(value) => value,
        }
    }
    pub fn intersect(self, op: &mut OpBuilder<'_>, keep: Value) -> Result<Self> {
        let info = op.type_info(&keep)?;
        if !info.is_some_and(|v| v.dtype == DataType::Bool) {
            return Err(invalid(format!(
                "local keep mask has type {info:?}; require a Boolean keep mask before intersecting position causality"
            )));
        }
        match self.kind {
            PositionMaskKind::Boolean(value) => Ok(Self {
                kind: PositionMaskKind::Boolean(op.onnx(
                    "And",
                    &[(&keep).into(), (&value).into()],
                    &[],
                )?),
            }),
            PositionMaskKind::Additive(value) => Ok(Self {
                kind: PositionMaskKind::Additive(op.onnx(
                    "Where",
                    &[
                        (&keep).into(),
                        (&value).into(),
                        Input::F32(f32::NEG_INFINITY),
                    ],
                    &[],
                )?),
            }),
        }
    }
}
#[derive(Clone)]
pub struct PositionCausalMask {
    bias: Option<LinearDistanceBias>,
}
fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("position attention mask: {detail}"))
}
pub(super) fn validate(op: &OpBuilder<'_>, input: &PositionBiasInputs) -> Result<()> {
    // Inspect both real graph origins before any cast, axes or slope literal.
    let query = op.type_info(&input.query_positions)?;
    let key = op.type_info(&input.key_positions)?;
    for (name, info) in [("query_positions", query), ("key_positions", key)] {
        if !info.is_some_and(|v| v.dtype == DataType::Int32 && v.rank() == 2) {
            return Err(invalid(format!(
                "{name} has declared type {info:?}; require actual Int32 [batch,tokens] coordinates, with checked range conversion at the caller rather than an unchecked Int64 narrowing cast"
            )));
        }
    }
    let query = query.expect("checked declared query shape");
    let key = key.expect("checked declared key shape");
    if query.shape[0] != key.shape[0] {
        return Err(invalid(format!(
            "query batch {:?} differs from key batch {:?}; use the same declared batch extent/symbol for actual position history",
            query.shape[0], key.shape[0]
        )));
    }
    Ok(())
}
pub(super) fn layout(op: &mut OpBuilder<'_>, input: PositionBiasInputs) -> Result<(Value, Value)> {
    let query = op.cast(&input.query_positions, DataType::Int64)?;
    let key = op.cast(&input.key_positions, DataType::Int64)?;
    let query = op.onnx("Unsqueeze", &[(&query).into(), Input::Ints(&[1, 3])], &[])?;
    let key = op.onnx("Unsqueeze", &[(&key).into(), Input::Ints(&[1, 2])], &[])?;
    Ok((query, key))
}
impl LinearDistanceBias {
    /// Slopes are explicit mathematical coefficients, not source bindings.
    /// Finite zero and signed slopes are valid; source sentinel policy is cold.
    pub fn new(slopes: Vec<f32>) -> Result<Self> {
        if slopes.is_empty()
            || slopes.len() > i64::MAX as usize
            || slopes.len().checked_mul(4).is_none()
        {
            return Err(invalid(format!(
                "head slope count {} must be positive and its Float32 vector shape/byte extent representable; correct the actual source head geometry",
                slopes.len()
            )));
        }
        if let Some((index, value)) = slopes.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(invalid(format!(
                "head slope {index} of {} is {value}; supply finite Float32 source-derived coefficients",
                slopes.len()
            )));
        }
        let heads = slopes.len();
        Ok(Self {
            slopes: TensorData::from_raw(
                DataType::Float32,
                vec![1, heads, 1, 1],
                slopes.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        })
    }
    fn forward_layout(&self, op: &mut OpBuilder<'_>, query: &Value, key: &Value) -> Result<Value> {
        let difference = op.sub(key, query)?;
        let distance = op.unary("Abs", &difference)?;
        let distance = op.cast(&distance, DataType::Float32)?;
        let negative = op.unary("Neg", &distance)?;
        op.onnx(
            "Mul",
            &[(&negative).into(), Input::Tensor(&self.slopes)],
            &[],
        )
    }
}
impl Module for LinearDistanceBias {
    type Inputs = PositionBiasInputs;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: PositionBiasInputs) -> Result<Value> {
        validate(op, &input)?;
        let (query, key) = layout(op, input)?;
        self.forward_layout(op, &query, &key)
    }
}
impl PositionCausalMask {
    pub fn new(slopes: Option<Vec<f32>>) -> Result<Self> {
        Ok(Self {
            bias: slopes.map(LinearDistanceBias::new).transpose()?,
        })
    }
}
impl Module for PositionCausalMask {
    type Inputs = PositionBiasInputs;
    type Outputs = PositionMaskValue;
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        input: PositionBiasInputs,
    ) -> Result<PositionMaskValue> {
        validate(op, &input)?;
        let (query, key) = layout(op, input)?;
        let valid = op.onnx("LessOrEqual", &[(&key).into(), (&query).into()], &[])?;
        match &self.bias {
            None => Ok(PositionMaskValue {
                kind: PositionMaskKind::Boolean(valid),
            }),
            Some(bias) => {
                let bias = bias.forward_layout(op, &query, &key)?;
                let value = op.onnx(
                    "Where",
                    &[
                        (&valid).into(),
                        (&bias).into(),
                        Input::F32(f32::NEG_INFINITY),
                    ],
                    &[],
                )?;
                Ok(PositionMaskValue {
                    kind: PositionMaskKind::Additive(value),
                })
            }
        }
    }
}
