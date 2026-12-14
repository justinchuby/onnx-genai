//! Projected grouped-head gated-delta recurrence. Format-specific head order,
//! projection/conv/gate rounding and effective parameter transforms are external.
use super::invalid;
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
};
use onnx_runtime_ir::{Attribute, DataType};
#[derive(Clone, Copy, Debug)]
pub struct GatedDeltaConfig {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_width: usize,
    pub value_width: usize,
    pub l2_epsilon: f32,
    /// Applied once by LinearAttention readout, never by normalization as well.
    pub query_scale: f32,
    pub trajectory: bool,
}
#[derive(Clone)]
pub struct GatedDeltaCore {
    config: GatedDeltaConfig,
    key_hidden: i64,
}
pub struct GatedDeltaInputs {
    /// [B,T,Hk*Dk], grouped key-head order, explicitly F32.
    pub query: Value,
    pub key: Value,
    /// [B,T,Hv*Dv]; each key head serves Hv/Hk consecutive value heads.
    pub value: Value,
    /// F32 log decay g, not exp(g): [B,T,Hv].
    pub log_decay: Value,
    /// Already discretized beta: [B,T,Hv], no implicit sigmoid/cast.
    pub beta: Value,
    /// Optional F32 [B,Hv,Dk,Dv]. No hidden runtime cache.
    pub past: Option<Value>,
}
pub struct GatedDeltaOutputs {
    pub output: Value,
    pub present: Value,
    pub trajectory: Option<Value>,
}
impl GatedDeltaCore {
    pub fn new(config: GatedDeltaConfig) -> Result<Self> {
        if config.key_heads == 0
            || config.value_heads == 0
            || config.key_width == 0
            || config.value_width == 0
            || !config.value_heads.is_multiple_of(config.key_heads)
        {
            return Err(invalid(
                "gated delta needs positive key/value head geometry with value heads a multiple of key heads",
            ));
        }
        for extent in [
            config.key_heads,
            config.value_heads,
            config.key_width,
            config.value_width,
        ] {
            if i64::try_from(extent).is_err() {
                return Err(invalid("gated delta head dimensions must fit INT64"));
            }
        }
        let key_hidden = config
            .key_heads
            .checked_mul(config.key_width)
            .and_then(|n| i64::try_from(n).ok())
            .ok_or_else(|| invalid("gated delta key projection width exceeds INT64"))?;
        if config
            .value_heads
            .checked_mul(config.value_width)
            .and_then(|n| i64::try_from(n).ok())
            .is_none()
            || !config.l2_epsilon.is_finite()
            || config.l2_epsilon <= 0.
            || !config.query_scale.is_finite()
            || config.query_scale <= 0.
        {
            return Err(invalid(
                "gated delta requires representable value projection width and finite positive L2 epsilon/query scale",
            ));
        }
        Ok(Self { config, key_hidden })
    }
    fn normalized(&self, op: &mut OpBuilder<'_>, input: &Value) -> Result<Value> {
        let heads = op.reshape_to(
            input,
            &[
                0,
                0,
                self.config.key_heads as i64,
                self.config.key_width as i64,
            ],
        )?;
        let squares = op.mul(&heads, &heads)?;
        let sum = op.onnx(
            "ReduceSum",
            &[(&squares).into(), Input::Ints(&[-1])],
            &[("keepdims", Attribute::Int(1))],
        )?;
        let sum = op.onnx(
            "Add",
            &[(&sum).into(), Input::F32(self.config.l2_epsilon)],
            &[],
        )?;
        let norm = op.unary("Sqrt", &sum)?;
        let normalized = op.div(&heads, &norm)?;
        op.reshape_to(&normalized, &[0, 0, self.key_hidden])
    }
}
impl Module for GatedDeltaCore {
    type Inputs = GatedDeltaInputs;
    type Outputs = GatedDeltaOutputs;
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        input: GatedDeltaInputs,
    ) -> Result<GatedDeltaOutputs> {
        self.forward_with_trajectory(op, input, self.config.trajectory)
    }
}
impl GatedDeltaCore {
    pub(crate) fn forward_with_trajectory(
        &self,
        op: &mut OpBuilder<'_>,
        input: GatedDeltaInputs,
        trajectory: bool,
    ) -> Result<GatedDeltaOutputs> {
        let value_hidden = (self.config.value_heads * self.config.value_width) as i64;
        for (name, value, width) in [
            ("query", &input.query, self.key_hidden),
            ("key", &input.key, self.key_hidden),
            ("value", &input.value, value_hidden),
            (
                "log_decay",
                &input.log_decay,
                self.config.value_heads as i64,
            ),
            ("beta", &input.beta, self.config.value_heads as i64),
        ] {
            if let Some(ty) = op.type_info(value)?
                && (ty.dtype != DataType::Float32
                    || ty.shape.len() != 3
                    || ty.shape[2].as_const().is_some_and(|actual| actual != width))
            {
                return Err(invalid(format!(
                    "gated delta {name} requires explicit F32 [batch,time,{width}]; preserve projection/gate rounding then cast deliberately before this core"
                )));
            }
        }
        if let Some(past) = &input.past
            && let Some(ty) = op.type_info(past)?
            && (ty.dtype != DataType::Float32
                || ty.shape.len() != 4
                || ty
                    .shape
                    .iter()
                    .skip(1)
                    .zip([
                        self.config.value_heads,
                        self.config.key_width,
                        self.config.value_width,
                    ])
                    .any(|(actual, expected)| {
                        actual
                            .as_const()
                            .is_some_and(|actual| actual != expected as i64)
                    }))
        {
            return Err(invalid(
                "gated delta past requires explicit F32 [batch,value_heads,key_width,value_width] state",
            ));
        }
        let query = self.normalized(op, &input.query)?;
        let key = self.normalized(op, &input.key)?;
        let result = op.onnx_multi(
            "LinearAttention",
            if trajectory { 3 } else { 2 },
            &[
                (&query).into(),
                (&key).into(),
                (&input.value).into(),
                input.past.as_ref().map_or(Input::Missing, Input::Value),
                (&input.log_decay).into(),
                (&input.beta).into(),
            ],
            &[
                ("q_num_heads", Attribute::Int(self.config.key_heads as i64)),
                ("kv_num_heads", Attribute::Int(self.config.key_heads as i64)),
                (
                    "v_num_heads",
                    Attribute::Int(self.config.value_heads as i64),
                ),
                ("scale", Attribute::Float(self.config.query_scale)),
                ("update_rule", Attribute::String(b"gated_delta".to_vec())),
            ],
        )?;
        let mut values = result.into_iter();
        let output = values
            .next()
            .ok_or_else(|| invalid("canonical LinearAttention omitted output"))?;
        let present = values
            .next()
            .ok_or_else(|| invalid("canonical LinearAttention omitted present state"))?;
        Ok(GatedDeltaOutputs {
            output,
            present,
            trajectory: values.next(),
        })
    }
}
