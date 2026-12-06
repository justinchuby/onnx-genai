//! Stateful projected gated-delta mixer built from format-independent operators.
use super::{
    CausalDepthwiseConv, GatedDeltaConfig, GatedDeltaCore, GatedDeltaInputs, GroupedProjection,
    Linear, ShortConvActivation, ShortConvInputs, compute_dtype, invalid, read_parameter,
};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use onnx_runtime_ir::{Attribute, DataType};

/// Explicit output-gate semantics, independent of convolution activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatedDeltaOutputGate {
    Silu,
    Sigmoid,
}
/// Order of value heads in the actual stored projection channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueHeadLayout {
    Grouped,
    Tiled,
}
/// Real original matrices, either separate or concatenated by output rows.
/// Concatenated weights are read once and their ACTIVATIONS are sliced; packed
/// source bytes are never divided into invented named weight files.
pub enum ProjectionPairWeights {
    Separate {
        first: Parameter,
        second: Parameter,
    },
    Concatenated(Parameter),
    /// One original matrix interleaves all declared fields inside each group.
    /// First/second list the field widths contributing to each pair output,
    /// flattened group-major per field then concatenated, never source repack.
    GroupedFields {
        projection: Parameter,
        groups: usize,
        first: Vec<usize>,
        second: Vec<usize>,
    },
}
#[derive(Clone)]
enum ProjectionPair {
    Separate(Linear, Linear),
    Concatenated(Linear, usize, usize),
    GroupedFields(GroupedProjection, usize),
}
impl ProjectionPair {
    fn new(
        weights: ProjectionPairWeights,
        input: usize,
        first: usize,
        second: usize,
        dtype: DataType,
    ) -> Result<Self> {
        let width = first
            .checked_add(second)
            .ok_or_else(|| invalid("gated delta projection row count overflow"))?;
        let checked = |parameter: Parameter, rows| -> Result<Linear> {
            let linear = Linear::new(parameter, None, dtype)?;
            if linear.input_width() != input || linear.output_width() != rows {
                return Err(invalid(format!(
                    "gated delta projection requires actual [{rows},{input}] logical weight geometry"
                )));
            }
            Ok(linear)
        };
        Ok(match weights {
            ProjectionPairWeights::Separate {
                first: a,
                second: b,
            } => Self::Separate(checked(a, first)?, checked(b, second)?),
            ProjectionPairWeights::Concatenated(p) => {
                Self::Concatenated(checked(p, width)?, first, second)
            }
            ProjectionPairWeights::GroupedFields {
                projection,
                groups,
                first: a,
                second: b,
            } => {
                let sum =
                    |fields: &[usize]| fields.iter().try_fold(0usize, |s, &n| s.checked_add(n));
                if a.is_empty()
                    || b.is_empty()
                    || sum(&a).and_then(|n| n.checked_mul(groups)) != Some(first)
                    || sum(&b).and_then(|n| n.checked_mul(groups)) != Some(second)
                {
                    return Err(invalid(
                        "grouped projection fields must cover the exact first/second semantic affine extents; supply the original per-group layout",
                    ));
                }
                let first_fields = a.len();
                let mut fields = a;
                fields.extend(b);
                Self::GroupedFields(
                    GroupedProjection::new(checked(projection, width)?, groups, fields)?,
                    first_fields,
                )
            }
        })
    }
    fn forward(&self, op: &mut OpBuilder<'_>, input: &Value) -> Result<(Value, Value)> {
        match self {
            Self::Separate(a, b) => {
                Ok((a.forward(op, input.clone())?, b.forward(op, input.clone())?))
            }
            Self::Concatenated(linear, a, b) => {
                let value = linear.forward(op, input.clone())?;
                Ok((
                    slice_last(op, &value, 0, *a)?,
                    slice_last(op, &value, *a, *a + *b)?,
                ))
            }
            Self::GroupedFields(projection, first_count) => {
                let mut fields = projection.forward(op, input.clone())?;
                let second = fields.split_off(*first_count);
                let concat = |op: &mut OpBuilder<'_>, values: Vec<Value>| -> Result<Value> {
                    if values.len() == 1 {
                        return values
                            .into_iter()
                            .next()
                            .ok_or_else(|| invalid("validated grouped pair field missing"));
                    }
                    let inputs = values.iter().map(Input::Value).collect::<Vec<_>>();
                    op.onnx("Concat", &inputs, &[("axis", Attribute::Int(-1))])
                };
                Ok((concat(op, fields)?, concat(op, second)?))
            }
        }
    }
}
pub struct GatedDeltaMixerWeights {
    /// First = Q,K,V concatenation; second = output gate Z.
    pub qkv_gate: ProjectionPairWeights,
    /// First = beta preactivation B; second = step preactivation A.
    pub beta_alpha: ProjectionPairWeights,
    pub convolution: Parameter,
    /// Effective negative decay coefficient, already -exp(A_log) if converted.
    pub decay: Parameter,
    pub dt_bias: Parameter,
    /// Actual effective per-value-channel scale [Dv], not an offset parameter.
    pub norm: Parameter,
    pub output: Parameter,
}
#[derive(Clone, Copy, Debug)]
pub struct GatedDeltaMixerConfig {
    pub hidden: usize,
    pub core: GatedDeltaConfig,
    pub dtype: DataType,
    pub norm_epsilon: f32,
    pub output_gate: GatedDeltaOutputGate,
    pub stored_value_layout: ValueHeadLayout,
    /// Actual input column order of output weight; it may differ from the
    /// other projections (for example an explicitly transformed source).
    pub output_value_layout: ValueHeadLayout,
}
#[derive(Clone)]
pub struct GatedDeltaMixer {
    config: GatedDeltaMixerConfig,
    qkv_gate: ProjectionPair,
    beta_alpha: ProjectionPair,
    convolution: CausalDepthwiseConv,
    core: GatedDeltaCore,
    decay: Parameter,
    dt_bias: Parameter,
    norm: Parameter,
    output: Linear,
    key_width: usize,
    value_width: usize,
    conv_width: usize,
}
pub struct GatedDeltaMixerInputs {
    pub hidden: Value,
    /// Raw convolution inputs in declared stored channel order [B,C,K-1].
    pub convolution_history: Option<Value>,
    /// F32 canonical GROUPED [B,Hv,Dk,Dv], independent of stored weight order.
    pub recurrent_state: Option<Value>,
}
pub struct GatedDeltaMixerOutputs {
    pub output: Value,
    pub convolution_history: Value,
    pub recurrent_state: Value,
    pub trajectory: Option<Value>,
}
fn slice_last(op: &mut OpBuilder<'_>, value: &Value, start: usize, end: usize) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            value.into(),
            Input::Ints(&[start as i64]),
            Input::Ints(&[end as i64]),
            Input::Ints(&[-1]),
        ],
        &[],
    )
}
impl GatedDeltaMixer {
    pub fn new(config: GatedDeltaMixerConfig, weights: GatedDeltaMixerWeights) -> Result<Self> {
        compute_dtype(config.dtype)?;
        let core = GatedDeltaCore::new(config.core)?;
        let key_width = config
            .core
            .key_heads
            .checked_mul(config.core.key_width)
            .ok_or_else(|| invalid("gated delta key width overflow"))?;
        let value_width = config
            .core
            .value_heads
            .checked_mul(config.core.value_width)
            .ok_or_else(|| invalid("gated delta value width overflow"))?;
        let conv_width = key_width
            .checked_mul(2)
            .and_then(|n| n.checked_add(value_width))
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(|| invalid("gated delta convolution channels exceed INT64"))?;
        if config.hidden == 0
            || i64::try_from(config.hidden).is_err()
            || !config.norm_epsilon.is_finite()
            || config.norm_epsilon <= 0.
        {
            return Err(invalid(
                "gated delta mixer needs positive representable hidden width and finite positive RMS epsilon",
            ));
        }
        for (name, parameter, width) in [
            ("effective decay", &weights.decay, config.core.value_heads),
            ("dt bias", &weights.dt_bias, config.core.value_heads),
            ("norm scale", &weights.norm, config.core.value_width),
        ] {
            parameter.validate_geometry()?;
            if parameter.binding().logical_shape != [width] {
                return Err(invalid(format!(
                    "gated delta {name} requires actual [{width}] parameter geometry"
                )));
            }
        }
        if !matches!(weights.convolution.binding().logical_shape.as_slice(),[c,_]|[c,1,_] if *c==conv_width)
        {
            return Err(invalid(
                "gated delta convolution must have actual [2*Hk*Dk+Hv*Dv,K] depthwise geometry",
            ));
        }
        let qkv_gate = ProjectionPair::new(
            weights.qkv_gate,
            config.hidden,
            conv_width,
            value_width,
            config.dtype,
        )?;
        let beta_alpha = ProjectionPair::new(
            weights.beta_alpha,
            config.hidden,
            config.core.value_heads,
            config.core.value_heads,
            config.dtype,
        )?;
        let convolution = CausalDepthwiseConv::new(
            weights.convolution,
            None,
            config.dtype,
            ShortConvActivation::Silu,
            1,
        )?;
        let output = Linear::new(weights.output, None, config.dtype)?;
        if output.input_width() != value_width || output.output_width() != config.hidden {
            return Err(invalid(
                "gated delta output weight must map actual value width to hidden width",
            ));
        }
        Ok(Self {
            config,
            qkv_gate,
            beta_alpha,
            convolution,
            core,
            decay: weights.decay,
            dt_bias: weights.dt_bias,
            norm: weights.norm,
            output,
            key_width,
            value_width,
            conv_width,
        })
    }
    pub fn convolution_history_width(&self) -> usize {
        self.convolution.history_width()
    }
    /// Swap ONLY activation head axes. Original parameter backing stays intact.
    fn order(
        &self,
        op: &mut OpBuilder<'_>,
        value: &Value,
        width: usize,
        from: ValueHeadLayout,
        to: ValueHeadLayout,
    ) -> Result<Value> {
        if from == to || self.config.core.value_heads == self.config.core.key_heads {
            return Ok(value.clone());
        }
        let k = self.config.core.key_heads as i64;
        let repeat = (self.config.core.value_heads / self.config.core.key_heads) as i64;
        let axes = match from {
            ValueHeadLayout::Grouped => [k, repeat],
            ValueHeadLayout::Tiled => [repeat, k],
        };
        let x = op.reshape_to(value, &[0, 0, axes[0], axes[1], width as i64])?;
        let x = op.transpose(&x, &[0, 1, 3, 2, 4])?;
        op.reshape_to(&x, &[0, 0, (self.config.core.value_heads * width) as i64])
    }
}
impl Module for GatedDeltaMixer {
    type Inputs = GatedDeltaMixerInputs;
    type Outputs = GatedDeltaMixerOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Self::Outputs> {
        // Validate all actual Value origins, state precision and geometry before
        // parameter registration/projection. No mutation on foreign input.
        let hidden = op.type_info(&input.hidden)?.ok_or_else(|| {
            invalid("gated delta mixer requires actual hidden rank/type contract")
        })?;
        if hidden.dtype != self.config.dtype
            || hidden.rank() != 3
            || hidden.shape[2].as_const() != Some(self.config.hidden as i64)
        {
            return Err(invalid(
                "gated delta mixer needs explicit configured dtype hidden[B,T,hidden]",
            ));
        }
        let batch = hidden.shape[0].clone();
        if let Some(history) = &input.convolution_history {
            let ty = op.type_info(history)?.ok_or_else(|| {
                invalid("gated delta convolution history requires actual type contract")
            })?;
            if ty.dtype != self.config.dtype
                || ty.rank() != 3
                || ty.shape[0] != batch
                || ty.shape[1].as_const() != Some(self.conv_width as i64)
                || ty.shape[2].as_const() != Some(self.convolution_history_width() as i64)
            {
                return Err(invalid(
                    "gated delta convolution history must be raw stored-order [B,conv_channels,K-1] in configured compute dtype",
                ));
            }
        }
        if let Some(state) = &input.recurrent_state {
            let ty = op.type_info(state)?.ok_or_else(|| {
                invalid("gated delta recurrent state requires actual type contract")
            })?;
            let c = self.config.core;
            if ty.dtype != DataType::Float32
                || ty.rank() != 4
                || ty.shape[0] != batch
                || ty.shape[1].as_const() != Some(c.value_heads as i64)
                || ty.shape[2].as_const() != Some(c.key_width as i64)
                || ty.shape[3].as_const() != Some(c.value_width as i64)
            {
                return Err(invalid(
                    "gated delta recurrent state must be F32 grouped [B,Hv,Dk,Dv]",
                ));
            }
        }
        let (qkv, z) = self.qkv_gate.forward(op, &input.hidden)?;
        let (b, a) = self.beta_alpha.forward(op, &input.hidden)?;
        let qkv = op.transpose(&qkv, &[0, 2, 1])?;
        let conv = self.convolution.forward(
            op,
            ShortConvInputs {
                input: qkv,
                past: input.convolution_history,
            },
        )?;
        let qkv = op.transpose(&conv.output, &[0, 2, 1])?;
        let q = slice_last(op, &qkv, 0, self.key_width)?;
        let k = slice_last(op, &qkv, self.key_width, self.key_width * 2)?;
        let v = slice_last(op, &qkv, self.key_width * 2, self.conv_width)?;
        let stored = self.config.stored_value_layout;
        let grouped = ValueHeadLayout::Grouped;
        let v = self.order(op, &v, self.config.core.value_width, stored, grouped)?;
        let z = self.order(op, &z, self.config.core.value_width, stored, grouped)?;
        // Beta sigmoid rounds in projection dtype BEFORE recurrence F32 cast.
        let beta = op.unary("Sigmoid", &b)?;
        let beta = op.cast(&beta, DataType::Float32)?;
        let beta = self.order(op, &beta, 1, stored, grouped)?;
        let a = op.cast(&a, DataType::Float32)?;
        let dt = read_parameter(op, &self.dt_bias, DataType::Float32)?;
        let a = op.add(&a, &dt)?;
        let step = op.unary("Softplus", &a)?;
        let effective_decay = read_parameter(op, &self.decay, DataType::Float32)?;
        let decay = op.mul(&step, &effective_decay)?;
        let decay = self.order(op, &decay, 1, stored, grouped)?;
        let query = op.cast(&q, DataType::Float32)?;
        let key = op.cast(&k, DataType::Float32)?;
        let value = op.cast(&v, DataType::Float32)?;
        let core = self.core.forward(
            op,
            GatedDeltaInputs {
                query,
                key,
                value,
                log_decay: decay,
                beta,
                past: input.recurrent_state,
            },
        )?;
        let x = op.cast(&core.output, self.config.dtype)?;
        let x = op.reshape_to(
            &x,
            &[
                0,
                0,
                self.config.core.value_heads as i64,
                self.config.core.value_width as i64,
            ],
        )?;
        let z = op.reshape_to(
            &z,
            &[
                0,
                0,
                self.config.core.value_heads as i64,
                self.config.core.value_width as i64,
            ],
        )?;
        let gated = RmsNormGated::new(
            self.norm.clone(),
            self.config.norm_epsilon,
            self.config.dtype,
            self.config.output_gate,
        )?
        .forward(op, RmsNormGatedInputs { hidden: x, gate: z })?
        .output;
        let gated = op.reshape_to(&gated, &[0, 0, self.value_width as i64])?;
        let gated = self.order(
            op,
            &gated,
            self.config.core.value_width,
            grouped,
            self.config.output_value_layout,
        )?;
        let output = self.output.forward(op, gated)?;
        Ok(GatedDeltaMixerOutputs {
            output,
            convolution_history: conv.present,
            recurrent_state: core.present,
            trajectory: core.trajectory,
        })
    }
}

/// RMS-then-gate with explicit compute-stage rounding. This differs from
/// full-F32 scale-before-cast RMS and is useful independently of any mixer.
#[derive(Clone)]
pub struct RmsNormGated {
    scale: Parameter,
    epsilon: f32,
    dtype: DataType,
    width: usize,
    gate: GatedDeltaOutputGate,
}
pub struct RmsNormGatedInputs {
    pub hidden: Value,
    pub gate: Value,
}
pub struct RmsNormGatedOutputs {
    pub output: Value,
    /// Effective-scale result in compute dtype before promotion/gating.
    /// Useful for composition/diagnostics without recomputing normalization.
    pub weighted: Value,
}
impl RmsNormGated {
    pub fn new(
        scale: Parameter,
        epsilon: f32,
        dtype: DataType,
        gate: GatedDeltaOutputGate,
    ) -> Result<Self> {
        compute_dtype(dtype)?;
        scale.validate_geometry()?;
        let width = match scale.binding().logical_shape.as_slice() {
            [width] if *width > 0 && i64::try_from(*width).is_ok() => *width,
            _ => {
                return Err(invalid(
                    "gated RMS needs actual positive one-dimensional effective scale",
                ));
            }
        };
        if !epsilon.is_finite() || epsilon <= 0. {
            return Err(invalid("gated RMS epsilon must be finite and positive"));
        }
        Ok(Self {
            scale,
            epsilon,
            dtype,
            width,
            gate,
        })
    }
}
impl Module for RmsNormGated {
    type Inputs = RmsNormGatedInputs;
    type Outputs = RmsNormGatedOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Self::Outputs> {
        let hidden = op.type_info(&input.hidden)?.cloned();
        let gate = op.type_info(&input.gate)?.cloned();
        let (Some(hidden), Some(gate)) = (hidden, gate) else {
            return Err(invalid(
                "gated RMS requires actual hidden/gate rank and dtype contracts",
            ));
        };
        if hidden.dtype != self.dtype
            || gate.dtype != self.dtype
            || hidden.shape.is_empty()
            || hidden.shape != gate.shape
            || hidden.shape.last().and_then(|d| d.as_const()) != Some(self.width as i64)
        {
            return Err(invalid(
                "gated RMS needs same-shape configured dtype hidden/gate tensors with final axis matching effective scale",
            ));
        }
        let x32 = op.cast(&input.hidden, DataType::Float32)?;
        let square = op.mul(&x32, &x32)?;
        let mean = op.onnx(
            "ReduceMean",
            &[(&square).into(), Input::Ints(&[-1])],
            &[("keepdims", Attribute::Int(1))],
        )?;
        let variance = op.onnx("Add", &[(&mean).into(), Input::F32(self.epsilon)], &[])?;
        let rms = op.unary("Sqrt", &variance)?;
        let normalized = op.div(&x32, &rms)?;
        let normalized = op.cast(&normalized, self.dtype)?;
        let scale = read_parameter(op, &self.scale, self.dtype)?;
        let weighted = op.mul(&normalized, &scale)?;
        let weighted32 = op.cast(&weighted, DataType::Float32)?;
        let gate = op.cast(&input.gate, DataType::Float32)?;
        let gate = op.unary(
            match self.gate {
                GatedDeltaOutputGate::Silu => "Swish",
                GatedDeltaOutputGate::Sigmoid => "Sigmoid",
            },
            &gate,
        )?;
        let output = op.mul(&weighted32, &gate)?;
        let output = op.cast(&output, self.dtype)?;
        Ok(RmsNormGatedOutputs { output, weighted })
    }
}
