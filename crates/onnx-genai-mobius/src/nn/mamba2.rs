//! Selective SSM2 (Mamba-2 / SSD) recurrent mixer built strictly from
//! standard ONNX ops (`CausalDepthwiseConv` + opset-29 `LinearAttention`
//! with `update_rule="gated"` and inverse GQA).
use super::{
    CausalDepthwiseConv, Linear, ShortConvActivation, ShortConvInputs, compute_dtype, invalid,
    read_parameter, split_last,
};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use onnx_runtime_ir::{Attribute, DataType};

#[derive(Clone, Copy, Debug)]
pub struct Mamba2MixerConfig {
    pub hidden: usize,
    pub d_inner: usize,
    pub d_state: usize,
    pub n_groups: usize,
    pub n_heads: usize,
    pub d_head: usize,
    pub epsilon: f32,
    pub norm_before_gate: bool,
    pub dtype: DataType,
}

#[derive(Clone)]
pub struct Mamba2MixerWeights {
    pub in_proj: Linear,
    pub conv_weight: Parameter,
    pub conv_bias: Option<Parameter>,
    pub dt_bias: Parameter,
    /// Negative decay factor `A` stored directly in GGUF (`ssm_a`, shape `[n_heads]`).
    pub a_neg: Parameter,
    /// Optional skip-connection vector `D` (`ssm_d`, shape `[n_heads]` or `[d_inner]`).
    pub d_skip: Option<Parameter>,
    pub norm: Option<Parameter>,
    pub out_proj: Linear,
}

pub struct Mamba2MixerInputs {
    pub hidden: Value,
    pub convolution_history: Option<Value>,
    pub recurrent_state: Option<Value>,
}

pub struct Mamba2MixerOutputs {
    pub output: Value,
    pub convolution_history: Value,
    pub recurrent_state: Value,
}

#[derive(Clone)]
pub struct Mamba2Mixer {
    config: Mamba2MixerConfig,
    in_proj: Linear,
    conv: CausalDepthwiseConv,
    dt_bias: Parameter,
    a_neg: Parameter,
    d_skip: Option<Parameter>,
    d_skip_per_head: bool,
    norm: Option<Parameter>,
    out_proj: Linear,
}

impl Mamba2Mixer {
    pub fn new(config: Mamba2MixerConfig, weights: Mamba2MixerWeights) -> Result<Self> {
        compute_dtype(config.dtype)?;
        if config.hidden == 0
            || config.d_inner == 0
            || config.d_state == 0
            || config.n_groups == 0
            || config.n_heads == 0
            || config.d_head == 0
            || config.n_heads.checked_mul(config.d_head) != Some(config.d_inner)
            || !config.n_heads.is_multiple_of(config.n_groups)
            || !config.d_inner.is_multiple_of(config.n_groups)
            || !config.epsilon.is_finite()
            || config.epsilon <= 0.
        {
            return Err(invalid(format!(
                "Mamba-2 mixer requires positive geometry with n_heads*d_head == d_inner and n_heads % n_groups == 0; got {config:?}"
            )));
        }
        let bc_width = config
            .n_groups
            .checked_mul(config.d_state)
            .ok_or_else(|| invalid("Mamba-2 n_groups*d_state overflow"))?;
        let conv_channels = config
            .d_inner
            .checked_add(
                bc_width
                    .checked_mul(2)
                    .ok_or_else(|| invalid("Mamba-2 2*n_groups*d_state overflow"))?,
            )
            .ok_or_else(|| invalid("Mamba-2 conv channel count overflow"))?;
        let expected_in_out = config
            .d_inner
            .checked_add(conv_channels)
            .and_then(|v| v.checked_add(config.n_heads))
            .ok_or_else(|| invalid("Mamba-2 in_proj output width overflow"))?;
        if weights.in_proj.input_width() != config.hidden
            || weights.in_proj.output_width() != expected_in_out
        {
            return Err(invalid(format!(
                "Mamba-2 in_proj has shape [{}, {}], expected [{expected_in_out}, {}]",
                weights.in_proj.output_width(),
                weights.in_proj.input_width(),
                config.hidden
            )));
        }
        if weights.out_proj.input_width() != config.d_inner
            || weights.out_proj.output_width() != config.hidden
        {
            return Err(invalid(format!(
                "Mamba-2 out_proj has shape [{}, {}], expected [{}, {}]",
                weights.out_proj.output_width(),
                weights.out_proj.input_width(),
                config.hidden,
                config.d_inner
            )));
        }
        let conv = CausalDepthwiseConv::new(
            weights.conv_weight,
            weights.conv_bias,
            config.dtype,
            ShortConvActivation::Silu,
            1,
        )?;
        weights.dt_bias.validate_geometry()?;
        weights.a_neg.validate_geometry()?;
        let is_vec_of = |shape: &[usize], n: usize| shape == [n] || shape == [n, 1];
        if !is_vec_of(&weights.dt_bias.binding().logical_shape, config.n_heads) {
            return Err(invalid(format!(
                "Mamba-2 dt_bias shape {:?} must be [{}] or [{}, 1]",
                weights.dt_bias.binding().logical_shape,
                config.n_heads,
                config.n_heads
            )));
        }
        if !is_vec_of(&weights.a_neg.binding().logical_shape, config.n_heads) {
            return Err(invalid(format!(
                "Mamba-2 ssm_a shape {:?} must be [{}] or [{}, 1]",
                weights.a_neg.binding().logical_shape,
                config.n_heads,
                config.n_heads
            )));
        }
        let d_skip_per_head = if let Some(d_skip) = &weights.d_skip {
            d_skip.validate_geometry()?;
            let d_shape = d_skip.binding().logical_shape.as_slice();
            if is_vec_of(d_shape, config.n_heads) {
                true
            } else if is_vec_of(d_shape, config.d_inner) {
                false
            } else {
                return Err(invalid(format!(
                    "Mamba-2 ssm_d shape {d_shape:?} must be [{}], [{}, 1], [{}], or [{}, 1]",
                    config.n_heads, config.n_heads, config.d_inner, config.d_inner
                )));
            }
        } else {
            false
        };
        if let Some(norm) = &weights.norm {
            norm.validate_geometry()?;
            let group_size = config.d_inner / config.n_groups;
            let norm_shape = norm.binding().logical_shape.as_slice();
            if norm_shape != [config.d_inner] && norm_shape != [config.n_groups, group_size] {
                return Err(invalid(format!(
                    "Mamba-2 ssm_norm shape {norm_shape:?} must be [{}] or [{}, {}]",
                    config.d_inner, config.n_groups, group_size
                )));
            }
        }
        Ok(Self {
            config,
            in_proj: weights.in_proj,
            conv,
            dt_bias: weights.dt_bias,
            a_neg: weights.a_neg,
            d_skip: weights.d_skip,
            d_skip_per_head,
            norm: weights.norm,
            out_proj: weights.out_proj,
        })
    }

    fn apply_group_rms_norm(
        &self,
        op: &mut OpBuilder<'_>,
        input: Value,
        norm: &Parameter,
    ) -> Result<Value> {
        let mut scale = read_parameter(op, norm, self.config.dtype)?;
        if norm.binding().logical_shape.len() != 1 {
            scale = op.reshape_to(&scale, &[self.config.d_inner as i64])?;
        }
        if self.config.n_groups == 1 {
            return op.onnx(
                "RMSNormalization",
                &[Input::Value(&input), Input::Value(&scale)],
                &[
                    ("axis", Attribute::Int(-1)),
                    ("epsilon", Attribute::Float(self.config.epsilon)),
                ],
            );
        }
        let group_size = (self.config.d_inner / self.config.n_groups) as i64;
        let grouped = op.reshape_to(&input, &[0, 0, self.config.n_groups as i64, group_size])?;
        let sq = op.mul(&grouped, &grouped)?;
        let mean = op.onnx(
            "ReduceMean",
            &[Input::Value(&sq), Input::Ints(&[-1])],
            &[("keepdims", Attribute::Int(1))],
        )?;
        let var_eps = op.onnx(
            "Add",
            &[Input::Value(&mean), Input::F32(self.config.epsilon)],
            &[],
        )?;
        let denom = op.unary("Sqrt", &var_eps)?;
        let inv = op.unary("Reciprocal", &denom)?;
        let normed = op.mul(&grouped, &inv)?;
        let flat = op.reshape_to(&normed, &[0, 0, self.config.d_inner as i64])?;
        op.mul(&flat, &scale)
    }
}

impl Module for Mamba2Mixer {
    type Inputs = Mamba2MixerInputs;
    type Outputs = Mamba2MixerOutputs;

    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Self::Outputs> {
        op.type_info(&input.hidden)?;
        let cfg = self.config;
        let bc_width = cfg.n_groups * cfg.d_state;
        let conv_channels = cfg.d_inner + 2 * bc_width;

        let projected = self.in_proj.forward(op, input.hidden)?;
        let mut parts =
            split_last(op, &projected, &[cfg.d_inner, conv_channels, cfg.n_heads])?.into_iter();
        let z = parts
            .next()
            .ok_or_else(|| invalid("Mamba-2 split missing z branch"))?;
        let xbc = parts
            .next()
            .ok_or_else(|| invalid("Mamba-2 split missing xBC branch"))?;
        let dt_raw = parts
            .next()
            .ok_or_else(|| invalid("Mamba-2 split missing dt branch"))?;

        let xbc_t = op.transpose(&xbc, &[0, 2, 1])?;
        let conv_out = self.conv.forward(
            op,
            ShortConvInputs {
                input: xbc_t,
                past: input.convolution_history,
            },
        )?;
        let xbc_conv = op.transpose(&conv_out.output, &[0, 2, 1])?;
        let mut xbc_parts =
            split_last(op, &xbc_conv, &[cfg.d_inner, bc_width, bc_width])?.into_iter();
        let x = xbc_parts
            .next()
            .ok_or_else(|| invalid("Mamba-2 conv split missing x"))?;
        let b_proj = xbc_parts
            .next()
            .ok_or_else(|| invalid("Mamba-2 conv split missing B"))?;
        let c_proj = xbc_parts
            .next()
            .ok_or_else(|| invalid("Mamba-2 conv split missing C"))?;

        let mut dt_bias = read_parameter(op, &self.dt_bias, cfg.dtype)?;
        if self.dt_bias.binding().logical_shape.len() != 1 {
            dt_bias = op.reshape_to(&dt_bias, &[cfg.n_heads as i64])?;
        }
        let dt_pre = op.add(&dt_raw, &dt_bias)?;
        let dt = op.unary("Softplus", &dt_pre)?;

        let mut a_neg = read_parameter(op, &self.a_neg, cfg.dtype)?;
        if self.a_neg.binding().logical_shape.len() != 1 {
            a_neg = op.reshape_to(&a_neg, &[cfg.n_heads as i64])?;
        }
        let decay = op.mul(&dt, &a_neg)?;

        let x_4d = op.reshape_to(&x, &[0, 0, cfg.n_heads as i64, cfg.d_head as i64])?;
        let dt_4d = op.onnx("Unsqueeze", &[Input::Value(&dt), Input::Ints(&[-1])], &[])?;
        let x_dt_4d = op.mul(&x_4d, &dt_4d)?;
        let x_dt = op.reshape_to(&x_dt_4d, &[0, 0, cfg.d_inner as i64])?;

        let mut la_outputs = op
            .onnx_multi(
                "LinearAttention",
                2,
                &[
                    Input::Value(&c_proj),
                    Input::Value(&b_proj),
                    Input::Value(&x_dt),
                    input
                        .recurrent_state
                        .as_ref()
                        .map_or(Input::Missing, Input::Value),
                    Input::Value(&decay),
                ],
                &[
                    ("q_num_heads", Attribute::Int(cfg.n_groups as i64)),
                    ("kv_num_heads", Attribute::Int(cfg.n_groups as i64)),
                    ("v_num_heads", Attribute::Int(cfg.n_heads as i64)),
                    ("scale", Attribute::Float(1.0)),
                    ("update_rule", Attribute::String(b"gated".to_vec())),
                ],
            )?
            .into_iter();
        let y_ssm = la_outputs
            .next()
            .ok_or_else(|| invalid("Mamba-2 LinearAttention missing output"))?;
        let present_state = la_outputs
            .next()
            .ok_or_else(|| invalid("Mamba-2 LinearAttention missing present_state"))?;

        let mut y = if let Some(d_param) = &self.d_skip {
            let mut d_skip = read_parameter(op, d_param, cfg.dtype)?;
            let skip = if self.d_skip_per_head {
                let d_4d = op.reshape_to(&d_skip, &[1, 1, cfg.n_heads as i64, 1])?;
                let skip_4d = op.mul(&x_4d, &d_4d)?;
                op.reshape_to(&skip_4d, &[0, 0, cfg.d_inner as i64])?
            } else {
                if d_param.binding().logical_shape.len() != 1 {
                    d_skip = op.reshape_to(&d_skip, &[cfg.d_inner as i64])?;
                }
                op.mul(&x, &d_skip)?
            };
            op.add(&y_ssm, &skip)?
        } else {
            y_ssm
        };

        let z_act = op.unary("Swish", &z)?;
        if cfg.norm_before_gate {
            if let Some(norm) = &self.norm {
                y = self.apply_group_rms_norm(op, y, norm)?;
            }
            y = op.mul(&y, &z_act)?;
        } else {
            y = op.mul(&y, &z_act)?;
            if let Some(norm) = &self.norm {
                y = self.apply_group_rms_norm(op, y, norm)?;
            }
        }

        let output = self.out_proj.forward(op, y)?;
        Ok(Mamba2MixerOutputs {
            output,
            convolution_history: conv_out.present,
            recurrent_state: present_state,
        })
    }
}
