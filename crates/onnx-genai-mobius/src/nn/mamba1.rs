// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! Selective SSM1 (Mamba-1 / Falcon-Mamba / Jamba) recurrent mixer built strictly
//! from standard ONNX ops (`CausalDepthwiseConv` + opset-29 `LinearAttention`
//! with `update_rule="gated"`, per-key-dim decay `[B, T, d_inner * d_state]`,
//! and inverse GQA `q_num_heads=1, kv_num_heads=d_inner`).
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
pub struct Mamba1MixerConfig {
    pub hidden: usize,
    pub d_inner: usize,
    pub d_state: usize,
    pub dt_rank: usize,
    pub epsilon: f32,
    /// Apply RMSNorm to `(dt_raw, B, C)` even when no learnable norm weights are
    /// present (Falcon-Mamba: `ssm.dt_b_c_rms = true`).
    pub dt_b_c_rms: bool,
    pub dtype: DataType,
}

#[derive(Clone)]
pub struct Mamba1MixerWeights {
    pub in_proj: Linear,
    pub conv_weight: Parameter,
    pub conv_bias: Option<Parameter>,
    pub x_proj: Linear,
    pub dt_norm: Option<Parameter>,
    pub b_norm: Option<Parameter>,
    pub c_norm: Option<Parameter>,
    pub dt_proj: Linear,
    /// Negative state-transition matrix `A` stored in GGUF (`ssm_a`, logical shape `[d_inner, d_state]`).
    pub a_neg: Parameter,
    /// Skip-connection vector `D` (`ssm_d`, logical shape `[d_inner]` or `[d_inner, 1]`).
    pub d_skip: Parameter,
    pub out_proj: Linear,
}

pub struct Mamba1MixerInputs {
    pub hidden: Value,
    pub convolution_history: Option<Value>,
    pub recurrent_state: Option<Value>,
}

pub struct Mamba1MixerOutputs {
    pub output: Value,
    pub convolution_history: Value,
    pub recurrent_state: Value,
}

#[derive(Clone)]
pub struct Mamba1Mixer {
    config: Mamba1MixerConfig,
    in_proj: Linear,
    conv: CausalDepthwiseConv,
    x_proj: Linear,
    dt_norm: Option<Parameter>,
    b_norm: Option<Parameter>,
    c_norm: Option<Parameter>,
    dt_proj: Linear,
    a_neg: Parameter,
    d_skip: Parameter,
    out_proj: Linear,
}

impl Mamba1Mixer {
    pub fn new(config: Mamba1MixerConfig, weights: Mamba1MixerWeights) -> Result<Self> {
        compute_dtype(config.dtype)?;
        if config.hidden == 0
            || config.d_inner == 0
            || config.d_state == 0
            || config.dt_rank == 0
            || !config.epsilon.is_finite()
            || config.epsilon <= 0.
        {
            return Err(invalid(format!(
                "Mamba-1 mixer requires positive geometry and finite positive epsilon; got {config:?}"
            )));
        }
        let expected_in_out = config
            .d_inner
            .checked_mul(2)
            .ok_or_else(|| invalid("Mamba-1 2*d_inner overflow"))?;
        if weights.in_proj.input_width() != config.hidden
            || weights.in_proj.output_width() != expected_in_out
        {
            return Err(invalid(format!(
                "Mamba-1 in_proj has shape [{}, {}], expected [{expected_in_out}, {}]",
                weights.in_proj.output_width(),
                weights.in_proj.input_width(),
                config.hidden
            )));
        }
        let expected_x_out = config
            .dt_rank
            .checked_add(
                config
                    .d_state
                    .checked_mul(2)
                    .ok_or_else(|| invalid("Mamba-1 2*d_state overflow"))?,
            )
            .ok_or_else(|| invalid("Mamba-1 dt_rank+2*d_state overflow"))?;
        if weights.x_proj.input_width() != config.d_inner
            || weights.x_proj.output_width() != expected_x_out
        {
            return Err(invalid(format!(
                "Mamba-1 ssm_x has shape [{}, {}], expected [{expected_x_out}, {}]",
                weights.x_proj.output_width(),
                weights.x_proj.input_width(),
                config.d_inner
            )));
        }
        if weights.dt_proj.input_width() != config.dt_rank
            || weights.dt_proj.output_width() != config.d_inner
        {
            return Err(invalid(format!(
                "Mamba-1 ssm_dt has shape [{}, {}], expected [{}, {}]",
                weights.dt_proj.output_width(),
                weights.dt_proj.input_width(),
                config.d_inner,
                config.dt_rank
            )));
        }
        if weights.out_proj.input_width() != config.d_inner
            || weights.out_proj.output_width() != config.hidden
        {
            return Err(invalid(format!(
                "Mamba-1 ssm_out has shape [{}, {}], expected [{}, {}]",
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
        weights.a_neg.validate_geometry()?;
        if weights.a_neg.binding().logical_shape != [config.d_inner, config.d_state] {
            return Err(invalid(format!(
                "Mamba-1 ssm_a shape {:?} must be [{}, {}]",
                weights.a_neg.binding().logical_shape,
                config.d_inner,
                config.d_state
            )));
        }
        weights.d_skip.validate_geometry()?;
        let d_shape = weights.d_skip.binding().logical_shape.as_slice();
        if d_shape != [config.d_inner] && d_shape != [config.d_inner, 1] {
            return Err(invalid(format!(
                "Mamba-1 ssm_d shape {d_shape:?} must be [{}] or [{}, 1]",
                config.d_inner, config.d_inner
            )));
        }
        for (label, opt_norm, width) in [
            ("ssm_dt_norm", &weights.dt_norm, config.dt_rank),
            ("ssm_b_norm", &weights.b_norm, config.d_state),
            ("ssm_c_norm", &weights.c_norm, config.d_state),
        ] {
            if let Some(norm) = opt_norm {
                norm.validate_geometry()?;
                if norm.binding().logical_shape != [width] {
                    return Err(invalid(format!(
                        "Mamba-1 {label} shape {:?} must be [{width}]",
                        norm.binding().logical_shape
                    )));
                }
            }
        }
        Ok(Self {
            config,
            in_proj: weights.in_proj,
            conv,
            x_proj: weights.x_proj,
            dt_norm: weights.dt_norm,
            b_norm: weights.b_norm,
            c_norm: weights.c_norm,
            dt_proj: weights.dt_proj,
            a_neg: weights.a_neg,
            d_skip: weights.d_skip,
            out_proj: weights.out_proj,
        })
    }

    fn apply_rms_norm(
        &self,
        op: &mut OpBuilder<'_>,
        input: Value,
        weight: Option<&Parameter>,
    ) -> Result<Value> {
        if let Some(w) = weight {
            let scale = read_parameter(op, w, self.config.dtype)?;
            return op.onnx(
                "RMSNormalization",
                &[Input::Value(&input), Input::Value(&scale)],
                &[
                    ("axis", Attribute::Int(-1)),
                    ("epsilon", Attribute::Float(self.config.epsilon)),
                ],
            );
        }
        let input_f32 = if self.config.dtype != DataType::Float32 {
            op.cast(&input, DataType::Float32)?
        } else {
            input
        };
        let sq = op.mul(&input_f32, &input_f32)?;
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
        let normed = op.div(&input_f32, &denom)?;
        if self.config.dtype != DataType::Float32 {
            op.cast(&normed, self.config.dtype)
        } else {
            Ok(normed)
        }
    }
}

impl Module for Mamba1Mixer {
    type Inputs = Mamba1MixerInputs;
    type Outputs = Mamba1MixerOutputs;

    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Self::Outputs> {
        op.type_info(&input.hidden)?;
        let cfg = self.config;

        // 1. in_proj: [B, T, hidden] -> split into x and z, each [B, T, d_inner]
        let xz = self.in_proj.forward(op, input.hidden)?;
        let mut xz_parts = split_last(op, &xz, &[cfg.d_inner, cfg.d_inner])?.into_iter();
        let x_pre = xz_parts
            .next()
            .ok_or_else(|| invalid("Mamba-1 split missing x branch"))?;
        let z = xz_parts
            .next()
            .ok_or_else(|| invalid("Mamba-1 split missing z branch"))?;

        // 2. Causal depthwise conv1d + bias + SiLU on x
        let x_t = op.transpose(&x_pre, &[0, 2, 1])?;
        let conv_out = self.conv.forward(
            op,
            ShortConvInputs {
                input: x_t,
                past: input.convolution_history,
            },
        )?;
        let x = op.transpose(&conv_out.output, &[0, 2, 1])?;

        // 3. x_proj: [B, T, d_inner] -> split into (dt_raw, B, C)
        let x_db = self.x_proj.forward(op, x.clone())?;
        let mut db_parts =
            split_last(op, &x_db, &[cfg.dt_rank, cfg.d_state, cfg.d_state])?.into_iter();
        let mut dt_raw = db_parts
            .next()
            .ok_or_else(|| invalid("Mamba-1 split missing dt_raw"))?;
        let mut b_proj = db_parts
            .next()
            .ok_or_else(|| invalid("Mamba-1 split missing B"))?;
        let mut c_proj = db_parts
            .next()
            .ok_or_else(|| invalid("Mamba-1 split missing C"))?;

        // Optional RMSNorm on (dt_raw, B, C) — weighted for Jamba, weightless for Falcon-Mamba.
        let use_rms = cfg.dt_b_c_rms
            || (self.dt_norm.is_some() && self.b_norm.is_some() && self.c_norm.is_some());
        if use_rms {
            dt_raw = self.apply_rms_norm(op, dt_raw, self.dt_norm.as_ref())?;
            b_proj = self.apply_rms_norm(op, b_proj, self.b_norm.as_ref())?;
            c_proj = self.apply_rms_norm(op, c_proj, self.c_norm.as_ref())?;
        }

        // 4. dt = softplus(dt_proj(dt_raw) + dt_bias): [B, T, d_inner]
        let dt_pre = self.dt_proj.forward(op, dt_raw)?;
        let dt = op.unary("Softplus", &dt_pre)?;

        // 5. Per-(head, state) log-decay: decay = dt * A_neg -> [B, T, d_inner * d_state]
        let a_neg = read_parameter(op, &self.a_neg, cfg.dtype)?; // [d_inner, d_state]
        let dt_4d = op.onnx("Unsqueeze", &[Input::Value(&dt), Input::Ints(&[-1])], &[])?;
        let decay_4d = op.mul(&dt_4d, &a_neg)?; // [B, T, d_inner, d_state]
        let decay_flat = op.reshape_to(&decay_4d, &[0, 0, (cfg.d_inner * cfg.d_state) as i64])?;

        // 6. Selective scan via standard opset-29 LinearAttention(update_rule="gated"):
        //    query = C [B, T, 1*d_state], key = B [B, T, 1*d_state],
        //    value = x * dt [B, T, d_inner*1], past_state = [B, d_inner, d_state, 1],
        //    decay = dt * A_neg [B, T, d_inner*d_state].
        let x_dt = op.mul(&x, &dt)?;
        let mut la_outputs = op
            .onnx_multi(
                "LinearAttention",
                2,
                &[
                    Input::Value(&c_proj),
                    Input::Value(&b_proj),
                    Input::Value(&x_dt),
                    match &input.recurrent_state {
                        Some(state) => Input::Value(state),
                        None => Input::Missing,
                    },
                    Input::Value(&decay_flat),
                ],
                &[
                    ("q_num_heads", Attribute::Int(1)),
                    ("kv_num_heads", Attribute::Int(1)),
                    ("v_num_heads", Attribute::Int(cfg.d_inner as i64)),
                    ("scale", Attribute::Float(1.0)),
                    ("update_rule", Attribute::String(b"gated".to_vec())),
                ],
            )?
            .into_iter();
        let ssm_y = la_outputs
            .next()
            .ok_or_else(|| invalid("Mamba-1 LinearAttention missing output"))?;
        let present_state = la_outputs
            .next()
            .ok_or_else(|| invalid("Mamba-1 LinearAttention missing present_state"))?;

        // 7. Skip connection + SiLU(z) gating + out_proj
        let mut d_skip = read_parameter(op, &self.d_skip, cfg.dtype)?;
        if self.d_skip.binding().logical_shape.len() != 1 {
            d_skip = op.reshape_to(&d_skip, &[cfg.d_inner as i64])?;
        }
        let skip = op.mul(&x, &d_skip)?;
        let y = op.add(&ssm_y, &skip)?;
        let z_gate = op.unary("Swish", &z)?;
        let gated = op.mul(&y, &z_gate)?;
        let output = self.out_proj.forward(op, gated)?;

        Ok(Mamba1MixerOutputs {
            output,
            convolution_history: conv_out.present,
            recurrent_state: present_state,
        })
    }
}
