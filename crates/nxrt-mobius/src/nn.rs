//! Composable modeling modules. Public graph IO belongs to tasks, not forward.
use crate::{
    MobiusError, Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use nxrt_ir::{Attribute, DataType};

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("modeling module: {detail}"))
}
fn compute_dtype(dtype: DataType) -> Result<()> {
    if matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        Ok(())
    } else {
        Err(invalid(format!(
            "compute dtype {dtype:?} is not a declared floating computation type"
        )))
    }
}
/// Read an original parameter using an explicit computation precision policy.
/// This constructs graph operations; the canonical loader retains the payload.
pub fn read_parameter(
    op: &mut OpBuilder<'_>,
    parameter: &Parameter,
    dtype: DataType,
) -> Result<Value> {
    compute_dtype(dtype)?;
    parameter.validate_geometry()?;
    let binding = parameter.binding();
    if binding.storage_dtype == DataType::Float8E4M3FN && binding.packed_format.is_none() {
        return Err(invalid(format!(
            "parameter {:?} uses Float8E4M3FN, supported only for selected-row lookup; use a supported projection or normalization storage type rather than widening the entire parameter",
            binding.name
        )));
    }
    let raw = op.parameter(parameter)?;
    if let Some(format) = &binding.packed_format {
        let dimensions = binding
            .logical_shape
            .iter()
            .map(|&n| {
                i64::try_from(n).map_err(|_| {
                    invalid(format!(
                        "parameter {:?} logical dimension {n} exceeds int64",
                        binding.name
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        op.onnx(
            "DequantizePacked",
            &[Input::Value(&raw)],
            &[
                ("format", Attribute::String(format.as_bytes().to_vec())),
                ("shape", Attribute::Ints(dimensions)),
                ("output_dtype", Attribute::Int(i64::from(dtype.to_onnx()))),
            ],
        )
    } else {
        let logical = unpacked_parameter_view(op, binding, raw)?;
        if binding.storage_dtype == dtype {
            Ok(logical)
        } else {
            op.cast(&logical, dtype)
        }
    }
}

fn unpacked_parameter_view(
    op: &mut OpBuilder<'_>,
    binding: &crate::component::TensorBinding,
    raw: Value,
) -> Result<Value> {
    if !binding.has_redundant_storage_axes() {
        return Ok(raw);
    }
    let dimensions = binding
        .logical_shape
        .iter()
        .map(|&n| {
            i64::try_from(n).map_err(|_| {
                invalid(format!(
                    "parameter {:?} logical dimension {n} exceeds INT64",
                    binding.name
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    op.reshape_to(&raw, &dimensions)
}

pub(crate) fn read_parameter_rows(
    op: &mut OpBuilder<'_>,
    parameter: &Parameter,
    indices: &Value,
    dtype: DataType,
) -> Result<Value> {
    compute_dtype(dtype)?;
    parameter.validate_geometry()?;
    let binding = parameter.binding();
    // Packed blocks need DequantizePacked -> Gather for selected-row fusion.
    // Plain fixed-width elements can be gathered before arithmetic conversion.
    let table = if binding.packed_format.is_some() {
        read_parameter(op, parameter, dtype)?
    } else {
        let raw = op.parameter(parameter)?;
        unpacked_parameter_view(op, binding, raw)?
    };
    let rows = op.onnx(
        "Gather",
        &[(&table).into(), indices.into()],
        &[("axis", Attribute::Int(0))],
    )?;
    if binding.packed_format.is_none() && binding.storage_dtype != dtype {
        op.cast(&rows, dtype)
    } else {
        Ok(rows)
    }
}

/// Collapse leading table axes as row-major views before selected-row lookup.
/// Original parameter geometry remains unchanged at the source boundary.
pub(crate) fn read_flattened_parameter_rows(
    op: &mut OpBuilder<'_>,
    parameter: &Parameter,
    indices: &Value,
    dtype: DataType,
) -> Result<Value> {
    compute_dtype(dtype)?;
    let rank = parameter.binding().logical_shape.len();
    if rank < 2 {
        return Err(invalid(
            "flattened row lookup needs a table of rank at least two",
        ));
    }
    let raw = if parameter.binding().packed_format.is_some() {
        read_parameter(op, parameter, dtype)?
    } else {
        parameter.validate_geometry()?;
        op.parameter(parameter)?
    };
    let table = op.onnx(
        "Flatten",
        &[(&raw).into()],
        &[("axis", Attribute::Int(rank as i64 - 1))],
    )?;
    let rows = op.onnx(
        "Gather",
        &[(&table).into(), indices.into()],
        &[("axis", Attribute::Int(0))],
    )?;
    if parameter.binding().packed_format.is_none() && parameter.binding().storage_dtype != dtype {
        op.cast(&rows, dtype)
    } else {
        Ok(rows)
    }
}

#[derive(Clone)]
pub struct Linear {
    weight: Parameter,
    bias: Option<Parameter>,
    dtype: DataType,
}
impl Linear {
    pub fn new(weight: Parameter, bias: Option<Parameter>, dtype: DataType) -> Result<Self> {
        compute_dtype(dtype)?;
        weight.validate_geometry()?;
        if let Some(bias) = &bias {
            bias.validate_geometry()?;
        }
        let shape = &weight.binding().logical_shape;
        if shape.len() != 2 || shape.contains(&0) {
            return Err(invalid(format!(
                "linear weight {:?} has actual logical shape {shape:?}; expected positive [output,input] dimensions; correct the original projection geometry",
                weight.binding().name
            )));
        }
        if let Some(bias) = &bias
            && bias.binding().logical_shape != [shape[0]]
        {
            return Err(invalid(format!(
                "linear weight {:?} has actual logical shape {shape:?}, but bias {:?} has actual logical shape {:?}; expected one bias value per projection output feature, shape [{}]; supply the original bias matching this weight's output width",
                weight.binding().name,
                bias.binding().name,
                bias.binding().logical_shape,
                shape[0]
            )));
        }
        Ok(Self {
            weight,
            bias,
            dtype,
        })
    }
    pub fn input_width(&self) -> usize {
        self.weight.binding().logical_shape[1]
    }
    pub fn output_width(&self) -> usize {
        self.weight.binding().logical_shape[0]
    }
}
impl Module for Linear {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        let weight = read_parameter(op, &self.weight, self.dtype)?;
        let output = op.matmul_transposed_rhs(&input, &weight)?;
        match &self.bias {
            None => Ok(output),
            Some(bias) => {
                let bias = read_parameter(op, bias, self.dtype)?;
                op.add(&output, &bias)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Silu,
    Relu,
    GeluErf,
    GeluTanh,
    QuickGelu,
    ReluSquared,
}
impl Module for Activation {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        match self {
            Self::Silu => op.unary("Swish", &input),
            Self::Relu => op.unary("Relu", &input),
            Self::ReluSquared => {
                let activated = op.unary("Relu", &input)?;
                op.mul(&activated, &activated)
            }
            Self::GeluErf | Self::GeluTanh => op.onnx(
                "Gelu",
                &[Input::Value(&input)],
                &[(
                    "approximate",
                    Attribute::String(if *self == Self::GeluTanh {
                        b"tanh".to_vec()
                    } else {
                        b"none".to_vec()
                    }),
                )],
            ),
            Self::QuickGelu => op.onnx(
                "Swish",
                &[Input::Value(&input)],
                &[("alpha", Attribute::Float(1.702))],
            ),
        }
    }
}

pub(crate) fn tanh_bounded_relu_squared(
    op: &mut OpBuilder<'_>,
    x: Value,
    limit: f32,
) -> Result<Value> {
    let scaled = op.onnx("Mul", &[(&x).into(), Input::F32(1.0 / limit)], &[])?;
    let tanh = op.unary("Tanh", &scaled)?;
    let limited = op.onnx("Mul", &[(&tanh).into(), Input::F32(limit)], &[])?;
    Activation::ReluSquared.forward(op, limited)
}

#[derive(Clone)]
pub struct RmsNorm {
    scale: Parameter,
    epsilon: f32,
    dtype: DataType,
}
impl RmsNorm {
    pub fn new(scale: Parameter, epsilon: f32, dtype: DataType) -> Result<Self> {
        compute_dtype(dtype)?;
        scale.validate_geometry()?;
        if !epsilon.is_finite() || epsilon <= 0. || scale.binding().logical_shape.len() != 1 {
            return Err(invalid(
                "RMS normalization requires a finite positive epsilon and a vector scale",
            ));
        }
        Ok(Self {
            scale,
            epsilon,
            dtype,
        })
    }
}
impl Module for RmsNorm {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        let scale = read_parameter(op, &self.scale, self.dtype)?;
        op.onnx(
            "RMSNormalization",
            &[Input::Value(&input), Input::Value(&scale)],
            &[
                ("axis", Attribute::Int(-1)),
                ("epsilon", Attribute::Float(self.epsilon)),
            ],
        )
    }
}

#[derive(Clone)]
pub struct LayerNorm {
    // None is genuine non-affine normalization; a bias cannot exist alone.
    affine: Option<(Parameter, Option<Parameter>)>,
    epsilon: f32,
    dtype: DataType,
}
impl LayerNorm {
    pub fn new(
        scale: Parameter,
        bias: Option<Parameter>,
        epsilon: f32,
        dtype: DataType,
    ) -> Result<Self> {
        compute_dtype(dtype)?;
        scale.validate_geometry()?;
        if let Some(bias) = &bias {
            bias.validate_geometry()?;
        }
        if !epsilon.is_finite() || epsilon <= 0. || scale.binding().logical_shape.len() != 1 {
            return Err(invalid(format!(
                "LayerNorm requires a finite positive epsilon and a vector scale; actual scale {:?} has logical shape {:?}, epsilon {epsilon:?}; correct the original scale geometry or normalization epsilon",
                scale.binding().name,
                scale.binding().logical_shape
            )));
        }
        if let Some(bias) = &bias
            && bias.binding().logical_shape != scale.binding().logical_shape
        {
            return Err(invalid(format!(
                "LayerNorm bias and scale must have the same feature geometry; actual scale {:?} shape {:?}, bias {:?} shape {:?}; supply the original bias matching that scale",
                scale.binding().name,
                scale.binding().logical_shape,
                bias.binding().name,
                bias.binding().logical_shape
            )));
        }
        Ok(Self {
            affine: Some((scale, bias)),
            epsilon,
            dtype,
        })
    }
    pub fn without_affine(epsilon: f32, dtype: DataType) -> Result<Self> {
        compute_dtype(dtype)?;
        if !epsilon.is_finite() || epsilon <= 0. {
            return Err(invalid(format!(
                "non-affine LayerNorm epsilon {epsilon:?} must be finite and positive; correct the source normalization declaration"
            )));
        }
        Ok(Self {
            affine: None,
            epsilon,
            dtype,
        })
    }
}
fn validate_layer_norm_input(op: &OpBuilder<'_>, input: &Value, dtype: DataType) -> Result<()> {
    let info=op.type_info(input)?.ok_or_else(||invalid(format!("LayerNorm input {input:?} requires declared rank and dtype; supply typed activation geometry")))?;
    if info.shape.is_empty() || info.dtype != dtype {
        return Err(invalid(format!(
            "LayerNorm input {input:?} has actual shape {:?}/dtype {:?}; expected rank>=1 and computation dtype {dtype:?}; correct or explicitly cast the activation before normalization",
            info.shape, info.dtype
        )));
    }
    Ok(())
}
// Standard LayerNormalization requires Scale even for unweighted source math.
// The graph builder interns this bounded identity scalar, never an H-sized Vec.
fn unit_layer_normalize(
    op: &mut OpBuilder<'_>,
    input: Value,
    epsilon: f32,
    dtype: DataType,
) -> Result<Value> {
    validate_layer_norm_input(op, &input, dtype)?;
    if let Some(info) = op.type_info(&input)?
        && info.shape.last().and_then(|d| d.as_const()) == Some(0)
    {
        return Err(invalid(format!(
            "non-affine LayerNorm input {input:?} has actual shape {:?} with zero normalized feature extent; supply a positive feature width (symbolic extents are checked by the standard operator at runtime)",
            info.shape
        )));
    }
    if dtype == DataType::Float32 {
        op.onnx(
            "LayerNormalization",
            &[Input::Value(&input), Input::F32(1.)],
            &[
                ("axis", Attribute::Int(-1)),
                ("epsilon", Attribute::Float(epsilon)),
            ],
        )
    } else {
        let unit = op.onnx(
            "Cast",
            &[Input::F32(1.)],
            &[("to", Attribute::Int(dtype.to_onnx() as i64))],
        )?;
        op.onnx(
            "LayerNormalization",
            &[Input::Value(&input), Input::Value(&unit)],
            &[
                ("axis", Attribute::Int(-1)),
                ("epsilon", Attribute::Float(epsilon)),
            ],
        )
    }
}
impl Module for LayerNorm {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        let Some((scale, bias)) = &self.affine else {
            return unit_layer_normalize(op, input, self.epsilon, self.dtype);
        };
        validate_layer_norm_input(op, &input, self.dtype)?;
        let scale = read_parameter(op, scale, self.dtype)?;
        let bias = bias
            .as_ref()
            .map(|b| read_parameter(op, b, self.dtype))
            .transpose()?;
        op.onnx(
            "LayerNormalization",
            &[
                Input::Value(&input),
                Input::Value(&scale),
                bias.as_ref().map_or(Input::Missing, Input::Value),
            ],
            &[
                ("axis", Attribute::Int(-1)),
                ("epsilon", Attribute::Float(self.epsilon)),
            ],
        )
    }
}

#[derive(Clone)]
pub struct GatedMlp {
    pair: ProjectionPair,
    down: Linear,
    activation: Activation,
    sub_norm: Option<RmsNorm>,
    swiglu_clamp: Option<(f32, bool)>,
}
impl GatedMlp {
    pub fn new(pair: ProjectionPair, down: Linear, activation: Activation) -> Result<Self> {
        Self::with_options(pair, down, activation, None, None)
    }
    pub(crate) fn with_sub_norm(
        pair: ProjectionPair,
        down: Linear,
        activation: Activation,
        sub_norm: Option<RmsNorm>,
    ) -> Result<Self> {
        Self::with_options(pair, down, activation, sub_norm, None)
    }
    pub(crate) fn with_options(
        pair: ProjectionPair,
        down: Linear,
        activation: Activation,
        sub_norm: Option<RmsNorm>,
        swiglu_clamp: Option<(f32, bool)>,
    ) -> Result<Self> {
        let widths = pair.output_widths();
        if widths[0] != widths[1] || down.input_width() != widths[0] {
            return Err(invalid(format!(
                "gated MLP requires matching gate/up geometry and a compatible final projection: pair output widths {widths:?}, down input width {}",
                down.input_width()
            )));
        }
        if let Some(norm) = &sub_norm
            && norm.scale.binding().logical_shape != [down.input_width()]
        {
            return Err(invalid(format!(
                "gated MLP sub-norm {:?} has shape {:?}, expected intermediate width [{}]",
                norm.scale.binding().name,
                norm.scale.binding().logical_shape,
                down.input_width()
            )));
        }
        if let Some((limit, _)) = swiglu_clamp
            && !(limit.is_finite() && limit > 0.0)
        {
            return Err(invalid(
                "gated MLP SwiGLU clamp limit must be finite and positive",
            ));
        }
        Ok(Self {
            pair,
            down,
            activation,
            sub_norm,
            swiglu_clamp,
        })
    }
}
impl Module for GatedMlp {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        let (gate, up) = self.pair.forward(op, input)?;
        let mut product = if let Some((limit, clamp_after_silu)) = self.swiglu_clamp {
            let up = op.onnx(
                "Clip",
                &[Input::Value(&up), Input::F32(-limit), Input::F32(limit)],
                &[],
            )?;
            let gate_act = if clamp_after_silu {
                let act = self.activation.forward(op, gate)?;
                op.onnx(
                    "Clip",
                    &[Input::Value(&act), Input::Missing, Input::F32(limit)],
                    &[],
                )?
            } else {
                let clamped = op.onnx(
                    "Clip",
                    &[Input::Value(&gate), Input::Missing, Input::F32(limit)],
                    &[],
                )?;
                self.activation.forward(op, clamped)?
            };
            op.mul(&gate_act, &up)?
        } else {
            let gate = self.activation.forward(op, gate)?;
            op.mul(&gate, &up)?
        };
        if let Some(sub_norm) = &self.sub_norm {
            product = op.with_scope("ffn_sub_norm", |op| sub_norm.forward(op, product))?;
        }
        self.down.forward(op, product)
    }
}

#[derive(Clone)]
pub struct Mlp {
    up: Linear,
    down: Linear,
    activation: Activation,
}
impl Mlp {
    pub fn new(up: Linear, down: Linear, activation: Activation) -> Result<Self> {
        if up.output_width() != down.input_width() {
            return Err(invalid(
                "MLP intermediate projection geometry does not match",
            ));
        }
        Ok(Self {
            up,
            down,
            activation,
        })
    }
}
impl Module for Mlp {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        let up = self.up.forward(op, input)?;
        let activated = self.activation.forward(op, up)?;
        self.down.forward(op, activated)
    }
}

/// Scalar parameter source for xIELU `alpha_p` / `alpha_n`: either an explicit
/// tensor parameter or a scalar float stored in GGUF layer metadata (`llama.cpp`).
#[derive(Clone)]
pub enum XIeluAlpha {
    Parameter(Parameter),
    Scalar(f32),
}

/// Plain two-layer MLP with learnable xIELU activation (`apertus`).
#[derive(Clone)]
pub struct XIeluMlp {
    up: Linear,
    down: Linear,
    alpha_p: XIeluAlpha,
    alpha_n: XIeluAlpha,
    beta: f32,
    eps: f32,
    dtype: DataType,
}
impl XIeluMlp {
    pub fn new(
        up: Linear,
        down: Linear,
        alpha_p: XIeluAlpha,
        alpha_n: XIeluAlpha,
        beta: f32,
        eps: f32,
        dtype: DataType,
    ) -> Result<Self> {
        compute_dtype(dtype)?;
        if up.output_width() != down.input_width() {
            return Err(invalid(
                "xIELU MLP intermediate projection geometry does not match",
            ));
        }
        let validate_alpha = |alpha: &XIeluAlpha| -> Result<()> {
            match alpha {
                XIeluAlpha::Parameter(p) => {
                    p.validate_geometry()?;
                    let s = p.binding().logical_shape.as_slice();
                    if !(s.is_empty() || s == [1]) {
                        return Err(invalid("xIELU requires scalar alpha_p/alpha_n parameters"));
                    }
                    Ok(())
                }
                XIeluAlpha::Scalar(v) => {
                    if !v.is_finite() {
                        return Err(invalid("xIELU scalar alpha_p/alpha_n must be finite"));
                    }
                    Ok(())
                }
            }
        };
        validate_alpha(&alpha_p)?;
        validate_alpha(&alpha_n)?;
        if !beta.is_finite() || !eps.is_finite() {
            return Err(invalid("xIELU requires finite beta and eps"));
        }
        Ok(Self {
            up,
            down,
            alpha_p,
            alpha_n,
            beta,
            eps,
            dtype,
        })
    }
}
impl Module for XIeluMlp {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        let x = self.up.forward(op, input)?;
        let read_alpha = |op: &mut OpBuilder<'_>, alpha: &XIeluAlpha| -> Result<Value> {
            match alpha {
                XIeluAlpha::Parameter(p) => {
                    let raw = read_parameter(op, p, self.dtype)?;
                    op.unary("Softplus", &raw)
                }
                XIeluAlpha::Scalar(v) => op.onnx("Softplus", &[Input::F32(*v)], &[]),
            }
        };
        let ap = read_alpha(op, &self.alpha_p)?;
        let an_sp = read_alpha(op, &self.alpha_n)?;
        let an = op.onnx("Add", &[Input::Value(&an_sp), Input::F32(self.beta)], &[])?;
        let beta_x = op.onnx("Mul", &[Input::Value(&x), Input::F32(self.beta)], &[])?;
        let x_sq = op.mul(&x, &x)?;
        let ap_x2 = op.mul(&ap, &x_sq)?;
        let pos = op.add(&ap_x2, &beta_x)?;
        let clamped = op.onnx("Min", &[Input::Value(&x), Input::F32(self.eps)], &[])?;
        let exp_x = op.unary("Exp", &clamped)?;
        let exp_m1 = op.onnx("Sub", &[Input::Value(&exp_x), Input::F32(1.0)], &[])?;
        let an_exp = op.mul(&an, &exp_m1)?;
        let an_x = op.mul(&an, &x)?;
        let neg_base = op.sub(&an_exp, &an_x)?;
        let neg = op.add(&neg_base, &beta_x)?;
        let cond = op.onnx("Greater", &[Input::Value(&x), Input::F32(0.0)], &[])?;
        let activated = op.onnx(
            "Where",
            &[Input::Value(&cond), Input::Value(&pos), Input::Value(&neg)],
            &[],
        )?;
        self.down.forward(op, activated)
    }
}

mod routed;
pub(crate) use routed::{
    ExpertActivation, ExpertGroupRouting, ExpertGroupScoring, ExpertWeightPlacement, RouterScore,
};
pub use routed::{
    ExpertGateUp, ExpertLinear, GateUpValues, RoutedMlp, Routing, SelectedNormalization,
};

mod mamba1;
pub use mamba1::{
    Mamba1Mixer, Mamba1MixerConfig, Mamba1MixerInputs, Mamba1MixerOutputs, Mamba1MixerWeights,
};
mod mamba2;
pub use mamba2::{
    Mamba2Mixer, Mamba2MixerConfig, Mamba2MixerInputs, Mamba2MixerOutputs, Mamba2MixerWeights,
};

mod projection_views;
pub use projection_views::{
    GroupedProjection, HeadwiseGateOutputs, HeadwiseGateProjection, split_last,
};

mod ngram;
pub use ngram::{NGramConfig, NGramInputs, NGramLookup, NGramOutputs};

mod stateful;
pub use stateful::{CausalDepthwiseConv, ShortConvActivation, ShortConvInputs, ShortConvOutputs};

mod stream_residual;
pub use stream_residual::{
    GatedResidual, GroupedRmsNorm, ResidualContext, ResidualInput, ScaleConvention, StreamGeometry,
    StreamMixer,
};

pub mod grouped_selection;

mod conditioned_ngram;
pub use conditioned_ngram::{
    ConditionedNGram, ConditionedNGramInputs, ConditionedNGramOutputs, ConditionedNGramWeights,
};

mod gated_delta;
pub use gated_delta::{GatedDeltaConfig, GatedDeltaCore, GatedDeltaInputs, GatedDeltaOutputs};

mod gated_delta_mixer;
pub(crate) use gated_delta_mixer::GatedDeltaValidPrefix;
pub use gated_delta_mixer::{
    GatedDeltaMixer, GatedDeltaMixerConfig, GatedDeltaMixerInputs, GatedDeltaMixerOutputs,
    GatedDeltaMixerWeights, GatedDeltaOutputGate, RmsNormGated, RmsNormGatedInputs,
    RmsNormGatedOutputs, ValueHeadLayout,
};

pub mod rank_to_physical;

mod compression_groups;
pub use compression_groups::{
    CompressionCountLayout, CompressionGroups, CompressionGroupsInputs, CompressionGroupsOutputs,
};

mod pooled_key_indexer;
pub use pooled_key_indexer::{
    IndexProjectionWeights, PooledKeyIndexer, PooledKeyIndexerConfig, PooledKeyIndexerInputs,
    PooledKeyIndexerOutputs, PooledKeyIndexerWeights,
};

mod routed_shared;
pub use routed_shared::RoutedWithShared;

mod compression_boundaries;
pub use compression_boundaries::{
    CompressionQueryBoundaries, CompressionQueryInputs, CompressionQueryOutputs,
};
mod indexed_sparse_attention;
pub use indexed_sparse_attention::{
    IndexedSparseAttention, IndexedSparseAttentionConfig, IndexedSparseAttentionInputs,
    IndexedSparseAttentionOutputs,
};

mod attention_window;
pub use attention_window::{
    ChunkedAttentionMask, PrefixWindowInputs, PrefixWindowMask, SlidingWindowMask, WindowInputs,
};

mod projection;
pub use projection::{Projection3, ProjectionPair, ProjectionPairWeights, ProjectionValues};

mod softcap;
pub use softcap::Softcap;

mod learned_position;
pub use learned_position::LearnedAbsolutePosition;

mod head_layer_norm;
pub use head_layer_norm::HeadLayerNorm;

mod linear_distance_bias;
pub use linear_distance_bias::{
    LinearDistanceBias, PositionBiasInputs, PositionCausalMask, PositionMaskValue,
};
