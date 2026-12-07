//! Composable modeling modules. Public graph IO belongs to tasks, not forward.
use crate::{
    MobiusError, Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use onnx_runtime_ir::{Attribute, DataType};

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
    } else if binding.storage_dtype != dtype {
        op.cast(&raw, dtype)
    } else {
        Ok(raw)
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
        let weight = op.transpose(&weight, &[1, 0])?;
        let output = op.matmul(&input, &weight)?;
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
    scale: Parameter,
    bias: Option<Parameter>,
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
            return Err(invalid(
                "LayerNorm requires a finite positive epsilon and a vector scale",
            ));
        }
        if bias
            .as_ref()
            .is_some_and(|b| b.binding().logical_shape != scale.binding().logical_shape)
        {
            return Err(invalid(
                "LayerNorm bias and scale must have the same feature geometry",
            ));
        }
        Ok(Self {
            scale,
            bias,
            epsilon,
            dtype,
        })
    }
}
impl Module for LayerNorm {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        let scale = read_parameter(op, &self.scale, self.dtype)?;
        let bias = self
            .bias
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
}
impl GatedMlp {
    pub fn new(pair: ProjectionPair, down: Linear, activation: Activation) -> Result<Self> {
        let widths = pair.output_widths();
        if widths[0] != widths[1] || down.input_width() != widths[0] {
            return Err(invalid(format!(
                "gated MLP requires matching gate/up geometry and a compatible final projection: pair output widths {widths:?}, down input width {}",
                down.input_width()
            )));
        }
        Ok(Self {
            pair,
            down,
            activation,
        })
    }
}
impl Module for GatedMlp {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        let (gate, up) = self.pair.forward(op, input)?;
        let gate = self.activation.forward(op, gate)?;
        let product = op.mul(&gate, &up)?;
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

mod routed;
pub use routed::{
    ExpertGateUp, ExpertLinear, GateUpValues, RoutedMlp, Routing, SelectedNormalization,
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
pub use attention_window::{SlidingWindowMask, WindowInputs};

mod projection;
pub use projection::{Projection3, ProjectionPair, ProjectionPairWeights, ProjectionValues};

mod softcap;
pub use softcap::Softcap;

mod learned_position;
pub use learned_position::LearnedAbsolutePosition;

mod head_layer_norm;
pub use head_layer_norm::HeadLayerNorm;
