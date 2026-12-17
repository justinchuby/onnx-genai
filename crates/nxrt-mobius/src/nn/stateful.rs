//! Explicit tensor-state modules. Tasks own state IO and transaction boundaries.
use super::{compute_dtype, invalid, read_parameter};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use onnx_runtime_ir::{Attribute, DataType};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShortConvActivation {
    None,
    Silu,
}
/// Depthwise causal convolution over channels-first [B,C,T].
/// Original squeezed [C,K] and ordinary [C,1,K] parameter geometry are explicit;
/// the former uses a graph Reshape, never a repacked source buffer.
#[derive(Clone)]
pub struct CausalDepthwiseConv {
    weight: Parameter,
    bias: Option<Parameter>,
    channels: usize,
    kernel: usize,
    dilation: i64,
    history: usize,
    dtype: DataType,
    activation: ShortConvActivation,
}
pub struct ShortConvInputs {
    pub input: Value,
    pub past: Option<Value>,
}
pub struct ShortConvOutputs {
    pub output: Value,
    pub present: Value,
}
impl CausalDepthwiseConv {
    pub fn new(
        weight: Parameter,
        bias: Option<Parameter>,
        dtype: DataType,
        activation: ShortConvActivation,
        dilation: usize,
    ) -> Result<Self> {
        compute_dtype(dtype)?;
        weight.validate_geometry()?;
        let (channels, kernel) = match weight.binding().logical_shape.as_slice() {
            [c, k] | [c, 1, k] if *c > 0 && *k > 0 => (*c, *k),
            _ => {
                return Err(invalid(
                    "causal depthwise weight must have actual positive [C,K] or [C,1,K] geometry",
                ));
            }
        };
        let dilation = i64::try_from(dilation)
            .ok()
            .filter(|n| *n > 0)
            .ok_or_else(|| invalid("short-convolution dilation must be positive and fit INT64"))?;
        let history=(kernel-1).checked_mul(usize::try_from(dilation).map_err(|_|invalid("dilation exceeds host indices"))?).filter(|n|i64::try_from(*n).is_ok_and(|n|n<i64::MAX)).ok_or_else(||invalid("short-convolution history (K-1)*dilation exceeds INT64; reduce its actual geometry"))?;
        if i64::try_from(channels).is_err() || i64::try_from(kernel).is_err() {
            return Err(invalid("short-convolution dimensions exceed INT64"));
        }
        if let Some(bias) = &bias {
            bias.validate_geometry()?;
            if bias.binding().logical_shape != [channels] {
                return Err(invalid(
                    "short-convolution bias must match actual channel width",
                ));
            }
        }
        Ok(Self {
            weight,
            bias,
            channels,
            kernel,
            dilation,
            history,
            dtype,
            activation,
        })
    }
    /// Minimal canonical raw-input history, oldest→newest, not activated output.
    pub fn history_width(&self) -> usize {
        self.history
    }
}
impl Module for CausalDepthwiseConv {
    type Inputs = ShortConvInputs;
    type Outputs = ShortConvOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: ShortConvInputs) -> Result<ShortConvOutputs> {
        // Validate all origins and explicit activation/state precision before
        // realizing any parameter or creating a reshape operation.
        for value in std::iter::once(&input.input).chain(input.past.as_ref()) {
            if let Some(ty) = op.type_info(value)?
                && ty.dtype != self.dtype
            {
                return Err(invalid(format!(
                    "short-convolution input/history needs explicit {:?} dtype, got {:?}; cast deliberately before calling the module",
                    self.dtype, ty.dtype
                )));
            }
        }
        let mut weight = read_parameter(op, &self.weight, self.dtype)?;
        if self.weight.binding().logical_shape.len() == 2 {
            weight = op.reshape_to(&weight, &[self.channels as i64, 1, self.kernel as i64])?;
        }
        let bias = self
            .bias
            .as_ref()
            .map(|p| read_parameter(op, p, self.dtype))
            .transpose()?;
        let result = op.onnx_multi(
            "CausalConvWithState",
            2,
            &[
                Input::Value(&input.input),
                Input::Value(&weight),
                bias.as_ref().map_or(Input::Missing, Input::Value),
                input.past.as_ref().map_or(Input::Missing, Input::Value),
            ],
            &[
                ("dilation", Attribute::Int(self.dilation)),
                (
                    "activation",
                    Attribute::String(match self.activation {
                        ShortConvActivation::None => b"none".to_vec(),
                        ShortConvActivation::Silu => b"silu".to_vec(),
                    }),
                ),
            ],
        )?;
        let [output, present]: [Value; 2] = result.try_into().map_err(|_| {
            invalid("canonical CausalConvWithState must return output and present history")
        })?;
        Ok(ShortConvOutputs { output, present })
    }
}
