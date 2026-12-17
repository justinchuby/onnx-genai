//! Routed and shared branches remain independent modules with optional learned gating.
use super::{GatedMlp, Linear, Mlp, RoutedMlp, invalid, read_parameter};
use crate::{
    Result,
    builder::{Module, OpBuilder, Parameter, Value},
};
use onnx_runtime_ir::DataType;
#[derive(Clone)]
enum SharedBranch {
    Gated(GatedMlp),
    Plain(Mlp),
}
impl SharedBranch {
    fn input_width(&self) -> usize {
        match self {
            Self::Gated(m) => m.pair.input_width(),
            Self::Plain(m) => m.up.input_width(),
        }
    }
    fn output_width(&self) -> usize {
        match self {
            Self::Gated(m) => m.down.output_width(),
            Self::Plain(m) => m.down.output_width(),
        }
    }
    fn is_f32(&self) -> bool {
        match self {
            Self::Gated(m) => {
                m.pair.output_dtypes() == [DataType::Float32; 2]
                    && m.down.dtype == DataType::Float32
            }
            Self::Plain(m) => m.up.dtype == DataType::Float32 && m.down.dtype == DataType::Float32,
        }
    }
    fn dtype_detail(&self) -> String {
        match self {
            Self::Gated(m) => format!(
                "shared pair output dtypes {:?}, shared down {:?}",
                m.pair.output_dtypes(),
                m.down.dtype
            ),
            Self::Plain(m) => format!("shared up {:?}, shared down {:?}", m.up.dtype, m.down.dtype),
        }
    }
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        match self {
            Self::Gated(m) => m.forward(op, input),
            Self::Plain(m) => m.forward(op, input),
        }
    }
}
/// routed(x) + shared(x), optionally with a learned sigmoid gate on shared(x).
/// The shared MLP is not an additional selected expert and is not normalized
/// by the routing probabilities. Its scalar gate is learned per token.
#[derive(Clone)]
pub struct RoutedWithShared {
    routed: RoutedMlp,
    shared: SharedBranch,
    shared_gate: Option<SharedGate>,
    hidden: usize,
    sum_scale: f32,
}
#[derive(Clone)]
enum SharedGate {
    Matrix(Linear),
    Vector(Parameter),
}
impl RoutedWithShared {
    /// First profile explicitly computes all branches in F32. Original weight
    /// storage can remain plain half or canonical packed parameters; the
    /// underlying modules retain their standard Cast/DequantizePacked paths.
    pub fn new(
        routed: RoutedMlp,
        shared: GatedMlp,
        shared_gate: Linear,
        dtype: DataType,
    ) -> Result<Self> {
        if shared_gate.dtype != dtype
            || shared_gate.input_width() != routed.hidden_width()
            || shared_gate.output_width() != 1
            || shared_gate.bias.is_some()
        {
            return Err(invalid(
                "shared matrix gate must be bias-free original [1,hidden] in declared compute dtype",
            ));
        }
        Self::with_gate(
            routed,
            SharedBranch::Gated(shared),
            Some(SharedGate::Matrix(shared_gate)),
            dtype,
        )
    }
    /// An original source vector [hidden], realized then reshaped for the
    /// scalar projection. No manufactured matrix Parameter or payload copy.
    pub fn from_vector_gate(
        routed: RoutedMlp,
        shared: GatedMlp,
        gate: Parameter,
        dtype: DataType,
    ) -> Result<Self> {
        gate.validate_geometry()?;
        if gate.binding().logical_shape != [routed.hidden_width()] {
            return Err(invalid(
                "shared vector gate must retain actual original [hidden] geometry",
            ));
        }
        Self::with_gate(
            routed,
            SharedBranch::Gated(shared),
            Some(SharedGate::Vector(gate)),
            dtype,
        )
    }
    pub(crate) fn ungated(routed: RoutedMlp, shared: GatedMlp, dtype: DataType) -> Result<Self> {
        Self::with_gate(routed, SharedBranch::Gated(shared), None, dtype)
    }
    pub(crate) fn ungated_plain(routed: RoutedMlp, shared: Mlp, dtype: DataType) -> Result<Self> {
        Self::with_gate(routed, SharedBranch::Plain(shared), None, dtype)
    }
    pub fn hidden_width(&self) -> usize {
        self.hidden
    }
    pub(crate) fn with_sum_scale(mut self, scale: f32) -> Result<Self> {
        if !scale.is_finite() {
            return Err(invalid("routed-with-shared sum scale must be finite"));
        }
        self.sum_scale = scale;
        Ok(self)
    }
    fn with_gate(
        routed: RoutedMlp,
        shared: SharedBranch,
        shared_gate: Option<SharedGate>,
        dtype: DataType,
    ) -> Result<Self> {
        let hidden = routed.hidden_width();
        if dtype != DataType::Float32 || !shared.is_f32() {
            return Err(invalid(format!(
                "routed-with-shared requires explicitly F32 routed, shared gate/up/down and scalar-gate computation: declared {dtype:?}, {}; preserve source storage and deliberately choose F32 before composing",
                shared.dtype_detail(),
            )));
        }
        if shared.input_width() != hidden || shared.output_width() != hidden {
            return Err(invalid(format!(
                "routed-with-shared requires shared MLP input/output hidden width {hidden}; shared intermediate width is independent of routed experts"
            )));
        }
        Ok(Self {
            routed,
            shared,
            shared_gate,
            hidden,
            sum_scale: 1.0,
        })
    }
}
impl Module for RoutedWithShared {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        // The sole external origin and concrete geometry precede all parameter
        // registration in either branch; foreign refusal leaves builder usable.
        let ty = op.type_info(&input)?.ok_or_else(|| {
            invalid("routed-with-shared requires actual input rank/dtype/hidden contract")
        })?;
        if ty.dtype != DataType::Float32
            || ty.shape.is_empty()
            || ty.shape.last().and_then(|d| d.as_const()) != Some(self.hidden as i64)
        {
            return Err(invalid(format!(
                "routed-with-shared expects F32 input[...,{}], with its declared actual hidden width",
                self.hidden
            )));
        }
        let routed = self.routed.forward(op, input.clone())?;
        let shared = self.shared.forward(op, input.clone())?;
        let sum = match &self.shared_gate {
            None => op.add(&routed, &shared)?,
            Some(gate) => {
                let scalar = match gate {
                    SharedGate::Matrix(linear) => linear.forward(op, input)?,
                    SharedGate::Vector(parameter) => {
                        let vector = read_parameter(op, parameter, DataType::Float32)?;
                        let matrix = op.reshape_to(&vector, &[1, self.hidden as i64])?;
                        let matrix = op.transpose(&matrix, &[1, 0])?;
                        op.matmul(&input, &matrix)?
                    }
                };
                let scalar = op.unary("Sigmoid", &scalar)?;
                let shared = op.mul(&shared, &scalar)?;
                op.add(&routed, &shared)?
            }
        };
        if self.sum_scale == 1.0 {
            Ok(sum)
        } else {
            op.onnx(
                "Mul",
                &[
                    crate::builder::Input::Value(&sum),
                    crate::builder::Input::F32(self.sum_scale),
                ],
                &[],
            )
        }
    }
}
