//! Reusable separate or contiguous fused three-way affine projections.
use super::{Linear, read_parameter, split_last};
use crate::{
    MobiusError, Result,
    builder::{Module, OpBuilder, Parameter, Value},
};
fn invalid(message: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("three-way projection: {message}"))
}
#[derive(Clone)]
enum ProjectionKind {
    Separate([Linear; 3]),
    Fused {
        projection: Linear,
        widths: [usize; 3],
        output_biases: Option<[Parameter; 3]>,
    },
}
#[derive(Clone)]
pub struct Projection3 {
    kind: ProjectionKind,
}
pub struct ProjectionValues {
    pub query: Value,
    pub key: Value,
    pub value: Value,
}
impl std::fmt::Debug for Projection3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Projection3")
            .field("input_width", &self.input_width())
            .field("output_widths", &self.output_widths())
            .finish()
    }
}
impl Projection3 {
    pub fn separate(query: Linear, key: Linear, value: Linear) -> Result<Self> {
        if query.input_width() != key.input_width() || query.input_width() != value.input_width() {
            return Err(invalid("separate input widths must agree"));
        }
        Ok(Self {
            kind: ProjectionKind::Separate([query, key, value]),
        })
    }
    /// One original fused projection whose output rows are [query|key|value].
    /// Optional separately stored biases apply after slicing; they cannot also
    /// coexist with a fused bias, which would be an ambiguous double addition.
    pub fn fused(
        projection: Linear,
        widths: [usize; 3],
        output_biases: Option<[Parameter; 3]>,
    ) -> Result<Self> {
        let sum = widths
            .iter()
            .try_fold(0usize, |sum, &n| sum.checked_add(n))
            .filter(|&n| i64::try_from(n).is_ok());
        if widths.contains(&0) || sum != Some(projection.output_width()) {
            return Err(invalid(
                "positive slice widths must exactly cover the original fused output and fit int64",
            ));
        }
        if output_biases.is_some() && projection.bias.is_some() {
            return Err(invalid("fused and separate biases cannot both be declared"));
        }
        if let Some(biases) = &output_biases {
            for (bias, width) in biases.iter().zip(widths) {
                bias.validate_geometry()?;
                if bias.binding().logical_shape != [width] {
                    return Err(invalid(
                        "each separate bias must match its actual output slice width",
                    ));
                }
            }
        }
        Ok(Self {
            kind: ProjectionKind::Fused {
                projection,
                widths,
                output_biases,
            },
        })
    }
    pub fn input_width(&self) -> usize {
        match &self.kind {
            ProjectionKind::Separate(v) => v[0].input_width(),
            ProjectionKind::Fused { projection, .. } => projection.input_width(),
        }
    }
    pub fn output_widths(&self) -> [usize; 3] {
        match &self.kind {
            ProjectionKind::Separate(v) => v.each_ref().map(Linear::output_width),
            ProjectionKind::Fused { widths, .. } => *widths,
        }
    }
}
impl Module for Projection3 {
    type Inputs = Value;
    type Outputs = ProjectionValues;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<ProjectionValues> {
        op.type_info(&input)?;
        match &self.kind {
            ProjectionKind::Separate(v) => Ok(ProjectionValues {
                query: v[0].forward(op, input.clone())?,
                key: v[1].forward(op, input.clone())?,
                value: v[2].forward(op, input)?,
            }),
            ProjectionKind::Fused {
                projection,
                widths,
                output_biases,
            } => {
                let full = projection.forward(op, input)?;
                let parts = split_last(op, &full, widths)?;
                let [mut query, mut key, mut value]: [Value; 3] =
                    parts.try_into().map_err(|_| {
                        invalid("three declared widths must produce exactly three activation views")
                    })?;
                if let Some(biases) = output_biases {
                    let mut biased = |value: Value, bias: &Parameter| -> Result<Value> {
                        let bias = read_parameter(op, bias, projection.dtype)?;
                        op.add(&value, &bias)
                    };
                    query = biased(query, &biases[0])?;
                    key = biased(key, &biases[1])?;
                    value = biased(value, &biases[2])?;
                }
                Ok(ProjectionValues { query, key, value })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        builder::{GraphBuilder, Limits},
        component::TensorBinding,
    };
    use onnx_runtime_ir::{DataType, WeightRef};
    fn weight() -> Parameter {
        Parameter::new(TensorBinding {
            name: "original fused matrix".into(),
            storage_dtype: DataType::Float32,
            storage_shape: vec![6, 2],
            logical_shape: vec![6, 2],
            packed_format: None,
        })
    }
    fn affine() -> Result<Linear> {
        Linear::new(weight(), None, DataType::Float32)
    }
    #[test]
    fn projection3_checks_widths_and_foreign_origin_before_source_registration_then_reuses()
    -> Result<()> {
        assert!(Projection3::fused(affine()?, [2, 2, 1], None).is_err());
        let invalid_bias = Parameter::new(TensorBinding {
            name: "invalid original separate bias".into(),
            storage_dtype: DataType::Float32,
            storage_shape: vec![1],
            logical_shape: vec![2],
            packed_format: None,
        });
        assert!(
            Projection3::fused(
                affine()?,
                [2, 2, 2],
                Some([invalid_bias.clone(), invalid_bias.clone(), invalid_bias]),
            )
            .is_err()
        );
        let module = Projection3::fused(affine()?, [2, 2, 2], None)?;
        let limits = Limits {
            max_nodes: 100,
            max_inline_bytes: 4096,
        };
        let mut graph = GraphBuilder::new(limits);
        let input = graph.input(
            "input",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into()],
        )?;
        let mut other = GraphBuilder::new(limits);
        let foreign = other.input(
            "foreign",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into()],
        )?;
        assert!(module.forward(&mut graph.ops(), foreign).is_err());
        graph.output("probe", &input)?;
        let rejected = graph.finish()?;
        assert_eq!(rejected.num_nodes(), 1);
        assert!(rejected.initializers.is_empty());
        let mut graph = GraphBuilder::new(limits);
        let input = graph.input(
            "input",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into()],
        )?;
        let first = module.forward(&mut graph.ops(), input.clone())?;
        let second = module.forward(&mut graph.ops(), input)?;
        graph.output("first.query", &first.query)?;
        graph.output("second.value", &second.value)?;
        let built = graph.finish()?;
        assert_eq!(
            built
                .initializers
                .values()
                .filter(|w| matches!(w, WeightRef::Unresolved { .. }))
                .count(),
            1,
            "one actual original source descriptor across repeated module calls"
        );
        Ok(())
    }
}
