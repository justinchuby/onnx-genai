//! Reusable separate or contiguous fused three-way affine projections.
use super::{GroupedProjection, Linear, read_parameter, split_last};
use crate::{
    MobiusError, Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use onnx_runtime_ir::{Attribute, DataType};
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

fn pair_invalid(message: impl Into<String>) -> MobiusError {
    MobiusError::InvalidArgument(format!("affine pair projection: {}", message.into()))
}
#[derive(Clone)]
pub struct ProjectionPair {
    kind: PairKind,
    input_width: usize,
    output_widths: [usize; 2],
    output_dtypes: [DataType; 2],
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
enum PairKind {
    Separate(Linear, Linear),
    Concatenated(Linear, usize, usize),
    GroupedFields(GroupedProjection, usize),
}
impl ProjectionPair {
    pub(crate) fn from_weights(
        weights: ProjectionPairWeights,
        input: usize,
        first: usize,
        second: usize,
        dtype: DataType,
    ) -> Result<Self> {
        let width = first
            .checked_add(second)
            .ok_or_else(|| pair_invalid("affine pair projection row count overflow"))?;
        let checked = |parameter: Parameter, rows| -> Result<Linear> {
            let linear = Linear::new(parameter, None, dtype)?;
            if linear.input_width() != input || linear.output_width() != rows {
                return Err(pair_invalid(format!(
                    "affine pair projection requires actual [{rows},{input}] logical weight geometry"
                )));
            }
            Ok(linear)
        };
        let kind = match weights {
            ProjectionPairWeights::Separate {
                first: a,
                second: b,
            } => PairKind::Separate(checked(a, first)?, checked(b, second)?),
            ProjectionPairWeights::Concatenated(p) => {
                PairKind::Concatenated(checked(p, width)?, first, second)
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
                    return Err(pair_invalid(
                        "grouped projection fields must cover the exact first/second semantic affine extents; supply the original per-group layout",
                    ));
                }
                let first_fields = a.len();
                let mut fields = a;
                fields.extend(b);
                PairKind::GroupedFields(
                    GroupedProjection::new(checked(projection, width)?, groups, fields)?,
                    first_fields,
                )
            }
        };
        Ok(Self {
            kind,
            input_width: input,
            output_widths: [first, second],
            output_dtypes: [dtype; 2],
        })
    }
    /// Preserve both original affine biases and their whole source parameters.
    pub fn separate(first: Linear, second: Linear) -> Result<Self> {
        if first.input_width() != second.input_width() {
            return Err(pair_invalid(format!(
                "separate affine input widths must agree: first {}, second {}",
                first.input_width(),
                second.input_width()
            )));
        }
        let input_width = first.input_width();
        let output_widths = [first.output_width(), second.output_width()];
        let output_dtypes = [first.dtype, second.dtype];
        Ok(Self {
            kind: PairKind::Separate(first, second),
            input_width,
            output_widths,
            output_dtypes,
        })
    }
    /// One original affine with [first|second] output rows; only activations split.
    pub fn concatenated(projection: Linear, widths: [usize; 2]) -> Result<Self> {
        let sum = widths[0]
            .checked_add(widths[1])
            .filter(|&n| i64::try_from(n).is_ok());
        if widths.contains(&0) || sum != Some(projection.output_width()) {
            return Err(pair_invalid(format!(
                "positive slice widths must exactly cover the original affine output and fit int64: requested {widths:?}, actual output width {}",
                projection.output_width()
            )));
        }
        let input_width = projection.input_width();
        let output_dtypes = [projection.dtype; 2];
        Ok(Self {
            kind: PairKind::Concatenated(projection, widths[0], widths[1]),
            input_width,
            output_widths: widths,
            output_dtypes,
        })
    }
    pub fn input_width(&self) -> usize {
        self.input_width
    }
    pub fn output_widths(&self) -> [usize; 2] {
        self.output_widths
    }
    /// Actual computation/output dtypes of both affine branches, not storage dtypes.
    pub fn output_dtypes(&self) -> [DataType; 2] {
        self.output_dtypes
    }
}
impl Module for ProjectionPair {
    type Inputs = Value;
    type Outputs = (Value, Value);
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<(Value, Value)> {
        op.type_info(&input)?;
        match &self.kind {
            PairKind::Separate(a, b) => {
                Ok((a.forward(op, input.clone())?, b.forward(op, input.clone())?))
            }
            PairKind::Concatenated(linear, a, b) => {
                let value = linear.forward(op, input.clone())?;
                Ok((
                    slice_last(op, &value, 0, *a)?,
                    slice_last(op, &value, *a, *a + *b)?,
                ))
            }
            PairKind::GroupedFields(projection, first_count) => {
                let mut fields = projection.forward(op, input.clone())?;
                let second = fields.split_off(*first_count);
                let concat = |op: &mut OpBuilder<'_>, values: Vec<Value>| -> Result<Value> {
                    if values.len() == 1 {
                        return values
                            .into_iter()
                            .next()
                            .ok_or_else(|| pair_invalid("validated grouped pair field missing"));
                    }
                    let inputs = values.iter().map(Input::Value).collect::<Vec<_>>();
                    op.onnx("Concat", &inputs, &[("axis", Attribute::Int(-1))])
                };
                Ok((concat(op, fields)?, concat(op, second)?))
            }
        }
    }
}

pub(super) fn slice_last(
    op: &mut OpBuilder<'_>,
    value: &Value,
    start: usize,
    end: usize,
) -> Result<Value> {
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
        let other = Linear::new(
            Parameter::new(TensorBinding {
                name: "different original input width".into(),
                storage_dtype: DataType::Float32,
                storage_shape: vec![2, 3],
                logical_shape: vec![2, 3],
                packed_format: None,
            }),
            None,
            DataType::Float32,
        )?;
        let error = ProjectionPair::separate(affine()?, other)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("affine pair projection") && error.contains("first 2, second 3"),
            "{error}"
        );
        let error = ProjectionPair::concatenated(affine()?, [2, 3])
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("requested [2, 3]") && error.contains("actual output width 6"),
            "{error}"
        );
        let pair = ProjectionPair::separate(affine()?, affine()?)?;
        let error = super::super::GatedMlp::new(pair, affine()?, super::super::Activation::Silu)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("gated MLP")
                && error.contains("pair output widths [6, 6]")
                && error.contains("down input width 2"),
            "{error}"
        );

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
        assert!(rejected.initializers().is_empty());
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
                .initializers()
                .values()
                .filter(|w| matches!(w, WeightRef::Unresolved { .. }))
                .count(),
            1,
            "one actual original source descriptor across repeated module calls"
        );
        Ok(())
    }
}
