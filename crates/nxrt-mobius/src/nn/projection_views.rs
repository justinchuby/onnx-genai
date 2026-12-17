//! Activation views preserve the original parameter and its packed layout.
use super::{Linear, invalid};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
};
use onnx_runtime_ir::Attribute;

/// Original affine rows are [group,field0,field1,...], with potentially
/// unequal positive field widths. Each output is [prefix,group*field_width],
/// preserving group order. Only activations are viewed; original weights and
/// optional bias retain one registered source descriptor each.
#[derive(Clone)]
pub struct GroupedProjection {
    affine: Linear,
    groups: usize,
    widths: Vec<usize>,
    per_group: usize,
}
impl GroupedProjection {
    pub fn new(affine: Linear, groups: usize, widths: Vec<usize>) -> Result<Self> {
        let per_group = widths
            .iter()
            .try_fold(0usize, |sum, &n| sum.checked_add(n))
            .ok_or_else(|| invalid("grouped projection field sum exceeds host indices"))?;
        let total = groups.checked_mul(per_group);
        if groups == 0
            || widths.is_empty()
            || widths.contains(&0)
            || total != Some(affine.output_width())
            || total.is_none_or(|n| i64::try_from(n).is_err())
            || i64::try_from(affine.input_width()).is_err()
        {
            return Err(invalid(format!(
                "grouped projection requires positive groups/field widths with original output rows = groups*sum(fields) and INT64-representable matrix extents; got groups={groups}, fields={widths:?}, original shape=[{},{}]; supply the actual stored affine layout",
                affine.output_width(),
                affine.input_width()
            )));
        }
        Ok(Self {
            affine,
            groups,
            widths,
            per_group,
        })
    }
}
impl Module for GroupedProjection {
    type Inputs = Value;
    type Outputs = Vec<Value>;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Vec<Value>> {
        let info = op.type_info(&input)?.ok_or_else(|| {
            invalid("grouped projection input requires known rank and actual final affine width")
        })?;
        if info.rank() == 0
            || info.shape.last().and_then(|d| d.as_const())
                != Some(self.affine.input_width() as i64)
        {
            return Err(invalid(
                "grouped projection input final width differs from its original matrix; supply matching hidden geometry before realizing parameters",
            ));
        }
        let combined = self.affine.forward(op, input)?;
        let shape = op.shape(&combined)?;
        let prefix = op.onnx(
            "Slice",
            &[(&shape).into(), Input::Ints(&[0]), Input::Ints(&[-1])],
            &[],
        )?;
        let grouped_shape = op.onnx(
            "Concat",
            &[
                (&prefix).into(),
                Input::Ints(&[self.groups as i64, self.per_group as i64]),
            ],
            &[("axis", Attribute::Int(0))],
        )?;
        let grouped = op.onnx(
            "Reshape",
            &[(&combined).into(), (&grouped_shape).into()],
            &[("allowzero", Attribute::Int(1))],
        )?;
        let parts = slice_last_known(op, &grouped, &self.widths)?;
        parts
            .into_iter()
            .zip(&self.widths)
            .map(|(part, &width)| {
                let extent = self
                    .groups
                    .checked_mul(width)
                    .and_then(|n| i64::try_from(n).ok())
                    .ok_or_else(|| invalid("validated grouped field extent exceeds INT64"))?;
                let flat_shape = op.onnx(
                    "Concat",
                    &[(&prefix).into(), Input::Ints(&[extent])],
                    &[("axis", Attribute::Int(0))],
                )?;
                op.onnx(
                    "Reshape",
                    &[(&part).into(), (&flat_shape).into()],
                    &[("allowzero", Attribute::Int(1))],
                )
            })
            .collect()
    }
}

/// Split a known final activation extent; all leading dimensions are retained.
/// Checks the input's graph ownership before emitting any graph operations.
pub fn split_last(op: &mut OpBuilder<'_>, value: &Value, widths: &[usize]) -> Result<Vec<Value>> {
    let info = op
        .type_info(value)?
        .ok_or_else(|| invalid("activation split requires a declared rank and final extent"))?;
    let total = widths
        .iter()
        .try_fold(0usize, |a, &b| a.checked_add(b))
        .ok_or_else(|| invalid("activation split widths overflow usize"))?;
    let total =
        i64::try_from(total).map_err(|_| invalid("activation split total exceeds INT64"))?;
    if widths.is_empty()
        || widths.contains(&0)
        || info.rank() == 0
        || info.shape.last().and_then(|d| d.as_const()) != Some(total)
    {
        return Err(invalid(format!(
            "activation split requires positive widths summing to known final extent {total}; got {:?}",
            info.shape
        )));
    }
    slice_last_known(op, value, widths)
}

fn slice_last_known(op: &mut OpBuilder<'_>, value: &Value, widths: &[usize]) -> Result<Vec<Value>> {
    let mut start = 0i64;
    widths
        .iter()
        .map(|&width| {
            let end = start + width as i64;
            let result = op.onnx(
                "Slice",
                &[
                    value.into(),
                    Input::Ints(&[start]),
                    Input::Ints(&[end]),
                    Input::Ints(&[-1]),
                ],
                &[],
            );
            start = end;
            result
        })
        .collect()
}

/// A single projection whose output is [q0,gate0,q1,gate1,...] by head.
#[derive(Clone)]
pub struct HeadwiseGateProjection {
    combined: Linear,
    heads: usize,
    head_width: usize,
}
pub struct HeadwiseGateOutputs {
    pub query: Value,
    pub gate: Value,
}
impl HeadwiseGateProjection {
    pub fn new(combined: Linear, heads: usize, head_width: usize) -> Result<Self> {
        let extent = heads.checked_mul(head_width).and_then(|n| n.checked_mul(2));
        if heads == 0
            || head_width == 0
            || extent != Some(combined.output_width())
            || extent.is_none_or(|n| i64::try_from(n).is_err())
        {
            return Err(invalid(
                "headwise gate projection requires original output width 2*heads*head_width, positive dimensions fitting INT64",
            ));
        }
        Ok(Self {
            combined,
            heads,
            head_width,
        })
    }
}
impl Module for HeadwiseGateProjection {
    type Inputs = Value;
    type Outputs = HeadwiseGateOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Self::Outputs> {
        let info = op.type_info(&input)?.ok_or_else(|| {
            invalid("headwise gate projection requires known input rank and final width")
        })?;
        if info.rank() == 0
            || info.shape.last().and_then(|d| d.as_const())
                != Some(self.combined.input_width() as i64)
        {
            return Err(invalid(
                "headwise gate projection input final width differs from original matrix input width",
            ));
        }
        let output = self.combined.forward(op, input)?;
        let shape = op.shape(&output)?;
        let prefix = op.onnx(
            "Slice",
            &[(&shape).into(), Input::Ints(&[0]), Input::Ints(&[-1])],
            &[],
        )?;
        let shape = op.onnx(
            "Concat",
            &[
                (&prefix).into(),
                Input::Ints(&[self.heads as i64, (2 * self.head_width) as i64]),
            ],
            &[("axis", Attribute::Int(0))],
        )?;
        let reshaped = op.onnx(
            "Reshape",
            &[(&output).into(), (&shape).into()],
            &[("allowzero", Attribute::Int(1))],
        )?;
        let mut halves =
            slice_last_known(op, &reshaped, &[self.head_width, self.head_width])?.into_iter();
        Ok(HeadwiseGateOutputs {
            query: halves
                .next()
                .ok_or_else(|| invalid("missing projected query half"))?,
            gate: halves
                .next()
                .ok_or_else(|| invalid("missing projected gate half"))?,
        })
    }
}
