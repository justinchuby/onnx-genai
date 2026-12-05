//! Exact upper-bound rank lookup using a boundary histogram and prefix sum.
//! Caller supplies monotonic compression-mask boundaries from its admitted
//! context. Storage costs O(batch * (global_max - global_min + 1)), including
//! gaps; canonical numeric allocation admission remains responsible for it.
use crate::{
    MobiusError, Result,
    builder::{Input, Module, OpBuilder, Value},
};
use onnx_runtime_ir::{Attribute, DataType, TensorData};

pub struct RankToPhysical;
pub struct RankToPhysicalInputs {
    /// INT64 [B,S,W], including negative and unavailable ranks unchanged.
    pub selected_ranks: Value,
    /// INT64 [B,T+1], nonempty monotonic boundary rows. Count span and its
    /// differences must fit INT64, as guaranteed by the compression mask producer.
    pub boundary_counts: Value,
}
fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("rank-to-physical mapping: {message}"))
}
fn unsqueeze(op: &mut OpBuilder<'_>, value: &Value) -> Result<Value> {
    op.onnx("Unsqueeze", &[value.into(), Input::Ints(&[0])], &[])
}
fn fill(op: &mut OpBuilder<'_>, shape: &Value, value: i64) -> Result<Value> {
    op.onnx(
        "ConstantOfShape",
        &[shape.into()],
        &[(
            "value",
            Attribute::Tensor(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                value.to_le_bytes().to_vec(),
            )),
        )],
    )
}
fn reshape(op: &mut OpBuilder<'_>, value: &Value, shape: &Value) -> Result<Value> {
    op.onnx(
        "Reshape",
        &[value.into(), shape.into()],
        &[("allowzero", Attribute::Int(1))],
    )
}
impl Module for RankToPhysical {
    type Inputs = RankToPhysicalInputs;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Value> {
        // Both origins precede even validation-dependent constants or Shape nodes.
        let ranks = op.type_info(&input.selected_ranks)?.cloned();
        let counts = op.type_info(&input.boundary_counts)?.cloned();
        let (Some(ranks), Some(counts)) = (ranks, counts) else {
            return Err(invalid(
                "declare known INT64 ranks[B,S,W] and nonempty boundaries[B,T+1] contracts",
            ));
        };
        if ranks.dtype != DataType::Int64
            || counts.dtype != DataType::Int64
            || ranks.rank() != 3
            || counts.rank() != 2
            || ranks.shape[0] != counts.shape[0]
            || counts.shape.iter().any(|d| d.as_const() == Some(0))
        {
            return Err(invalid(
                "supply INT64 ranks[B,S,W] and boundaries[B,T+1] with matching batch, nonempty batch and at least one boundary; symbolic dimensions retain the same producer contract",
            ));
        }
        let minimum = op.onnx(
            "ReduceMin",
            &[(&input.boundary_counts).into()],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let maximum = op.onnx(
            "ReduceMax",
            &[(&input.boundary_counts).into()],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let span = op.sub(&maximum, &minimum)?;
        let width = op.onnx("Add", &[(&span).into(), Input::I64(1)], &[])?;
        let count_shape = op.shape(&input.boundary_counts)?;
        let batch = op.onnx(
            "Gather",
            &[(&count_shape).into(), Input::I64(0)],
            &[("axis", Attribute::Int(0))],
        )?;
        let batch = unsqueeze(op, &batch)?;
        let width = unsqueeze(op, &width)?;
        let table_shape = op.onnx(
            "Concat",
            &[(&batch).into(), (&width).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let empty = fill(op, &table_shape, 0)?;
        let ones = fill(op, &count_shape, 1)?;
        let positions = op.sub(&input.boundary_counts, &minimum)?;
        let histogram = op.onnx(
            "ScatterElements",
            &[(&empty).into(), (&positions).into(), (&ones).into()],
            &[
                ("axis", Attribute::Int(1)),
                ("reduction", Attribute::String(b"add".to_vec())),
            ],
        )?;
        let cumulative = op.onnx("CumSum", &[(&histogram).into(), Input::I64(1)], &[])?;
        // Flatten only queries and selection width; explicit allowzero preserves
        // empty S or W, without ambiguous inferred dimensions or copied zeros.
        let rank_shape = op.shape(&input.selected_ranks)?;
        let queries = op.onnx(
            "Gather",
            &[(&rank_shape).into(), Input::I64(1)],
            &[("axis", Attribute::Int(0))],
        )?;
        let selections = op.onnx(
            "Gather",
            &[(&rank_shape).into(), Input::I64(2)],
            &[("axis", Attribute::Int(0))],
        )?;
        let length = op.mul(&queries, &selections)?;
        let length = unsqueeze(op, &length)?;
        let flat_shape = op.onnx(
            "Concat",
            &[(&batch).into(), (&length).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let flat = reshape(op, &input.selected_ranks, &flat_shape)?;
        // Clamp before subtraction so extreme unavailable ranks cannot overflow
        // rank - global_min. Producer guarantees the actual boundary span fits.
        let clamped = op.onnx("Max", &[(&flat).into(), (&minimum).into()], &[])?;
        let clamped = op.onnx("Min", &[(&clamped).into(), (&maximum).into()], &[])?;
        let indices = op.sub(&clamped, &minimum)?;
        let total = op.onnx(
            "GatherElements",
            &[(&cumulative).into(), (&indices).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let below = op.onnx("Less", &[(&flat).into(), (&minimum).into()], &[])?;
        let total = op.onnx(
            "Where",
            &[(&below).into(), Input::I64(0), (&total).into()],
            &[],
        )?;
        let boundary = op.onnx("Sub", &[(&total).into(), Input::I64(1)], &[])?;
        let prefix = op.onnx(
            "GatherND",
            &[(&input.boundary_counts).into(), Input::Ints(&[0, 0])],
            &[],
        )?;
        let physical = op.add(&boundary, &prefix)?;
        reshape(op, &physical, &rank_shape)
    }
}
