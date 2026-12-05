//! One full count mask supplies query ranks, packed segment starts and mapping.
use super::{CompressionCountLayout, invalid};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
};
use onnx_runtime_ir::{Attribute, DataType, TensorData};
pub struct CompressionQueryBoundaries {
    layout: CompressionCountLayout,
}
pub struct CompressionQueryInputs {
    pub scores: Value,
    pub boundary_counts: Value,
}
pub struct CompressionQueryOutputs {
    pub query_counts: Value,
    pub sequence_starts: Value,
    pub full_boundaries: Value,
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
fn tail(op: &mut OpBuilder<'_>, value: &Value, length: &Value) -> Result<Value> {
    // Use actual right endpoint instead of -S: when S=0, -0 would
    // incorrectly select the entire history rather than an empty query.
    let shape = op.shape(value)?;
    let end = op.onnx(
        "Gather",
        &[(&shape).into(), Input::Ints(&[1])],
        &[("axis", Attribute::Int(0))],
    )?;
    let start = op.sub(&end, length)?;
    op.onnx(
        "Slice",
        &[
            value.into(),
            (&start).into(),
            (&end).into(),
            Input::Ints(&[1]),
        ],
        &[],
    )
}
impl CompressionQueryBoundaries {
    pub fn new(layout: CompressionCountLayout) -> Self {
        Self { layout }
    }
}
impl Module for CompressionQueryBoundaries {
    type Inputs = CompressionQueryInputs;
    type Outputs = CompressionQueryOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Self::Outputs> {
        let scores = op.type_info(&input.scores)?.cloned();
        let counts = op.type_info(&input.boundary_counts)?.cloned();
        let (Some(scores), Some(counts)) = (scores, counts) else {
            return Err(invalid(
                "compression query boundaries require actual scores/counts rank contracts",
            ));
        };
        if scores.dtype != DataType::Float32
            || scores.rank() != 3
            || scores.shape[1].as_const() == Some(0)
            || counts.dtype != DataType::Int64
        {
            return Err(invalid(
                "compression boundaries expects F32 scores[B,positive_queries,pools] and full INT64 count mask",
            ));
        }
        let count_axis = match self.layout {
            CompressionCountLayout::Batched
                if counts.rank() == 2 && counts.shape[0] == scores.shape[0] =>
            {
                1
            }
            CompressionCountLayout::Packed
                if counts.rank() == 1 && scores.shape[0].as_const() == Some(1) =>
            {
                0
            }
            _ => {
                return Err(invalid(
                    "compression boundaries count layout must match scores batch; packed rank1 has B=1",
                ));
            }
        };
        if let (Some(l), Some(s)) = (
            counts.shape[count_axis].as_const(),
            scores.shape[1].as_const(),
        ) && l <= s
        {
            return Err(invalid(
                "full compression boundary mask needs at least queries+1 entries",
            ));
        }
        let full = if self.layout == CompressionCountLayout::Packed {
            op.onnx(
                "Unsqueeze",
                &[(&input.boundary_counts).into(), Input::Ints(&[0])],
                &[],
            )?
        } else {
            input.boundary_counts
        };
        let next = op.onnx(
            "Slice",
            &[
                (&full).into(),
                Input::Ints(&[1]),
                Input::Ints(&[i64::MAX]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let previous = op.onnx(
            "Slice",
            &[
                (&full).into(),
                Input::Ints(&[0]),
                Input::Ints(&[-1]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let increments = op.sub(&next, &previous)?;
        let jumps = op.onnx("Greater", &[(&increments).into(), Input::I64(1)], &[])?;
        let minus_one = op.onnx("Sub", &[(&next).into(), Input::I64(1)], &[])?;
        let markers = op.onnx(
            "Where",
            &[(&jumps).into(), (&minus_one).into(), Input::I64(0)],
            &[],
        )?;
        // Exact monotonic prefix-max without an O(queries²) triangular comparison.
        // Count values are bounded real context ranks, not sparse tokenizer IDs.
        let maximum = op.onnx(
            "ReduceMax",
            &[(&next).into()],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let maximum = op.onnx("Max", &[(&maximum).into(), Input::I64(0)], &[])?;
        let width = op.onnx("Add", &[(&maximum).into(), Input::I64(1)], &[])?;
        let width = op.onnx("Unsqueeze", &[(&width).into(), Input::Ints(&[0])], &[])?;
        let full_shape = op.shape(&full)?;
        let batch = op.onnx(
            "Gather",
            &[(&full_shape).into(), Input::Ints(&[0])],
            &[("axis", Attribute::Int(0))],
        )?;
        let histogram_shape = op.onnx(
            "Concat",
            &[(&batch).into(), (&width).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let empty = fill(op, &histogram_shape, 0)?;
        let updates = op.cast(&jumps, DataType::Int64)?;
        let histogram = op.onnx(
            "ScatterElements",
            &[(&empty).into(), (&markers).into(), (&updates).into()],
            &[
                ("axis", Attribute::Int(1)),
                ("reduction", Attribute::String(b"add".to_vec())),
            ],
        )?;
        let ordinal_by_rank = op.onnx("CumSum", &[(&histogram).into(), Input::I64(1)], &[])?;
        let nonnegative = op.onnx("Max", &[(&next).into(), Input::I64(0)], &[])?;
        let ordinal = op.onnx(
            "GatherElements",
            &[(&ordinal_by_rank).into(), (&nonnegative).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let start_table = fill(op, &full_shape, 0)?;
        let start_table = op.onnx(
            "ScatterElements",
            &[(&start_table).into(), (&ordinal).into(), (&markers).into()],
            &[
                ("axis", Attribute::Int(1)),
                ("reduction", Attribute::String(b"add".to_vec())),
            ],
        )?;
        let starts = op.onnx(
            "GatherElements",
            &[(&start_table).into(), (&ordinal).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let score_shape = op.shape(&input.scores)?;
        let queries = op.onnx(
            "Gather",
            &[(&score_shape).into(), Input::Ints(&[1])],
            &[("axis", Attribute::Int(0))],
        )?;
        // The module's valid full-boundary contract requires at least S+1
        // entries. Materialize that actual B,S shape on the sliced values:
        // this is an identity for valid masks and a runtime element-count
        // check for a too-short dynamic mask, not a guessed Slice annotation.
        let query_shape = op.onnx(
            "Slice",
            &[(&score_shape).into(), Input::Ints(&[0]), Input::Ints(&[2])],
            &[],
        )?;
        let increments = tail(op, &increments, &queries)?;
        let increments = op.reshape(&increments, &query_shape)?;
        let counts = tail(op, &next, &queries)?;
        let counts = op.reshape(&counts, &query_shape)?;
        let starts = tail(op, &starts, &queries)?;
        let starts = op.reshape(&starts, &query_shape)?;
        let valid = op.onnx("Greater", &[(&increments).into(), Input::I64(0)], &[])?;
        let counts = op.onnx(
            "Where",
            &[(&valid).into(), (&counts).into(), Input::I64(0)],
            &[],
        )?;
        Ok(CompressionQueryOutputs {
            query_counts: counts,
            sequence_starts: starts,
            full_boundaries: full,
        })
    }
}
