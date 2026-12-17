//! Causal top-k compression groups expressed with standard ONNX operators.
//! Counts are valid-token ranks, independent of rotary position coordinates.
use crate::{
    MobiusError, Result,
    builder::{Input, Module, OpBuilder, Value},
};
use onnx_runtime_ir::{Attribute, DataType, TensorData};

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("causal grouped selection: {message}"))
}

pub struct GroupedCausalSelection {
    group_size: i64,
    budget: i64,
}
pub struct GroupSelectionInputs {
    /// [batch, queries, candidate_groups], before causal masking. Ranking uses
    /// ONNX TopK semantics; ties and NaNs are not promised to reproduce a
    /// particular PyTorch backend's nondeterministic choice of indices.
    pub scores: Value,
    /// [batch, queries], cumulative valid-token counts at each query.
    pub query_counts: Value,
    /// [batch, queries], encoded packed-sequence starts from the count mask.
    pub sequence_starts: Value,
}
impl GroupedCausalSelection {
    pub fn new(group_size: usize, budget: usize) -> Result<Self> {
        let group_size = i64::try_from(group_size)
            .ok()
            .filter(|&size| size > 0)
            .ok_or_else(|| invalid("group size must be positive and fit INT64"))?;
        let budget = i64::try_from(budget).map_err(|_| invalid("token budget must fit INT64"))?;
        budget
            .checked_add(group_size - 1)
            .ok_or_else(|| invalid("token budget plus unfinished tail exceeds INT64"))?;
        Ok(Self { group_size, budget })
    }
}
fn unsqueeze(op: &mut OpBuilder<'_>, value: &Value, axis: i64) -> Result<Value> {
    op.onnx("Unsqueeze", &[value.into(), Input::Ints(&[axis])], &[])
}
fn range(op: &mut OpBuilder<'_>, end: i64) -> Result<Value> {
    op.onnx(
        "Range",
        &[Input::I64(0), Input::I64(end), Input::I64(1)],
        &[],
    )
}
fn pad_invalid(op: &mut OpBuilder<'_>, value: &Value, count: i64) -> Result<Value> {
    if count == 0 {
        return Ok(value.clone());
    }
    op.onnx(
        "Pad",
        &[
            value.into(),
            Input::Ints(&[0, 0, 0, 0, 0, count]),
            Input::I64(-1),
        ],
        &[],
    )
}
impl Module for GroupedCausalSelection {
    type Inputs = GroupSelectionInputs;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Value> {
        // Check all origins before emitting any constants or operations.
        let scores = op.type_info(&input.scores)?.cloned();
        let counts = op.type_info(&input.query_counts)?.cloned();
        let starts = op.type_info(&input.sequence_starts)?.cloned();
        let Some(scores) = scores else {
            return Err(invalid("scores require a known FLOAT rank-3 contract"));
        };
        let Some(counts) = counts else {
            return Err(invalid(
                "query counts require a known INT64 rank-2 contract",
            ));
        };
        let Some(starts) = starts else {
            return Err(invalid(
                "sequence starts require a known INT64 rank-2 contract",
            ));
        };
        if scores.dtype != DataType::Float32
            || scores.rank() != 3
            || counts.dtype != DataType::Int64
            || counts.rank() != 2
            || starts.dtype != DataType::Int64
            || starts.rank() != 2
            || scores.shape[..2] != counts.shape
            || starts.shape != counts.shape
        {
            return Err(invalid(
                "supply FLOAT scores[B,S,G] and INT64 count/start tensors[B,S] with the same batch/query dimensions",
            ));
        }
        let query_counts = unsqueeze(op, &input.query_counts, -1)?;
        let starts = unsqueeze(op, &input.sequence_starts, -1)?;
        let complete = op.onnx(
            "Div",
            &[(&query_counts).into(), Input::I64(self.group_size)],
            &[],
        )?;
        let first = op.onnx("Div", &[(&starts).into(), Input::I64(self.group_size)], &[])?;
        let group_budget = self.budget / self.group_size;
        let ranks = if group_budget == 0 {
            let prefix = op.shape(&input.query_counts)?;
            let shape = op.onnx(
                "Concat",
                &[(&prefix).into(), Input::Ints(&[self.budget])],
                &[("axis", Attribute::Int(0))],
            )?;
            op.onnx(
                "ConstantOfShape",
                &[(&shape).into()],
                &[(
                    "value",
                    Attribute::Tensor(TensorData::from_raw(
                        DataType::Int64,
                        vec![1],
                        (-1i64).to_le_bytes().to_vec(),
                    )),
                )],
            )?
        } else {
            let shape = op.shape(&input.scores)?;
            let length = op.onnx(
                "Gather",
                &[(&shape).into(), Input::I64(2)],
                &[("axis", Attribute::Int(0))],
            )?;
            let candidates = op.onnx(
                "Range",
                &[Input::I64(0), (&length).into(), Input::I64(1)],
                &[],
            )?;
            let after_start = op.onnx(
                "GreaterOrEqual",
                &[(&candidates).into(), (&first).into()],
                &[],
            )?;
            let before_end = op.onnx("Less", &[(&candidates).into(), (&complete).into()], &[])?;
            let valid = op.onnx("And", &[(&after_start).into(), (&before_end).into()], &[])?;
            let masked = op.onnx(
                "Where",
                &[
                    (&valid).into(),
                    (&input.scores).into(),
                    Input::F32(f32::NEG_INFINITY),
                ],
                &[],
            )?;
            // Keep TopK legal even for an empty candidate axis. With a
            // known width, retain at least one constant suffix entry so a
            // backend can recognize masked scores without padding by K.
            let padding = scores.shape[2]
                .as_const()
                .map_or(group_budget, |width| (group_budget - width).max(1));
            let padded = op.onnx(
                "Pad",
                &[
                    (&masked).into(),
                    Input::Ints(&[0, 0, 0, 0, 0, padding]),
                    Input::F32(f32::NEG_INFINITY),
                ],
                &[],
            )?;
            let outputs = op.onnx_multi(
                "TopK",
                2,
                &[(&padded).into(), Input::Ints(&[group_budget])],
                &[
                    ("axis", Attribute::Int(-1)),
                    ("largest", Attribute::Int(1)),
                    ("sorted", Attribute::Int(1)),
                ],
            )?;
            let [values, ids]: [Value; 2] = outputs
                .try_into()
                .map_err(|_| invalid("canonical TopK must return scores and indices"))?;
            let masked = op.onnx(
                "Equal",
                &[(&values).into(), Input::F32(f32::NEG_INFINITY)],
                &[],
            )?;
            let ids = op.onnx(
                "Where",
                &[(&masked).into(), Input::I64(-1), (&ids).into()],
                &[],
            )?;
            let ids = unsqueeze(op, &ids, -1)?;
            let base = op.onnx("Mul", &[(&ids).into(), Input::I64(self.group_size)], &[])?;
            let offsets = range(op, self.group_size)?;
            let expanded = op.add(&base, &offsets)?;
            let expanded = op.onnx("Max", &[(&expanded).into(), Input::I64(-1)], &[])?;
            let expanded = op.reshape_to(&expanded, &[0, 0, group_budget * self.group_size])?;
            pad_invalid(op, &expanded, self.budget % self.group_size)?
        };
        let tail_base = op.onnx(
            "Mul",
            &[(&complete).into(), Input::I64(self.group_size)],
            &[],
        )?;
        let offsets = range(op, self.group_size - 1)?;
        let tail = op.add(&tail_base, &offsets)?;
        let valid = op.onnx("Less", &[(&tail).into(), (&query_counts).into()], &[])?;
        let tail = op.onnx(
            "Where",
            &[(&valid).into(), (&tail).into(), Input::I64(-1)],
            &[],
        )?;
        op.onnx(
            "Concat",
            &[(&ranks).into(), (&tail).into()],
            &[("axis", Attribute::Int(-1))],
        )
    }
}
