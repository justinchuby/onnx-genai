//! Exact count-boundary grouping with retained raw state, standard operators.
use super::{compute_dtype, invalid};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
};
use onnx_runtime_ir::{Attribute, DataType};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressionCountLayout {
    /// Full [B,L] counts; candidate capacity ceil(current S/G).
    Batched,
    /// Full [L] packed counts including negative capacity prefix; B must be 1.
    Packed,
}
#[derive(Clone)]
pub struct CompressionGroups {
    group_size: i64,
    width: i64,
    dtype: DataType,
    layout: CompressionCountLayout,
}
pub struct CompressionGroupsInputs {
    /// [B,S,D]; actual raw keys and original position cos/sin, not pooled keys.
    pub states: Value,
    /// Actual full right-aligned monotonic boundary counts, NOT query-only
    /// counts or rotary coordinates. Positive jumps reserve packed boundaries;
    /// negative prefix is retained for packed candidate capacity.
    pub boundary_counts: Value,
    /// [B,G,D], zero-padded retained unfinished raw group, initially all zero.
    pub past_tail: Value,
}
pub struct CompressionGroupsOutputs {
    /// [B,N,G,D], zero-padded candidates, including unfinished/unused pools.
    pub groups: Value,
    /// [B,G,D], selected by completed_groups; raw key+cos+sin preserved.
    pub tail: Value,
    /// [B,1] floor(boundary at query START/G); cache overwrite origin.
    pub past_groups: Value,
    /// [B,1] floor(end/G)-past_groups, not candidate allocation length.
    pub completed_groups: Value,
}
fn concat(op: &mut OpBuilder<'_>, values: &[&Value]) -> Result<Value> {
    let inputs = values.iter().map(|v| Input::Value(v)).collect::<Vec<_>>();
    op.onnx("Concat", &inputs, &[("axis", Attribute::Int(0))])
}
fn shape_dim(op: &mut OpBuilder<'_>, shape: &Value, index: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[shape.into(), Input::Ints(&[index])],
        &[("axis", Attribute::Int(0))],
    )
}
fn slice(
    op: &mut OpBuilder<'_>,
    value: &Value,
    start: &Value,
    end: i64,
    axis: i64,
) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            value.into(),
            start.into(),
            Input::Ints(&[end]),
            Input::Ints(&[axis]),
        ],
        &[],
    )
}
fn unsqueeze(op: &mut OpBuilder<'_>, value: &Value, axes: &[i64]) -> Result<Value> {
    op.onnx("Unsqueeze", &[value.into(), Input::Ints(axes)], &[])
}
impl CompressionGroups {
    pub fn new(
        group_size: usize,
        state_width: usize,
        dtype: DataType,
        layout: CompressionCountLayout,
    ) -> Result<Self> {
        compute_dtype(dtype)?;
        let group_size = i64::try_from(group_size)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("compression group size must be positive and fit INT64"))?;
        let width = i64::try_from(state_width)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("compression raw-state width must be positive and fit INT64"))?;
        Ok(Self {
            group_size,
            width,
            dtype,
            layout,
        })
    }
}
impl Module for CompressionGroups {
    type Inputs = CompressionGroupsInputs;
    type Outputs = CompressionGroupsOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Self::Outputs> {
        self.forward_with_count_window(op, input, false)
    }
}
impl CompressionGroups {
    // A query window contains exactly the boundaries before and after the
    // supplied token rows. Public masked callers supply their full table.
    pub(super) fn forward_with_count_window(
        &self,
        op: &mut OpBuilder<'_>,
        input: CompressionGroupsInputs,
        query_window: bool,
    ) -> Result<CompressionGroupsOutputs> {
        let states = op.type_info(&input.states)?.cloned();
        let counts = op.type_info(&input.boundary_counts)?.cloned();
        let tail = op.type_info(&input.past_tail)?.cloned();
        let (Some(states), Some(counts), Some(tail)) = (states, counts, tail) else {
            return Err(invalid(
                "compression groups needs actual states/counts/tail rank and dtype contracts",
            ));
        };
        if states.dtype != self.dtype
            || states.rank() != 3
            || states.shape[2].as_const() != Some(self.width)
            || tail.dtype != self.dtype
            || tail.rank() != 3
            || tail.shape[0] != states.shape[0]
            || tail.shape[1].as_const() != Some(self.group_size)
            || tail.shape[2].as_const() != Some(self.width)
            || counts.dtype != DataType::Int64
        {
            return Err(invalid(
                "compression groups expects configured dtype states[B,S,D] and raw tail[B,G,D], with INT64 full boundary counts",
            ));
        }
        let length_axis = match self.layout {
            CompressionCountLayout::Batched
                if counts.rank() == 2 && counts.shape[0] == states.shape[0] =>
            {
                1
            }
            CompressionCountLayout::Packed
                if counts.rank() == 1 && states.shape[0].as_const() == Some(1) =>
            {
                0
            }
            _ => {
                return Err(invalid(
                    "compression boundary layout requires full batched[B,L] or explicitly packed[L] with B=1; preserve negative packed capacity prefix",
                ));
            }
        };
        if let (Some(l), Some(s)) = (
            counts.shape[length_axis].as_const(),
            states.shape[1].as_const(),
        ) && l <= s
        {
            return Err(invalid(
                "compression full boundary counts must contain at least current sequence length + 1 entries",
            ));
        }
        if query_window && self.layout != CompressionCountLayout::Batched {
            return Err(invalid("query-window boundaries require batched counts"));
        }
        // The count producer owns monotonic bounded context facts: the last S+1
        // entries start nonnegative, slots fit the declared full mask capacity,
        // and all differences/products fit INT64. These are count semantics,
        // not assumptions inferred from model names or position IDs.
        let state_shape = op.onnx("Shape", &[(&input.states).into()], &[])?;
        let batch = shape_dim(op, &state_shape, 0)?;
        let time = shape_dim(op, &state_shape, 1)?;
        let width = shape_dim(op, &state_shape, 2)?;
        let counts_shape = op.onnx("Shape", &[(&input.boundary_counts).into()], &[])?;
        let full_len = shape_dim(op, &counts_shape, length_axis as i64)?;
        let counts = if query_window {
            input.boundary_counts
        } else {
            let window_len = op.onnx("Add", &[(&time).into(), Input::I64(1)], &[])?;
            let query_start = op.sub(&full_len, &window_len)?;
            slice(op, &input.boundary_counts, &query_start, i64::MAX, -1)?
        };
        let counts = if self.layout == CompressionCountLayout::Packed {
            unsqueeze(op, &counts, &[0])?
        } else {
            counts
        };
        let start = op.onnx(
            "Slice",
            &[
                (&counts).into(),
                Input::Ints(&[0]),
                Input::Ints(&[1]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let end = op.onnx(
            "Slice",
            &[
                (&counts).into(),
                Input::Ints(&[-1]),
                Input::Ints(&[i64::MAX]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let past_groups = op.onnx("Div", &[(&start).into(), Input::I64(self.group_size)], &[])?;
        let last_groups = op.onnx("Div", &[(&end).into(), Input::I64(self.group_size)], &[])?;
        let completed_groups = op.sub(&last_groups, &past_groups)?;
        let candidate_length = if self.layout == CompressionCountLayout::Packed {
            op.onnx("Sub", &[(&full_len).into(), Input::I64(1)], &[])?
        } else {
            time
        };
        let rounded = op.onnx(
            "Add",
            &[(&candidate_length).into(), Input::I64(self.group_size - 1)],
            &[],
        )?;
        let candidates = op.onnx(
            "Div",
            &[(&rounded).into(), Input::I64(self.group_size)],
            &[],
        )?;
        let padding = op.onnx(
            "Mul",
            &[(&candidates).into(), Input::I64(self.group_size)],
            &[],
        )?;
        let padding_shape = concat(op, &[&batch, &padding, &width])?;
        let zero = op.onnx("ConstantOfShape", &[(&padding_shape).into()], &[])?;
        let zero = op.cast(&zero, self.dtype)?;
        let window = op.onnx(
            "Concat",
            &[(&input.past_tail).into(), (&zero).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let next = op.onnx(
            "Slice",
            &[
                (&counts).into(),
                Input::Ints(&[1]),
                Input::Ints(&[i64::MAX]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let previous = op.onnx(
            "Slice",
            &[
                (&counts).into(),
                Input::Ints(&[0]),
                Input::Ints(&[-1]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let valid = op.onnx("Greater", &[(&next).into(), (&previous).into()], &[])?;
        let valid = unsqueeze(op, &valid, &[2])?;
        let zero_scalar = op.onnx(
            "Cast",
            &[Input::F32(0.)],
            &[("to", Attribute::Int(i64::from(self.dtype.to_onnx())))],
        )?;
        let updates = op.onnx(
            "Where",
            &[
                (&valid).into(),
                (&input.states).into(),
                (&zero_scalar).into(),
            ],
            &[],
        )?;
        let origin = op.onnx(
            "Mul",
            &[(&past_groups).into(), Input::I64(self.group_size)],
            &[],
        )?;
        let slots = op.sub(&next, &origin)?;
        let slots = op.onnx("Sub", &[(&slots).into(), Input::I64(1)], &[])?;
        let slots = op.onnx("Max", &[(&slots).into(), Input::I64(0)], &[])?;
        let slots = unsqueeze(op, &slots, &[2])?;
        let slots = op.onnx("Expand", &[(&slots).into(), (&state_shape).into()], &[])?;
        let window = op.onnx(
            "ScatterElements",
            &[(&window).into(), (&slots).into(), (&updates).into()],
            &[
                ("axis", Attribute::Int(1)),
                ("reduction", Attribute::String(b"add".to_vec())),
            ],
        )?;
        let groups_plus_one = op.onnx("Add", &[(&candidates).into(), Input::I64(1)], &[])?;
        let group = op.onnx("Identity", &[Input::Ints(&[self.group_size])], &[])?;
        let group_shape = concat(op, &[&batch, &groups_plus_one, &group, &width])?;
        let groups = op.onnx(
            "Reshape",
            &[(&window).into(), (&group_shape).into()],
            &[("allowzero", Attribute::Int(1))],
        )?;
        let tail = if states.shape[0].as_const() == Some(1) && self.dtype == DataType::Float32 {
            // A single batch has one group index for the entire raw tail.
            let index = op.onnx(
                "Squeeze",
                &[(&completed_groups).into(), Input::Ints(&[0])],
                &[],
            )?;
            op.onnx(
                "Gather",
                &[(&groups).into(), (&index).into()],
                &[("axis", Attribute::Int(1))],
            )?
        } else {
            let tail_indices = unsqueeze(op, &completed_groups, &[2, 3])?;
            let one = op.onnx("Identity", &[Input::Ints(&[1])], &[])?;
            let tail_shape = concat(op, &[&batch, &one, &group, &width])?;
            let tail_indices = op.onnx(
                "Expand",
                &[(&tail_indices).into(), (&tail_shape).into()],
                &[],
            )?;
            op.onnx(
                "GatherElements",
                &[(&groups).into(), (&tail_indices).into()],
                &[("axis", Attribute::Int(1))],
            )?
        };
        let tail = op.onnx("Squeeze", &[(&tail).into(), Input::Ints(&[1])], &[])?;
        let groups = op.onnx(
            "Slice",
            &[
                (&groups).into(),
                Input::Ints(&[0]),
                Input::Ints(&[-1]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        Ok(CompressionGroupsOutputs {
            groups,
            tail,
            past_groups,
            completed_groups,
        })
    }
}
