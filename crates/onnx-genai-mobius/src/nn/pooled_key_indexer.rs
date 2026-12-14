//! Original-projection pooled key scoring, explicit raw and pooled tensor state.
use super::{
    CompressionCountLayout, CompressionGroups, CompressionGroupsInputs, GroupedRmsNorm, Linear,
    ScaleConvention, compute_dtype, invalid,
};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use onnx_runtime_ir::{Attribute, DataType};
pub enum IndexProjectionWeights {
    Separate { query: Parameter, key: Parameter },
    Concatenated(Parameter),
}
#[derive(Clone)]
enum Projection {
    Separate(Linear, Linear),
    Concatenated(Linear),
}
pub struct PooledKeyIndexerWeights {
    pub projection: IndexProjectionWeights,
    pub query_norm: Parameter,
    pub key_norm: Parameter,
}
#[derive(Clone, Copy, Debug)]
pub struct PooledKeyIndexerConfig {
    pub hidden: usize,
    pub query_heads: usize,
    pub head_width: usize,
    pub rotary_width: usize,
    pub group_size: usize,
    pub dtype: DataType,
    pub norm_epsilon: f32,
    pub count_layout: CompressionCountLayout,
}
#[derive(Clone)]
pub struct PooledKeyIndexer {
    config: PooledKeyIndexerConfig,
    projection: Projection,
    query_norm: GroupedRmsNorm,
    key_norm: GroupedRmsNorm,
    grouping: CompressionGroups,
    q_width: usize,
    raw_width: usize,
}
pub struct PooledKeyIndexerInputs {
    pub hidden: Value,
    /// Actual declared mRoPE producer outputs, not valid-count-derived positions.
    pub cos: Value,
    pub sin: Value,
    pub boundary_counts: Value,
    /// Raw unnormalized key+original cos+sin [B,G,D+2R]. Initially zero.
    pub tail: Value,
    /// Actual old pooled key table [B,P,D], P may be0 on first invocation.
    pub pooled_keys: Value,
}
pub struct PooledKeyIndexerOutputs {
    /// F32 [B,S,Pnew], sum_h ReLU(q_h dot k), divided by sqrt(D).
    pub scores: Value,
    pub pooled_keys: Value,
    pub tail: Value,
    /// Real raw candidate groups; caller may retain these for speculation rewind.
    pub raw_groups: Value,
    /// Unnormalized per-token key + cos + sin `[B, S, D+2R]` before grouping.
    pub raw_states: Value,
    pub past_groups: Value,
    pub completed_groups: Value,
}
fn slice(op: &mut OpBuilder<'_>, x: &Value, start: i64, end: i64, axis: i64) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            x.into(),
            Input::Ints(&[start]),
            Input::Ints(&[end]),
            Input::Ints(&[axis]),
        ],
        &[],
    )
}
fn unsqueeze(op: &mut OpBuilder<'_>, x: &Value, axis: i64) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(&[axis])], &[])
}
fn dim(op: &mut OpBuilder<'_>, shape: &Value, index: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[shape.into(), Input::Ints(&[index])],
        &[("axis", Attribute::Int(0))],
    )
}
fn cat_shape(op: &mut OpBuilder<'_>, values: &[&Value]) -> Result<Value> {
    let inputs = values.iter().map(|v| Input::Value(v)).collect::<Vec<_>>();
    op.onnx("Concat", &inputs, &[("axis", Attribute::Int(0))])
}
impl PooledKeyIndexer {
    pub fn group_size(&self) -> usize {
        self.config.group_size
    }
    pub fn count_layout(&self) -> CompressionCountLayout {
        self.config.count_layout
    }
    pub fn new(config: PooledKeyIndexerConfig, weights: PooledKeyIndexerWeights) -> Result<Self> {
        compute_dtype(config.dtype)?;
        let q_width = config
            .query_heads
            .checked_mul(config.head_width)
            .filter(|&v| v > 0 && i64::try_from(v).is_ok())
            .ok_or_else(|| {
                invalid("pooled indexer requires positive representable query-head geometry")
            })?;
        let raw_width = config
            .rotary_width
            .checked_mul(2)
            .and_then(|r| r.checked_add(config.head_width))
            .filter(|&v| i64::try_from(v).is_ok())
            .ok_or_else(|| invalid("pooled indexer raw key/rotary width overflow"))?;
        if config.hidden == 0
            || i64::try_from(config.hidden).is_err()
            || config.rotary_width == 0
            || !config.rotary_width.is_multiple_of(2)
            || config.rotary_width > config.head_width
        {
            return Err(invalid(
                "pooled indexer needs positive hidden width and positive even rotary width no larger than head width",
            ));
        }
        let pair_width = q_width
            .checked_add(config.head_width)
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(|| invalid("pooled indexer combined projection width overflow"))?;
        let linear = |parameter: Parameter, width| -> Result<Linear> {
            let value = Linear::new(parameter, None, config.dtype)?;
            if value.input_width() != config.hidden || value.output_width() != width {
                return Err(invalid(format!(
                    "pooled indexer projection needs actual [{width},{}] weight geometry",
                    config.hidden
                )));
            }
            Ok(value)
        };
        let projection = match weights.projection {
            IndexProjectionWeights::Separate { query, key } => {
                Projection::Separate(linear(query, q_width)?, linear(key, config.head_width)?)
            }
            IndexProjectionWeights::Concatenated(p) => {
                Projection::Concatenated(linear(p, pair_width)?)
            }
        };
        for p in [&weights.query_norm, &weights.key_norm] {
            if p.binding().logical_shape != [config.head_width] {
                return Err(invalid(
                    "pooled indexer effective RMS scales must match one actual head width",
                ));
            }
        }
        let query_norm = GroupedRmsNorm::new(
            weights.query_norm,
            config.head_width,
            config.norm_epsilon,
            ScaleConvention::Effective,
        )?;
        let key_norm = GroupedRmsNorm::new(
            weights.key_norm,
            config.head_width,
            config.norm_epsilon,
            ScaleConvention::Effective,
        )?;
        let grouping = CompressionGroups::new(
            config.group_size,
            raw_width,
            config.dtype,
            config.count_layout,
        )?;
        Ok(Self {
            config,
            projection,
            query_norm,
            key_norm,
            grouping,
            q_width,
            raw_width,
        })
    }
    // x[B,S,heads,D]; cos/sin[B,S,R]. Operations intentionally keep
    // configured dtype, preserving original multiply/add rounding stages.
    fn rotary(&self, op: &mut OpBuilder<'_>, x: &Value, cos: &Value, sin: &Value) -> Result<Value> {
        let r = self.config.rotary_width as i64;
        let rotating = slice(op, x, 0, r, -1)?;
        let left = slice(op, &rotating, 0, r / 2, -1)?;
        let right = slice(op, &rotating, r / 2, r, -1)?;
        let negative = op.unary("Neg", &right)?;
        let rotated = op.onnx(
            "Concat",
            &[(&negative).into(), (&left).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let cos = unsqueeze(op, cos, 2)?;
        let sin = unsqueeze(op, sin, 2)?;
        let a = op.mul(&rotating, &cos)?;
        let b = op.mul(&rotated, &sin)?;
        let rotary = op.add(&a, &b)?;
        if self.config.rotary_width == self.config.head_width {
            return Ok(rotary);
        }
        let rest = slice(op, x, r, self.config.head_width as i64, -1)?;
        op.onnx(
            "Concat",
            &[(&rotary).into(), (&rest).into()],
            &[("axis", Attribute::Int(-1))],
        )
    }
}
impl Module for PooledKeyIndexer {
    type Inputs = PooledKeyIndexerInputs;
    type Outputs = PooledKeyIndexerOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Self::Outputs> {
        self.forward_with_count_window(op, input, None, false)
    }
}
impl PooledKeyIndexer {
    // A contiguous decoder may supply only the query boundaries. Their last
    // entry still determines the total logical length of the growing pool.
    pub(super) fn forward_with_count_window(
        &self,
        op: &mut OpBuilder<'_>,
        input: PooledKeyIndexerInputs,
        logical_length: Option<&Value>,
        fixed_pool: bool,
    ) -> Result<PooledKeyIndexerOutputs> {
        let query_window = logical_length.is_some();
        if let Some(length) = logical_length
            && !op
                .type_info(length)?
                .is_some_and(|ty| ty.dtype == DataType::Int64 && ty.rank() == 0)
        {
            return Err(invalid(
                "query-window boundaries require a scalar INT64 logical length",
            ));
        }
        // Check all six origins before any graph mutation, including last old-state.
        let hidden = op.type_info(&input.hidden)?.cloned();
        let cos = op.type_info(&input.cos)?.cloned();
        let sin = op.type_info(&input.sin)?.cloned();
        let counts = op.type_info(&input.boundary_counts)?.cloned();
        let tail = op.type_info(&input.tail)?.cloned();
        let old = op.type_info(&input.pooled_keys)?.cloned();
        let (Some(hidden), Some(cos), Some(sin), Some(counts), Some(tail), Some(old)) =
            (hidden, cos, sin, counts, tail, old)
        else {
            return Err(invalid(
                "pooled indexer requires actual rank/type contracts for hidden, position cos/sin, full counts and both histories",
            ));
        };
        let narrow_pool_dtype = (fixed_pool
            && self.config.dtype == DataType::Float32
            && matches!(old.dtype, DataType::Float16 | DataType::Float8E4M3FN))
        .then_some(old.dtype);
        if hidden.dtype != self.config.dtype
            || hidden.rank() != 3
            || hidden.shape[2].as_const() != Some(self.config.hidden as i64)
            || cos.dtype != self.config.dtype
            || sin.dtype != self.config.dtype
            || cos.rank() != 3
            || cos.shape != sin.shape
            || cos.shape[1] != hidden.shape[1]
            || cos.shape[2].as_const() != Some(self.config.rotary_width as i64)
            || (cos.shape[0] != hidden.shape[0] && cos.shape[0].as_const() != Some(1))
            || (old.dtype != self.config.dtype && narrow_pool_dtype.is_none())
            || old.rank() != 3
            || old.shape[0] != hidden.shape[0]
            || old.shape[2].as_const() != Some(self.config.head_width as i64)
            || tail.dtype != self.config.dtype
            || tail.rank() != 3
            || tail.shape[0] != hidden.shape[0]
            || tail.shape[1].as_const() != Some(self.config.group_size as i64)
            || tail.shape[2].as_const() != Some(self.raw_width as i64)
        {
            return Err(invalid(format!(
                "pooled indexer expects configured dtype {:?} hidden[B,S,{}], actual cos/sin[B or1,S,{}], pooled[B,P,{}] and raw tail[B,{},{}]; got hidden={:?}{:?}, cos={:?}{:?}, sin={:?}{:?}, pooled={:?}{:?}, tail={:?}{:?}; preserve each input's actual batch/query axes and configured widths rather than equating independent unknown dimensions",
                self.config.dtype,
                self.config.hidden,
                self.config.rotary_width,
                self.config.head_width,
                self.config.group_size,
                self.raw_width,
                hidden.dtype,
                hidden.shape,
                cos.dtype,
                cos.shape,
                sin.dtype,
                sin.shape,
                old.dtype,
                old.shape,
                tail.dtype,
                tail.shape,
            )));
        }
        if hidden.shape[1].as_const() == Some(0) {
            return Err(invalid(
                "pooled indexer requires a nonempty actual query; do not advance/cache an empty generation chunk",
            ));
        }
        let count_axis = match self.config.count_layout {
            CompressionCountLayout::Batched
                if counts.dtype == DataType::Int64
                    && counts.rank() == 2
                    && counts.shape[0] == hidden.shape[0] =>
            {
                1
            }
            CompressionCountLayout::Packed
                if counts.dtype == DataType::Int64
                    && counts.rank() == 1
                    && hidden.shape[0].as_const() == Some(1) =>
            {
                0
            }
            _ => {
                return Err(invalid(
                    "pooled indexer requires declared full batched or packed boundary-count layout",
                ));
            }
        };
        if let (Some(l), Some(s)) = (
            counts.shape[count_axis].as_const(),
            hidden.shape[1].as_const(),
        ) && l <= s
        {
            return Err(invalid(
                "pooled indexer full boundary counts need at least S+1 entries",
            ));
        }
        let (q, k) = match &self.projection {
            Projection::Separate(q, k) => (
                q.forward(op, input.hidden.clone())?,
                k.forward(op, input.hidden.clone())?,
            ),
            Projection::Concatenated(linear) => {
                let combined = linear.forward(op, input.hidden.clone())?;
                (
                    slice(op, &combined, 0, self.q_width as i64, -1)?,
                    slice(
                        op,
                        &combined,
                        self.q_width as i64,
                        (self.q_width + self.config.head_width) as i64,
                        -1,
                    )?,
                )
            }
        };
        let q = op.reshape_to(
            &q,
            &[
                0,
                0,
                self.config.query_heads as i64,
                self.config.head_width as i64,
            ],
        )?;
        let q = self.query_norm.forward(op, q)?;
        let q = self.rotary(op, &q, &input.cos, &input.sin)?;
        // Broadcast actual position producer's singleton batch, preserving content.
        let shape = op.shape(&input.hidden)?;
        let batch = dim(op, &shape, 0)?;
        let time = dim(op, &shape, 1)?;
        let r = op.onnx(
            "Identity",
            &[Input::Ints(&[self.config.rotary_width as i64])],
            &[],
        )?;
        let position_shape = cat_shape(op, &[&batch, &time, &r])?;
        let cos = op.onnx(
            "Expand",
            &[(&input.cos).into(), (&position_shape).into()],
            &[],
        )?;
        let sin = op.onnx(
            "Expand",
            &[(&input.sin).into(), (&position_shape).into()],
            &[],
        )?;
        // A narrow index cache rounds raw keys before pooling. Keep
        // the adjacent position sine/cosine in their original compute dtype.
        let k = if let Some(target_dtype) = narrow_pool_dtype {
            let rounded = op.cast(&k, target_dtype)?;
            op.cast(&rounded, self.config.dtype)?
        } else {
            k
        };
        let raw = op.onnx(
            "Concat",
            &[(&k).into(), (&cos).into(), (&sin).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        if query_window
            && (self.config.count_layout != CompressionCountLayout::Batched
                || hidden.shape[0].as_const() != Some(1))
        {
            return Err(invalid(
                "query-window boundaries require a single batched sequence",
            ));
        }
        let grouped = self.grouping.forward_with_count_window(
            op,
            CompressionGroupsInputs {
                states: raw.clone(),
                boundary_counts: input.boundary_counts.clone(),
                past_tail: input.tail,
            },
            query_window,
        )?;
        let raw_keys = slice(op, &grouped.groups, 0, self.config.head_width as i64, -1)?;
        let keys32 = op.cast(&raw_keys, DataType::Float32)?;
        let mean = op.onnx(
            "ReduceMean",
            &[(&keys32).into(), Input::Ints(&[2])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let mean = op.cast(&mean, self.config.dtype)?;
        let mean = self.key_norm.forward(op, mean)?;
        let cos = slice(
            op,
            &grouped.groups,
            self.config.head_width as i64,
            (self.config.head_width + self.config.rotary_width) as i64,
            -1,
        )?;
        let sin = slice(
            op,
            &grouped.groups,
            (self.config.head_width + self.config.rotary_width) as i64,
            self.raw_width as i64,
            -1,
        )?;
        let cos = op.onnx(
            "Gather",
            &[(&cos).into(), Input::I64(0)],
            &[("axis", Attribute::Int(2))],
        )?;
        let sin = op.onnx(
            "Gather",
            &[(&sin).into(), Input::I64(0)],
            &[("axis", Attribute::Int(2))],
        )?;
        let keys = unsqueeze(op, &mean, 2)?;
        let keys = self.rotary(op, &keys, &cos, &sin)?;
        let keys = op.onnx("Squeeze", &[(&keys).into(), Input::Ints(&[2])], &[])?;
        // Original completed prefix stays; replace candidate pools from query START.
        let old_shape = op.shape(&input.pooled_keys)?;
        let old_len = dim(op, &old_shape, 1)?;
        let (capacity, pooled) = if fixed_pool {
            (old_len, input.pooled_keys)
        } else {
            let full_len = if let Some(length) = logical_length {
                // Keep capacity derived from the shape scalar, not a value read
                // back out of the query boundary tensor.
                let length = unsqueeze(op, length, 0)?;
                op.onnx("Add", &[(&length).into(), Input::I64(1)], &[])?
            } else {
                let full_shape = op.shape(&input.boundary_counts)?;
                dim(op, &full_shape, count_axis as i64)?
            };
            let groups = op.onnx(
                "Add",
                &[
                    (&full_len).into(),
                    Input::I64(self.config.group_size as i64 - 2),
                ],
                &[],
            )?;
            let capacity = op.onnx(
                "Div",
                &[(&groups).into(), Input::I64(self.config.group_size as i64)],
                &[],
            )?;
            let capacity = op.onnx("Max", &[(&capacity).into(), (&old_len).into()], &[])?;
            let pad = op.sub(&capacity, &old_len)?;
            let zero = op.onnx("Identity", &[Input::Ints(&[0])], &[])?;
            let pads = cat_shape(op, &[&zero, &zero, &zero, &zero, &pad, &zero])?;
            let pooled = op.onnx("Pad", &[(&input.pooled_keys).into(), (&pads).into()], &[])?;
            (capacity, pooled)
        };
        let key_shape = op.shape(&keys)?;
        let n = dim(op, &key_shape, 1)?;
        let pooled = if fixed_pool {
            // For contiguous queries, floor(start / G) + ceil(query / G)
            // is at most ceil(end / G), so every candidate row fits the pool.
            let count = op.onnx("Squeeze", &[(&n).into(), Input::Ints(&[0])], &[])?;
            let rows = op.onnx(
                "Range",
                &[Input::I64(0), (&count).into(), Input::I64(1)],
                &[],
            )?;
            let rows = op.add(&rows, &grouped.past_groups)?;
            let rows = unsqueeze(op, &rows, 2)?;
            let indices = op.onnx("Expand", &[(&rows).into(), (&key_shape).into()], &[])?;
            let keys = if let Some(target_dtype) = narrow_pool_dtype {
                op.cast(&keys, target_dtype)?
            } else {
                keys
            };
            op.onnx(
                "ScatterElements",
                &[(&pooled).into(), (&indices).into(), (&keys).into()],
                &[("axis", Attribute::Int(1))],
            )?
        } else {
            let capacity_scalar =
                op.onnx("Squeeze", &[(&capacity).into(), Input::Ints(&[0])], &[])?;
            let rows = op.onnx(
                "Range",
                &[Input::I64(0), (&capacity_scalar).into(), Input::I64(1)],
                &[],
            )?;
            let local = op.sub(&rows, &grouped.past_groups)?;
            let lower = op.onnx("GreaterOrEqual", &[(&local).into(), Input::I64(0)], &[])?;
            let upper = op.onnx("Less", &[(&local).into(), (&n).into()], &[])?;
            let valid = op.onnx("And", &[(&lower).into(), (&upper).into()], &[])?;
            let last = op.onnx("Sub", &[(&n).into(), Input::I64(1)], &[])?;
            let index = op.onnx("Max", &[(&local).into(), Input::I64(0)], &[])?;
            let index = op.onnx("Min", &[(&index).into(), (&last).into()], &[])?;
            let index = unsqueeze(op, &index, 2)?;
            let pool_shape = op.shape(&pooled)?;
            let index = op.onnx("Expand", &[(&index).into(), (&pool_shape).into()], &[])?;
            let replacement = op.onnx(
                "GatherElements",
                &[(&keys).into(), (&index).into()],
                &[("axis", Attribute::Int(1))],
            )?;
            let valid = unsqueeze(op, &valid, 2)?;
            // Exact replacement, not old+(new-old) (which would change half/F32
            // rounding). Full-capacity traversal omits only unused out-of-table
            // packed candidates while retaining the actual raw groups/tail.
            op.onnx(
                "Where",
                &[(&valid).into(), (&replacement).into(), (&pooled).into()],
                &[],
            )?
        };
        let q = op.cast(&q, DataType::Float32)?;
        let keys32 = op.cast(&pooled, DataType::Float32)?;
        let keys32 = op.transpose(&keys32, &[0, 2, 1])?;
        let keys32 = unsqueeze(op, &keys32, 1)?;
        let dots = op.matmul(&q, &keys32)?;
        let rectified = op.unary("Relu", &dots)?;
        let sum = op.onnx(
            "ReduceSum",
            &[(&rectified).into(), Input::Ints(&[2])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let scores = op.onnx(
            "Div",
            &[
                (&sum).into(),
                Input::F32((self.config.head_width as f32).sqrt()),
            ],
            &[],
        )?;
        Ok(PooledKeyIndexerOutputs {
            scores,
            pooled_keys: pooled,
            tail: grouped.tail,
            raw_groups: grouped.groups,
            raw_states: raw,
            past_groups: grouped.past_groups,
            completed_groups: grouped.completed_groups,
        })
    }
}
