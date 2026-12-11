//! Shared indexer/causal-rank/physical-mask composition with standard Attention.
use super::grouped_selection::{GroupSelectionInputs, GroupedCausalSelection};
use super::rank_to_physical::{RankToPhysical, RankToPhysicalInputs};
use super::{
    CompressionQueryBoundaries, CompressionQueryInputs, PooledKeyIndexer, PooledKeyIndexerInputs,
    invalid,
};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
};
use onnx_runtime_ir::{Attribute, DataType, TensorData};
#[derive(Clone, Copy, Debug)]
pub struct IndexedSparseAttentionConfig {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub token_budget: usize,
    pub attention_scale: f32,
}
pub struct IndexedSparseAttention {
    indexer: PooledKeyIndexer,
    boundaries: CompressionQueryBoundaries,
    selection: GroupedCausalSelection,
    config: IndexedSparseAttentionConfig,
    q_width: i64,
    kv_width: i64,
}
pub struct IndexedSparseAttentionInputs {
    pub indexer: PooledKeyIndexerInputs,
    /// Actual projected, normalized and position-rotated decoder Q/K. Indexer
    /// projections are independent; no decoder weights/state are guessed here.
    pub query: Value,
    pub key: Value,
    pub value: Value,
    pub past_key: Value,
    pub past_value: Value,
}
pub struct IndexedSparseAttentionOutputs {
    pub context: Value,
    pub present_key: Value,
    pub present_value: Value,
    pub physical_indices: Value,
    pub visibility: Value,
    pub indexer_keys: Value,
    pub indexer_tail: Value,
    pub indexer_raw_groups: Value,
    pub query_counts: Value,
    pub sequence_starts: Value,
}
fn fill_i64(op: &mut OpBuilder<'_>, shape: &Value) -> Result<Value> {
    op.onnx(
        "ConstantOfShape",
        &[shape.into()],
        &[(
            "value",
            Attribute::Tensor(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                0i64.to_le_bytes().to_vec(),
            )),
        )],
    )
}
impl IndexedSparseAttention {
    pub fn new(indexer: PooledKeyIndexer, config: IndexedSparseAttentionConfig) -> Result<Self> {
        if config.query_heads == 0
            || config.kv_heads == 0
            || config.head_width == 0
            || !config.query_heads.is_multiple_of(config.kv_heads)
            || !config.attention_scale.is_finite()
            || config.attention_scale <= 0.
        {
            return Err(invalid(
                "indexed attention requires positive GQA geometry, query heads divisible by KV heads and finite positive explicit attention scale",
            ));
        }
        let q_width = config
            .query_heads
            .checked_mul(config.head_width)
            .and_then(|n| i64::try_from(n).ok())
            .ok_or_else(|| invalid("indexed query projection width exceeds INT64"))?;
        let kv_width = config
            .kv_heads
            .checked_mul(config.head_width)
            .and_then(|n| i64::try_from(n).ok())
            .ok_or_else(|| invalid("indexed KV projection width exceeds INT64"))?;
        let boundaries = CompressionQueryBoundaries::new(indexer.count_layout());
        let selection = GroupedCausalSelection::new(indexer.group_size(), config.token_budget)?;
        Ok(Self {
            indexer,
            boundaries,
            selection,
            config,
            q_width,
            kv_width,
        })
    }
}
impl Module for IndexedSparseAttention {
    type Inputs = IndexedSparseAttentionInputs;
    type Outputs = IndexedSparseAttentionOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Self::Outputs> {
        self.forward_with_context(op, input, None, None)
    }
}

impl IndexedSparseAttention {
    pub(crate) fn all_groups_visible(&self, context: usize) -> bool {
        let group = self.indexer.group_size();
        context / group <= self.config.token_budget / group
    }

    pub(crate) fn fixed_causal_mask(
        op: &mut OpBuilder<'_>,
        positions: &Value,
        capacity: usize,
    ) -> Result<Value> {
        let capacity =
            i64::try_from(capacity).map_err(|_| invalid("fixed QSA capacity exceeds INT64"))?;
        let slots: Vec<_> = (0..capacity).collect();
        let positions = op.onnx("Unsqueeze", &[positions.into(), Input::Ints(&[1, 3])], &[])?;
        op.onnx(
            "LessOrEqual",
            &[Input::Ints(&slots), (&positions).into()],
            &[],
        )
    }

    /// Updates fixed-capacity K/V and reads the supplied causal or sparse mask.
    pub(crate) fn forward_fixed(
        &self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        key: &Value,
        value: &Value,
        past_key: &Value,
        past_value: &Value,
        positions: &Value,
        mask: &Value,
    ) -> Result<[Value; 3]> {
        let heads = |op: &mut OpBuilder<'_>, value: &Value, n: usize| -> Result<Value> {
            let split = op.reshape_to(value, &[0, 0, n as i64, self.config.head_width as i64])?;
            op.onnx(
                "Transpose",
                &[(&split).into()],
                &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
            )
        };
        let query = heads(op, query, self.config.query_heads)?;
        let key = heads(op, key, self.config.kv_heads)?;
        let value = heads(op, value, self.config.kv_heads)?;
        let positions = op.onnx("Unsqueeze", &[positions.into(), Input::Ints(&[1, 3])], &[])?;
        let shape = op.shape(&key)?;
        let indices = op.onnx("Expand", &[(&positions).into(), (&shape).into()], &[])?;
        let update = |op: &mut OpBuilder<'_>, past: &Value, current: &Value| {
            op.onnx(
                "ScatterElements",
                &[past.into(), (&indices).into(), current.into()],
                &[("axis", Attribute::Int(2))],
            )
        };
        let cache_dtype = op
            .type_info(past_key)?
            .map(|ty| ty.dtype)
            .filter(|dtype| matches!(dtype, DataType::Float16 | DataType::Float32))
            .ok_or_else(|| invalid("fixed QSA requires F16 or FP32 K/V"))?;
        let key = op.cast(&key, cache_dtype)?;
        let value = op.cast(&value, cache_dtype)?;
        let key = update(op, past_key, &key)?;
        let value = update(op, past_value, &value)?;
        let attention_key = op.cast(&key, DataType::Float32)?;
        let attention_value = op.cast(&value, DataType::Float32)?;
        let context = op.onnx(
            "Attention",
            &[
                (&query).into(),
                (&attention_key).into(),
                (&attention_value).into(),
                mask.into(),
            ],
            &[("scale", Attribute::Float(self.config.attention_scale))],
        )?;
        let context = op.onnx(
            "Transpose",
            &[(&context).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;
        let context = op.reshape_to(&context, &[0, 0, self.q_width as i64])?;
        Ok([context, key, value])
    }
    pub(crate) fn forward_with_context(
        &self,
        op: &mut OpBuilder<'_>,
        input: IndexedSparseAttentionInputs,
        contiguous_context: Option<(usize, &Value)>,
        fixed_positions: Option<&Value>,
    ) -> Result<IndexedSparseAttentionOutputs> {
        // Complete groups consume the budget. An unfinished tail is always
        // visible, up to one position before the next group becomes complete.
        let all_visible =
            contiguous_context.is_some_and(|(ceiling, _)| self.all_groups_visible(ceiling));
        // Every outside handle is checked BEFORE the first indexer projection/node.
        for value in [
            &input.indexer.hidden,
            &input.indexer.cos,
            &input.indexer.sin,
            &input.indexer.boundary_counts,
            &input.indexer.tail,
            &input.indexer.pooled_keys,
            &input.query,
            &input.key,
            &input.value,
            &input.past_key,
            &input.past_value,
        ] {
            op.type_info(value)?;
        }
        let hidden = op
            .type_info(&input.indexer.hidden)?
            .cloned()
            .ok_or_else(|| invalid("indexed attention needs actual hidden rank contract"))?;
        if hidden.rank() != 3 {
            return Err(invalid("indexed hidden must be [B,positive_query,H]"));
        }
        for (name, value, width) in [
            ("query", &input.query, self.q_width),
            ("key", &input.key, self.kv_width),
            ("value", &input.value, self.kv_width),
        ] {
            let ty = op.type_info(value)?.ok_or_else(|| {
                invalid(format!("indexed {name} needs actual rank/dtype contract"))
            })?;
            if ty.dtype != DataType::Float32
                || ty.rank() != 3
                || ty.shape[..2] != hidden.shape[..2]
                || ty.shape[2].as_const() != Some(width)
            {
                return Err(invalid(format!(
                    "indexed {name} requires F32 [B,S,{width}] aligned with actual hidden query positions; got {name}={:?}{:?}, hidden={:?}{:?}; preserve the same batch/query axes and configured projection width rather than equating independent unknown dimensions",
                    ty.dtype, ty.shape, hidden.dtype, hidden.shape,
                )));
            }
        }
        let key = op
            .type_info(&input.past_key)?
            .cloned()
            .ok_or_else(|| invalid("indexed past key needs actual shape contract"))?;
        let value = op
            .type_info(&input.past_value)?
            .ok_or_else(|| invalid("indexed past value needs actual shape contract"))?;
        if !(key.dtype == DataType::Float32
            || (fixed_positions.is_some() && key.dtype == DataType::Float16))
            || value.dtype != key.dtype
            || key.rank() != 4
            || key.shape != value.shape
            || key.shape[0] != hidden.shape[0]
            || key.shape[1].as_const() != Some(self.config.kv_heads as i64)
            || key.shape[3].as_const() != Some(self.config.head_width as i64)
        {
            return Err(invalid(
                "indexed attention past K/V must be aligned [B,kv_heads,past_positions,head_width] with matching storage, F32 for growing cache, including explicit zero-length initial history",
            ));
        }
        let full_boundaries = input.indexer.boundary_counts.clone();
        let contiguous = contiguous_context.is_some();
        let indexed = self.indexer.forward_with_count_window(
            op,
            input.indexer,
            contiguous_context.map(|(_, length)| length),
            fixed_positions.is_some(),
        )?;
        let boundaries = if contiguous {
            super::compression_boundaries::contiguous_query_boundaries(
                op,
                &indexed.scores,
                full_boundaries,
            )?
        } else {
            self.boundaries.forward(
                op,
                CompressionQueryInputs {
                    scores: indexed.scores.clone(),
                    boundary_counts: full_boundaries,
                },
            )?
        };
        let ranks = self.selection.forward(
            op,
            GroupSelectionInputs {
                scores: indexed.scores,
                query_counts: boundaries.query_counts.clone(),
                sequence_starts: boundaries.sequence_starts.clone(),
            },
        )?;
        let physical = if contiguous {
            // Grouped selection emits -1 or ranks inside the actual prefix.
            // The contiguous prefix's logical ranks are physical positions.
            ranks
        } else {
            RankToPhysical.forward(
                op,
                RankToPhysicalInputs {
                    selected_ranks: ranks,
                    boundary_counts: boundaries.full_boundaries,
                },
            )?
        };
        // One full KV table is the actual decoder past plus current query rows.
        let query_shape = op.shape(&input.query)?;
        let past_shape = op.shape(&input.past_key)?;
        let batch = op.onnx(
            "Gather",
            &[(&query_shape).into(), Input::Ints(&[0])],
            &[("axis", Attribute::Int(0))],
        )?;
        let queries = op.onnx(
            "Gather",
            &[(&query_shape).into(), Input::Ints(&[1])],
            &[("axis", Attribute::Int(0))],
        )?;
        let old = op.onnx(
            "Gather",
            &[(&past_shape).into(), Input::Ints(&[2])],
            &[("axis", Attribute::Int(0))],
        )?;
        let length = if fixed_positions.is_some() {
            old
        } else {
            op.add(&old, &queries)?
        };
        let mask_shape = op.onnx(
            "Concat",
            &[(&batch).into(), (&queries).into(), (&length).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let empty = fill_i64(op, &mask_shape)?;
        let valid_low = op.onnx("GreaterOrEqual", &[(&physical).into(), Input::I64(0)], &[])?;
        let valid_high = op.onnx("Less", &[(&physical).into(), (&length).into()], &[])?;
        let valid = op.onnx("And", &[(&valid_low).into(), (&valid_high).into()], &[])?;
        let updates = op.cast(&valid, DataType::Int64)?;
        let last = op.onnx("Sub", &[(&length).into(), Input::I64(1)], &[])?;
        let safe = op.onnx("Max", &[(&physical).into(), Input::I64(0)], &[])?;
        let safe = op.onnx("Min", &[(&safe).into(), (&last).into()], &[])?;
        // Add counts then nonzero is exact OR, including duplicate physical indices
        // and all-invalid rows. No O(selected_width * KV_length) comparison cube.
        let counts = op.onnx(
            "ScatterElements",
            &[(&empty).into(), (&safe).into(), (&updates).into()],
            &[
                ("axis", Attribute::Int(-1)),
                ("reduction", Attribute::String(b"add".to_vec())),
            ],
        )?;
        let visibility = op.onnx("Greater", &[(&counts).into(), Input::I64(0)], &[])?;
        let mask = op.onnx("Unsqueeze", &[(&visibility).into(), Input::Ints(&[1])], &[])?;
        let [context, present_key, present_value] = if let Some(positions) = fixed_positions {
            if contiguous_context.is_none() {
                return Err(invalid("fixed sparse QSA requires contiguous counts"));
            }
            // Partial groups are visible until the next group completes.
            let group = self.indexer.group_size();
            let last_dense = (self.config.token_budget / group)
                .checked_add(1)
                .and_then(|groups| groups.checked_mul(group))
                .and_then(|tokens| tokens.checked_sub(2))
                .and_then(|position| i64::try_from(position).ok())
                .ok_or_else(|| invalid("fixed QSA dense position bound exceeds INT64"))?;
            let capacity = op
                .type_info(&input.past_key)?
                .and_then(|ty| ty.shape[2].as_const())
                .and_then(|cap| usize::try_from(cap).ok())
                .ok_or_else(|| invalid("fixed QSA requires a concrete positive cache capacity"))?;
            let dense = Self::fixed_causal_mask(op, positions, capacity)?;
            let short = op.onnx(
                "LessOrEqual",
                &[positions.into(), Input::I64(last_dense)],
                &[],
            )?;
            let short = op.onnx("Unsqueeze", &[(&short).into(), Input::Ints(&[1, 3])], &[])?;
            let long = op.unary("Not", &short)?;
            let dense = op.onnx("And", &[(&short).into(), (&dense).into()], &[])?;
            let sparse = op.onnx("And", &[(&long).into(), (&mask).into()], &[])?;
            let mask = op.onnx("Or", &[(&dense).into(), (&sparse).into()], &[])?;
            self.forward_fixed(
                op,
                &input.query,
                &input.key,
                &input.value,
                &input.past_key,
                &input.past_value,
                positions,
                &mask,
            )?
        } else {
            let output = op.onnx_multi(
                "Attention",
                3,
                &[
                    (&input.query).into(),
                    (&input.key).into(),
                    (&input.value).into(),
                    if all_visible {
                        Input::Missing
                    } else {
                        (&mask).into()
                    },
                    (&input.past_key).into(),
                    (&input.past_value).into(),
                ],
                &[
                    ("is_causal", Attribute::Int(i64::from(all_visible))),
                    (
                        "q_num_heads",
                        Attribute::Int(self.config.query_heads as i64),
                    ),
                    ("kv_num_heads", Attribute::Int(self.config.kv_heads as i64)),
                    ("scale", Attribute::Float(self.config.attention_scale)),
                ],
            )?;
            let result: [Value; 3] = output.try_into().map_err(|_| {
                invalid("canonical Attention must return context and complete present K/V")
            })?;
            result
        };
        Ok(IndexedSparseAttentionOutputs {
            context,
            present_key,
            present_value,
            physical_indices: physical,
            visibility,
            indexer_keys: indexed.pooled_keys,
            indexer_tail: indexed.tail,
            indexer_raw_groups: indexed.raw_groups,
            query_counts: boundaries.query_counts,
            sequence_starts: boundaries.sequence_starts,
        })
    }
}
