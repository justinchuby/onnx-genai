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
        if key.dtype != DataType::Float32
            || value.dtype != DataType::Float32
            || key.rank() != 4
            || key.shape != value.shape
            || key.shape[0] != hidden.shape[0]
            || key.shape[1].as_const() != Some(self.config.kv_heads as i64)
            || key.shape[3].as_const() != Some(self.config.head_width as i64)
        {
            return Err(invalid(
                "indexed attention past K/V must be aligned F32 [B,kv_heads,past_positions,head_width], including explicit zero-length initial history",
            ));
        }
        let full_boundaries = input.indexer.boundary_counts.clone();
        let indexed = self.indexer.forward(op, input.indexer)?;
        let boundaries = self.boundaries.forward(
            op,
            CompressionQueryInputs {
                scores: indexed.scores.clone(),
                boundary_counts: full_boundaries,
            },
        )?;
        let ranks = self.selection.forward(
            op,
            GroupSelectionInputs {
                scores: indexed.scores,
                query_counts: boundaries.query_counts.clone(),
                sequence_starts: boundaries.sequence_starts.clone(),
            },
        )?;
        let physical = RankToPhysical.forward(
            op,
            RankToPhysicalInputs {
                selected_ranks: ranks,
                boundary_counts: boundaries.full_boundaries,
            },
        )?;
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
        let length = op.add(&old, &queries)?;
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
        let output = op.onnx_multi(
            "Attention",
            3,
            &[
                (&input.query).into(),
                (&input.key).into(),
                (&input.value).into(),
                (&mask).into(),
                (&input.past_key).into(),
                (&input.past_value).into(),
            ],
            &[
                ("is_causal", Attribute::Int(0)),
                (
                    "q_num_heads",
                    Attribute::Int(self.config.query_heads as i64),
                ),
                ("kv_num_heads", Attribute::Int(self.config.kv_heads as i64)),
                ("scale", Attribute::Float(self.config.attention_scale)),
            ],
        )?;
        let [context, present_key, present_value]: [Value; 3] =
            output.try_into().map_err(|_| {
                invalid("canonical Attention must return context and complete present K/V")
            })?;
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
