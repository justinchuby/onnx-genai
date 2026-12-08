//! Exact integer n-gram hashing and original-source lookup. Mutable history is
//! an explicit task input/output, never state hidden inside a reusable module.
use super::{compute_dtype, invalid, read_parameter};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use onnx_runtime_ir::{Attribute, DataType};

/// Actual source hash constants; no primes or multipliers are regenerated.
pub struct NGramConfig {
    pub size: usize,
    pub heads_per_order: usize,
    pub eos_token: i64,
    pub multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
}
#[derive(Clone)]
pub struct NGramLookup {
    table: Parameter,
    scale: Option<Parameter>,
    size: usize,
    heads_per_order: usize,
    eos_token: i64,
    multipliers: Vec<i64>,
    head_vocab_sizes: Vec<i64>,
    head_offsets: Vec<i64>,
    dtype: DataType,
}
pub struct NGramInputs {
    pub token_ids: Value,
    /// Raw trailing size-1 IDs, initially EOS-filled. EOS segment resets are
    /// evaluated during hashing, not by mutating/sanitizing the stored history.
    pub past_tokens: Value,
}
pub struct NGramOutputs {
    pub embeddings: Value,
    pub indices: Value,
    pub present_tokens: Value,
}
impl NGramLookup {
    pub fn new(table: Parameter, config: NGramConfig, dtype: DataType) -> Result<Self> {
        compute_dtype(dtype)?;
        table.validate_geometry()?;
        let shape = &table.binding().logical_shape;
        let heads = config
            .size
            .checked_sub(1)
            .and_then(|n| n.checked_mul(config.heads_per_order))
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                invalid("n-gram size must be at least 2 with a positive, representable head count")
            })?;
        if config.eos_token < 0
            || config.multipliers.len() != config.size
            || config.head_vocab_sizes.len() != heads
            || config.head_offsets.len() != heads
            || shape.len() != 2
            || shape.contains(&0)
            || shape.iter().any(|&n| i64::try_from(n).is_err())
            || i64::try_from(config.size).is_err()
        {
            return Err(invalid(
                "n-gram lookup needs nonnegative EOS, one int64 multiplier per order, matching per-head ranges, and an actual positive [rows,features] table",
            ));
        }
        for (&offset, &vocab) in config.head_offsets.iter().zip(&config.head_vocab_sizes) {
            if offset < 0
                || vocab <= 0
                || offset
                    .checked_add(vocab)
                    .is_none_or(|end| end > shape[0] as i64)
            {
                return Err(invalid(format!(
                    "n-gram head range offset={offset}, size={vocab} exceeds original table rows {}; repair its source hash constants",
                    shape[0]
                )));
            }
        }
        Ok(Self {
            table,
            scale: None,
            size: config.size,
            heads_per_order: config.heads_per_order,
            eos_token: config.eos_token,
            multipliers: config.multipliers,
            head_vocab_sizes: config.head_vocab_sizes,
            head_offsets: config.head_offsets,
            dtype,
        })
    }
    /// Optional effective original scalar applied after row lookup. Parameter
    /// storage is retained; no full table is expanded or modified.
    pub fn with_scale(mut self, scale: Parameter) -> Result<Self> {
        scale.validate_geometry()?;
        if !matches!(scale.binding().logical_shape.as_slice(), [] | [1]) {
            return Err(invalid(
                "n-gram effective lookup scale must be an actual scalar or [1] original parameter",
            ));
        }
        self.scale = Some(scale);
        Ok(self)
    }
    /// Explicit lookup computation precision, independent of table storage.
    pub fn compute_dtype(&self) -> DataType {
        self.dtype
    }
    /// Actual flattened width of the per-head original source rows.
    pub fn embedding_width(&self) -> Result<usize> {
        self.head_vocab_sizes.len().checked_mul(self.table.binding().logical_shape[1])
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(|| invalid("n-gram gathered feature width exceeds INT64; reduce actual table/head geometry"))
    }
    pub fn history_length(&self) -> usize {
        self.size - 1
    }
}
fn slice_tokens(op: &mut OpBuilder<'_>, value: &Value, start: i64, end: i64) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            value.into(),
            Input::Ints(&[start]),
            Input::Ints(&[end]),
            Input::Ints(&[1]),
        ],
        &[],
    )
}
impl Module for NGramLookup {
    type Inputs = NGramInputs;
    type Outputs = NGramOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: NGramInputs) -> Result<NGramOutputs> {
        // Both origins and layouts precede literals, parameter registration and
        // Shape/Slice mutation, so a foreign/invalid entry cannot poison reuse.
        let tokens = op
            .type_info(&input.token_ids)?
            .ok_or_else(|| invalid("n-gram token IDs require a known rank-2 int64 contract"))?;
        let past = op
            .type_info(&input.past_tokens)?
            .ok_or_else(|| invalid("n-gram history requires a known rank-2 int64 contract"))?;
        if tokens.dtype != DataType::Int64
            || past.dtype != DataType::Int64
            || tokens.shape.len() != 2
            || past.shape.len() != 2
            || past.shape[1].as_const() != Some(self.history_length() as i64)
        {
            return Err(invalid(format!(
                "n-gram inputs must be int64 [batch,tokens] and actual [batch,{}] raw history; seed the first history with EOS",
                self.history_length()
            )));
        }
        let context = self.history_length() as i64;
        let history = op.onnx(
            "Concat",
            &[(&input.past_tokens).into(), (&input.token_ids).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let query_shape = op.shape(&input.token_ids)?;
        let history_shape = op.shape(&input.past_tokens)?;
        let present_tokens = slice_tokens(op, &history, -context, i64::MAX)?;
        // The source history has exactly context entries, so its trailing
        // context rows retain the original history geometry for every chunk.
        let present_tokens = op.reshape(&present_tokens, &history_shape)?;
        let mut shifts = vec![input.token_ids.clone()];
        let mut valid: Option<Value> = None;
        for shift in 1..self.size {
            let shift = shift as i64;
            let previous = slice_tokens(op, &history, context - shift, -shift)?;
            // history has context+S positions and 1 <= shift <= context:
            // [context-shift : context+S-shift] contains exactly S positions.
            // Express that actual extent through the current input's Shape;
            // a symbolic Slice with negative ends cannot infer this identity.
            // Reshape checks the live element count instead of asserting that
            // unrelated unknown dimensions happen to have equal identities.
            let previous = op.reshape(&previous, &query_shape)?;
            let is_eos = op.onnx(
                "Equal",
                &[(&previous).into(), Input::I64(self.eos_token)],
                &[],
            )?;
            let not_eos = op.onnx("Not", &[(&is_eos).into()], &[])?;
            let current_valid = match valid {
                Some(ref old) => op.onnx("And", &[old.into(), (&not_eos).into()], &[])?,
                None => not_eos,
            };
            // EOS at the source itself also yields EOS. For all earlier tokens
            // the accumulated chain excludes every EOS before the current ID.
            let shifted = op.onnx(
                "Where",
                &[
                    (&current_valid).into(),
                    (&previous).into(),
                    Input::I64(self.eos_token),
                ],
                &[],
            )?;
            valid = Some(current_valid);
            shifts.push(shifted);
        }
        let mut mixed = op.onnx(
            "Mul",
            &[(&shifts[0]).into(), Input::I64(self.multipliers[0])],
            &[],
        )?;
        let mut blocks = Vec::new();
        for (order, previous) in shifts.iter().enumerate().skip(1) {
            let product = op.onnx(
                "Mul",
                &[previous.into(), Input::I64(self.multipliers[order])],
                &[],
            )?;
            mixed = op.onnx("BitwiseXor", &[(&mixed).into(), (&product).into()], &[])?;
            let expanded = op.onnx("Unsqueeze", &[(&mixed).into(), Input::Ints(&[-1])], &[])?;
            let start = (order - 1) * self.heads_per_order;
            let end = start + self.heads_per_order;
            let remainder = op.onnx(
                "Mod",
                &[
                    (&expanded).into(),
                    Input::Ints(&self.head_vocab_sizes[start..end]),
                ],
                &[("fmod", Attribute::Int(0))],
            )?;
            blocks.push(op.onnx(
                "Add",
                &[
                    (&remainder).into(),
                    Input::Ints(&self.head_offsets[start..end]),
                ],
                &[],
            )?);
        }
        let indices = op.onnx(
            "Concat",
            &blocks.iter().map(Input::from).collect::<Vec<_>>(),
            &[("axis", Attribute::Int(-1))],
        )?;
        // Standard DQ -> Gather permits canonical DequantizePackedGather fusion;
        // modeling does not select a provider-specific fused operator or copy a table.
        let table = read_parameter(op, &self.table, self.dtype)?;
        let rows = op.onnx(
            "Gather",
            &[(&table).into(), (&indices).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let rows = match &self.scale {
            None => rows,
            Some(scale) => {
                let scale = read_parameter(op, scale, self.dtype)?;
                op.mul(&rows, &scale)?
            }
        };
        let embeddings = op.reshape_to(&rows, &[0, 0, -1])?;
        Ok(NGramOutputs {
            embeddings,
            indices,
            present_tokens,
        })
    }
}
