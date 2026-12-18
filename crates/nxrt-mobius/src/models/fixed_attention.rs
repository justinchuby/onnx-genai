//! Contiguous absolute positions with fixed-capacity head-major storage.
use super::dense::KvValues;
use crate::{
    Result,
    builder::{Input, OpBuilder, Value},
    nn::ProjectionValues,
};
use nxrt_ir::DataType;

pub(super) struct Positions {
    pub write_start: Value,
    pub cache_pos: Value,
    pub q_pos: Value,
    pub causal_mask: Value,
}
impl Positions {
    pub fn new(op: &mut OpBuilder<'_>, positions: &Value, context: usize) -> Result<Self> {
        let write_start = op.onnx(
            "Gather",
            &[positions.into(), Input::I64(0)],
            &[("axis", nxrt_ir::Attribute::Int(1))],
        )?;
        let cache_pos = op.onnx(
            "Range",
            &[Input::I64(0), Input::I64(context as i64), Input::I64(1)],
            &[],
        )?;
        let q_pos = op.onnx("Unsqueeze", &[positions.into(), Input::Ints(&[1, 3])], &[])?;
        let causal_mask = op.onnx("LessOrEqual", &[(&cache_pos).into(), (&q_pos).into()], &[])?;

        Ok(Self {
            write_start,
            cache_pos,
            q_pos,
            causal_mask,
        })
    }
}

pub(super) struct Geometry {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub cache_dtype: DataType,
}
impl Geometry {
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        p: ProjectionValues,
        write_start: &Value,
        fixed_mask: &Value,
        cache: KvValues,
    ) -> Result<(Value, KvValues)> {
        let to_4d = |op: &mut OpBuilder<'_>, v: Value, heads: usize| -> Result<Value> {
            let v = op.reshape_to(&v, &[0, 0, heads as i64, self.head_width as i64])?;
            op.transpose(&v, &[0, 2, 1, 3])
        };
        let q = to_4d(op, p.query, self.heads)?;
        let mut k = to_4d(op, p.key, self.kv_heads)?;
        let mut v = to_4d(op, p.value, self.kv_heads)?;
        if self.cache_dtype != DataType::Float32 {
            k = op.cast(&k, self.cache_dtype)?;
            v = op.cast(&v, self.cache_dtype)?;
        }
        let scatter = |op: &mut OpBuilder<'_>, past: &Value, upd: &Value| -> Result<Value> {
            op.onnx(
                "TensorScatter",
                &[past.into(), upd.into(), write_start.into()],
                &[
                    ("axis", nxrt_ir::Attribute::Int(2)),
                    ("mode", nxrt_ir::Attribute::String(b"linear".to_vec())),
                ],
            )
        };
        let present_key = scatter(op, &cache.key, &k)?;
        let present_value = scatter(op, &cache.value, &v)?;
        let (k_attn, v_attn) = if self.cache_dtype != DataType::Float32 {
            (
                op.cast(&present_key, DataType::Float32)?,
                op.cast(&present_value, DataType::Float32)?,
            )
        } else {
            (present_key.clone(), present_value.clone())
        };
        let ctx_4d = op.onnx(
            "Attention",
            &[
                (&q).into(),
                (&k_attn).into(),
                (&v_attn).into(),
                fixed_mask.into(),
            ],
            &[("is_causal", nxrt_ir::Attribute::Int(0))],
        )?;
        let ctx = op.transpose(&ctx_4d, &[0, 2, 1, 3])?;
        let ctx = op.reshape_to(&ctx, &[0, 0, -1])?;
        Ok((
            ctx,
            KvValues {
                key: present_key,
                value: present_value,
            },
        ))
    }
}
