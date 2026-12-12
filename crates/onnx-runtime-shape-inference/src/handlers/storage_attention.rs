use onnx_runtime_ir::storage_attention::{Metadata, OP, validate_input_types};

use crate::{InferenceContext, ShapeInferError};

pub(super) fn infer(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let invalid = |detail| ShapeInferError::Invalid {
        op: OP.into(),
        detail,
    };
    Metadata::from_node(ctx.node).map_err(invalid)?;
    validate_input_types(ctx.node, |index| ctx.input_dtype(index)).map_err(invalid)?;
    if (0..3).any(|index| ctx.input_dtype(index).is_none()) {
        return Ok(());
    }
    let key_dtype = ctx.input_dtype(1);
    super::linalg::attention_with_key_dtype(ctx, key_dtype)
}
