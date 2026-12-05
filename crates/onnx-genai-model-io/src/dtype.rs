//! The canonical ONNX dtype lives in IR. Workflow storage explicitly admits
//! its existing fixed-width subset; having an enum variant does not add support.
use crate::{ModelIoError, Result};
pub use onnx_runtime_ir::DataType;
pub fn require_workflow_dtype(dtype: DataType) -> Result<()> {
    if matches!(
        dtype,
        DataType::Float32
            | DataType::Float16
            | DataType::BFloat16
            | DataType::Float8E4M3FN
            | DataType::Float8E5M2
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::Uint8
            | DataType::Uint16
            | DataType::Uint32
            | DataType::Uint64
            | DataType::Bool
    ) {
        Ok(())
    } else {
        Err(ModelIoError::InvalidArgument(format!(
            "workflow tensor storage does not support {dtype:?}; use a supported fixed-width workflow tensor type or an explicit backend conversion"
        )))
    }
}
