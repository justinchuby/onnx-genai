use crate::{ModelIoError, Result};
/// Tensor data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    Float32,
    Float16,
    BFloat16,
    Float8E4M3,
    Float8E5M2,
    Int8,
    Int16,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    Bool,
}

impl DataType {
    /// Size in bytes of one element.
    pub fn size_of(&self) -> usize {
        match self {
            DataType::Float32 | DataType::Int32 | DataType::Uint32 => 4,
            DataType::Float16 | DataType::BFloat16 | DataType::Int16 | DataType::Uint16 => 2,
            DataType::Float8E4M3
            | DataType::Float8E5M2
            | DataType::Int8
            | DataType::Uint8
            | DataType::Bool => 1,
            DataType::Int64 | DataType::Uint64 => 8,
        }
    }

    /// Alignment one element must be stored at.
    ///
    /// Every dtype here is a scalar whose alignment equals its size, but this is
    /// stated separately from [`size_of`](Self::size_of) because it answers a
    /// different question: `size_of` sizes an allocation, while this is the
    /// precondition `slice::from_raw_parts` and `ptr::write` impose on the
    /// pointer ORT hands back for the tensor's data.
    pub fn align_of(&self) -> usize {
        self.size_of()
    }

    pub fn to_onnx(self) -> u32 {
        match self {
            DataType::Float32 => 1,
            DataType::Float16 => 10,
            DataType::BFloat16 => 16,
            DataType::Float8E4M3 => 17,
            DataType::Float8E5M2 => 19,
            DataType::Int8 => 3,
            DataType::Int16 => 5,
            DataType::Int32 => 6,
            DataType::Int64 => 7,
            DataType::Uint8 => 2,
            DataType::Uint16 => 4,
            DataType::Uint32 => 12,
            DataType::Uint64 => 13,
            DataType::Bool => 9,
        }
    }

    pub fn from_onnx(dtype: u32) -> Result<Self> {
        match dtype {
            1 => Ok(DataType::Float32),
            10 => Ok(DataType::Float16),
            16 => Ok(DataType::BFloat16),
            17 => Ok(DataType::Float8E4M3),
            19 => Ok(DataType::Float8E5M2),
            3 => Ok(DataType::Int8),
            5 => Ok(DataType::Int16),
            6 => Ok(DataType::Int32),
            7 => Ok(DataType::Int64),
            2 => Ok(DataType::Uint8),
            4 => Ok(DataType::Uint16),
            12 => Ok(DataType::Uint32),
            13 => Ok(DataType::Uint64),
            9 => Ok(DataType::Bool),
            other => Err(ModelIoError::InvalidArgument(format!(
                "unsupported ONNX tensor element data type: {other}"
            ))),
        }
    }
}
