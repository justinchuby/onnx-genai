//! Exact PyTorch dtype promotion rules (ported from `torch-onnx/_torchlib/ops/_promotion.py`
//! and `torch/_prims_common`).

use onnx_runtime_ir::DataType;

use crate::error::{ImportError, Result};

/// Promotion policy kind matching `torch._prims_common.ELEMENTWISE_TYPE_PROMOTION_KIND`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromotionKind {
    /// Standard PyTorch elementwise promotion (`add`, `sub`, `mul`, `maximum`, ...).
    Default,
    /// Common dtype without upcasting opmath (`where`, `cat`, `stack`, ...).
    CommonDtype,
    /// True division (`div`, `truediv`): promotes integers and booleans to default float (`Float32`).
    TrueDiv,
    /// Integer/bool to float promotion (`sin`, `exp`, `sqrt`, `log`, ...).
    IntToFloat,
    /// Bool promoted to `Int64`, integers preserved.
    BoolToLong,
    /// Result is always `Bool`, computation uses promoted input dtype (`eq`, `lt`, `ge`, ...).
    AlwaysBool,
    /// Complex inputs yield their corresponding real float dtype (`abs`, `angle`).
    ComplexToFloat,
    /// Keep result dtype as computation dtype without fp16/bf16 -> f32 opmath upcast.
    NoOpmath,
}

/// Scalar category ordering: `Bool < Int < Float < Complex`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ScalarCategory {
    Bool = 0,
    Int = 1,
    Float = 2,
    Complex = 3,
}

/// One operand participating in PyTorch type promotion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromotionOperand {
    /// A tensor value with its logical dtype, whether it is 0-D (scalar tensor), and whether it is complex.
    Tensor {
        dtype: DataType,
        is_zero_dim: bool,
        is_complex: bool,
    },
    /// A Python / FX scalar literal (`bool`, `int`, `float`, `complex`).
    Scalar(ScalarCategory),
}

/// Result of PyTorch dtype promotion: `(computation_dtype, result_dtype, is_complex)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromotedTypes {
    pub computation: DataType,
    pub result: DataType,
    pub is_complex: bool,
}

/// Category of an ONNX [`DataType`] (when `is_complex` is true, category is `Complex`).
pub fn dtype_category(dtype: DataType, is_complex: bool) -> Result<ScalarCategory> {
    if is_complex || dtype.is_complex() {
        return Ok(ScalarCategory::Complex);
    }
    match dtype {
        DataType::Bool => Ok(ScalarCategory::Bool),
        DataType::Uint8
        | DataType::Int8
        | DataType::Uint16
        | DataType::Int16
        | DataType::Int32
        | DataType::Uint32
        | DataType::Int64
        | DataType::Uint64 => Ok(ScalarCategory::Int),
        DataType::Float16
        | DataType::BFloat16
        | DataType::Float32
        | DataType::Float64
        | DataType::Float8E4M3FN
        | DataType::Float8E4M3FNUZ
        | DataType::Float8E5M2
        | DataType::Float8E5M2FNUZ
        | DataType::Float8E8M0 => Ok(ScalarCategory::Float),
        other => Err(ImportError::Lowering {
            node: "<promotion>".to_string(),
            target: "dtype_category".to_string(),
            detail: format!("cannot apply numeric type promotion to ONNX dtype {other:?}"),
        }),
    }
}

/// Pairwise PyTorch dtype lattice (`torch.promote_types`).
pub fn promote_pair(a: DataType, b: DataType) -> DataType {
    if a == b {
        return a;
    }
    if a == DataType::Bool {
        return b;
    }
    if b == DataType::Bool {
        return a;
    }

    // Complex promotion
    if a.is_complex() || b.is_complex() {
        if a == DataType::Complex128
            || b == DataType::Complex128
            || a == DataType::Float64
            || b == DataType::Float64
        {
            return DataType::Complex128;
        }
        return DataType::Complex64;
    }

    // Floating point dominates integer
    if a.is_float() && !b.is_float() {
        return a;
    }
    if b.is_float() && !a.is_float() {
        return b;
    }

    // Float + Float
    if a.is_float() && b.is_float() {
        if a == DataType::Float64 || b == DataType::Float64 {
            return DataType::Float64;
        }
        if a == DataType::Float32 || b == DataType::Float32 {
            return DataType::Float32;
        }
        // PyTorch rule: Float16 + BFloat16 -> Float32
        if (a == DataType::Float16 && b == DataType::BFloat16)
            || (a == DataType::BFloat16 && b == DataType::Float16)
        {
            return DataType::Float32;
        }
        // FP8 combined with Float16/BFloat16 -> the wider half type; two distinct FP8 -> Float32
        if a == DataType::Float16 || b == DataType::Float16 {
            return DataType::Float16;
        }
        if a == DataType::BFloat16 || b == DataType::BFloat16 {
            return DataType::BFloat16;
        }
        return DataType::Float32;
    }

    // Int + Int
    use DataType::{Int8, Int16, Int32, Int64, Uint8, Uint16, Uint32, Uint64};
    match (a, b) {
        (Int64, _) | (_, Int64) => Int64,
        (Uint64, _) | (_, Uint64) => Uint64,
        (Int32, Uint32) | (Uint32, Int32) => Int64,
        (Int32, _) | (_, Int32) => Int32,
        (Uint32, Int16 | Int8) | (Int16 | Int8, Uint32) => Int64,
        (Uint32, _) | (_, Uint32) => Uint32,
        (Int16, Uint16) | (Uint16, Int16) => Int32,
        (Int16, _) | (_, Int16) => Int16,
        (Uint16, Int8) | (Int8, Uint16) => Int32,
        (Uint16, _) | (_, Uint16) => Uint16,
        (Int8, Uint8) | (Uint8, Int8) => Int16,
        _ => Int64,
    }
}

/// Computation dtype (`torch._prims_common.get_computation_dtype`): upcasts low-precision floats
/// (`Float16`, `BFloat16`) to `Float32` when opmath is enabled.
pub fn computation_dtype(dtype: DataType) -> DataType {
    match dtype {
        DataType::Float16 | DataType::BFloat16 => DataType::Float32,
        other => other,
    }
}

/// Promote operands using PyTorch's dimensioned > 0-D tensor > Python scalar precedence.
pub fn promote_operands(
    operands: &[PromotionOperand],
    kind: PromotionKind,
) -> Result<PromotedTypes> {
    let mut highest_cat = ScalarCategory::Bool;
    for op in operands {
        let cat = match *op {
            PromotionOperand::Tensor {
                dtype, is_complex, ..
            } => dtype_category(dtype, is_complex)?,
            PromotionOperand::Scalar(cat) => cat,
        };
        if cat > highest_cat {
            highest_cat = cat;
        }
    }

    let mut dimensioned: Option<DataType> = None;
    let mut zero_dim: Option<DataType> = None;
    let mut any_complex = highest_cat == ScalarCategory::Complex;

    for op in operands {
        let PromotionOperand::Tensor {
            dtype,
            is_zero_dim,
            is_complex,
        } = *op
        else {
            continue;
        };
        let cat = dtype_category(dtype, is_complex)?;
        let effective = if highest_cat == ScalarCategory::Complex
            && matches!(cat, ScalarCategory::Float | ScalarCategory::Complex)
        {
            any_complex = true;
            // For unpacked complex representation, storage dtype is the real component dtype
            // (Float16 / Float32 / Float64). Promote component dtypes directly.
            dtype
        } else if cat != highest_cat {
            continue;
        } else {
            dtype
        };

        if is_zero_dim {
            zero_dim = Some(match zero_dim {
                Some(prev) => promote_pair(prev, effective),
                None => effective,
            });
        } else {
            dimensioned = Some(match dimensioned {
                Some(prev) => promote_pair(prev, effective),
                None => effective,
            });
        }
    }

    let mut dtype = dimensioned.or(zero_dim).unwrap_or(match highest_cat {
        ScalarCategory::Bool => DataType::Bool,
        ScalarCategory::Int => DataType::Int64,
        ScalarCategory::Float | ScalarCategory::Complex => DataType::Float32,
    });

    if matches!(kind, PromotionKind::TrueDiv | PromotionKind::IntToFloat)
        && (dtype.is_int() || dtype == DataType::Bool)
    {
        dtype = DataType::Float32;
    }
    if kind == PromotionKind::BoolToLong && dtype == DataType::Bool {
        dtype = DataType::Int64;
    }

    let comp = if matches!(kind, PromotionKind::NoOpmath | PromotionKind::CommonDtype) {
        dtype
    } else {
        computation_dtype(dtype)
    };

    if kind == PromotionKind::AlwaysBool {
        return Ok(PromotedTypes {
            computation: comp,
            result: DataType::Bool,
            is_complex: false,
        });
    }

    if kind == PromotionKind::ComplexToFloat && any_complex {
        return Ok(PromotedTypes {
            computation: comp,
            result: dtype,
            is_complex: false,
        });
    }

    Ok(PromotedTypes {
        computation: comp,
        result: dtype,
        is_complex: any_complex,
    })
}

/// Choose `(accumulation_dtype, output_dtype)` for reduction ops (`sum`, `mean`, `prod`).
pub fn reduction_dtypes(
    input_dtype: DataType,
    explicit_dtype: Option<DataType>,
    integral_to_long: bool,
) -> (DataType, DataType) {
    let mut result = explicit_dtype.unwrap_or(input_dtype);
    if explicit_dtype.is_none() && integral_to_long && (result == DataType::Bool || result.is_int())
    {
        result = DataType::Int64;
    }
    let accum = if result == DataType::Bool {
        DataType::Int64
    } else {
        computation_dtype(result)
    };
    (accum, result)
}
