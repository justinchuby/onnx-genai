//! Data/shape source rules: `Shape`, `Size`, `Constant`, `ConstantOfShape`,
//! `Cast`, `Identity`. These are the primary *producers* of shape-data — the
//! head of every shape-computation chain.

use onnx_runtime_ir::{Attribute, DataType, image_decoder::PixelFormat};

use crate::context::InferenceContext;
use crate::dim_expr::DimExpr;
use crate::error::ShapeInferError;
use crate::handlers::checked_axis;
use crate::registry::InferenceRegistry;
use crate::shape_data::ShapeData;

/// Image content determines height and width, while pixel_format fixes C.
fn image_decoder(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let invalid = |detail| ShapeInferError::Invalid {
        op: "ImageDecoder".into(),
        detail,
    };
    if let Some(rank) = ctx.input_rank(0)
        && rank != 1
    {
        return Err(invalid(format!(
            "encoded_stream must be rank 1, got rank {rank}"
        )));
    }
    if let Some(dtype) = ctx.input_dtype(0)
        && dtype != DataType::Uint8
    {
        return Err(invalid(format!(
            "encoded_stream must be UINT8, got {dtype:?}"
        )));
    }
    let pixel_format = PixelFormat::from_node(ctx.node).map_err(invalid)?;
    let height = ctx.fresh_dim();
    let width = ctx.fresh_dim();
    ctx.set_output(
        0,
        DataType::Uint8,
        vec![
            height,
            width,
            DimExpr::constant(pixel_format.channels() as i64),
        ],
    );
    Ok(())
}

/// `Shape`: emit the input's dims as a 1-D int64 tensor, and record those dims
/// as shape-data so downstream `Gather`/`Slice`/`Concat`/`Reshape` resolve.
pub fn shape(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let Some(input) = ctx.input_shape(0).map(<[DimExpr]>::to_vec) else {
        return Ok(());
    };
    let rank = i64::try_from(input.len()).map_err(|_| ShapeInferError::Invalid {
        op: "Shape".into(),
        detail: "input rank exceeds the supported integer range".into(),
    })?;
    // opset-15 start/end slicing of the dim list.
    let clamp = |v: i64| -> usize {
        let v = if v < 0 {
            v.checked_add(rank).unwrap_or(i64::MIN)
        } else {
            v
        };
        usize::try_from(v.clamp(0, rank)).expect("clamped shape axis fits usize")
    };
    let start = clamp(
        ctx.node
            .attr("start")
            .and_then(Attribute::as_int)
            .unwrap_or(0),
    );
    let end = clamp(
        ctx.node
            .attr("end")
            .and_then(Attribute::as_int)
            .unwrap_or(rank),
    );
    let elems: Vec<DimExpr> = input.get(start..end.max(start)).unwrap_or(&[]).to_vec();

    ctx.set_output(
        0,
        DataType::Int64,
        vec![DimExpr::constant(elems.len() as i64)],
    );
    ctx.set_output_shape_data(0, ShapeData::vector(DataType::Int64, elems));
    Ok(())
}

/// `Size`: the total element count as a rank-0 int64 scalar (symbolic when any
/// dim is symbolic).
pub fn size(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let Some(input) = ctx.input_shape(0).map(<[DimExpr]>::to_vec) else {
        return Ok(());
    };
    if input.iter().all(DimExpr::is_const) {
        let total = input.iter().try_fold(1usize, |total, dim| {
            let extent = usize::try_from(dim.as_const().expect("checked constant")).ok()?;
            total.checked_mul(extent)
        });
        if total.is_none_or(|total| total > isize::MAX as usize) {
            return Err(ShapeInferError::Invalid {
                op: "Size".into(),
                detail: "input element count exceeds isize::MAX".into(),
            });
        }
    }
    let total = DimExpr::product(&input);
    ctx.set_output(0, DataType::Int64, Vec::new());
    ctx.set_output_shape_data(0, ShapeData::scalar(DataType::Int64, total));
    Ok(())
}

/// `Constant`: derive shape, dtype, and (for small integer tensors) shape-data
/// from the node's attribute.
pub fn constant(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let node = ctx.node;
    if let Some(Attribute::Tensor(t)) = node.attr("value") {
        let shape = t
            .dims
            .iter()
            .map(|&d| DimExpr::constant(d as i64))
            .collect();
        ctx.set_output(0, t.dtype, shape);
        if let Some(sd) = ShapeData::from_tensor(t.dtype, &t.dims, &t.data) {
            ctx.set_output_shape_data(0, sd);
        }
        return Ok(());
    }
    if let Some(i) = node.attr("value_int").and_then(Attribute::as_int) {
        ctx.set_output(0, DataType::Int64, Vec::new());
        ctx.set_output_shape_data(0, ShapeData::scalar(DataType::Int64, DimExpr::constant(i)));
        return Ok(());
    }
    if let Some(v) = node.attr("value_ints").and_then(Attribute::as_ints) {
        let elems: Vec<DimExpr> = v.iter().map(|&x| DimExpr::constant(x)).collect();
        ctx.set_output(0, DataType::Int64, vec![DimExpr::constant(v.len() as i64)]);
        ctx.set_output_shape_data(0, ShapeData::vector(DataType::Int64, elems));
        return Ok(());
    }
    if node.attr("value_float").is_some() {
        ctx.set_output(0, DataType::Float32, Vec::new());
        return Ok(());
    }
    if let Some(Attribute::Floats(v)) = node.attr("value_floats") {
        ctx.set_output(
            0,
            DataType::Float32,
            vec![DimExpr::constant(v.len() as i64)],
        );
        return Ok(());
    }
    Ok(())
}

/// `ConstantOfShape`: output shape is the (shape-data) input vector; dtype from
/// the `value` attribute (default float32).
pub fn constant_of_shape(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let (dtype, fill) = value_attr_scalar(ctx.node);
    // The value tensor determines T2, even when the shape is a runtime input.
    let since = match dtype {
        DataType::Float16
        | DataType::Float32
        | DataType::Float64
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::Uint8
        | DataType::Uint16
        | DataType::Uint32
        | DataType::Uint64
        | DataType::Bool => 9,
        DataType::BFloat16
        | DataType::Float8E4M3FN
        | DataType::Float8E4M3FNUZ
        | DataType::Float8E5M2
        | DataType::Float8E5M2FNUZ => 20,
        DataType::Int4 | DataType::Uint4 => 21,
        DataType::Float4E2M1 => 23,
        DataType::Float8E8M0 => 24,
        DataType::Int2 | DataType::Uint2 => 25,
        _ => {
            return Err(ShapeInferError::Invalid {
                op: "ConstantOfShape".into(),
                detail: format!(
                    "the 'value' tensor dtype {dtype:?} is not admitted at opset {}; \
                     use a numeric or bool dtype supported by that ConstantOfShape revision",
                    ctx.opset("")
                ),
            });
        }
    };
    let opset = ctx.opset("");
    if opset < since {
        return Err(ShapeInferError::Invalid {
            op: "ConstantOfShape".into(),
            detail: format!(
                "the 'value' tensor dtype {dtype:?} requires opset {since} or later, \
                 but this node uses opset {opset}; export with opset {since} or later \
                 or choose a dtype supported at opset {opset}"
            ),
        });
    }
    if let Some(rank) = ctx.input_rank(0)
        && rank != 1
    {
        return Err(ShapeInferError::InvalidRank {
            op: "ConstantOfShape".into(),
            index: 0,
            rank,
            detail: "shape input must be a 1-D tensor".into(),
        });
    }
    if let Some(sd) = ctx.input_shape_data(0).cloned() {
        let shape = sd.as_shape();
        for dim in &shape {
            if let Some(extent) = dim.as_const()
                && !(0..=isize::MAX as i64).contains(&extent)
            {
                return Err(ShapeInferError::Invalid {
                    op: "ConstantOfShape".into(),
                    detail: format!("shape extent {extent} is outside 0..=isize::MAX"),
                });
            }
        }
        let numel_known = shape.iter().all(|d| d.as_const().is_some());
        ctx.set_output(0, dtype, shape.clone());
        // Small all-constant integer fills can themselves seed a chain.
        if let (Some(fill), true) = (
            fill,
            numel_known && (dtype.is_int() || dtype == DataType::Bool),
        ) {
            // Overflow-safe product: a pathological shape whose element count
            // exceeds i64 degrades to "no shape-data" rather than panicking or
            // wrapping (mirrors the DimExpr overflow contract).
            let numel: Option<i64> = shape
                .iter()
                .filter_map(|d| d.as_const())
                .try_fold(1i64, |acc, d| acc.checked_mul(d));
            if let Some(numel) = numel
                && (0..=1024).contains(&numel)
            {
                let elems = vec![fill; numel as usize];
                ctx.set_output_shape_data(0, ShapeData::vector(dtype, elems));
            }
        }
        return Ok(());
    }
    // The values of a runtime shape vector need not be known to preserve its
    // output rank and fill dtype. Keep every extent independently unknown.
    // Bound cold symbolic expansion, just as constant fill propagation above
    // is bounded; larger declarations remain unresolved rather than rejected.
    if let Some(rank) = ctx
        .input_shape(0)
        .and_then(|shape| shape.first())
        .and_then(DimExpr::as_const)
        .filter(|rank| (0..=1024).contains(rank))
    {
        let shape = (0..rank).map(|_| ctx.fresh_dim()).collect();
        ctx.set_output(0, dtype, shape);
    }
    Ok(())
}

/// `Cast`: shape-preserving dtype change; shape-data is cast through if the
/// target type stays integral.
pub fn cast(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let Some(to) = ctx.node.attr("to").and_then(Attribute::as_int) else {
        return Err(ShapeInferError::MissingAttribute {
            op: "Cast".into(),
            attr: "to".into(),
        });
    };
    let Some(dtype) = i32::try_from(to).ok().and_then(DataType::from_onnx) else {
        return Err(ShapeInferError::Invalid {
            op: "Cast".into(),
            detail: format!("unknown target dtype {to}"),
        });
    };
    if let Some(shape) = ctx.input_shape(0).map(<[DimExpr]>::to_vec) {
        ctx.set_output(0, dtype, shape);
    }
    if (dtype.is_int() || dtype == DataType::Bool)
        && let Some(sd) = ctx.input_shape_data(0).cloned()
    {
        ctx.set_output_shape_data(
            0,
            ShapeData {
                dtype,
                dims: sd.dims,
                elems: sd.elems,
                float_elems: None,
            },
        );
    }
    Ok(())
}

fn bit_cast(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    use onnx_runtime_ir::opset26::{bit_cast_target, validate_bit_cast};
    let invalid = |detail| ShapeInferError::Invalid {
        op: "BitCast".into(),
        detail,
    };
    let dtype = bit_cast_target(ctx.node).map_err(invalid)?;
    if let Some(input) = ctx.input_type(0) {
        validate_bit_cast(input.dtype, dtype).map_err(invalid)?;
        ctx.set_output(0, dtype, input.shape.clone());
    }
    // Bit reinterpretation is not a numeric cast of ShapeData.
    Ok(())
}

/// `Identity`: pass the input's type and shape-data straight through.
pub fn identity(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    if let Some(t) = ctx.input_type(0).cloned() {
        ctx.set_output_type(0, t);
    }
    if let Some(sd) = ctx.input_shape_data(0).cloned() {
        ctx.set_output_shape_data(0, sd);
    }
    Ok(())
}

/// `Dropout`: data is passed through and its optional trailing mask has the
/// same shape with a boolean element type.
pub fn dropout(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let Some(t) = ctx.input_type(0).cloned() else {
        return Ok(());
    };
    ctx.set_output_type(0, t.clone());
    if ctx.num_outputs() > 1 {
        ctx.set_output(1, DataType::Bool, t.shape);
    }
    Ok(())
}

/// `EyeLike`: preserve the matrix shape and optionally override its dtype.
fn eye_like(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let invalid = |detail| ShapeInferError::Invalid {
        op: "EyeLike".into(),
        detail,
    };
    let attrs = onnx_runtime_ir::eye_like::Attributes::parse(ctx.node).map_err(invalid)?;
    let dtype = attrs
        .resolve_dtype(ctx.opset(""), ctx.input_type(0).map(|input| input.dtype))
        .map_err(invalid)?;
    let Some(input) = ctx.input_type(0).cloned() else {
        return Ok(());
    };
    if input.rank() != 2 {
        return Err(ShapeInferError::InvalidRank {
            op: "EyeLike".into(),
            index: 0,
            rank: input.rank(),
            detail: "input must be a rank-2 tensor".into(),
        });
    }
    ctx.set_output(0, dtype.unwrap_or(input.dtype), input.shape);
    Ok(())
}

/// Read the `value` attribute of a `ConstantOfShape` as `(dtype, fill_scalar)`.
fn value_attr_scalar(node: &onnx_runtime_ir::Node) -> (DataType, Option<DimExpr>) {
    if let Some(Attribute::Tensor(t)) = node.attr("value") {
        let fill = ShapeData::from_tensor(t.dtype, &t.dims, &t.data)
            .and_then(|sd| sd.elems.into_iter().next());
        return (t.dtype, fill);
    }
    (DataType::Float32, None)
}

/// Register the data/shape source family.
pub fn register(reg: &mut InferenceRegistry) {
    reg.register("", "ImageDecoder", 20, image_decoder);
    reg.register("", "Shape", 1, shape);
    reg.register("", "Size", 1, size);
    reg.register("", "Constant", 1, constant);
    reg.register("", "ConstantOfShape", 1, constant_of_shape);
    reg.register("", "Cast", 1, cast);
    reg.register("", "CastLike", 1, cast_like);
    reg.register("", "BitCast", 26, bit_cast);
    reg.register("", "Identity", 1, identity);
    reg.register("", "Dropout", 1, dropout);
    reg.register("", "EyeLike", 9, eye_like);
    for version in [10, 13, 19, 21, 23, 25] {
        reg.register("", "QuantizeLinear", version, quantize_linear);
        reg.register("", "DequantizeLinear", version, dequantize_linear);
    }
    reg.register("", "DynamicQuantizeLinear", 11, dynamic_quantize_linear);
}

/// `CastLike(input, target_type)`: shape from input, dtype from the second
/// operand.
fn cast_like(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let dtype = ctx.input_dtype(1);
    if let (Some(shape), Some(dtype)) = (ctx.input_shape(0).map(<[DimExpr]>::to_vec), dtype) {
        ctx.set_output(0, dtype, shape);
    }
    Ok(())
}

fn quantized_output_dtype(ctx: &InferenceContext) -> Result<Option<DataType>, ShapeInferError> {
    let Some(raw) = ctx
        .node
        .attr("output_dtype")
        .and_then(Attribute::as_int)
        .filter(|&raw| raw != 0)
    else {
        return Ok(None);
    };
    i32::try_from(raw)
        .ok()
        .and_then(DataType::from_onnx)
        .map(Some)
        .ok_or_else(|| ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail: format!("unknown output_dtype {raw}"),
        })
}

fn validate_quantization_granularity(
    ctx: &InferenceContext,
    data_input: usize,
    scale_input: usize,
    zero_point_input: usize,
) -> Result<(), ShapeInferError> {
    let (Some(data), Some(scale)) = (ctx.input_type(data_input), ctx.input_type(scale_input))
    else {
        return Ok(());
    };
    let data_rank = data.rank();
    let scale_rank = scale.rank();
    let block_size = if ctx.opset("") >= 21 {
        ctx.node
            .attr("block_size")
            .and_then(Attribute::as_int)
            .unwrap_or(0)
    } else {
        0
    };
    if block_size == 0 && scale_rank == 0 {
        return Ok(());
    }
    if data_rank == 0 {
        return Err(ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail: "non-scalar scale cannot quantize a scalar input".into(),
        });
    }
    let raw_axis = ctx
        .node
        .attr("axis")
        .and_then(Attribute::as_int)
        .unwrap_or(1);
    let axis = checked_axis(raw_axis, data_rank).ok_or_else(|| ShapeInferError::Invalid {
        op: ctx.op().into(),
        detail: format!("axis {raw_axis} is out of range for rank {data_rank}"),
    })?;

    if block_size != 0 {
        if scale_rank != data_rank {
            return Err(ShapeInferError::Invalid {
                op: ctx.op().into(),
                detail: format!(
                    "blocked scale rank {scale_rank} must match input rank {data_rank}"
                ),
            });
        }
        if block_size <= 0 {
            return Err(ShapeInferError::Invalid {
                op: ctx.op().into(),
                detail: "blocked quantization requires a positive block_size".into(),
            });
        }
        let zero_point = ctx.input_type(zero_point_input);
        if let Some(zero_point) = zero_point
            && zero_point.rank() != data_rank
        {
            return Err(ShapeInferError::Invalid {
                op: ctx.op().into(),
                detail: format!(
                    "blocked zero-point rank {} must match input rank {data_rank}",
                    zero_point.rank()
                ),
            });
        }
        for dimension in 0..data_rank {
            let Some(data_extent) = data.shape[dimension].as_const() else {
                continue;
            };
            let expected = if dimension == axis {
                i128::from(data_extent)
                    .checked_add(i128::from(block_size) - 1)
                    .ok_or_else(|| ShapeInferError::Invalid {
                        op: ctx.op().into(),
                        detail: "blocked quantization extent arithmetic overflowed".into(),
                    })?
                    / i128::from(block_size)
            } else {
                i128::from(data_extent)
            };
            for (name, extent) in [
                ("scale", scale.shape[dimension].as_const()),
                (
                    "zero-point",
                    zero_point.and_then(|value| value.shape[dimension].as_const()),
                ),
            ] {
                if let Some(extent) = extent
                    && i128::from(extent) != expected
                {
                    return Err(ShapeInferError::Invalid {
                        op: ctx.op().into(),
                        detail: format!(
                            "blocked {name} dimension {dimension} is {extent}, expected {expected}"
                        ),
                    });
                }
            }
        }
        return Ok(());
    }

    if scale_rank == 1 {
        if let (Some(scale_extent), Some(data_extent)) =
            (scale.shape[0].as_const(), data.shape[axis].as_const())
            && scale_extent != data_extent
        {
            return Err(ShapeInferError::Invalid {
                op: ctx.op().into(),
                detail: format!(
                    "per-axis scale length {scale_extent} does not match input axis {axis} extent {data_extent}"
                ),
            });
        }
        return Ok(());
    }
    if ctx.opset("") < 21 || scale_rank != data_rank {
        return Err(ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail: format!("scale rank {scale_rank} must be 0, 1, or the input rank {data_rank}"),
        });
    }

    Err(ShapeInferError::Invalid {
        op: ctx.op().into(),
        detail: "blocked quantization requires a positive block_size".into(),
    })
}

/// `QuantizeLinear`: output shape follows x; its type follows zero_point,
/// `output_dtype` (opset 21+), or defaults to uint8.
fn quantize_linear(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let attribute_dtype = quantized_output_dtype(ctx)?;
    let dtype = if ctx.has_input(2) {
        let zero_point_dtype = ctx.input_dtype(2);
        if let (Some(attribute), Some(zero_point)) = (attribute_dtype, zero_point_dtype)
            && attribute != zero_point
        {
            return Err(ShapeInferError::Invalid {
                op: "QuantizeLinear".into(),
                detail: "output_dtype does not match y_zero_point dtype".into(),
            });
        }
        zero_point_dtype
    } else {
        Some(attribute_dtype.unwrap_or(DataType::Uint8))
    };
    if dtype
        .or(attribute_dtype)
        .is_some_and(onnx_runtime_ir::int16_quantization::is_code)
    {
        use onnx_runtime_ir::int16_quantization as q;
        let invalid = |detail| ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail,
        };
        let opset = ctx.opset("");
        q::validate_revision(ctx.node, opset, ctx.input_rank(1)).map_err(invalid)?;
        if let (Some(x), Some(scale)) = (ctx.input_dtype(0), ctx.input_dtype(1)) {
            q::validate_quantize_types(opset, x, scale).map_err(invalid)?;
            let precision = q::attribute_dtype(ctx.node, "precision").map_err(invalid)?;
            q::quantize_precision(precision, x, scale).map_err(invalid)?;
        }
    }
    validate_quantization_granularity(ctx, 0, 1, 2)?;
    if let (Some(shape), Some(dtype)) = (ctx.input_shape(0).map(<[DimExpr]>::to_vec), dtype) {
        ctx.set_output(0, dtype, shape);
    }
    Ok(())
}

/// `DequantizeLinear`: output shape follows x; 16-bit integer inputs can
/// override the scale's output dtype starting at opset 23.
fn dequantize_linear(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let mut output = ctx.input_dtype(1);
    if ctx
        .input_dtype(0)
        .or_else(|| ctx.input_dtype(2))
        .is_some_and(onnx_runtime_ir::int16_quantization::is_code)
    {
        use onnx_runtime_ir::int16_quantization as q;
        let invalid = |detail| ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail,
        };
        let opset = ctx.opset("");
        q::validate_revision(ctx.node, opset, ctx.input_rank(1)).map_err(invalid)?;
        if let Some(dtype) = output {
            q::validate_dequantize_scale(opset, dtype).map_err(invalid)?;
            output = Some(q::dequantize_output(ctx.node, dtype).map_err(invalid)?);
        }
    }
    validate_quantization_granularity(ctx, 0, 1, 2)?;
    if let (Some(shape), Some(dtype)) = (ctx.input_shape(0).map(<[DimExpr]>::to_vec), output) {
        ctx.set_output(0, dtype, shape);
    }
    Ok(())
}

/// `DynamicQuantizeLinear`: uint8 data with scalar float32 scale and uint8
/// zero_point.
fn dynamic_quantize_linear(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    if let Some(shape) = ctx.input_shape(0).map(<[DimExpr]>::to_vec) {
        ctx.set_output(0, DataType::Uint8, shape);
        ctx.set_output(1, DataType::Float32, Vec::new());
        ctx.set_output(2, DataType::Uint8, Vec::new());
    }
    Ok(())
}
