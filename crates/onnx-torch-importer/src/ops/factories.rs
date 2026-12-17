//! Lowering for ATen tensor factory ops (ported from `torch-onnx/_torchlib/ops/factories.py`).

use onnx_runtime_ir::{Attribute, DataType, ValueId};

use super::{DispatchOutcome, LoweringCtx, ScalarOrTensor};
use crate::error::Result;

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        "aten.arange.default"
            | "aten.arange.start"
            | "aten.arange.start_step"
            | "aten.linspace.default"
            | "aten.empty.memory_format"
            | "aten.empty.default"
            | "aten.empty_like.default"
            | "aten.empty_strided.default"
            | "aten.zeros.default"
            | "aten.zeros_like.default"
            | "aten.ones.default"
            | "aten.ones_like.default"
            | "aten.full.default"
            | "aten.full_like.default"
            | "aten.fill.Scalar"
            | "aten.fill.Tensor"
            | "aten.new_empty.default"
            | "aten.new_empty_strided.default"
            | "aten.new_zeros.default"
            | "aten.new_ones.default"
            | "aten.new_full.default"
            | "aten.scalar_tensor.default"
            | "aten.tensor.bool"
            | "aten.tensor.int"
            | "aten.tensor.float"
            | "aten.eye.default"
            | "aten.eye.m"
            | "aten.lift_fresh_copy.default"
    )
}

pub fn try_lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Option<DispatchOutcome> {
    if !supports(target) {
        return None;
    }
    Some(lower(ctx, target).into())
}

fn is_integral_scalar_or_tensor(ctx: &LoweringCtx<'_, '_>, v: &ScalarOrTensor) -> bool {
    match v {
        ScalarOrTensor::Int(_) | ScalarOrTensor::Bool(_) => true,
        ScalarOrTensor::Float(_) | ScalarOrTensor::Complex(_, _) => false,
        ScalarOrTensor::Tensor(id) => ctx.builder.dtype(*id).is_int(),
    }
}

fn range_supported_dtype(dt: DataType) -> bool {
    // Opset 27+ Range natively supports Float16, BFloat16, Float32, Float64, Int16, Int32, Int64.
    matches!(
        dt,
        DataType::Float16
            | DataType::BFloat16
            | DataType::Float32
            | DataType::Float64
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
    )
}

fn emit_arange(
    ctx: &mut LoweringCtx<'_, '_>,
    start: ScalarOrTensor,
    end: ScalarOrTensor,
    step: ScalarOrTensor,
    explicit_dtype: Option<DataType>,
) -> Result<ValueId> {
    let all_integral = is_integral_scalar_or_tensor(ctx, &start)
        && is_integral_scalar_or_tensor(ctx, &end)
        && is_integral_scalar_or_tensor(ctx, &step);
    let target_dt = explicit_dtype.unwrap_or(if all_integral {
        DataType::Int64
    } else {
        DataType::Float32
    });

    if range_supported_dtype(target_dt) && (all_integral || !target_dt.is_int()) {
        let s = ctx.materialize_as(&start, target_dt)?;
        let e = ctx.materialize_as(&end, target_dt)?;
        let d = ctx.materialize_as(&step, target_dt)?;
        Ok(ctx.builder.range(s, e, d))
    } else {
        let work_dt = if target_dt == DataType::Float64 {
            DataType::Float64
        } else {
            DataType::Float32
        };
        let s = ctx.materialize_as(&start, work_dt)?;
        let e = ctx.materialize_as(&end, work_dt)?;
        let d = ctx.materialize_as(&step, work_dt)?;
        let r = ctx.builder.range(s, e, d);
        Ok(ctx.builder.cast(r, target_dt))
    }
}

fn lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<ValueId> {
    match target {
        "aten.arange.default" => {
            let end = ctx.scalar_or_tensor_arg("end", 0)?;
            let dtype = ctx.opt_dtype_arg("dtype", 1)?;
            emit_arange(
                ctx,
                ScalarOrTensor::Int(0),
                end,
                ScalarOrTensor::Int(1),
                dtype,
            )
        }
        "aten.arange.start" => {
            let start = ctx.scalar_or_tensor_arg("start", 0)?;
            let end = ctx.scalar_or_tensor_arg("end", 1)?;
            let dtype = ctx.opt_dtype_arg("dtype", 2)?;
            emit_arange(ctx, start, end, ScalarOrTensor::Int(1), dtype)
        }
        "aten.arange.start_step" => {
            let start = ctx.scalar_or_tensor_arg("start", 0)?;
            let end = ctx.scalar_or_tensor_arg("end", 1)?;
            let step = match ctx.find_arg("step", 2) {
                Some(arg) => ctx.arg_to_scalar_or_tensor(arg, "step")?,
                None => ScalarOrTensor::Int(1),
            };
            let dtype = ctx.opt_dtype_arg("dtype", 3)?;
            emit_arange(ctx, start, end, step, dtype)
        }
        "aten.linspace.default" => {
            let start = ctx.float_arg("start", 0, None)?;
            let end = ctx.float_arg("end", 1, None)?;
            let steps = ctx.int_arg("steps", 2, None)?;
            let dtype = ctx.opt_dtype_arg("dtype", 3)?.unwrap_or(DataType::Float32);
            if steps <= 0 {
                let shape = ctx.builder.const_i64_vec(&[0]);
                return ctx.builder.constant_of_shape(shape, 0.0, dtype);
            }
            if steps == 1 {
                let shape = ctx.builder.const_i64_vec(&[1]);
                return ctx.builder.constant_of_shape(shape, start, dtype);
            }
            let zero = ctx.builder.const_i64(0);
            let limit = ctx.builder.const_i64(steps);
            let one = ctx.builder.const_i64(1);
            let idx = ctx.builder.range(zero, limit, one);
            let idx_f = ctx.builder.cast(idx, DataType::Float64);
            let delta = ctx.builder.const_f64((end - start) / ((steps - 1) as f64));
            let s_val = ctx.builder.const_f64(start);
            let scaled = ctx.builder.mul(idx_f, delta);
            let vals = ctx.builder.add(s_val, scaled);
            Ok(ctx.builder.cast(vals, dtype))
        }
        "aten.zeros.default" | "aten.empty.memory_format" | "aten.empty.default" => {
            let shape_elems = ctx.symints_arg("size", 0)?;
            let dtype = ctx.opt_dtype_arg("dtype", 1)?.unwrap_or(DataType::Float32);
            let shape = ctx.builder.build_shape_tensor(&shape_elems);
            ctx.builder.constant_of_shape(shape, 0.0, dtype)
        }
        "aten.empty_strided.default" => {
            let shape_elems = ctx.symints_arg("size", 0)?;
            let dtype = ctx.opt_dtype_arg("dtype", 2)?.unwrap_or(DataType::Float32);
            let shape = ctx.builder.build_shape_tensor(&shape_elems);
            ctx.builder.constant_of_shape(shape, 0.0, dtype)
        }
        "aten.ones.default" => {
            let shape_elems = ctx.symints_arg("size", 0)?;
            let dtype = ctx.opt_dtype_arg("dtype", 1)?.unwrap_or(DataType::Float32);
            let shape = ctx.builder.build_shape_tensor(&shape_elems);
            ctx.builder.constant_of_shape(shape, 1.0, dtype)
        }
        "aten.full.default" => {
            let shape_elems = ctx.symints_arg("size", 0)?;
            let fill = ctx.scalar_or_tensor_arg("fill_value", 1)?;
            let explicit_st = ctx.opt_scalar_type_arg("dtype", 2)?;
            let explicit_dtype = explicit_st
                .map(|st| st.to_onnx_storage_dtype("aten.full.default argument 'dtype'"))
                .transpose()?;
            let shape = ctx.builder.build_shape_tensor(&shape_elems);
            match fill {
                ScalarOrTensor::Bool(b) => {
                    let dt = explicit_dtype.unwrap_or(DataType::Bool);
                    ctx.builder
                        .constant_of_shape(shape, if b { 1.0 } else { 0.0 }, dt)
                }
                ScalarOrTensor::Int(i) => {
                    let dt = explicit_dtype.unwrap_or(DataType::Int64);
                    ctx.builder.constant_of_shape_int(shape, i, dt)
                }
                ScalarOrTensor::Float(f) => {
                    let dt = explicit_dtype.unwrap_or(DataType::Float32);
                    ctx.builder.constant_of_shape(shape, f, dt)
                }
                ScalarOrTensor::Complex(re, im) => {
                    let output_is_complex = explicit_st.map(|st| st.is_complex()).unwrap_or(true);
                    let dt = explicit_dtype
                        .or_else(|| crate::ops::complex::inferred_output_component_dtype(ctx))
                        .unwrap_or(DataType::Float32);
                    if output_is_complex {
                        let r = ctx.builder.constant_of_shape(shape, re, dt)?;
                        let i = ctx.builder.constant_of_shape(shape, im, dt)?;
                        Ok(crate::ops::complex::pack_parts(ctx.builder, r, i))
                    } else if dt.is_int() {
                        ctx.builder.constant_of_shape_int(shape, re as i64, dt)
                    } else if dt == DataType::Bool {
                        ctx.builder.constant_of_shape(
                            shape,
                            if re != 0.0 || im != 0.0 { 1.0 } else { 0.0 },
                            DataType::Bool,
                        )
                    } else {
                        ctx.builder.constant_of_shape(shape, re, dt)
                    }
                }
                ScalarOrTensor::Tensor(v) => {
                    let dt = explicit_dtype.unwrap_or_else(|| ctx.builder.dtype(v));
                    let v_cast = ctx.builder.cast(v, dt);
                    Ok(ctx.builder.expand(v_cast, shape))
                }
            }
        }
        "aten.zeros_like.default" | "aten.empty_like.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dtype = ctx
                .opt_dtype_arg("dtype", 1)?
                .unwrap_or_else(|| ctx.builder.dtype(x));
            let shape = ctx.builder.shape(x, None, None);
            ctx.builder.constant_of_shape(shape, 0.0, dtype)
        }
        "aten.ones_like.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dtype = ctx
                .opt_dtype_arg("dtype", 1)?
                .unwrap_or_else(|| ctx.builder.dtype(x));
            let shape = ctx.builder.shape(x, None, None);
            ctx.builder.constant_of_shape(shape, 1.0, dtype)
        }
        "aten.full_like.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let fill = ctx.scalar_or_tensor_arg("fill_value", 1)?;
            let dtype = ctx
                .opt_dtype_arg("dtype", 2)?
                .unwrap_or_else(|| ctx.builder.dtype(x));
            let shape = ctx.builder.shape(x, None, None);
            let scalar = ctx.materialize_as(&fill, dtype)?;
            Ok(ctx.builder.expand(scalar, shape))
        }
        "aten.fill.Scalar" | "aten.fill.Tensor" => {
            let x = ctx.tensor_arg("self", 0)?;
            let value = ctx.scalar_or_tensor_arg("value", 1)?;
            let dtype = ctx.builder.dtype(x);
            let shape = ctx.builder.shape(x, None, None);
            let scalar = ctx.materialize_as(&value, dtype)?;
            Ok(ctx.builder.expand(scalar, shape))
        }
        "aten.new_zeros.default" | "aten.new_empty.default" | "aten.new_empty_strided.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let shape_elems = ctx.symints_arg("size", 1)?;
            let dtype_pos = if target == "aten.new_empty_strided.default" {
                3
            } else {
                2
            };
            let dtype = ctx
                .opt_dtype_arg("dtype", dtype_pos)?
                .unwrap_or_else(|| ctx.builder.dtype(x));
            let shape = ctx.builder.build_shape_tensor(&shape_elems);
            ctx.builder.constant_of_shape(shape, 0.0, dtype)
        }
        "aten.new_ones.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let shape_elems = ctx.symints_arg("size", 1)?;
            let dtype = ctx
                .opt_dtype_arg("dtype", 2)?
                .unwrap_or_else(|| ctx.builder.dtype(x));
            let shape = ctx.builder.build_shape_tensor(&shape_elems);
            ctx.builder.constant_of_shape(shape, 1.0, dtype)
        }
        "aten.new_full.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let shape_elems = ctx.symints_arg("size", 1)?;
            let fill = ctx.scalar_or_tensor_arg("fill_value", 2)?;
            let dtype = ctx
                .opt_dtype_arg("dtype", 3)?
                .unwrap_or_else(|| ctx.builder.dtype(x));
            let shape = ctx.builder.build_shape_tensor(&shape_elems);
            let scalar = ctx.materialize_as(&fill, dtype)?;
            Ok(ctx.builder.expand(scalar, shape))
        }
        "aten.scalar_tensor.default" => {
            let s = ctx.scalar_or_tensor_arg("s", 0)?;
            let dtype = ctx.opt_dtype_arg("dtype", 1)?.unwrap_or(DataType::Float32);
            ctx.materialize_as(&s, dtype)
        }
        "aten.tensor.bool" => {
            let v = ctx.bool_arg("t", 0, None)?;
            let dt = ctx.opt_dtype_arg("dtype", 1)?.unwrap_or(DataType::Bool);
            ctx.builder.const_scalar(if v { 1.0 } else { 0.0 }, dt)
        }
        "aten.tensor.int" => {
            let v = ctx.int_arg("t", 0, None)?;
            let dt = ctx.opt_dtype_arg("dtype", 1)?.unwrap_or(DataType::Int64);
            ctx.builder.const_int_scalar(v, dt)
        }
        "aten.tensor.float" => {
            let v = ctx.float_arg("t", 0, None)?;
            let dt = ctx.opt_dtype_arg("dtype", 1)?.unwrap_or(DataType::Float32);
            ctx.builder.const_scalar(v, dt)
        }
        "aten.eye.default" | "aten.eye.m" => {
            let n = ctx.int_arg("n", 0, None)?;
            let m = if target == "aten.eye.m" {
                ctx.int_arg("m", 1, Some(n))?
            } else {
                n
            };
            let dtype_pos = if target == "aten.eye.m" { 2 } else { 1 };
            let dtype = ctx
                .opt_dtype_arg("dtype", dtype_pos)?
                .unwrap_or(DataType::Float32);
            let shape = ctx.builder.const_i64_vec(&[n, m]);
            let zeros = ctx.builder.constant_of_shape(shape, 0.0, dtype)?;
            Ok(ctx.builder.emit1(
                "EyeLike",
                vec![Some(zeros)],
                dtype,
                vec![("dtype", Attribute::Int(i64::from(dtype.to_onnx())))],
            ))
        }
        "aten.lift_fresh_copy.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(ctx.builder.identity(x))
        }
        _ => unreachable!(),
    }
}
