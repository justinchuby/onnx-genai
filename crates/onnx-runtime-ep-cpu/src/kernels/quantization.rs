//! Standard ONNX linear quantization kernels.

use std::borrow::Cow;
use std::mem::MaybeUninit;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::int16_quantization as q16;
use onnx_runtime_ir::{DataType, Node};

use super::{check_arity, outputs_actually_overlap, to_dense_bytes, write_dense_bytes};
use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed,
    to_dense_f32_widen, validate_host_output, write_dense,
};

#[cfg(not(miri))]
const MIN_PARALLEL_QUANT_ELEMS: usize = 32 * 1024;
#[cfg(miri)]
const MIN_PARALLEL_QUANT_ELEMS: usize = 32;

#[cfg(not(miri))]
const QUANT_TASK_WORK_ELEMS: usize = 16 * 1024;
#[cfg(miri)]
const QUANT_TASK_WORK_ELEMS: usize = 16;

#[cfg(test)]
static PARALLEL_QUANT_NATIVE_DISPATCHES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_parallel_quant_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if backend == crate::task_runtime::Backend::Native {
        PARALLEL_QUANT_NATIVE_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

fn validate_host_input(op: &str, slot: usize, input: &TensorView) -> Result<()> {
    input.validate()?;
    if !input.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "{op}: input {slot} is on non-host device {:?}; transfer it to CPU first",
                input.device
            ),
        });
    }
    Ok(())
}

pub struct QuantizeLinearKernel {
    axis: i64,
    block_size: Option<usize>,
    output_dtype: Option<DataType>,
    precision: std::result::Result<Option<DataType>, String>,
    int16: Option<(u64, Node)>,
}

struct QuantizeLinearFactory {
    int16_revision: Option<u64>,
}

pub(crate) fn register_linear_quantization(
    registry: &mut onnx_runtime_ep_api::OpRegistry,
    native: bool,
) {
    use onnx_runtime_ep_api::{OpKey, WorkspacePlanning};
    for version in [10, 13, 19, 21, 23, 25] {
        let int16_revision = native.then_some(version);
        registry.register(
            OpKey::new("QuantizeLinear", "", version),
            WorkspacePlanning::None,
            Box::new(QuantizeLinearFactory { int16_revision }),
        );
        registry.register(
            OpKey::new("DequantizeLinear", "", version),
            WorkspacePlanning::None,
            Box::new(DequantizeLinearFactory { int16_revision }),
        );
    }
}

impl KernelFactory for QuantizeLinearFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(QuantizeLinearKernel {
            int16: self.int16_revision.map(|revision| (revision, node.clone())),
            output_dtype: q16::attribute_dtype(node, "output_dtype")
                .ok()
                .flatten()
                .filter(|&dtype| q16::is_code(dtype)),
            precision: q16::attribute_dtype(node, "precision"),
            axis: node.attr("axis").and_then(|a| a.as_int()).unwrap_or(1),
            block_size: node
                .attr("block_size")
                .and_then(|a| a.as_int())
                .filter(|&n| n > 0)
                .map(|n| n as usize),
        }))
    }
}

pub struct DequantizeLinearKernel {
    axis: i64,
    block_size: Option<usize>,
    output_dtype: Option<DataType>,
    int16: Option<(u64, Node)>,
}

struct DequantizeLinearFactory {
    int16_revision: Option<u64>,
}

impl KernelFactory for DequantizeLinearFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(DequantizeLinearKernel {
            int16: self.int16_revision.map(|revision| (revision, node.clone())),
            axis: node.attr("axis").and_then(|a| a.as_int()).unwrap_or(1),
            block_size: node
                .attr("block_size")
                .and_then(|a| a.as_int())
                .filter(|&n| n > 0)
                .map(|n| n as usize),
            output_dtype: match node
                .attr("output_dtype")
                .and_then(|a| a.as_int())
                .unwrap_or(0)
            {
                0 => None,
                1 => Some(DataType::Float32),
                10 => Some(DataType::Float16),
                16 => Some(DataType::BFloat16),
                dtype => {
                    return Err(EpError::KernelFailed(format!(
                        "DequantizeLinear: output_dtype={dtype} is unsupported on CPU; use FLOAT, FLOAT16 or BFLOAT16"
                    )));
                }
            },
        }))
    }
}

pub struct DynamicQuantizeLinearKernel;
pub struct DynamicQuantizeLinearFactory;

impl KernelFactory for DynamicQuantizeLinearFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(DynamicQuantizeLinearKernel))
    }
}

impl Kernel for QuantizeLinearKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("QuantizeLinear", inputs, outputs, 2, 3, 1)?;
        for (slot, input) in inputs.iter().enumerate() {
            if slot == 2 && input.is_absent() {
                continue;
            }
            validate_host_input("QuantizeLinear", slot, input)?;
        }
        validate_host_output("QuantizeLinear", &outputs[0])?;
        if outputs[0].shape != inputs[0].shape {
            return Err(EpError::KernelFailed(format!(
                "QuantizeLinear: output shape {:?} must match input shape {:?}",
                outputs[0].shape, inputs[0].shape
            )));
        }
        if let Some((revision, node)) = &self.int16
            && q16::is_code(outputs[0].dtype)
        {
            return self.quantize_int16(*revision, node, inputs, &mut outputs[0]);
        }
        let zp_dtype = if inputs.len() == 3 && !inputs[2].is_absent() {
            inputs[2].dtype
        } else {
            DataType::Uint8
        };
        if outputs[0].dtype != zp_dtype {
            return Err(EpError::KernelFailed(format!(
                "QuantizeLinear: output dtype {:?} must match zero_point dtype {zp_dtype:?}",
                outputs[0].dtype
            )));
        }
        if !matches!(
            inputs[0].dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(EpError::KernelFailed(format!(
                "QuantizeLinear: only Float32, Float16, and BFloat16 inputs are supported, got {:?}",
                inputs[0].dtype
            )));
        }
        if !matches!(
            inputs[1].dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(EpError::KernelFailed(format!(
                "QuantizeLinear: only Float32, Float16, and BFloat16 scales are supported, got {:?}",
                inputs[1].dtype
            )));
        }
        // Validate parameter shapes up front before materializing `scale` or `zp`
        // so oversized invalid strided views fail immediately without allocating.
        let zp_shape = inputs.get(2).filter(|v| !v.is_absent()).map(|v| v.shape);
        let params = Params::from_shapes(
            "QuantizeLinear",
            inputs[0].shape,
            inputs[1].shape,
            zp_shape,
            self.axis,
            self.block_size,
        )?;
        let zp = if inputs.len() == 3 && !inputs[2].is_absent() {
            read_integers("QuantizeLinear", &inputs[2], false)?
        } else {
            vec![0]
        };
        let mut staged_u8: Vec<u8> = Vec::new();
        let mut staged_i8: Vec<i8> = Vec::new();
        let mut staged_i32: Vec<i32> = Vec::new();
        let direct;
        {
            let scale_cow = to_dense_f32_widen("QuantizeLinear", &inputs[1])?;
            let scale: &[f32] = &scale_cow;
            validate_scale_and_zp("QuantizeLinear", scale, &zp)?;
            let len = onnx_runtime_ir::checked_numel(inputs[0].shape).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "QuantizeLinear: input shape {:?} overflows element count",
                    inputs[0].shape
                ))
            })?;
            if len == 0 {
                if !matches!(zp_dtype, DataType::Int8 | DataType::Uint8 | DataType::Int32) {
                    return Err(EpError::KernelFailed(format!(
                        "QuantizeLinear: unsupported output dtype {zp_dtype:?}"
                    )));
                }
                return Ok(());
            }
            let x_cow = to_dense_f32_widen("QuantizeLinear", &inputs[0])?;
            let x: &[f32] = &x_cow;
            let mut read_ranges = Vec::with_capacity(2);
            if let Cow::Borrowed(s) = &x_cow {
                read_ranges.push(slice_byte_range(s));
            }
            if let Cow::Borrowed(s) = &scale_cow {
                read_ranges.push(slice_byte_range(s));
            }

            match zp_dtype {
                DataType::Uint8 => {
                    direct =
                        output_direct_write_eligible_typed::<u8>(&outputs[0], len, &read_ranges);
                    if direct {
                        // SAFETY: disjoint aligned contiguous host output of `len` u8s.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                outputs[0].data_ptr_mut::<MaybeUninit<u8>>(),
                                len,
                            )
                        };
                        quantize_f32_into(x, scale, &zp, &params, dst, |q| {
                            q.clamp(0, i64::from(u8::MAX)) as u8
                        });
                    } else {
                        staged_u8.try_reserve_exact(len).map_err(|_| {
                            EpError::KernelFailed(format!(
                                "QuantizeLinear: failed to allocate {len} output elements"
                            ))
                        })?;
                        quantize_f32_into(
                            x,
                            scale,
                            &zp,
                            &params,
                            &mut staged_u8.spare_capacity_mut()[..len],
                            |q| q.clamp(0, i64::from(u8::MAX)) as u8,
                        );
                        // SAFETY: initialized all `len` slots.
                        unsafe { staged_u8.set_len(len) };
                    }
                }
                DataType::Int8 => {
                    direct =
                        output_direct_write_eligible_typed::<i8>(&outputs[0], len, &read_ranges);
                    if direct {
                        // SAFETY: disjoint aligned contiguous host output of `len` i8s.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                outputs[0].data_ptr_mut::<MaybeUninit<i8>>(),
                                len,
                            )
                        };
                        quantize_f32_into(x, scale, &zp, &params, dst, |q| {
                            q.clamp(i64::from(i8::MIN), i64::from(i8::MAX)) as i8
                        });
                    } else {
                        staged_i8.try_reserve_exact(len).map_err(|_| {
                            EpError::KernelFailed(format!(
                                "QuantizeLinear: failed to allocate {len} output elements"
                            ))
                        })?;
                        quantize_f32_into(
                            x,
                            scale,
                            &zp,
                            &params,
                            &mut staged_i8.spare_capacity_mut()[..len],
                            |q| q.clamp(i64::from(i8::MIN), i64::from(i8::MAX)) as i8,
                        );
                        // SAFETY: initialized all `len` slots.
                        unsafe { staged_i8.set_len(len) };
                    }
                }
                DataType::Int32 => {
                    direct =
                        output_direct_write_eligible_typed::<i32>(&outputs[0], len, &read_ranges);
                    if direct {
                        // SAFETY: disjoint aligned contiguous host output of `len` i32s.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                outputs[0].data_ptr_mut::<MaybeUninit<i32>>(),
                                len,
                            )
                        };
                        quantize_f32_into(x, scale, &zp, &params, dst, |q| {
                            q.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
                        });
                    } else {
                        staged_i32.try_reserve_exact(len).map_err(|_| {
                            EpError::KernelFailed(format!(
                                "QuantizeLinear: failed to allocate {len} output elements"
                            ))
                        })?;
                        quantize_f32_into(
                            x,
                            scale,
                            &zp,
                            &params,
                            &mut staged_i32.spare_capacity_mut()[..len],
                            |q| q.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
                        );
                        // SAFETY: initialized all `len` slots.
                        unsafe { staged_i32.set_len(len) };
                    }
                }
                other => {
                    return Err(EpError::KernelFailed(format!(
                        "QuantizeLinear: unsupported output dtype {other:?}"
                    )));
                }
            }
        }
        if direct {
            return Ok(());
        }
        match zp_dtype {
            DataType::Uint8 => write_dense::<u8>(&mut outputs[0], &staged_u8),
            DataType::Int8 => write_dense::<i8>(&mut outputs[0], &staged_i8),
            DataType::Int32 => write_dense::<i32>(&mut outputs[0], &staged_i32),
            _ => unreachable!(),
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn quantize_f32_into<Out: Copy + Send>(
    x: &[f32],
    scale: &[f32],
    zp: &[i64],
    params: &Params,
    dst: &mut [MaybeUninit<Out>],
    clamp: fn(i64) -> Out,
) {
    let len = x.len();
    let scalar_params = params.count == 1;
    let scalar_zp = zp.len() == 1;
    let zp0 = zp[0];
    let s0 = scale[0];

    let run_range = |start: usize, out_slice: &mut [MaybeUninit<Out>]| {
        if scalar_params {
            for (i, slot) in out_slice.iter_mut().enumerate() {
                let q = ((x[start + i] / s0).round_ties_even() as i64).saturating_add(zp0);
                slot.write(clamp(q));
            }
        } else if scalar_zp {
            for (i, slot) in out_slice.iter_mut().enumerate() {
                let p = params.at(start + i);
                let q = ((x[start + i] / scale[p]).round_ties_even() as i64).saturating_add(zp0);
                slot.write(clamp(q));
            }
        } else {
            for (i, slot) in out_slice.iter_mut().enumerate() {
                let p = params.at(start + i);
                let q = ((x[start + i] / scale[p]).round_ties_even() as i64).saturating_add(zp[p]);
                slot.write(clamp(q));
            }
        }
    };

    if len >= MIN_PARALLEL_QUANT_ELEMS && crate::task_runtime::caller_has_standard_fp_mode() {
        let min_elems = QUANT_TASK_WORK_ELEMS.clamp(1, len);
        if len / min_elems >= 2 {
            let backend = crate::task_runtime::chunk_runs_mut(dst, 1, min_elems, |start, run| {
                let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                run_range(start, run);
            });
            record_parallel_quant_dispatch(backend);
            return;
        }
    }
    run_range(0, dst);
}

impl QuantizeLinearKernel {
    fn quantize_int16(
        &self,
        revision: u64,
        node: &Node,
        inputs: &[TensorView],
        out: &mut TensorMut,
    ) -> Result<()> {
        let op = "QuantizeLinear";
        let invalid = |detail| EpError::KernelFailed(format!("{op}: {detail}"));
        q16::validate_revision(node, revision, Some(inputs[1].shape.len())).map_err(invalid)?;
        q16::validate_quantize_types(revision, inputs[0].dtype, inputs[1].dtype)
            .map_err(invalid)?;
        let zp = inputs.get(2).filter(|v| !v.is_absent());
        let expected = zp
            .map(|z| z.dtype)
            .or(self.output_dtype)
            .unwrap_or(DataType::Uint8);
        if out.dtype != expected || self.output_dtype.is_some_and(|dtype| dtype != expected) {
            return Err(invalid(format!(
                "output dtype {:?}, zero_point dtype {:?} and output_dtype {:?} must agree",
                out.dtype,
                zp.map(|z| z.dtype),
                self.output_dtype
            )));
        }
        let precision = q16::quantize_precision(
            *self
                .precision
                .as_ref()
                .map_err(|detail| invalid(detail.clone()))?,
            inputs[0].dtype,
            inputs[1].dtype,
        )
        .map_err(invalid)?;
        let params = Params::from_shapes(
            op,
            inputs[0].shape,
            inputs[1].shape,
            zp.map(|v| v.shape),
            self.axis,
            self.block_size,
        )?;
        let read = |view: &TensorView| -> Result<Vec<f64>> {
            if view.dtype == DataType::Int32 {
                Ok(read_integers(op, view, false)?
                    .into_iter()
                    .map(|value| value as f64)
                    .collect())
            } else {
                Ok(read_floats(op, view)?.into_iter().map(f64::from).collect())
            }
        };
        let scale = read(&inputs[1])?;
        let zeros = zp.map_or_else(|| Ok(vec![0]), |view| read_integers(op, view, true))?;
        validate_scale_and_zp(op, &scale, &zeros)?;
        if inputs[0].shape.contains(&0) {
            return Ok(());
        }
        let x = read(&inputs[0])?;
        let narrow = |value: f64| match precision {
            DataType::Float16 => half::f16::from_f64(value).to_f64(),
            DataType::BFloat16 => half::bf16::from_f64(value).to_f64(),
            _ => value,
        };
        let mut bytes = Vec::with_capacity(x.len() * out.dtype.byte_size());
        for (i, value) in x.into_iter().enumerate() {
            let p = params.at(i);
            let quotient = if precision == DataType::Float32 {
                f64::from(value as f32 / scale[p] as f32)
            } else {
                narrow(narrow(value) / narrow(scale[p]))
            };
            let code = (quotient.round_ties_even() as i64)
                .saturating_add(zeros[if zp.is_some() { p } else { 0 }]);
            write_integer(&mut bytes, out.dtype, code)?;
        }
        write_dense_bytes(out, &bytes)
    }
}

impl Kernel for DequantizeLinearKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("DequantizeLinear", inputs, outputs, 2, 3, 1)?;
        for (slot, input) in inputs.iter().enumerate() {
            if slot == 2 && input.is_absent() {
                continue;
            }
            validate_host_input("DequantizeLinear", slot, input)?;
        }
        validate_host_output("DequantizeLinear", &outputs[0])?;
        if outputs[0].shape != inputs[0].shape {
            return Err(EpError::KernelFailed(format!(
                "DequantizeLinear: output shape {:?} must match input shape {:?}",
                outputs[0].shape, inputs[0].shape
            )));
        }
        let accepts_int16 = self.int16.is_some();
        if let Some((revision, node)) = &self.int16
            && q16::is_code(inputs[0].dtype)
        {
            let invalid = |detail| EpError::KernelFailed(format!("DequantizeLinear: {detail}"));
            q16::validate_revision(node, *revision, Some(inputs[1].shape.len()))
                .map_err(invalid)?;
            q16::validate_dequantize_scale(*revision, inputs[1].dtype).map_err(invalid)?;
        }
        if !matches!(
            inputs[1].dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(EpError::KernelFailed(format!(
                "DequantizeLinear: only Float32, Float16, and BFloat16 scales are supported, got {:?}",
                inputs[1].dtype
            )));
        }
        let output_dtype = self.output_dtype.unwrap_or(inputs[1].dtype);
        if outputs[0].dtype != output_dtype {
            return Err(EpError::KernelFailed(format!(
                "DequantizeLinear: output dtype {:?} must match resolved dtype {output_dtype:?}",
                outputs[0].dtype
            )));
        }
        let zp_shape = inputs.get(2).filter(|v| !v.is_absent()).map(|v| v.shape);
        let params = Params::from_shapes(
            "DequantizeLinear",
            inputs[0].shape,
            inputs[1].shape,
            zp_shape,
            self.axis,
            self.block_size,
        )?;
        let zp = if inputs.len() == 3 && !inputs[2].is_absent() {
            if inputs[2].dtype != inputs[0].dtype {
                return Err(EpError::KernelFailed(format!(
                    "DequantizeLinear: zero_point dtype {:?} must match input dtype {:?}",
                    inputs[2].dtype, inputs[0].dtype
                )));
            }
            let values = read_integers("DequantizeLinear", &inputs[2], accepts_int16)?;
            if inputs[0].dtype == DataType::Int32 && values.iter().any(|&v| v != 0) {
                return Err(EpError::KernelFailed(
                    "DequantizeLinear: Int32 zero_point must be all zeros per the ONNX specification"
                        .into(),
                ));
            }
            values
        } else {
            vec![0]
        };
        let len = onnx_runtime_ir::checked_numel(inputs[0].shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "DequantizeLinear: input shape {:?} overflows element count",
                inputs[0].shape
            ))
        })?;
        match inputs[0].dtype {
            DataType::Uint8 => dequantize_dispatch_out::<u8>(
                &params,
                inputs,
                &mut outputs[0],
                &zp,
                len,
                output_dtype,
            ),
            DataType::Int8 => dequantize_dispatch_out::<i8>(
                &params,
                inputs,
                &mut outputs[0],
                &zp,
                len,
                output_dtype,
            ),
            DataType::Int16 if accepts_int16 => dequantize_dispatch_out::<i16>(
                &params,
                inputs,
                &mut outputs[0],
                &zp,
                len,
                output_dtype,
            ),
            DataType::Uint16 if accepts_int16 => dequantize_dispatch_out::<u16>(
                &params,
                inputs,
                &mut outputs[0],
                &zp,
                len,
                output_dtype,
            ),
            DataType::Int32 => dequantize_dispatch_out::<i32>(
                &params,
                inputs,
                &mut outputs[0],
                &zp,
                len,
                output_dtype,
            ),
            DataType::Int4 | DataType::Uint4 => {
                let scale = read_floats("DequantizeLinear", &inputs[1])?;
                validate_scale_and_zp("DequantizeLinear", &scale, &zp)?;
                if len == 0 {
                    return Ok(());
                }
                let x = read_integers("DequantizeLinear", &inputs[0], accepts_int16)?;
                let out: Vec<f32> = x
                    .into_iter()
                    .enumerate()
                    .map(|(i, value)| {
                        let p = params.at(i);
                        (value - zp[if zp.len() == 1 { 0 } else { p }]) as f32 * scale[p]
                    })
                    .collect();
                write_floats(&mut outputs[0], &out)
            }
            other => {
                let extra = if accepts_int16 { "Int16, Uint16, " } else { "" };
                Err(EpError::KernelFailed(format!(
                    "DequantizeLinear: expected Int4, Uint4, Int8, Uint8, {extra}or Int32 quantized tensors, got {other:?}"
                )))
            }
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn dequantize_dispatch_out<In: NumericElem + Copy + Send + Sync + Into<i64>>(
    params: &Params,
    inputs: &[TensorView],
    output: &mut TensorMut,
    zp: &[i64],
    len: usize,
    output_dtype: DataType,
) -> Result<()> {
    match output_dtype {
        DataType::Float32 => dequantize_typed::<In, f32>(params, inputs, output, zp, len, |v| v),
        DataType::Float16 => {
            dequantize_typed::<In, half::f16>(params, inputs, output, zp, len, half::f16::from_f32)
        }
        DataType::BFloat16 => dequantize_typed::<In, half::bf16>(
            params,
            inputs,
            output,
            zp,
            len,
            half::bf16::from_f32,
        ),
        other => Err(EpError::KernelFailed(format!(
            "DequantizeLinear: floating output must be Float32, Float16, or BFloat16, got {other:?}"
        ))),
    }
}

fn dequantize_typed<
    In: NumericElem + Copy + Send + Sync + Into<i64>,
    Out: NumericElem + Copy + Send,
>(
    params: &Params,
    inputs: &[TensorView],
    output: &mut TensorMut,
    zp: &[i64],
    len: usize,
    narrow: fn(f32) -> Out,
) -> Result<()> {
    let mut staged: Vec<Out> = Vec::new();
    let direct;
    {
        let scale_cow = to_dense_f32_widen("DequantizeLinear", &inputs[1])?;
        let scale: &[f32] = &scale_cow;
        validate_scale_and_zp("DequantizeLinear", scale, zp)?;
        if len == 0 {
            return Ok(());
        }
        let x_cow = to_dense_borrowed::<In>("DequantizeLinear", &inputs[0])?;
        let x: &[In] = &x_cow;
        let mut read_ranges = Vec::with_capacity(2);
        if let Cow::Borrowed(s) = &x_cow {
            read_ranges.push(slice_byte_range(s));
        }
        if let Cow::Borrowed(s) = &scale_cow {
            read_ranges.push(slice_byte_range(s));
        }
        direct = output_direct_write_eligible_typed::<Out>(output, len, &read_ranges);

        let scalar_params = params.count == 1;
        let scalar_zp = zp.len() == 1;
        let zp0 = zp[0];
        let s0 = scale[0];

        let run_range = |start: usize, out_slice: &mut [MaybeUninit<Out>]| {
            if scalar_params {
                for (i, slot) in out_slice.iter_mut().enumerate() {
                    let v = (x[start + i].into() - zp0) as f32 * s0;
                    slot.write(narrow(v));
                }
            } else if scalar_zp {
                for (i, slot) in out_slice.iter_mut().enumerate() {
                    let p = params.at(start + i);
                    let v = (x[start + i].into() - zp0) as f32 * scale[p];
                    slot.write(narrow(v));
                }
            } else {
                for (i, slot) in out_slice.iter_mut().enumerate() {
                    let p = params.at(start + i);
                    let v = (x[start + i].into() - zp[p]) as f32 * scale[p];
                    slot.write(narrow(v));
                }
            }
        };

        let fill = |dst: &mut [MaybeUninit<Out>]| {
            if len >= MIN_PARALLEL_QUANT_ELEMS && crate::task_runtime::caller_has_standard_fp_mode()
            {
                let min_elems = QUANT_TASK_WORK_ELEMS.clamp(1, len);
                if len / min_elems >= 2 {
                    let backend =
                        crate::task_runtime::chunk_runs_mut(dst, 1, min_elems, |start, run| {
                            let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                            run_range(start, run);
                        });
                    record_parallel_quant_dispatch(backend);
                    return;
                }
            }
            run_range(0, dst);
        };

        if direct {
            // SAFETY: disjoint aligned contiguous host output of `len` `Out`s.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<Out>>(), len)
            };
            fill(dst);
        } else {
            staged.try_reserve_exact(len).map_err(|_| {
                EpError::KernelFailed(format!(
                    "DequantizeLinear: failed to allocate {len} output elements"
                ))
            })?;
            fill(&mut staged.spare_capacity_mut()[..len]);
            // SAFETY: `fill` initialized all `len` slots.
            unsafe { staged.set_len(len) };
        }
    }
    if direct {
        Ok(())
    } else {
        write_dense::<Out>(output, &staged)
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Exact O(rank) disjointness check between a potentially large strided tensor
/// and a scalar output, avoiding the 65,536-element cap of general enumeration
/// when regular stride periodicity proves the scalar sits strictly in a gap.
fn strided_tensor_overlaps_scalar(tensor: &TensorMut, scalar: &TensorMut) -> bool {
    if tensor.shape.contains(&0) {
        return false;
    }
    let s_size = scalar.dtype.byte_size();
    let t_size = tensor.dtype.byte_size();
    if s_size == 0 || t_size == 0 {
        return false;
    }
    let Some(s_start) = (scalar.data.0 as usize).checked_add(scalar.byte_offset) else {
        return true;
    };
    let Some(s_end) = s_start.checked_add(s_size) else {
        return true;
    };
    let Some(t_origin) = (tensor.data.0 as usize).checked_add(tensor.byte_offset) else {
        return true;
    };
    let mut min_off = 0i128;
    let mut max_off = 0i128;
    let mut stride_gcd = 0u128;
    for (&dim, &stride) in tensor.shape.iter().zip(tensor.strides.iter()) {
        if dim <= 1 || stride == 0 {
            continue;
        }
        let step_bytes = i128::from(stride) * (t_size as i128);
        let span = step_bytes * ((dim - 1) as i128);
        if span < 0 {
            min_off += span;
        } else {
            max_off += span;
        }
        stride_gcd = gcd_u128(stride_gcd, step_bytes.unsigned_abs());
    }
    let t_min = (t_origin as i128) + min_off;
    let t_max_end = (t_origin as i128) + max_off + (t_size as i128);
    if (s_end as i128) <= t_min || t_max_end <= (s_start as i128) {
        return false;
    }
    // Every written element of `tensor` starts at `t_origin + k * stride_gcd`.
    // If `stride_gcd > t_size` and no byte in `[s_start, s_end)` falls inside
    // `[0, t_size)` modulo `stride_gcd`, the scalar sits strictly in a stride gap.
    if stride_gcd > t_size as u128 {
        let mut any_hit = false;
        for addr in s_start..s_end {
            let rem = ((addr as i128) - (t_origin as i128)).rem_euclid(stride_gcd as i128) as u128;
            if rem < t_size as u128 {
                any_hit = true;
                break;
            }
        }
        if !any_hit {
            return false;
        }
    }
    outputs_actually_overlap(tensor, scalar)
}

impl Kernel for DynamicQuantizeLinearKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("DynamicQuantizeLinear", inputs, outputs, 1, 1, 3)?;
        validate_host_input("DynamicQuantizeLinear", 0, &inputs[0])?;
        for out in outputs.iter() {
            validate_host_output("DynamicQuantizeLinear", out)?;
        }
        if inputs[0].dtype != DataType::Float32 {
            return Err(EpError::KernelFailed(format!(
                "DynamicQuantizeLinear: input dtype must be Float32 per the ONNX schema, got {:?}; \
                 cast the input to Float32 or use QuantizeLinear with a BFloat16 scale",
                inputs[0].dtype,
            )));
        }
        if outputs[0].dtype != DataType::Uint8
            || outputs[1].dtype != DataType::Float32
            || outputs[2].dtype != DataType::Uint8
        {
            return Err(EpError::KernelFailed(
                "DynamicQuantizeLinear: output dtypes must be Uint8, Float32, Uint8".into(),
            ));
        }
        if outputs[0].shape != inputs[0].shape {
            return Err(EpError::KernelFailed(format!(
                "DynamicQuantizeLinear: output 0 shape {:?} must match input shape {:?}",
                outputs[0].shape, inputs[0].shape
            )));
        }
        if !outputs[1].shape.is_empty() || !outputs[2].shape.is_empty() {
            return Err(EpError::KernelFailed(format!(
                "DynamicQuantizeLinear: scale and zero_point outputs must be scalars, got {:?} and {:?}",
                outputs[1].shape, outputs[2].shape
            )));
        }
        if strided_tensor_overlaps_scalar(&outputs[0], &outputs[1])
            || strided_tensor_overlaps_scalar(&outputs[0], &outputs[2])
            || outputs_actually_overlap(&outputs[1], &outputs[2])
        {
            return Err(EpError::KernelFailed(
                "DynamicQuantizeLinear: output buffers must not overlap".into(),
            ));
        }

        let len = onnx_runtime_ir::checked_numel(inputs[0].shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "DynamicQuantizeLinear: input shape {:?} overflows element count",
                inputs[0].shape
            ))
        })?;
        let mut staged_y: Vec<u8> = Vec::new();
        let mut direct_y = false;
        let (scale, zp);
        {
            let x_cow = to_dense_borrowed::<f32>("DynamicQuantizeLinear", &inputs[0])?;
            let x: &[f32] = &x_cow;
            let (mut min, mut max) = (0.0f32, 0.0f32);
            for &value in x {
                min = min.min(value);
                max = max.max(value);
            }
            let raw_scale = (max - min) / 255.0;
            scale = if raw_scale == 0.0 { 1.0 } else { raw_scale };
            zp = (-min / scale).round_ties_even().clamp(0.0, 255.0) as u8;
            let zp_f32 = zp as f32;

            if len > 0 {
                let mut read_ranges = Vec::with_capacity(1);
                if let Cow::Borrowed(s) = &x_cow {
                    read_ranges.push(slice_byte_range(s));
                }
                direct_y = output_direct_write_eligible_typed::<u8>(&outputs[0], len, &read_ranges);
                let fill = |dst: &mut [MaybeUninit<u8>]| {
                    if len >= MIN_PARALLEL_QUANT_ELEMS
                        && crate::task_runtime::caller_has_standard_fp_mode()
                    {
                        let min_elems = QUANT_TASK_WORK_ELEMS.clamp(1, len);
                        if len / min_elems >= 2 {
                            let backend = crate::task_runtime::chunk_runs_mut(
                                dst,
                                1,
                                min_elems,
                                |start, run| {
                                    let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                                    for (i, slot) in run.iter_mut().enumerate() {
                                        let q = ((x[start + i] / scale).round_ties_even() + zp_f32)
                                            .clamp(0.0, 255.0)
                                            as u8;
                                        slot.write(q);
                                    }
                                },
                            );
                            record_parallel_quant_dispatch(backend);
                            return;
                        }
                    }
                    for (&value, slot) in x.iter().zip(dst.iter_mut()) {
                        slot.write(
                            ((value / scale).round_ties_even() + zp_f32).clamp(0.0, 255.0) as u8,
                        );
                    }
                };
                if direct_y {
                    // SAFETY: disjoint aligned contiguous host output of `len` u8s.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            outputs[0].data_ptr_mut::<MaybeUninit<u8>>(),
                            len,
                        )
                    };
                    fill(dst);
                } else {
                    staged_y.try_reserve_exact(len).map_err(|_| {
                        EpError::KernelFailed(format!(
                            "DynamicQuantizeLinear: failed to allocate {len} output bytes"
                        ))
                    })?;
                    fill(&mut staged_y.spare_capacity_mut()[..len]);
                    // SAFETY: `fill` initialized all `len` bytes.
                    unsafe { staged_y.set_len(len) };
                }
            }
        }
        if len > 0 && !direct_y {
            write_dense::<u8>(&mut outputs[0], &staged_y)?;
        }
        write_dense::<f32>(&mut outputs[1], &[scale])?;
        write_dense::<u8>(&mut outputs[2], &[zp])
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

struct Params {
    axis_dim: usize,
    inner: usize,
    block_size: usize,
    count: usize,
    blocked: bool,
}

fn validate_scale_and_zp<T: Into<f64> + Copy>(op: &str, scale: &[T], zp: &[i64]) -> Result<()> {
    if scale.iter().any(|&s| {
        let s = s.into();
        s <= 0.0 || !s.is_finite()
    }) {
        return Err(EpError::KernelFailed(format!(
            "{op}: scale values must be finite and positive"
        )));
    }
    if zp.len() != 1 && zp.len() != scale.len() {
        return Err(EpError::KernelFailed(format!(
            "{op}: zero_point must be scalar or have the same length as scale"
        )));
    }
    Ok(())
}

impl Params {
    fn from_shapes(
        op: &str,
        x_shape: &[usize],
        scale_shape: &[usize],
        zp_shape: Option<&[usize]>,
        axis: i64,
        block_size: Option<usize>,
    ) -> Result<Self> {
        if let Some(shape) = zp_shape
            && shape != scale_shape
        {
            return Err(EpError::KernelFailed(format!(
                "{op}: zero_point shape {shape:?} must match scale shape {scale_shape:?}"
            )));
        }
        let scale_len = onnx_runtime_ir::checked_numel(scale_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{op}: scale shape {scale_shape:?} overflows element count"
            ))
        })?;
        if block_size.is_none() && scale_shape.is_empty() && scale_len == 1 {
            return Ok(Self {
                axis_dim: 1,
                inner: 1,
                block_size: 1,
                count: 1,
                blocked: false,
            });
        }
        let rank = x_shape.len();
        let axis = super::resolve_axis(op, axis, rank)?;
        let axis_dim = x_shape[axis];
        let blocked = block_size.is_some();
        let block_size = block_size.unwrap_or(1);
        let expected = axis_dim.div_ceil(block_size);
        let mut expected_shape = if blocked {
            x_shape.to_vec()
        } else {
            vec![axis_dim]
        };
        if blocked {
            expected_shape[axis] = expected;
        }
        if scale_shape != expected_shape {
            return Err(EpError::KernelFailed(format!(
                "{op}: scale shape {scale_shape:?} must be {expected_shape:?} for axis {axis} and block_size {block_size}"
            )));
        }
        // Empty tensors never compute parameter indices, so avoid multiplying
        // trailing extents that might overflow on valid empty strided views.
        let inner = if x_shape.contains(&0) {
            0
        } else {
            onnx_runtime_ir::checked_numel(&x_shape[axis + 1..]).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "{op}: trailing shape {:?} overflows element count",
                    &x_shape[axis + 1..]
                ))
            })?
        };
        Ok(Self {
            axis_dim,
            inner,
            block_size,
            count: scale_len,
            blocked,
        })
    }

    fn at(&self, linear_index: usize) -> usize {
        if self.count == 1 {
            0
        } else if self.blocked {
            let outer = linear_index / self.inner / self.axis_dim;
            let axis = (linear_index / self.inner) % self.axis_dim;
            (outer * self.axis_dim.div_ceil(self.block_size) + axis / self.block_size) * self.inner
                + linear_index % self.inner
        } else {
            ((linear_index / self.inner) % self.axis_dim) / self.block_size
        }
    }
}

fn read_floats(op: &str, view: &TensorView) -> Result<Vec<f32>> {
    let bytes = to_dense_bytes(view)?;
    Ok(match view.dtype {
        DataType::Float32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        DataType::Float16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_le_bytes(*b).to_f32())
            .collect(),
        DataType::BFloat16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::bf16::from_le_bytes(*b).to_f32())
            .collect(),
        other => {
            return Err(EpError::KernelFailed(format!(
                "{op}: only Float32, Float16, and BFloat16 inputs are supported, got {other:?}"
            )));
        }
    })
}

fn read_integers(op: &str, view: &TensorView, int16: bool) -> Result<Vec<i64>> {
    if matches!(view.dtype, DataType::Int4 | DataType::Uint4) {
        view.validate()?;
        if !view.device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "{op}: sub-byte inputs must be host-accessible"
            )));
        }
        if view.numel() == 0 {
            return Ok(Vec::new());
        }
        if !view.is_contiguous() {
            return Err(EpError::KernelFailed(format!(
                "{op}: sub-byte inputs must be contiguous and host-accessible"
            )));
        }
        // SAFETY: validated contiguous packed storage contains ceil(numel/2) bytes.
        let bytes = unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), view.byte_size()) };
        return Ok((0..view.numel())
            .map(|i| {
                let code = (bytes[i / 2] >> ((i % 2) * 4)) & 15;
                if view.dtype == DataType::Int4 {
                    i64::from((code ^ 8) as i8 - 8)
                } else {
                    i64::from(code)
                }
            })
            .collect());
    }
    let bytes = to_dense_bytes(view)?;
    Ok(match view.dtype {
        DataType::Int8 => bytes.iter().map(|&b| b as i8 as i64).collect(),
        DataType::Uint8 => bytes.into_iter().map(i64::from).collect(),
        DataType::Int16 if int16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i64::from(i16::from_le_bytes(*b)))
            .collect(),
        DataType::Uint16 if int16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i64::from(u16::from_le_bytes(*b)))
            .collect(),
        DataType::Int32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b) as i64)
            .collect(),
        other => {
            let extra = if int16 { "Int16, Uint16, " } else { "" };
            return Err(EpError::KernelFailed(format!(
                "{op}: expected Int4, Uint4, Int8, Uint8, {extra}or Int32 quantized tensors, got {other:?}"
            )));
        }
    })
}

fn write_floats(out: &mut TensorMut, data: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(data.len() * out.dtype.byte_size());
    match out.dtype {
        DataType::Float32 => {
            for &value in data {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        DataType::Float16 => {
            for &value in data {
                bytes.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
            }
        }
        DataType::BFloat16 => {
            for &value in data {
                bytes.extend_from_slice(&half::bf16::from_f32(value).to_le_bytes());
            }
        }
        other => {
            return Err(EpError::KernelFailed(format!(
                "quantization: floating output must be Float32, Float16, or BFloat16, got {other:?}"
            )));
        }
    }
    write_dense_bytes(out, &bytes)
}

fn write_integer(bytes: &mut Vec<u8>, dtype: DataType, value: i64) -> Result<()> {
    match dtype {
        DataType::Int8 => bytes.push(value.clamp(i8::MIN as i64, i8::MAX as i64) as i8 as u8),
        DataType::Uint8 => bytes.push(value.clamp(0, u8::MAX as i64) as u8),
        DataType::Int16 => bytes.extend_from_slice(
            &(value.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16).to_le_bytes(),
        ),
        DataType::Uint16 => {
            bytes.extend_from_slice(&(value.clamp(0, i64::from(u16::MAX)) as u16).to_le_bytes())
        }
        DataType::Int32 => bytes.extend_from_slice(
            &(value.clamp(i32::MIN as i64, i32::MAX as i64) as i32).to_le_bytes(),
        ),
        other => {
            return Err(EpError::KernelFailed(format!(
                "QuantizeLinear: unsupported output dtype {other:?}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::ExecutionProvider;

    use crate::kernels::testutil::Owned;

    #[test]
    fn ort_plugin_keeps_legacy_linear_quantization_factories() {
        let native = crate::CpuExecutionProvider::new().unwrap();
        let plugin = crate::CpuExecutionProvider::for_ort_plugin().unwrap();
        let q = Node::new(onnx_runtime_ir::NodeId(0), "QuantizeLinear", vec![], vec![]);
        let dq = Node::new(
            onnx_runtime_ir::NodeId(1),
            "DequantizeLinear",
            vec![],
            vec![],
        );
        let scale = Owned::f32(&[], &[0.5]);
        let x = Owned::f32(&[2], &[1.0, 2.0]);

        for dtype in [DataType::Uint8, DataType::Int16, DataType::Uint16] {
            assert!(super::super::supported_dtypes_for_op("QuantizeLinear", "").contains(&dtype));
            assert_eq!(
                super::super::supported_dtypes_for_op("DequantizeLinear", "").contains(&dtype),
                dtype == DataType::Uint8
            );
            let zp = Owned::zeros(dtype, &[]);
            for (provider, opset, accepts_int16) in [
                (&plugin, 21, false),
                (&native, 10, true),
                (&native, 19, true),
                (&native, 21, true),
            ] {
                let accepted = dtype == DataType::Uint8 || accepts_int16;
                let mut codes = Owned::zeros(dtype, &[2]);
                let result = provider.get_kernel(&q, &[], opset).unwrap().execute(
                    &[x.view(), scale.view(), zp.view()],
                    &mut [codes.view_mut()],
                );
                assert_eq!(
                    result.is_ok(),
                    accepted,
                    "Q {dtype:?} at opset {opset}: {result:?}"
                );
                let mut values = Owned::zeros_f32(&[2]);
                let result = provider.get_kernel(&dq, &[], opset).unwrap().execute(
                    &[codes.view(), scale.view(), zp.view()],
                    &mut [values.view_mut()],
                );
                assert_eq!(
                    result.is_ok(),
                    accepted,
                    "DQ {dtype:?} at opset {opset}: {result:?}"
                );
                if accepted {
                    assert_eq!(values.bytes, x.bytes);
                }
            }
        }
    }

    #[test]
    fn int16_factories_validate_runtime_rank_without_compile_shapes() {
        let provider = crate::CpuExecutionProvider::new().unwrap();
        let x = Owned::f32(&[2, 2], &[1.; 4]);
        let scale = Owned::f32(&[2], &[0.5; 2]);
        let zp = Owned::zeros(DataType::Int16, &[2]);
        let mut codes = Owned::zeros(DataType::Int16, &[2, 2]);
        let mut values = Owned::zeros_f32(&[2, 2]);
        let q = Node::new(onnx_runtime_ir::NodeId(0), "QuantizeLinear", vec![], vec![]);
        let dq = Node::new(
            onnx_runtime_ir::NodeId(1),
            "DequantizeLinear",
            vec![],
            vec![],
        );
        let result = provider.get_kernel(&q, &[], 10).unwrap().execute(
            &[x.view(), scale.view(), zp.view()],
            &mut [codes.view_mut()],
        );
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("requires a scalar scale")
        );
        let result = provider.get_kernel(&dq, &[], 10).unwrap().execute(
            &[codes.view(), scale.view(), zp.view()],
            &mut [values.view_mut()],
        );
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("requires a scalar scale")
        );
    }

    fn i8(shape: &[usize], data: &[i8]) -> Owned {
        Owned {
            bytes: data.iter().map(|&v| v as u8).collect(),
            shape: shape.to_vec(),
            strides: onnx_runtime_ir::compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides"),
            dtype: DataType::Int8,
        }
    }

    #[test]
    fn dequantize_per_tensor_and_default_zero_point() {
        let x = i8(&[3], &[-2, 0, 3]);
        let scale = Owned::f32(&[], &[0.5]);
        let mut out = Owned::zeros_f32(&[3]);
        DequantizeLinearKernel {
            int16: None,
            output_dtype: None,
            axis: 1,
            block_size: None,
        }
        .execute(&[x.view(), scale.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![-1.0, 0.0, 1.5]);
    }

    #[test]
    fn dequantize_per_axis_uint8() {
        let x = Owned::u8(&[2, 2], &[2, 4, 6, 8]);
        let scale = Owned::f32(&[2], &[0.5, 0.25]);
        let zp = Owned::u8(&[2], &[2, 4]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        DequantizeLinearKernel {
            int16: None,
            output_dtype: None,
            axis: 1,
            block_size: None,
        }
        .execute(&[x.view(), scale.view(), zp.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![0.0, 0.0, 2.0, 1.0]);
    }

    #[test]
    fn quantize_ties_saturates_and_defaults_to_uint8() {
        let x = Owned::f32(&[6], &[-1.0, 0.5, 1.5, 2.5, 300.0, -300.0]);
        let scale = Owned::f32(&[], &[1.0]);
        let mut out = Owned::zeros(DataType::Uint8, &[6]);
        QuantizeLinearKernel {
            int16: None,
            output_dtype: None,
            precision: Ok(None),
            axis: 1,
            block_size: None,
        }
        .execute(&[x.view(), scale.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_u8(), vec![0, 0, 2, 2, 255, 0]);
    }

    #[test]
    fn quantize_per_axis_and_round_trip() {
        let x = Owned::f32(&[2, 2], &[1.0, 1.0, 2.0, 2.0]);
        let scale = Owned::f32(&[2], &[0.5, 0.25]);
        let zp = Owned::u8(&[2], &[2, 4]);
        let mut q = Owned::zeros(DataType::Uint8, &[2, 2]);
        QuantizeLinearKernel {
            int16: None,
            output_dtype: None,
            precision: Ok(None),
            axis: 1,
            block_size: None,
        }
        .execute(&[x.view(), scale.view(), zp.view()], &mut [q.view_mut()])
        .unwrap();
        assert_eq!(q.to_u8(), vec![4, 8, 6, 12]);
        let mut round_trip = Owned::zeros_f32(&[2, 2]);
        DequantizeLinearKernel {
            int16: None,
            output_dtype: None,
            axis: 1,
            block_size: None,
        }
        .execute(
            &[q.view(), scale.view(), zp.view()],
            &mut [round_trip.view_mut()],
        )
        .unwrap();
        assert_eq!(round_trip.to_f32(), x.to_f32());
    }

    #[test]
    fn dequantize_blocked_axis() {
        let x = Owned::u8(&[1, 4], &[2, 4, 6, 8]);
        let scale = Owned::f32(&[1, 2], &[0.5, 0.25]);
        let zp = Owned::u8(&[1, 2], &[2, 4]);
        let mut out = Owned::zeros_f32(&[1, 4]);
        DequantizeLinearKernel {
            int16: None,
            output_dtype: None,
            axis: 1,
            block_size: Some(2),
        }
        .execute(&[x.view(), scale.view(), zp.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![0.0, 1.0, 0.5, 1.0]);
    }

    #[test]
    fn quantize_bfloat16_decode_and_prefill_match_widened_reference() {
        for rows in [1, 4] {
            let values: Vec<f32> = (0..rows * 8)
                .map(|index| ((index * 7 % 23) as f32 - 11.0) * 0.1875)
                .collect();
            let input = Owned::bf16(&[rows, 8], &values);
            let scale = Owned::bf16(&[], &[0.25]);
            let zero_point = Owned::u8(&[], &[113]);
            let mut output = Owned::zeros(DataType::Uint8, &[rows, 8]);
            QuantizeLinearKernel {
                int16: None,
                output_dtype: None,
                precision: Ok(None),
                axis: 1,
                block_size: None,
            }
            .execute(
                &[input.view(), scale.view(), zero_point.view()],
                &mut [output.view_mut()],
            )
            .unwrap();
            let scale = scale.to_bf16_as_f32()[0];
            let expected: Vec<u8> = input
                .to_bf16_as_f32()
                .into_iter()
                .map(|value| ((value / scale).round_ties_even() as i64 + 113).clamp(0, 255) as u8)
                .collect();
            assert_eq!(output.to_u8(), expected);
        }
    }

    #[test]
    fn dequantize_bfloat16_decode_and_prefill_match_widened_reference() {
        for rows in [1, 4] {
            let quantized: Vec<u8> = (0..rows * 8)
                .map(|index| 100 + (index * 5 % 29) as u8)
                .collect();
            let input = Owned::u8(&[rows, 8], &quantized);
            let scale = Owned::bf16(&[], &[0.03125]);
            let zero_point = Owned::u8(&[], &[113]);
            let mut output = Owned::zeros(DataType::BFloat16, &[rows, 8]);
            DequantizeLinearKernel {
                int16: None,
                output_dtype: None,
                axis: 1,
                block_size: None,
            }
            .execute(
                &[input.view(), scale.view(), zero_point.view()],
                &mut [output.view_mut()],
            )
            .unwrap();
            let scale = scale.to_bf16_as_f32()[0];
            let expected: Vec<f32> = quantized
                .iter()
                .map(|&value| (i64::from(value) - 113) as f32 * scale)
                .collect();
            for (actual, expected) in output.to_bf16_as_f32().into_iter().zip(expected) {
                let tolerance = 5e-4 + 1e-2 * expected.abs();
                assert!((actual - expected).abs() <= tolerance);
            }
        }
    }

    #[test]
    fn dynamic_quantize_uses_zero_in_range() {
        let x = Owned::f32(&[3], &[-2.0, 2.0, 6.0]);
        let mut y = Owned::zeros(DataType::Uint8, &[3]);
        let mut scale = Owned::zeros_f32(&[]);
        let mut zp = Owned::zeros(DataType::Uint8, &[]);
        DynamicQuantizeLinearKernel
            .execute(
                &[x.view()],
                &mut [y.view_mut(), scale.view_mut(), zp.view_mut()],
            )
            .unwrap();
        assert_eq!(scale.to_f32(), vec![8.0 / 255.0]);
        assert_eq!(zp.to_u8(), vec![64]);
        assert_eq!(y.to_u8(), vec![0, 128, 255]);
    }

    #[test]
    fn dynamic_quantize_rejects_bfloat16_per_schema() {
        let input = Owned::bf16(&[3], &[-2.0, 2.0, 6.0]);
        let mut quantized = Owned::zeros(DataType::Uint8, &[3]);
        let mut scale = Owned::zeros_f32(&[]);
        let mut zero_point = Owned::zeros(DataType::Uint8, &[]);
        let error = DynamicQuantizeLinearKernel
            .execute(
                &[input.view()],
                &mut [
                    quantized.view_mut(),
                    scale.view_mut(),
                    zero_point.view_mut(),
                ],
            )
            .unwrap_err();
        assert!(format!("{error}").contains("Float32 per the ONNX schema"));
    }

    #[test]
    fn quantization_saturating_add_parallel_uninit_and_host_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel quantization Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        // 1. Regression: +inf / huge positive float with positive zero_point must saturate to 255, not wrap/panic.
        let extreme = Owned::f32(&[4], &[f32::INFINITY, f32::MAX, f32::NEG_INFINITY, -1e38]);
        let s = Owned::f32(&[], &[1.0]);
        let zp = Owned::u8(&[], &[128]);
        let mut out_ext = Owned::zeros(DataType::Uint8, &[4]);
        QuantizeLinearKernel {
            int16: None,
            output_dtype: None,
            precision: Ok(None),
            axis: 1,
            block_size: None,
        }
        .execute(
            &[extreme.view(), s.view(), zp.view()],
            &mut [out_ext.view_mut()],
        )
        .unwrap();
        assert_eq!(out_ext.to_u8(), [255, 255, 0, 0]);

        // 2. Parallel QuantizeLinear + DequantizeLinear + DynamicQuantizeLinear into MaybeUninit outputs.
        let n = if cfg!(miri) { 96usize } else { 65_536usize };
        let vals: Vec<f32> = (0..n).map(|i| ((i % 20) as f32 - 10.0) * 0.5).collect();
        let shape = [n];
        let x_owned = Owned::f32(&shape, &vals);

        let mut q_uninit = vec![MaybeUninit::<u8>::uninit(); n];
        let mut q_out = TensorMut::new(
            DevicePtrMut(q_uninit.as_mut_ptr().cast()),
            DataType::Uint8,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let before = PARALLEL_QUANT_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        QuantizeLinearKernel {
            int16: None,
            output_dtype: None,
            precision: Ok(None),
            axis: 0,
            block_size: None,
        }
        .execute(
            &[x_owned.view(), s.view(), zp.view()],
            std::slice::from_mut(&mut q_out),
        )
        .unwrap();
        let after = PARALLEL_QUANT_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "QuantizeLinear expected Backend::Native parallel dispatch"
            );
        }
        let q_bytes: Vec<u8> = q_uninit
            .iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        let q_owned = Owned::u8(&shape, &q_bytes);

        let mut dq_uninit = vec![MaybeUninit::<f32>::uninit(); n];
        let mut dq_out = TensorMut::new(
            DevicePtrMut(dq_uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let before = PARALLEL_QUANT_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        DequantizeLinearKernel {
            int16: None,
            output_dtype: None,
            axis: 0,
            block_size: None,
        }
        .execute(
            &[q_owned.view(), s.view(), zp.view()],
            std::slice::from_mut(&mut dq_out),
        )
        .unwrap();
        let after = PARALLEL_QUANT_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "DequantizeLinear expected Backend::Native parallel dispatch"
            );
        }
        for (i, slot) in dq_uninit.iter().enumerate() {
            let expected = (i64::from(q_bytes[i]) - 128) as f32;
            assert_eq!(unsafe { slot.assume_init() }, expected);
        }

        // 3. DynamicQuantizeLinear into uninit outputs + parallel dispatch + shape/host checks.
        let mut dyn_y = vec![MaybeUninit::<u8>::uninit(); n];
        let mut dyn_scale = MaybeUninit::<f32>::uninit();
        let mut dyn_zp = MaybeUninit::<u8>::uninit();
        let before = PARALLEL_QUANT_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        DynamicQuantizeLinearKernel
            .execute(
                &[x_owned.view()],
                &mut [
                    TensorMut::new(
                        DevicePtrMut(dyn_y.as_mut_ptr().cast()),
                        DataType::Uint8,
                        &shape,
                        &[1],
                        DeviceId::cpu(),
                    ),
                    TensorMut::new(
                        DevicePtrMut(dyn_scale.as_mut_ptr().cast()),
                        DataType::Float32,
                        &[],
                        &[],
                        DeviceId::cpu(),
                    ),
                    TensorMut::new(
                        DevicePtrMut(dyn_zp.as_mut_ptr().cast()),
                        DataType::Uint8,
                        &[],
                        &[],
                        DeviceId::cpu(),
                    ),
                ],
            )
            .unwrap();
        let after = PARALLEL_QUANT_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "DynamicQuantizeLinear expected Backend::Native parallel dispatch"
            );
        }
        assert!(unsafe { dyn_scale.assume_init() } > 0.0);
        let _ = unsafe { dyn_zp.assume_init() };
        let _ = unsafe { dyn_y[0].assume_init() };

        // 4. Reject mismatched output shape and non-host input.
        let mut bad_shape = Owned::zeros(DataType::Uint8, &[2, 2]);
        assert!(
            QuantizeLinearKernel {
                int16: None,
                output_dtype: None,
                precision: Ok(None),
                axis: 0,
                block_size: None,
            }
            .execute(&[extreme.view(), s.view()], &mut [bad_shape.view_mut()])
            .is_err()
        );
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[4],
            &[1],
            DeviceId::cuda(0),
        );
        assert!(
            QuantizeLinearKernel {
                int16: None,
                output_dtype: None,
                precision: Ok(None),
                axis: 0,
                block_size: None,
            }
            .execute(&[gpu_in, s.view()], &mut [out_ext.view_mut()])
            .is_err()
        );

        // 5. Real shared-backing aliasing under Stacked Borrows:
        //    (a) QuantizeLinear output aliasing input x
        let mut q_alias = [1.0f32, -2.0, 3.0, 4.0];
        let ptr = q_alias.as_mut_ptr();
        QuantizeLinearKernel {
            int16: None,
            output_dtype: None,
            precision: Ok(None),
            axis: 0,
            block_size: None,
        }
        .execute(
            &[
                TensorView::new(
                    DevicePtr(ptr.cast()),
                    DataType::Float32,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                ),
                s.view(),
                zp.view(),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(ptr.cast()),
                DataType::Uint8,
                &[4],
                &[1],
                DeviceId::cpu(),
            )],
        )
        .unwrap();
        let q_alias_bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), 4) };
        assert_eq!(q_alias_bytes, &[129, 126, 131, 132]);

        //    (b) DequantizeLinear output aliasing input x
        let mut dq_alias = [129u8, 126, 131, 132, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let dq_ptr = dq_alias.as_mut_ptr();
        DequantizeLinearKernel {
            int16: None,
            output_dtype: None,
            axis: 0,
            block_size: None,
        }
        .execute(
            &[
                TensorView::new(
                    DevicePtr(dq_ptr.cast()),
                    DataType::Uint8,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                ),
                s.view(),
                zp.view(),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(dq_ptr.cast()),
                DataType::Float32,
                &[4],
                &[1],
                DeviceId::cpu(),
            )],
        )
        .unwrap();
        let dq_got: Vec<f32> = dq_alias
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(dq_got, [1.0, -2.0, 3.0, 4.0]);

        //    (c) DynamicQuantizeLinear: y, scale, and zp each alias input x while staying mutually disjoint.
        let mut dyn_alias = [0.0f32, 255.0, 127.5, 63.75]; // 16 bytes
        let dptr = dyn_alias.as_mut_ptr().cast::<u8>();
        DynamicQuantizeLinearKernel
            .execute(
                &[TensorView::new(
                    DevicePtr(dptr.cast()),
                    DataType::Float32,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                )],
                &mut [
                    // y at bytes 0..4
                    TensorMut::new(
                        DevicePtrMut(dptr.cast()),
                        DataType::Uint8,
                        &[4],
                        &[1],
                        DeviceId::cpu(),
                    ),
                    // scale at bytes 8..12 (4-byte aligned)
                    TensorMut::new(
                        DevicePtrMut(dptr.cast()),
                        DataType::Float32,
                        &[],
                        &[],
                        DeviceId::cpu(),
                    )
                    .with_byte_offset(8),
                    // zp at byte 12
                    TensorMut::new(
                        DevicePtrMut(dptr.cast()),
                        DataType::Uint8,
                        &[],
                        &[],
                        DeviceId::cpu(),
                    )
                    .with_byte_offset(12),
                ],
            )
            .unwrap();
        let dyn_bytes = unsafe { std::slice::from_raw_parts(dptr, 16) };
        assert_eq!(&dyn_bytes[0..2], &[0, 255]);
        assert_eq!(
            f32::from_le_bytes(dyn_bytes[8..12].try_into().unwrap()),
            1.0
        );
        assert_eq!(dyn_bytes[12], 0);

        // 6. Strided DynamicQuantizeLinear output overlapping scalar zp must reject without mutating.
        let x2 = Owned::f32(&[2], &[0.0, 1.0]);
        let mut strided_buf = [0xaa_u8; 4];
        let sptr = strided_buf.as_mut_ptr();
        let mut sc_buf = [0.0f32; 1];
        assert!(
            DynamicQuantizeLinearKernel
                .execute(
                    &[x2.view()],
                    &mut [
                        // y writes bytes 0 and 2
                        TensorMut::new(
                            DevicePtrMut(sptr.cast()),
                            DataType::Uint8,
                            &[2],
                            &[2],
                            DeviceId::cpu(),
                        ),
                        TensorMut::new(
                            DevicePtrMut(sc_buf.as_mut_ptr().cast()),
                            DataType::Float32,
                            &[],
                            &[],
                            DeviceId::cpu(),
                        ),
                        // zp writes byte 2 -> overlaps y!
                        TensorMut::new(
                            DevicePtrMut(sptr.cast()),
                            DataType::Uint8,
                            &[],
                            &[],
                            DeviceId::cpu(),
                        )
                        .with_byte_offset(2),
                    ],
                )
                .is_err()
        );
        assert_eq!(strided_buf, [0xaa; 4]);

        // 7. DequantizeLinear rejects nonzero Int32 zero_point per ONNX spec.
        let i32_x = Owned::i32(&[1], &[7]);
        let i32_zp = Owned::i32(&[], &[2]);
        let mut f32_out = Owned::zeros_f32(&[1]);
        assert!(
            DequantizeLinearKernel {
                int16: None,
                output_dtype: None,
                axis: 0,
                block_size: None,
            }
            .execute(
                &[i32_x.view(), s.view(), i32_zp.view()],
                &mut [f32_out.view_mut()],
            )
            .is_err()
        );
    }
}
