//! Indexed data kernels: `GatherElements`, `GatherND`, `ScatterElements`,
//! `ScatterND`, and `OneHot`.

use std::borrow::Cow;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::{
    check_arity, elem_size, fill_dense_elements, to_dense_bytes, to_dense_i64,
    view_may_overlap_output, write_dense_bytes,
};
use crate::dispatch_arith;
use crate::dtype::{
    ComputeDomain, NumericElem, to_dense, to_dense_borrowed, validate_host_output, write_dense,
};

const MIN_PARALLEL_INDEX_BYTES: usize = if cfg!(miri) { 256 } else { 64 * 1024 };
const INDEX_TASK_WORK_BYTES: usize = if cfg!(miri) { 64 } else { 16 * 1024 };

#[cfg(test)]
static PARALLEL_INDEX_NATIVE_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_parallel_index_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if matches!(backend, crate::task_runtime::Backend::Native) {
        PARALLEL_INDEX_NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

#[inline]
fn normalize_index(op: &str, raw: i64, dim: usize, label: &str, axis: usize) -> Result<usize> {
    let adjusted = if raw < 0 {
        i128::from(raw) + dim as i128
    } else {
        i128::from(raw)
    };
    if adjusted < 0 || adjusted >= dim as i128 {
        return Err(EpError::KernelFailed(format!(
            "{op}: index {raw} out of range for {label} {axis} (extent {dim})"
        )));
    }
    Ok(adjusted as usize)
}

fn validate_host_input(op: &str, label: &str, view: &TensorView) -> Result<()> {
    view.validate()?;
    if !view.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "{op}: {label} is on non-host device {:?}; transfer it to CPU first",
                view.device
            ),
        });
    }
    Ok(())
}

fn borrow_contiguous_bytes<'a>(
    view: &'a TensorView,
    total_bytes: usize,
    output: &TensorMut,
) -> Result<Cow<'a, [u8]>> {
    if view.is_contiguous()
        && total_bytes <= isize::MAX as usize
        && (view.data.0 as usize)
            .checked_add(view.byte_offset)
            .and_then(|start| start.checked_add(total_bytes))
            .is_some()
        && !view_may_overlap_output(view, output)
    {
        // SAFETY: validated host-accessible contiguous view covering `total_bytes`
        // and proved disjoint from `output`.
        let slice = unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), total_bytes) };
        return Ok(Cow::Borrowed(slice));
    }
    Ok(Cow::Owned(to_dense_bytes(view)?))
}

fn direct_bytes_output_eligible(output: &TensorMut, total_bytes: usize) -> bool {
    output.is_contiguous()
        && total_bytes <= isize::MAX as usize
        && (output.data.0 as usize)
            .checked_add(output.byte_offset)
            .and_then(|start| start.checked_add(total_bytes))
            .is_some()
}

pub struct GatherElementsKernel {
    axis: i64,
}
pub struct GatherElementsFactory;
impl KernelFactory for GatherElementsFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(GatherElementsKernel {
            axis: node.attr("axis").and_then(|a| a.as_int()).unwrap_or(0),
        }))
    }
}
impl Kernel for GatherElementsKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("GatherElements", inputs, outputs, 2, 2, 1)?;
        let data = &inputs[0];
        let indices = &inputs[1];
        validate_host_input("GatherElements", "input 0", data)?;
        validate_host_input("GatherElements", "indices input 1", indices)?;
        validate_host_output("GatherElements", &outputs[0])?;
        if data.shape.len() != indices.shape.len() {
            return Err(EpError::KernelFailed(
                "GatherElements: data and indices must have equal rank".into(),
            ));
        }
        let rank = data.shape.len();
        let axis = normalize_axis("GatherElements", self.axis, rank)?;
        for d in 0..rank {
            if d != axis && indices.shape[d] > data.shape[d] {
                return Err(EpError::KernelFailed(format!(
                    "GatherElements: indices dimension {} exceeds data dimension {} at axis {d}",
                    indices.shape[d], data.shape[d]
                )));
            }
        }
        let esize = elem_size(data.dtype)?;
        if outputs[0].dtype != data.dtype {
            return Err(EpError::KernelFailed(
                "GatherElements: output dtype must match data".into(),
            ));
        }
        if outputs[0].shape != indices.shape {
            return Err(EpError::KernelFailed(format!(
                "GatherElements: output shape {:?} must match indices shape {:?}",
                outputs[0].shape, indices.shape
            )));
        }
        if indices.shape.contains(&0) {
            return Ok(());
        }

        let n = onnx_runtime_ir::checked_numel(indices.shape).ok_or_else(|| {
            EpError::KernelFailed("GatherElements: output element count overflowed".into())
        })?;
        let out_bytes = n.checked_mul(esize).ok_or_else(|| {
            EpError::KernelFailed("GatherElements: output byte count overflowed".into())
        })?;
        let data_elems = onnx_runtime_ir::checked_numel(data.shape).ok_or_else(|| {
            EpError::KernelFailed("GatherElements: data element count overflowed".into())
        })?;
        let data_bytes = data_elems.checked_mul(esize).ok_or_else(|| {
            EpError::KernelFailed("GatherElements: data byte count overflowed".into())
        })?;

        // Pre-validate and normalize every index in place before mutating outputs
        // (avoids allocating a second `Vec<usize>` alongside the widened index buffer).
        let mut norm_idx = to_dense_i64(indices)?;
        let axis_dim = data.shape[axis];
        for slot in &mut norm_idx {
            *slot = normalize_index("GatherElements", *slot, axis_dim, "axis", axis)? as i64;
        }

        let src = borrow_contiguous_bytes(data, data_bytes, &outputs[0])?;
        let direct_out = direct_bytes_output_eligible(&outputs[0], out_bytes);
        let mut staged = if direct_out {
            Vec::new()
        } else {
            vec![0u8; out_bytes]
        };
        let dst_ptr = if direct_out {
            outputs[0].data_ptr_mut::<u8>()
        } else {
            staged.as_mut_ptr()
        };

        let same_non_axis = (0..rank).all(|d| d == axis || indices.shape[d] == data.shape[d]);
        if same_non_axis {
            let outer = onnx_runtime_ir::checked_numel(&indices.shape[..axis]).unwrap_or(1);
            let idx_axis = indices.shape[axis];
            let inner = onnx_runtime_ir::checked_numel(&indices.shape[axis + 1..]).unwrap_or(1);
            let data_slab = axis_dim * inner;
            let idx_slab = idx_axis * inner;
            let src_ptr = src.as_ptr();

            let copy_outer = |dst_raw: *mut u8, o: usize| {
                let d_base = o * data_slab;
                let o_base = o * idx_slab;
                for a in 0..idx_axis {
                    let row_off = o_base + a * inner;
                    for i in 0..inner {
                        let linear = row_off + i;
                        let src_elem = d_base + (norm_idx[linear] as usize) * inner + i;
                        // SAFETY: validated disjoint ranges and pre-normalized indices.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src_ptr.add(src_elem * esize),
                                dst_raw.add(linear * esize),
                                esize,
                            );
                        }
                    }
                }
            };

            if outer >= 2 && out_bytes >= MIN_PARALLEL_INDEX_BYTES {
                let slab_bytes = idx_slab.saturating_mul(esize).max(1);
                let min_outer = (INDEX_TASK_WORK_BYTES / slab_bytes).clamp(1, outer);
                if outer / min_outer >= 2 {
                    let src_sync = crate::strided::SyncConstPtr(src_ptr);
                    let dst_sync = crate::strided::SyncMutPtr(dst_ptr);
                    let norm_ref = norm_idx.as_slice();
                    let backend =
                        crate::task_runtime::for_each_range(outer, min_outer, |start, end| {
                            let sp = src_sync.as_ptr();
                            let dp = dst_sync.as_ptr();
                            for o in start..end {
                                let d_base = o * data_slab;
                                let o_base = o * idx_slab;
                                for a in 0..idx_axis {
                                    let row_off = o_base + a * inner;
                                    for i in 0..inner {
                                        let linear = row_off + i;
                                        let src_elem =
                                            d_base + (norm_ref[linear] as usize) * inner + i;
                                        // SAFETY: each worker owns disjoint `[o * idx_slab..(o + 1) * idx_slab]`.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                sp.add(src_elem * esize),
                                                dp.add(linear * esize),
                                                esize,
                                            );
                                        }
                                    }
                                }
                            }
                        });
                    record_parallel_index_dispatch(backend);
                } else {
                    for o in 0..outer {
                        copy_outer(dst_ptr, o);
                    }
                }
            } else {
                for o in 0..outer {
                    copy_outer(dst_ptr, o);
                }
            }
        } else {
            // General case where `indices.shape[d] < data.shape[d]` for some `d != axis`:
            // incremental coordinate odometer with zero division or modulo.
            let data_strides = checked_contiguous("GatherElements", data.shape)?;
            let axis_stride = data_strides[axis];
            let mut coords = vec![0usize; rank];
            let mut base_off = 0usize;
            let src_ptr = src.as_ptr();
            for (linear, &axis_coord) in norm_idx.iter().enumerate() {
                let src_elem = base_off + (axis_coord as usize) * axis_stride;
                // SAFETY: validated disjoint ranges and pre-normalized indices.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_ptr.add(src_elem * esize),
                        dst_ptr.add(linear * esize),
                        esize,
                    );
                }
                for d in (0..rank).rev() {
                    coords[d] += 1;
                    if coords[d] < indices.shape[d] {
                        if d != axis {
                            base_off += data_strides[d];
                        }
                        break;
                    }
                    if d != axis {
                        base_off -= (coords[d] - 1) * data_strides[d];
                    }
                    coords[d] = 0;
                }
            }
        }

        if !direct_out {
            write_dense_bytes(&mut outputs[0], &staged)?;
        }
        Ok(())
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

pub struct GatherNDKernel {
    batch_dims: i64,
}
pub struct GatherNDFactory;
impl KernelFactory for GatherNDFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(GatherNDKernel {
            batch_dims: node
                .attr("batch_dims")
                .and_then(|a| a.as_int())
                .unwrap_or(0),
        }))
    }
}
impl Kernel for GatherNDKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("GatherND", inputs, outputs, 2, 2, 1)?;
        let data = &inputs[0];
        let indices = &inputs[1];
        validate_host_input("GatherND", "input 0", data)?;
        validate_host_input("GatherND", "indices input 1", indices)?;
        validate_host_output("GatherND", &outputs[0])?;
        if indices.shape.is_empty() {
            return Err(EpError::KernelFailed(
                "GatherND: indices must have rank >= 1".into(),
            ));
        }
        let batch = self.batch_dims;
        if batch < 0 || batch as usize > data.shape.len() || batch as usize >= indices.shape.len() {
            return Err(EpError::KernelFailed("GatherND: invalid batch_dims".into()));
        }
        let batch = batch as usize;
        if data.shape[..batch] != indices.shape[..batch] {
            return Err(EpError::KernelFailed(
                "GatherND: batch dimensions must match".into(),
            ));
        }
        let k = *indices.shape.last().unwrap();
        if k > data.shape.len() - batch {
            return Err(EpError::KernelFailed(
                "GatherND: index tuple is longer than data suffix rank".into(),
            ));
        }
        if outputs[0].dtype != data.dtype {
            return Err(EpError::KernelFailed(
                "GatherND: output dtype must match data".into(),
            ));
        }
        let esize = elem_size(data.dtype)?;
        let mut expected_shape = indices.shape[..indices.shape.len() - 1].to_vec();
        expected_shape.extend_from_slice(&data.shape[batch + k..]);
        if outputs[0].shape != expected_shape.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "GatherND: output shape {:?} does not match expected {expected_shape:?}",
                outputs[0].shape
            )));
        }
        let batches = onnx_runtime_ir::checked_numel(&data.shape[..batch]).ok_or_else(|| {
            EpError::KernelFailed("GatherND: batch element count overflowed".into())
        })?;
        let tuples_per_batch =
            onnx_runtime_ir::checked_numel(&indices.shape[batch..indices.shape.len() - 1])
                .ok_or_else(|| EpError::KernelFailed("GatherND: tuple count overflowed".into()))?;
        let total_tuples = batches.checked_mul(tuples_per_batch).ok_or_else(|| {
            EpError::KernelFailed("GatherND: total tuple count overflowed".into())
        })?;

        // Validate and normalize every tuple index in place BEFORE checking empty
        // tails or computing data strides, so out-of-range indices into empty axes
        // (e.g. `[2, 0]` or `[0, 2^32, 2^32]`) are rejected cleanly without overflow.
        let mut idx = if total_tuples > 0 && k > 0 {
            let mut raw = to_dense_i64(indices)?;
            for tuple_idx in 0..total_tuples {
                let row = tuple_idx * k;
                for d in 0..k {
                    let dim = data.shape[batch + d];
                    raw[row + d] =
                        normalize_index("GatherND", raw[row + d], dim, "tuple dimension", d)?
                            as i64;
                }
            }
            raw
        } else {
            Vec::new()
        };

        if expected_shape.contains(&0) {
            return Ok(());
        }

        let data_elems = onnx_runtime_ir::checked_numel(data.shape).ok_or_else(|| {
            EpError::KernelFailed("GatherND: data element count overflowed".into())
        })?;
        let data_bytes = data_elems
            .checked_mul(esize)
            .ok_or_else(|| EpError::KernelFailed("GatherND: data byte count overflowed".into()))?;
        let data_batch_len =
            onnx_runtime_ir::checked_numel(&data.shape[batch..]).ok_or_else(|| {
                EpError::KernelFailed("GatherND: data batch length overflowed".into())
            })?;
        let tail_len = onnx_runtime_ir::checked_numel(&data.shape[batch + k..])
            .ok_or_else(|| EpError::KernelFailed("GatherND: tail length overflowed".into()))?;
        let tail_bytes = tail_len
            .checked_mul(esize)
            .ok_or_else(|| EpError::KernelFailed("GatherND: tail byte count overflowed".into()))?;
        let out_bytes = total_tuples.checked_mul(tail_bytes).ok_or_else(|| {
            EpError::KernelFailed("GatherND: output byte count overflowed".into())
        })?;

        let data_strides = checked_contiguous("GatherND", data.shape)?;
        let tuple_strides = &data_strides[batch..batch + k];

        let src = borrow_contiguous_bytes(data, data_bytes, &outputs[0])?;
        let direct_out = direct_bytes_output_eligible(&outputs[0], out_bytes);
        let mut staged = if direct_out {
            Vec::new()
        } else {
            vec![0u8; out_bytes]
        };
        let dst_ptr = if direct_out {
            outputs[0].data_ptr_mut::<u8>()
        } else {
            staged.as_mut_ptr()
        };
        let src_ptr = src.as_ptr();
        let idx_ref = idx.as_slice();

        let tuple_src_byte_offset = |tuple_idx: usize| -> usize {
            let b = tuple_idx / tuples_per_batch;
            let mut base = b * data_batch_len;
            if k > 0 {
                let row = tuple_idx * k;
                for (d, &stride) in tuple_strides.iter().enumerate() {
                    base += (idx_ref[row + d] as usize) * stride;
                }
            }
            base * esize
        };

        if total_tuples >= 2 && out_bytes >= MIN_PARALLEL_INDEX_BYTES {
            let min_tuples = (INDEX_TASK_WORK_BYTES / tail_bytes.max(1)).clamp(1, total_tuples);
            if total_tuples / min_tuples >= 2 {
                let src_sync = crate::strided::SyncConstPtr(src_ptr);
                let dst_sync = crate::strided::SyncMutPtr(dst_ptr);
                let backend =
                    crate::task_runtime::for_each_range(total_tuples, min_tuples, |start, end| {
                        let sp = src_sync.as_ptr();
                        let dp = dst_sync.as_ptr();
                        for tuple_idx in start..end {
                            let src_off = tuple_src_byte_offset(tuple_idx);
                            let dst_off = tuple_idx * tail_bytes;
                            // SAFETY: validated disjoint ranges, pre-checked offsets,
                            // and each worker writes disjoint `[start * tail_bytes..end * tail_bytes]`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    sp.add(src_off),
                                    dp.add(dst_off),
                                    tail_bytes,
                                );
                            }
                        }
                    });
                record_parallel_index_dispatch(backend);
            } else {
                for tuple_idx in 0..total_tuples {
                    let src_off = tuple_src_byte_offset(tuple_idx);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_ptr.add(src_off),
                            dst_ptr.add(tuple_idx * tail_bytes),
                            tail_bytes,
                        );
                    }
                }
            }
        } else {
            for tuple_idx in 0..total_tuples {
                let src_off = tuple_src_byte_offset(tuple_idx);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_ptr.add(src_off),
                        dst_ptr.add(tuple_idx * tail_bytes),
                        tail_bytes,
                    );
                }
            }
        }
        idx.clear();

        if !direct_out {
            write_dense_bytes(&mut outputs[0], &staged)?;
        }
        Ok(())
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

fn normalize_axis(op: &str, axis: i64, rank: usize) -> Result<usize> {
    super::resolve_axis(op, axis, rank)
}

fn checked_contiguous(op: &str, shape: &[usize]) -> Result<Vec<usize>> {
    let mut result = vec![1usize; shape.len()];
    for d in (0..shape.len()).rev().skip(1) {
        result[d] = result[d + 1].checked_mul(shape[d + 1]).ok_or_else(|| {
            EpError::KernelFailed(format!("{op}: stride overflow for shape {shape:?}"))
        })?;
    }
    Ok(result)
}

use onnx_runtime_ir::scatter::{ScatterReduction, validate_nd_index_type};

trait ScatterElem: NumericElem {
    type Sum: Copy + Default + std::ops::AddAssign;
    fn sum_value(self) -> Self::Sum;
    fn mean(sum: Self::Sum, count: usize) -> Self;
}

macro_rules! scatter_elem {
    ($sum:ty; $($ty:ty),+) => {$(
        impl ScatterElem for $ty {
            type Sum = $sum;
            #[inline]
            fn sum_value(self) -> $sum { self as $sum }
            #[inline]
            fn mean(sum: $sum, count: usize) -> Self { (sum / count as $sum) as Self }
        }
    )+};
}
scatter_elem!(i128; i8, i16, i32, i64, u8, u16, u32, u64);
scatter_elem!(f64; f32, f64);

macro_rules! scatter_half {
    ($($ty:ty),+) => {$(
        impl ScatterElem for $ty {
            type Sum = f64;
            #[inline]
            fn sum_value(self) -> f64 { self.to_f64() }
            #[inline]
            fn mean(sum: f64, count: usize) -> Self {
                Self::from_f32(round_to_odd_f32(sum / count as f64))
            }
        }
    )+};
}
scatter_half!(half::f16, half::bf16);

// Preserve the sticky bit in the f32 intermediate so narrowing again cannot
// turn an inexact value into an apparent FP16/BF16 midpoint.
fn round_to_odd_f32(value: f64) -> f32 {
    let narrowed = value as f32;
    let bits = narrowed.to_bits();
    if narrowed.is_finite() && f64::from(narrowed) != value && bits & 1 == 0 {
        let adjusted = if f64::from(narrowed.abs()) < value.abs() {
            bits + 1
        } else {
            bits - 1
        };
        f32::from_bits(adjusted)
    } else {
        narrowed
    }
}

// Keep a separate wide sum until the last contribution; in particular, an
// integer sum can overflow its element type even when the mean is in range.
struct MeanValues<S>(Vec<(S, usize)>);

impl<S: Copy + Default + std::ops::AddAssign> MeanValues<S> {
    fn add<T: ScatterElem<Sum = S>>(&mut self, at: usize, original: T, update: T) {
        let (sum, count) = &mut self.0[at];
        if *count == 0 {
            *sum = original.sum_value();
            *count = 1;
        }
        *sum += update.sum_value();
        *count += 1;
    }

    fn finish<T: ScatterElem<Sum = S>>(self, out: &mut [T]) {
        for (value, (sum, count)) in out.iter_mut().zip(self.0) {
            if count != 0 {
                *value = T::mean(sum, count);
            }
        }
    }
}

#[inline]
fn scatter_update<T: ScatterElem>(
    out: &mut [T],
    mean: &mut Option<MeanValues<T::Sum>>,
    reduction: ScatterReduction,
    at: usize,
    update: T,
) where
    T::Acc: PartialOrd,
{
    out[at] = match reduction {
        ScatterReduction::None => update,
        ScatterReduction::Add => T::from_acc(out[at].to_acc().c_add(update.to_acc())),
        ScatterReduction::Mul => T::from_acc(out[at].to_acc().c_mul(update.to_acc())),
        ScatterReduction::Max => T::from_acc(out[at].to_acc().c_max(update.to_acc())),
        ScatterReduction::Min => T::from_acc(out[at].to_acc().c_min(update.to_acc())),
        ScatterReduction::Mean => {
            mean.as_mut()
                .expect("mean scratch allocated")
                .add(at, out[at], update);
            return;
        }
    };
}

pub struct ScatterElementsKernel {
    axis: i64,
    reduction: ScatterReduction,
}

/// `ScatterND`: update slices selected by the trailing index tuples.
pub struct ScatterNDKernel {
    reduction: ScatterReduction,
    opset: u64,
}

pub struct ScatterNDFactory(pub u64);

impl KernelFactory for ScatterNDFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[onnx_runtime_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        scatter_unsupported_reason(node, self.0, input_dtypes)
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ScatterNDKernel {
            reduction: ScatterReduction::parse(node, self.0).map_err(EpError::KernelFailed)?,
            opset: self.0,
        }))
    }
}

fn scatter_unsupported_reason(
    node: &Node,
    opset: u64,
    input_dtypes: &[DataType],
) -> Option<String> {
    if let Err(reason) = ScatterReduction::parse(node, opset) {
        return Some(reason);
    }
    if input_dtypes.is_empty() {
        return None;
    }
    let op = &node.op_type;
    if input_dtypes.len() != 3 {
        return Some(format!(
            "{op} requires 3 inputs, got {}",
            input_dtypes.len()
        ));
    }
    let data_dtype = input_dtypes[0];
    if !matches!(
        data_dtype,
        DataType::Float32
            | DataType::Float16
            | DataType::BFloat16
            | DataType::Float64
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::Uint8
            | DataType::Uint16
            | DataType::Uint32
            | DataType::Uint64
    ) {
        return Some(format!(
            "{op}: data dtype {data_dtype:?} is not implemented by the CPU kernel"
        ));
    }
    if op == "ScatterND" {
        if let Err(reason) = validate_nd_index_type(op, opset, input_dtypes[1]) {
            return Some(reason);
        }
    } else if !matches!(input_dtypes[1], DataType::Int32 | DataType::Int64) {
        return Some(format!(
            "{op}: indices must be Int32 or Int64, got {:?}",
            input_dtypes[1]
        ));
    }
    if input_dtypes[2] != data_dtype {
        return Some(format!(
            "{op}: updates dtype {:?} must match data dtype {data_dtype:?}",
            input_dtypes[2]
        ));
    }
    None
}

impl Kernel for ScatterNDKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("ScatterND", inputs, outputs, 3, 3, 1)?;
        dispatch_arith!(inputs[0].dtype, "ScatterND", T => {
            scatter_nd_typed::<T>(self, inputs, outputs)
        })
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }

    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }
}
pub struct ScatterElementsFactory(pub u64);
impl KernelFactory for ScatterElementsFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[onnx_runtime_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        scatter_unsupported_reason(node, self.0, input_dtypes)
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ScatterElementsKernel {
            axis: node.attr("axis").and_then(Attribute::as_int).unwrap_or(0),
            reduction: ScatterReduction::parse(node, self.0).map_err(EpError::KernelFailed)?,
        }))
    }
}
impl Kernel for ScatterElementsKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("ScatterElements", inputs, outputs, 3, 3, 1)?;
        dispatch_arith!(inputs[0].dtype, "ScatterElements", T => {
            scatter_elements_typed::<T>(self, inputs, outputs)
        })
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }

    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }
}

/// Returns whether `output` can serve directly as the mutable scatter target
/// for `data` of `data_len` elements:
/// - `ExactInPlace`: `data` and `output` share the exact same aligned contiguous
///   origin and neither `indices` nor `updates` overlaps `output` (zero data copy).
/// - `DirectCopy`: `data` and `output` are aligned, contiguous, and disjoint (and
///   `indices`/`updates` are disjoint from `output`), so `data` can be copied once
///   directly into `output` without a staging `Vec<T>`.
/// - `Staged`: fall back to `to_dense::<T>(data)` -> scatter -> `write_dense`.
enum ScatterTargetMode {
    ExactInPlace,
    DirectCopy,
    Staged,
}

fn classify_scatter_target<T: NumericElem>(
    data: &TensorView,
    updates: &TensorView,
    output: &TensorMut,
    data_len: usize,
) -> ScatterTargetMode {
    if !data.is_contiguous() || !output.is_contiguous() {
        return ScatterTargetMode::Staged;
    }
    let Ok(layout) = std::alloc::Layout::array::<T>(data_len) else {
        return ScatterTargetMode::Staged;
    };
    let align = align_of::<T>();
    let Some(in_start) = (data.data.0 as usize).checked_add(data.byte_offset) else {
        return ScatterTargetMode::Staged;
    };
    let Some(out_start) = (output.data.0 as usize).checked_add(output.byte_offset) else {
        return ScatterTargetMode::Staged;
    };
    if !in_start.is_multiple_of(align) || !out_start.is_multiple_of(align) {
        return ScatterTargetMode::Staged;
    }
    let bytes = layout.size();
    let (Some(_), Some(_)) = (in_start.checked_add(bytes), out_start.checked_add(bytes)) else {
        return ScatterTargetMode::Staged;
    };
    if view_may_overlap_output(updates, output) {
        return ScatterTargetMode::Staged;
    }
    if in_start == out_start {
        ScatterTargetMode::ExactInPlace
    } else if !view_may_overlap_output(data, output) {
        ScatterTargetMode::DirectCopy
    } else {
        ScatterTargetMode::Staged
    }
}

fn scatter_elements_typed<T: ScatterElem>(
    kernel: &ScatterElementsKernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()>
where
    T::Acc: PartialOrd,
{
    let data = &inputs[0];
    let indices = &inputs[1];
    let updates = &inputs[2];
    validate_host_input("ScatterElements", "input 0", data)?;
    validate_host_input("ScatterElements", "indices input 1", indices)?;
    validate_host_input("ScatterElements", "updates input 2", updates)?;
    validate_host_output("ScatterElements", &outputs[0])?;
    if !matches!(indices.dtype, DataType::Int32 | DataType::Int64) {
        return Err(EpError::KernelFailed(
            "ScatterElements: indices must be Int32 or Int64".into(),
        ));
    }
    if updates.dtype != T::DTYPE || outputs[0].dtype != T::DTYPE {
        return Err(EpError::KernelFailed(
            "ScatterElements: data, updates, and output must share a dtype".into(),
        ));
    }
    if indices.shape != updates.shape || indices.shape.len() != data.shape.len() {
        return Err(EpError::KernelFailed(
            "ScatterElements: indices and updates must have equal rank and shape".into(),
        ));
    }
    if outputs[0].shape != data.shape {
        return Err(EpError::KernelFailed(
            "ScatterElements: output shape must match data".into(),
        ));
    }
    let rank = data.shape.len();
    let axis = normalize_axis("ScatterElements", kernel.axis, rank)?;
    for d in 0..rank {
        if d != axis && indices.shape[d] > data.shape[d] {
            return Err(EpError::KernelFailed(format!(
                "ScatterElements: indices dimension {} exceeds data dimension {} at axis {d}",
                indices.shape[d], data.shape[d]
            )));
        }
    }
    let idx_len = onnx_runtime_ir::checked_numel(indices.shape).ok_or_else(|| {
        EpError::KernelFailed("ScatterElements: indices element count overflowed".into())
    })?;

    // Validate and normalize every index in place BEFORE early-returning on
    // empty data (so `data.shape = [0], axis = 0, indices = [0]` fails cleanly).
    let mut norm_indices = if idx_len > 0 {
        let mut raw = to_dense_i64(indices)?;
        let axis_dim = data.shape[axis];
        for slot in &mut raw {
            *slot = normalize_index("ScatterElements", *slot, axis_dim, "axis", axis)? as i64;
        }
        raw
    } else {
        Vec::new()
    };

    if data.shape.contains(&0) {
        return Ok(());
    }

    let data_len = onnx_runtime_ir::checked_numel(data.shape).ok_or_else(|| {
        EpError::KernelFailed("ScatterElements: data element count overflowed".into())
    })?;
    let axis_dim = data.shape[axis];
    let same_non_axis = (0..rank).all(|d| d == axis || indices.shape[d] == data.shape[d]);
    let data_strides = if idx_len > 0 && !same_non_axis {
        checked_contiguous("ScatterElements", data.shape)?
    } else {
        Vec::new()
    };

    let target_mode = classify_scatter_target::<T>(data, updates, &outputs[0], data_len);
    let updates_cow = to_dense_borrowed::<T>("ScatterElements", updates)?;
    let updates_slice: &[T] = &updates_cow;
    let norm_ref = norm_indices.as_slice();

    let run_scatter = |out: &mut [T]| {
        if idx_len == 0 {
            return;
        }
        let mut mean = (kernel.reduction == ScatterReduction::Mean && !updates_slice.is_empty())
            .then(|| MeanValues(vec![Default::default(); out.len()]));
        if same_non_axis {
            let outer = onnx_runtime_ir::checked_numel(&indices.shape[..axis]).unwrap_or(1);
            let idx_axis = indices.shape[axis];
            let inner = onnx_runtime_ir::checked_numel(&indices.shape[axis + 1..]).unwrap_or(1);
            let data_slab = axis_dim * inner;
            let idx_slab = idx_axis * inner;
            for o in 0..outer {
                let d_base = o * data_slab;
                let o_base = o * idx_slab;
                for a in 0..idx_axis {
                    let row_off = o_base + a * inner;
                    for i in 0..inner {
                        let linear = row_off + i;
                        let dest = d_base + (norm_ref[linear] as usize) * inner + i;
                        scatter_update(
                            out,
                            &mut mean,
                            kernel.reduction,
                            dest,
                            updates_slice[linear],
                        );
                    }
                }
            }
        } else {
            let axis_stride = data_strides[axis];
            let mut coords = vec![0usize; rank];
            let mut base_off = 0usize;
            for (linear, (&coord, &update)) in norm_ref.iter().zip(updates_slice).enumerate() {
                let dest = base_off + (coord as usize) * axis_stride;
                scatter_update(out, &mut mean, kernel.reduction, dest, update);
                if linear + 1 < idx_len {
                    for d in (0..rank).rev() {
                        coords[d] += 1;
                        if coords[d] < indices.shape[d] {
                            if d != axis {
                                base_off += data_strides[d];
                            }
                            break;
                        }
                        if d != axis {
                            base_off -= (coords[d] - 1) * data_strides[d];
                        }
                        coords[d] = 0;
                    }
                }
            }
        }
        if let Some(mean) = mean {
            mean.finish(out);
        }
    };

    let result = match target_mode {
        ScatterTargetMode::ExactInPlace => {
            // SAFETY: `data` and `outputs[0]` are identical aligned contiguous host
            // allocations of `data_len` initialized `T`s, disjoint from `updates`.
            let out =
                unsafe { std::slice::from_raw_parts_mut(outputs[0].data_ptr_mut::<T>(), data_len) };
            run_scatter(out);
            Ok(())
        }
        ScatterTargetMode::DirectCopy => {
            let dst = outputs[0].data_ptr_mut::<T>();
            // SAFETY: `data` and `outputs[0]` are disjoint aligned contiguous
            // allocations of `data_len` elements; after copying, all `data_len`
            // destination elements are initialized.
            unsafe {
                std::ptr::copy_nonoverlapping(data.data_ptr::<T>(), dst, data_len);
            }
            let out = unsafe { std::slice::from_raw_parts_mut(dst, data_len) };
            run_scatter(out);
            Ok(())
        }
        ScatterTargetMode::Staged => {
            let mut out = to_dense::<T>(data)?;
            run_scatter(&mut out);
            drop(updates_cow);
            write_dense::<T>(&mut outputs[0], &out)
        }
    };
    norm_indices.clear();
    result
}

fn scatter_nd_typed<T: ScatterElem>(
    kernel: &ScatterNDKernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()>
where
    T::Acc: PartialOrd,
{
    let data = &inputs[0];
    let indices = &inputs[1];
    let updates = &inputs[2];
    validate_host_input("ScatterND", "input 0", data)?;
    validate_host_input("ScatterND", "indices input 1", indices)?;
    validate_host_input("ScatterND", "updates input 2", updates)?;
    validate_host_output("ScatterND", &outputs[0])?;
    validate_nd_index_type("ScatterND", kernel.opset, indices.dtype)
        .map_err(EpError::KernelFailed)?;
    if updates.dtype != T::DTYPE || outputs[0].dtype != T::DTYPE {
        return Err(EpError::KernelFailed(
            "ScatterND: data, updates, and output must share a dtype".into(),
        ));
    }
    if data.shape.is_empty() || indices.shape.is_empty() {
        return Err(EpError::KernelFailed(
            "ScatterND: data and indices must have rank at least 1".into(),
        ));
    }
    if outputs[0].shape != data.shape {
        return Err(EpError::KernelFailed(
            "ScatterND: output shape must match data".into(),
        ));
    }

    let index_depth = *indices.shape.last().expect("rank checked above");
    if index_depth > data.shape.len() {
        return Err(EpError::KernelFailed(format!(
            "ScatterND: index tuple length {index_depth} exceeds data rank {}",
            data.shape.len()
        )));
    }
    let mut expected_updates_shape = indices.shape[..indices.shape.len() - 1].to_vec();
    expected_updates_shape.extend_from_slice(&data.shape[index_depth..]);
    if updates.shape != expected_updates_shape {
        return Err(EpError::KernelFailed(format!(
            "ScatterND: updates shape {:?} must be {:?}",
            updates.shape, expected_updates_shape
        )));
    }
    let tuple_count = onnx_runtime_ir::checked_numel(&indices.shape[..indices.shape.len() - 1])
        .ok_or_else(|| EpError::KernelFailed("ScatterND: tuple count overflowed".into()))?;

    // Validate and normalize every tuple index in place BEFORE early-returning on
    // empty data (so `data.shape = [2, 0], indices = [[2]]` still fails cleanly).
    let mut norm_indices = if tuple_count > 0 && index_depth > 0 {
        let mut raw = to_dense_i64(indices)?;
        for tuple in 0..tuple_count {
            let row = tuple * index_depth;
            for dimension in 0..index_depth {
                let dim = data.shape[dimension];
                raw[row + dimension] = normalize_index(
                    "ScatterND",
                    raw[row + dimension],
                    dim,
                    "tuple dimension",
                    dimension,
                )? as i64;
            }
        }
        raw
    } else {
        Vec::new()
    };

    if data.shape.contains(&0) {
        return Ok(());
    }

    let data_len = onnx_runtime_ir::checked_numel(data.shape)
        .ok_or_else(|| EpError::KernelFailed("ScatterND: data element count overflowed".into()))?;
    let slice_len = onnx_runtime_ir::checked_numel(&data.shape[index_depth..])
        .ok_or_else(|| EpError::KernelFailed("ScatterND: slice length overflowed".into()))?;
    let data_strides = checked_contiguous("ScatterND", data.shape)?;

    let target_mode = classify_scatter_target::<T>(data, updates, &outputs[0], data_len);
    let updates_cow = to_dense_borrowed::<T>("ScatterND", updates)?;
    let updates_slice: &[T] = &updates_cow;
    let norm_ref = norm_indices.as_slice();

    let tuple_dest = |tuple: usize| -> usize {
        let mut destination = 0usize;
        if index_depth > 0 {
            let row = tuple * index_depth;
            for (dimension, &stride) in data_strides[..index_depth].iter().enumerate() {
                destination += (norm_ref[row + dimension] as usize) * stride;
            }
        }
        destination
    };

    let run_scatter = |out: &mut [T]| {
        if kernel.reduction == ScatterReduction::None {
            for tuple in 0..tuple_count {
                let dest = tuple_dest(tuple);
                let src_base = tuple * slice_len;
                out[dest..dest + slice_len]
                    .copy_from_slice(&updates_slice[src_base..src_base + slice_len]);
            }
            return;
        }
        let mut mean = (kernel.reduction == ScatterReduction::Mean && !updates_slice.is_empty())
            .then(|| MeanValues(vec![Default::default(); out.len()]));
        for tuple in 0..tuple_count {
            let dest = tuple_dest(tuple);
            let src_base = tuple * slice_len;
            for element in 0..slice_len {
                scatter_update(
                    out,
                    &mut mean,
                    kernel.reduction,
                    dest + element,
                    updates_slice[src_base + element],
                );
            }
        }
        if let Some(mean) = mean {
            mean.finish(out);
        }
    };

    let result = match target_mode {
        ScatterTargetMode::ExactInPlace => {
            // SAFETY: `data` and `outputs[0]` share identical aligned contiguous
            // initialized host storage of `data_len` `T`s, disjoint from `updates`.
            let out =
                unsafe { std::slice::from_raw_parts_mut(outputs[0].data_ptr_mut::<T>(), data_len) };
            run_scatter(out);
            Ok(())
        }
        ScatterTargetMode::DirectCopy => {
            let dst = outputs[0].data_ptr_mut::<T>();
            // SAFETY: `data` and `outputs[0]` are disjoint aligned contiguous
            // allocations of `data_len` elements.
            unsafe {
                std::ptr::copy_nonoverlapping(data.data_ptr::<T>(), dst, data_len);
            }
            let out = unsafe { std::slice::from_raw_parts_mut(dst, data_len) };
            run_scatter(out);
            Ok(())
        }
        ScatterTargetMode::Staged => {
            let mut out = to_dense::<T>(data)?;
            run_scatter(&mut out);
            drop(updates_cow);
            write_dense::<T>(&mut outputs[0], &out)
        }
    };
    norm_indices.clear();
    result
}

pub struct OneHotKernel {
    axis: i64,
    wrap_negative_indices: bool,
}
pub struct OneHotFactory {
    pub wrap_negative_indices: bool,
}
impl KernelFactory for OneHotFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(OneHotKernel {
            axis: node.attr("axis").and_then(Attribute::as_int).unwrap_or(-1),
            wrap_negative_indices: self.wrap_negative_indices,
        }))
    }
}
impl Kernel for OneHotKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("OneHot", inputs, outputs, 3, 3, 1)?;
        let indices = &inputs[0];
        validate_host_input("OneHot", "indices input 0", indices)?;
        validate_host_input("OneHot", "depth input 1", &inputs[1])?;
        validate_host_input("OneHot", "values input 2", &inputs[2])?;
        validate_host_output("OneHot", &outputs[0])?;
        if indices.dtype != DataType::Int64 || inputs[1].dtype != DataType::Int64 {
            return Err(EpError::KernelFailed(
                "OneHot: indices and depth must be Int64".into(),
            ));
        }
        let depth = to_dense_i64(&inputs[1])?;
        if depth.len() != 1 || depth[0] < 0 {
            return Err(EpError::KernelFailed(
                "OneHot: depth must be a non-negative scalar".into(),
            ));
        }
        let depth = usize::try_from(depth[0]).map_err(|_| {
            EpError::KernelFailed("OneHot: depth exceeds addressable memory".into())
        })?;
        let values = &inputs[2];
        if values.shape != [2] || outputs[0].dtype != values.dtype {
            return Err(EpError::KernelFailed(
                "OneHot: values must have shape [2] and output must match its dtype".into(),
            ));
        }
        let output_rank = indices.shape.len() + 1;
        let axis = super::resolve_axis("OneHot", self.axis, output_rank)?;
        let mut expected_shape = indices.shape.to_vec();
        expected_shape.insert(axis, depth);
        if outputs[0].shape != expected_shape {
            return Err(EpError::KernelFailed(
                "OneHot: output shape does not match indices, depth, and axis".into(),
            ));
        }
        let element_size = elem_size(values.dtype)?;
        if expected_shape.contains(&0) {
            return Ok(());
        }

        let out_elems = onnx_runtime_ir::checked_numel(&expected_shape).ok_or_else(|| {
            EpError::KernelFailed("OneHot: output element count overflowed".into())
        })?;
        let out_bytes = out_elems
            .checked_mul(element_size)
            .ok_or_else(|| EpError::KernelFailed("OneHot: output byte count overflowed".into()))?;
        let values_bytes = to_dense_bytes(values)?;
        let indices_vec = to_dense_i64(indices)?;
        let off_value = &values_bytes[..element_size];
        let on_value = &values_bytes[element_size..];

        let outer = onnx_runtime_ir::checked_numel(&indices.shape[..axis]).unwrap_or(1);
        let inner = onnx_runtime_ir::checked_numel(&indices.shape[axis..]).unwrap_or(1);

        let direct_out = direct_bytes_output_eligible(&outputs[0], out_bytes);
        let mut staged = if direct_out {
            Vec::new()
        } else {
            vec![0u8; out_bytes]
        };
        let dst_ptr = if direct_out {
            outputs[0].data_ptr_mut::<u8>()
        } else {
            staged.as_mut_ptr()
        };

        let depth_i128 = depth as i128;
        // SAFETY: `dst_ptr` covers `out_elems * element_size` writable bytes and
        // `off_value`/`on_value` live in the distinct `values_bytes` Vec.
        unsafe {
            fill_dense_elements(dst_ptr, out_elems, off_value);
            for o in 0..outer {
                let idx_base = o * inner;
                let out_slab = o * depth * inner;
                for i in 0..inner {
                    let raw = i128::from(indices_vec[idx_base + i]);
                    let resolved = if raw >= 0 && raw < depth_i128 {
                        raw as usize
                    } else if self.wrap_negative_indices && raw < 0 && raw >= -depth_i128 {
                        (raw + depth_i128) as usize
                    } else {
                        continue;
                    };
                    let out_linear = out_slab + resolved * inner + i;
                    std::ptr::copy_nonoverlapping(
                        on_value.as_ptr(),
                        dst_ptr.add(out_linear * element_size),
                        element_size,
                    );
                }
            }
        }

        if !direct_out {
            write_dense_bytes(&mut outputs[0], &staged)?;
        }
        Ok(())
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    #[test]
    fn gather_elements_negative_axis_and_index() {
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let i = Owned::i64(&[2, 2], &[2, 0, -1, 1]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        GatherElementsKernel { axis: -1 }
            .execute(&[x.view(), i.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![3., 1., 6., 5.]);
    }
    #[test]
    fn gather_nd_tuples_and_negative_indices() {
        let x = Owned::f32(&[2, 2, 2], &[0., 1., 2., 3., 4., 5., 6., 7.]);
        let i = Owned::i64(&[2, 2], &[0, 1, -1, 0]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        GatherNDKernel { batch_dims: 0 }
            .execute(&[x.view(), i.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![2., 3., 4., 5.]);
    }
    #[test]
    fn gather_nd_with_batch_dims() {
        let x = Owned::f32(&[2, 2, 2], &[0., 1., 2., 3., 4., 5., 6., 7.]);
        let i = Owned::i64(&[2, 2, 1], &[1, 0, 0, 1]);
        let mut out = Owned::zeros_f32(&[2, 2, 2]);
        GatherNDKernel { batch_dims: 1 }
            .execute(&[x.view(), i.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![2., 3., 0., 1., 4., 5., 6., 7.]);
    }

    #[test]
    fn scatter_elements_negative_axis_and_add_reduction() {
        let data = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let indices = Owned::i64(&[2, 2], &[2, 0, -1, 1]);
        let updates = Owned::f32(&[2, 2], &[10., 20., 30., 40.]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        ScatterElementsKernel {
            axis: -1,
            reduction: ScatterReduction::Add,
        }
        .execute(
            &[data.view(), indices.view(), updates.view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_f32(), vec![21., 2., 13., 4., 45., 36.]);
    }

    #[test]
    fn scatter_elements_overwrites_duplicate_indices() {
        let data = Owned::i32(&[3], &[1, 2, 3]);
        let indices = Owned::i64(&[3], &[1, 1, 0]);
        let updates = Owned::i32(&[3], &[7, 8, 9]);
        let mut out = Owned::zeros(DataType::Int32, &[3]);
        ScatterElementsKernel {
            axis: 0,
            reduction: ScatterReduction::None,
        }
        .execute(
            &[data.view(), indices.view(), updates.view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_i32(), vec![9, 8, 3]);
    }

    #[test]
    fn scatter_nd_replaces_slices_at_multidimensional_tuples() {
        // ONNX ScatterND: indices [2,2] address the first two dimensions of
        // data [2,3,2], so each update is a trailing slice of length two.
        let data = Owned::f32(
            &[2, 3, 2],
            &[0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.],
        );
        let indices = Owned::i64(&[2, 2], &[1, 0, 0, 1]);
        let updates = Owned::f32(&[2, 2], &[10., 11., 20., 21.]);
        let mut out = Owned::zeros_f32(&[2, 3, 2]);
        ScatterNDKernel {
            reduction: ScatterReduction::None,
            opset: 11,
        }
        .execute(
            &[data.view(), indices.view(), updates.view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(
            out.to_f32(),
            vec![0., 1., 20., 21., 4., 5., 10., 11., 8., 9., 10., 11.]
        );
    }

    #[test]
    fn scatter_nd_add_reduces_duplicate_indices() {
        // Duplicate coordinates are well-defined with reduction=add.
        let data = Owned::i32(&[2, 2], &[1, 2, 3, 4]);
        let indices = Owned::i64(&[3, 1], &[0, 1, 1]);
        let updates = Owned::i32(&[3, 2], &[10, 20, 30, 40, 50, 60]);
        let mut out = Owned::zeros(DataType::Int32, &[2, 2]);
        ScatterNDKernel {
            reduction: ScatterReduction::Add,
            opset: 16,
        }
        .execute(
            &[data.view(), indices.view(), updates.view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_i32(), vec![11, 22, 83, 104]);
    }

    #[test]
    fn scatter_nd_mul_reduces_duplicate_indices() {
        let data = Owned::i32(&[2, 2], &[2, 3, 4, 5]);
        let indices = Owned::i64(&[3, 1], &[0, 1, 1]);
        let updates = Owned::i32(&[3, 2], &[7, 11, 2, 3, 5, 7]);
        let mut out = Owned::zeros(DataType::Int32, &[2, 2]);
        ScatterNDKernel {
            reduction: ScatterReduction::Mul,
            opset: 16,
        }
        .execute(
            &[data.view(), indices.view(), updates.view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_i32(), vec![14, 33, 40, 105]);
    }

    #[test]
    fn one_hot_negative_index_is_all_off_and_negative_axis() {
        let indices = Owned::i64(&[2], &[0, -1]);
        let depth = Owned::i64(&[], &[3]);
        let values = Owned::i32(&[2], &[2, 5]);
        let mut out = Owned::zeros(DataType::Int32, &[2, 3]);
        OneHotKernel {
            axis: -1,
            wrap_negative_indices: false,
        }
        .execute(
            &[indices.view(), depth.view(), values.view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_i32(), vec![5, 2, 2, 2, 2, 2]);
    }

    #[test]
    fn one_hot_opset11_wraps_negative_indices_and_preserves_bf16_bits() {
        let indices = Owned::i64(&[3], &[-1, 3, -4]);
        let depth = Owned::i64(&[], &[3]);
        let values = Owned::f32(&[2], &[0., 1.]);
        let mut out = Owned::zeros_f32(&[3, 3]);
        OneHotKernel {
            axis: -1,
            wrap_negative_indices: true,
        }
        .execute(
            &[indices.view(), depth.view(), values.view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_f32(), vec![0., 0., 1., 0., 0., 0., 0., 0., 0.]);

        let bf_idx = Owned::i64(&[3], &[0, 2, 1]);
        let bf_vals = Owned::bf16(&[2], &[-1.5, 2.25]);
        let mut bf_out = Owned::zeros(DataType::BFloat16, &[3, 3]);
        OneHotKernel {
            axis: -1,
            wrap_negative_indices: true,
        }
        .execute(
            &[bf_idx.view(), depth.view(), bf_vals.view()],
            &mut [bf_out.view_mut()],
        )
        .unwrap();
        assert_eq!(
            bf_out.to_bf16_as_f32(),
            vec![2.25, -1.5, -1.5, -1.5, -1.5, 2.25, -1.5, 2.25, -1.5]
        );
    }

    #[test]
    fn one_hot_inserts_axis_before_indices_dimensions() {
        let indices = Owned::i64(&[2, 2], &[0, 2, 1, 0]);
        let depth = Owned::i64(&[], &[3]);
        let values = Owned::i32(&[2], &[4, 9]);
        let mut out = Owned::zeros(DataType::Int32, &[2, 3, 2]);
        OneHotKernel {
            axis: 1,
            wrap_negative_indices: true,
        }
        .execute(
            &[indices.view(), depth.view(), values.view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_i32(), vec![9, 4, 4, 4, 4, 9, 4, 9, 9, 4, 4, 4]);
    }
    #[test]
    fn indexed_bf16_movement_preserves_bits() {
        let x = Owned::bf16(&[2, 2], &[1., -2., 3., 4.]);
        let indices = Owned::i64(&[2, 1], &[1, 0]);
        let mut ge = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[2, 1]);
        GatherElementsKernel { axis: 1 }
            .execute(&[x.view(), indices.view()], &mut [ge.view_mut()])
            .unwrap();
        assert_eq!(
            ge.to_u16_bits(),
            vec![x.to_u16_bits()[1], x.to_u16_bits()[2]]
        );
        let nd_indices = Owned::i64(&[2, 2], &[0, 1, 1, 0]);
        let mut nd = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[2]);
        GatherNDKernel { batch_dims: 0 }
            .execute(&[x.view(), nd_indices.view()], &mut [nd.view_mut()])
            .unwrap();
        assert_eq!(
            nd.to_u16_bits(),
            vec![x.to_u16_bits()[1], x.to_u16_bits()[2]]
        );
        let updates = Owned::bf16(&[2, 1], &[9., -8.]);
        let mut scatter = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[2, 2]);
        ScatterElementsKernel {
            axis: 1,
            reduction: ScatterReduction::None,
        }
        .execute(
            &[x.view(), indices.view(), updates.view()],
            &mut [scatter.view_mut()],
        )
        .unwrap();
        assert_eq!(
            scatter.to_u16_bits(),
            vec![
                x.to_u16_bits()[0],
                updates.to_u16_bits()[0],
                updates.to_u16_bits()[1],
                x.to_u16_bits()[3]
            ]
        );
    }

    #[test]
    fn indexing_overflow_inplace_subshape_and_parallel_aliasing() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use std::sync::atomic::Ordering;

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel indexing Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        // 1. i64::MIN index / axis must return clean errors without debug overflow.
        let x2x3 = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let bad_idx = Owned::i64(&[2, 1], &[0, i64::MIN]);
        let mut out2x1 = Owned::zeros_f32(&[2, 1]);
        assert!(
            GatherElementsKernel { axis: 1 }
                .execute(&[x2x3.view(), bad_idx.view()], &mut [out2x1.view_mut()])
                .is_err()
        );
        let mut out2x3 = Owned::f32(&[2, 3], &[-9.0; 6]);
        let upd2x1 = Owned::f32(&[2, 1], &[99., 88.]);
        assert!(
            ScatterElementsKernel {
                axis: 1,
                reduction: ScatterReduction::None,
            }
            .execute(
                &[x2x3.view(), bad_idx.view(), upd2x1.view()],
                &mut [out2x3.view_mut()]
            )
            .is_err()
        );
        // Invalid later index must not partially mutate output.
        assert_eq!(out2x3.to_f32(), vec![-9.0; 6]);

        let bad_nd_idx = Owned::i64(&[2, 1], &[0, i64::MIN]);
        let mut out_nd = Owned::zeros_f32(&[2, 3]);
        assert!(
            GatherNDKernel { batch_dims: 0 }
                .execute(&[x2x3.view(), bad_nd_idx.view()], &mut [out_nd.view_mut()])
                .is_err()
        );
        let upd_nd = Owned::f32(&[2, 3], &[10.; 6]);
        let mut out_snd = Owned::f32(&[2, 3], &[-7.0; 6]);
        assert!(
            ScatterNDKernel {
                reduction: ScatterReduction::None,
                opset: 16,
            }
            .execute(
                &[x2x3.view(), bad_nd_idx.view(), upd_nd.view()],
                &mut [out_snd.view_mut()]
            )
            .is_err()
        );
        assert_eq!(out_snd.to_f32(), vec![-7.0; 6]);

        let oh_idx = Owned::i64(&[2], &[0, 1]);
        let oh_depth = Owned::i64(&[], &[2]);
        let oh_vals = Owned::f32(&[2], &[0., 1.]);
        let mut oh_out = Owned::zeros_f32(&[2, 2]);
        assert!(
            OneHotKernel {
                axis: i64::MIN,
                wrap_negative_indices: true,
            }
            .execute(
                &[oh_idx.view(), oh_depth.view(), oh_vals.view()],
                &mut [oh_out.view_mut()]
            )
            .is_err()
        );

        // 1b. Empty outputs must still validate nonempty indices, and zero-axis
        //     inputs with huge trailing dims must reject the index without stride overflow.
        {
            let empty_2x0 = Owned::zeros_f32(&[2, 0]);
            let oob_tuple = Owned::i64(&[1, 1], &[2]);
            let mut empty_out = Owned::zeros_f32(&[1, 0]);
            assert!(
                GatherNDKernel { batch_dims: 0 }
                    .execute(
                        &[empty_2x0.view(), oob_tuple.view()],
                        &mut [empty_out.view_mut()]
                    )
                    .is_err()
            );
            let empty_upd = Owned::zeros_f32(&[1, 0]);
            let mut empty_s_out = Owned::zeros_f32(&[2, 0]);
            assert!(
                ScatterNDKernel {
                    reduction: ScatterReduction::None,
                    opset: 16,
                }
                .execute(
                    &[empty_2x0.view(), oob_tuple.view(), empty_upd.view()],
                    &mut [empty_s_out.view_mut()]
                )
                .is_err()
            );
            let empty_0 = Owned::zeros_f32(&[0]);
            let idx_0 = Owned::i64(&[1], &[0]);
            let upd_0 = Owned::f32(&[1], &[1.0]);
            let mut out_0 = Owned::zeros_f32(&[0]);
            assert!(
                ScatterElementsKernel {
                    axis: 0,
                    reduction: ScatterReduction::None,
                }
                .execute(
                    &[empty_0.view(), idx_0.view(), upd_0.view()],
                    &mut [out_0.view_mut()]
                )
                .is_err()
            );

            // Strided empty data `[0, 2^32, 2^32]` with 1 depth-3 tuple: must reject
            // axis-0 index without overflowing `2^32 * 2^32` stride multiplication.
            let huge_empty = TensorView::new(
                DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
                DataType::Float32,
                &[0, 1 << 32, 1 << 32],
                &[0, 0, 0],
                DeviceId::cpu(),
            );
            let huge_idx = Owned::i64(&[1, 3], &[0, 0, 0]);
            let mut huge_out = Owned::zeros_f32(&[1]);
            assert!(
                GatherNDKernel { batch_dims: 0 }
                    .execute(&[huge_empty, huge_idx.view()], &mut [huge_out.view_mut()])
                    .is_err()
            );
        }

        // 2. Non-axis sub-shape (`indices.shape[d] < data.shape[d]`) odometer path
        //    for both GatherElements and ScatterElements.
        let sub_data = Owned::f32(&[3, 2, 3], &(0..18).map(|v| v as f32).collect::<Vec<f32>>());
        let sub_idx = Owned::i64(&[2, 2, 2], &[1, 0, 0, 1, 0, 1, 1, 0]);
        let mut sub_ge = Owned::zeros_f32(&[2, 2, 2]);
        GatherElementsKernel { axis: 1 }
            .execute(&[sub_data.view(), sub_idx.view()], &mut [sub_ge.view_mut()])
            .unwrap();
        assert_eq!(sub_ge.to_f32(), vec![3., 1., 0., 4., 6., 10., 9., 7.]);

        let sub_upd = Owned::f32(
            &[2, 2, 2],
            &[100., 101., 102., 103., 104., 105., 106., 107.],
        );
        let mut sub_se = Owned::zeros_f32(&[3, 2, 3]);
        ScatterElementsKernel {
            axis: 1,
            reduction: ScatterReduction::Add,
        }
        .execute(
            &[sub_data.view(), sub_idx.view(), sub_upd.view()],
            &mut [sub_se.view_mut()],
        )
        .unwrap();
        let mut exp_se: Vec<f32> = (0..18).map(|v| v as f32).collect();
        exp_se[3] += 100.;
        exp_se[1] += 101.;
        exp_se[0] += 102.;
        exp_se[4] += 103.;
        exp_se[6] += 104.;
        exp_se[10] += 105.;
        exp_se[9] += 106.;
        exp_se[7] += 107.;
        assert_eq!(sub_se.to_f32(), exp_se);

        // 3. Exact same-origin in-place ScatterElements & ScatterND (single mutable root
        //    pointer for Miri Stacked/Tree Borrows strict provenance).
        {
            let mut buf = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
            let base = buf.as_mut_ptr();
            let dv = TensorView::new(
                DevicePtr(base.cast_const().cast()),
                DataType::Float32,
                &[2, 3],
                &[3, 1],
                DeviceId::cpu(),
            );
            let mut ov = TensorMut::new(
                DevicePtrMut(base.cast()),
                DataType::Float32,
                &[2, 3],
                &[3, 1],
                DeviceId::cpu(),
            );
            let iv = Owned::i64(&[2, 2], &[2, 0, -1, 1]);
            let uv = Owned::f32(&[2, 2], &[10., 20., 30., 40.]);
            ScatterElementsKernel {
                axis: -1,
                reduction: ScatterReduction::Add,
            }
            .execute(&[dv, iv.view(), uv.view()], std::slice::from_mut(&mut ov))
            .unwrap();
            assert_eq!(buf, vec![21., 2., 13., 4., 45., 36.]);

            let mut nd_buf = vec![0.0f32; 12];
            for (k, v) in nd_buf.iter_mut().enumerate() {
                *v = k as f32;
            }
            let nd_base = nd_buf.as_mut_ptr();
            let nd_dv = TensorView::new(
                DevicePtr(nd_base.cast_const().cast()),
                DataType::Float32,
                &[2, 3, 2],
                &[6, 2, 1],
                DeviceId::cpu(),
            );
            let mut nd_ov = TensorMut::new(
                DevicePtrMut(nd_base.cast()),
                DataType::Float32,
                &[2, 3, 2],
                &[6, 2, 1],
                DeviceId::cpu(),
            );
            let nd_iv = Owned::i64(&[2, 2], &[1, 0, 0, 1]);
            let nd_uv = Owned::f32(&[2, 2], &[10., 11., 20., 21.]);
            ScatterNDKernel {
                reduction: ScatterReduction::None,
                opset: 16,
            }
            .execute(
                &[nd_dv, nd_iv.view(), nd_uv.view()],
                std::slice::from_mut(&mut nd_ov),
            )
            .unwrap();
            assert_eq!(
                nd_buf,
                vec![0., 1., 20., 21., 4., 5., 10., 11., 8., 9., 10., 11.]
            );
        }

        // 4. Parallel GatherElements & GatherND with real Backend::Native dispatch.
        let (p_outer, p_axis, p_inner) = if cfg!(miri) {
            (8usize, 4usize, 4usize)
        } else {
            (64usize, 16usize, 32usize)
        };
        let p_data: Vec<f32> = (0..p_outer * p_axis * p_inner)
            .map(|v| v as f32 * 0.5)
            .collect();
        let p_idx: Vec<i64> = (0..p_outer * p_axis * p_inner)
            .map(|v| ((v * 3 + 1) % p_axis) as i64)
            .collect();
        let pd = Owned::f32(&[p_outer, p_axis, p_inner], &p_data);
        let pi = Owned::i64(&[p_outer, p_axis, p_inner], &p_idx);
        let mut p_ge = Owned::zeros_f32(&[p_outer, p_axis, p_inner]);
        let before = PARALLEL_INDEX_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        GatherElementsKernel { axis: 1 }
            .execute(&[pd.view(), pi.view()], &mut [p_ge.view_mut()])
            .unwrap();
        let after = PARALLEL_INDEX_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "GatherElements expected Backend::Native parallel dispatch"
            );
        }
        let got_ge = p_ge.to_f32();
        for o in 0..p_outer {
            for a in 0..p_axis {
                for i in 0..p_inner {
                    let lin = (o * p_axis + a) * p_inner + i;
                    let want = p_data[(o * p_axis + p_idx[lin] as usize) * p_inner + i];
                    assert_eq!(got_ge[lin].to_bits(), want.to_bits());
                }
            }
        }

        let nd_idx_vec: Vec<i64> = (0..p_outer * p_axis)
            .flat_map(|t| [(t % p_outer) as i64, ((t * 5) % p_axis) as i64])
            .collect();
        let p_nd_i = Owned::i64(&[p_outer * p_axis, 2], &nd_idx_vec);
        let mut p_nd_o = Owned::zeros_f32(&[p_outer * p_axis, p_inner]);
        let before = PARALLEL_INDEX_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        GatherNDKernel { batch_dims: 0 }
            .execute(&[pd.view(), p_nd_i.view()], &mut [p_nd_o.view_mut()])
            .unwrap();
        let after = PARALLEL_INDEX_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "GatherND expected Backend::Native parallel dispatch"
            );
        }
        let got_nd = p_nd_o.to_f32();
        for t in 0..p_outer * p_axis {
            let b0 = nd_idx_vec[2 * t] as usize;
            let b1 = nd_idx_vec[2 * t + 1] as usize;
            let src_start = (b0 * p_axis + b1) * p_inner;
            assert_eq!(
                &got_nd[t * p_inner..(t + 1) * p_inner],
                &p_data[src_start..src_start + p_inner]
            );
        }
    }
}
