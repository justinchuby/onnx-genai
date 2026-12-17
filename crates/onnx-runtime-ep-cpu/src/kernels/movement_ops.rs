//! Pure metadata data-movement ops: `Flatten`, `Squeeze`, `Size`, and `Trilu`
//! (`docs/architecture/ORT2.md` §4.4).
//!
//! `Flatten` and `Squeeze` only change a tensor's *shape*, never its row-major
//! element order, and the runtime pre-allocates the output with the target
//! shape (computed by shape inference). Each kernel therefore moves raw storage
//! bytes, including packed elements. `Squeeze` also validates its actual axes
//! and unit extents before copying: equal element counts alone are insufficient
//! when a retained dimension is zero.
//!
//! `Size` reports the input's total element count as a rank-0 `int64` scalar; it
//! reads only shape metadata and is dtype-agnostic on its input.

use std::mem::MaybeUninit;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use onnx_runtime_ep_api::{
    EpError, Kernel, KernelFactory, Result, TensorMut, TensorView, ViewOutput,
};
use onnx_runtime_ir::{
    Attribute, DataType, Node, checked_numel, compute_contiguous_strides, is_contiguous,
};

use super::{
    check_arity, checked_dense_byte_len, elem_size, to_dense_bytes, to_dense_i64,
    view_may_overlap_output, write_dense_bytes,
};
use crate::dtype::{output_direct_write_eligible_typed, validate_host_output, write_dense};

#[cfg(not(miri))]
const MIN_PARALLEL_TRILU_BYTES: usize = 64 * 1024;
#[cfg(miri)]
const MIN_PARALLEL_TRILU_BYTES: usize = 64;

#[cfg(not(miri))]
const TRILU_TASK_WORK_BYTES: usize = 32 * 1024;
#[cfg(miri)]
const TRILU_TASK_WORK_BYTES: usize = 32;

#[cfg(test)]
static PARALLEL_TRILU_NATIVE_DISPATCHES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_parallel_trilu_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if backend == crate::task_runtime::Backend::Native {
        PARALLEL_TRILU_NATIVE_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

/// Copy a shape-only result in logical row-major order without changing its dtype.
pub(super) fn copy_shape_only(op: &str, input: &TensorView, output: &mut TensorMut) -> Result<()> {
    if input.dtype != output.dtype {
        return Err(EpError::KernelFailed(format!(
            "{op}: output dtype {:?} must match input dtype {:?}",
            output.dtype, input.dtype
        )));
    }
    input.validate()?;
    output.validate()?;
    if !input.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "{op}: input tensor is on non-host device {:?}; transfer it to CPU first",
                input.device
            ),
        });
    }
    if !output.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "{op}: output tensor is on non-host device {:?}; allocate the output on CPU",
                output.device
            ),
        });
    }
    let elements = |shape: &[usize]| {
        if shape.contains(&0) {
            return Ok(0);
        }
        checked_numel(shape).ok_or_else(|| {
            EpError::KernelFailed(format!("{op}: element count overflows for shape {shape:?}"))
        })
    };
    let len = elements(input.shape)?;
    if len != elements(output.shape)? {
        return Err(EpError::KernelFailed(format!(
            "{op}: input shape {:?} and output shape {:?} must have the same element count",
            input.shape, output.shape
        )));
    }
    if !input.dtype.is_sub_byte() {
        let elem_bytes = elem_size(input.dtype)?;
        let (_, total_bytes) = checked_dense_byte_len(input.shape, elem_bytes)?;
        if total_bytes == 0 {
            return Ok(());
        }
        // Exact same-origin contiguous alias is a zero-copy no-op.
        if input.is_contiguous()
            && output.is_contiguous()
            && std::ptr::eq(input.data_ptr::<u8>(), output.data_ptr_mut::<u8>())
        {
            return Ok(());
        }
        // Fast zero-allocation copy when output is contiguous and disjoint from input:
        // handles both contiguous input (single memcpy) and trailing-contiguous strided
        // inputs (e.g. Transpose -> Reshape) via inner-row memcpy without a heap buffer.
        if output.is_contiguous() && !view_may_overlap_output(input, output) {
            if input.is_contiguous() {
                // SAFETY: validated disjoint contiguous host buffers of `total_bytes`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        input.data_ptr::<u8>(),
                        output.data_ptr_mut::<u8>(),
                        total_bytes,
                    );
                }
                return Ok(());
            } else if let Some(&last_dim) = input.shape.last()
                && input.strides.last() == Some(&1)
                && last_dim > 0
                && input.strides.iter().all(|&s| s >= 0)
            {
                let rank = input.shape.len();
                let inner_bytes = last_dim * elem_bytes;
                let outer_rows = len / last_dim;
                let mut idx = [0usize; 16];
                if rank <= 16 {
                    let src_base = input.data_ptr::<u8>();
                    let dst_base = output.data_ptr_mut::<u8>();
                    for r in 0..outer_rows {
                        let mut elem_off = 0usize;
                        for d in 0..rank - 1 {
                            elem_off += idx[d] * input.strides[d] as usize;
                        }
                        // SAFETY: disjoint validated host buffers; trailing axis has stride 1.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src_base.add(elem_off * elem_bytes),
                                dst_base.add(r * inner_bytes),
                                inner_bytes,
                            );
                        }
                        for d in (0..rank - 1).rev() {
                            idx[d] += 1;
                            if idx[d] < input.shape[d] {
                                break;
                            }
                            idx[d] = 0;
                        }
                    }
                    return Ok(());
                }
            }
        }
        let bytes = to_dense_bytes(input)?;
        return write_dense_bytes(output, &bytes);
    }

    if len == 0 {
        return Ok(());
    }
    if !input.is_contiguous() || !output.is_contiguous() {
        return Err(EpError::KernelFailed(format!(
            "{op}: packed {:?} storage requires contiguous input and output",
            input.dtype
        )));
    }
    let bytes = input.dtype.checked_storage_bytes(len).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{op}: packed {:?} storage size overflows for {len} elements",
            input.dtype
        ))
    })?;
    if bytes != 0 && !std::ptr::eq(input.data_ptr::<u8>(), output.data_ptr_mut::<u8>()) {
        // SAFETY: validated host-accessible contiguous views cover `bytes`;
        // `ptr::copy` (`memmove`) remains sound even if input and output alias.
        unsafe {
            std::ptr::copy(input.data_ptr::<u8>(), output.data_ptr_mut::<u8>(), bytes);
        }
    }
    Ok(())
}

/// Stateless `Flatten` kernel (row-major byte copy into the pre-shaped output).
pub struct FlattenKernel;

/// Factory for [`FlattenKernel`] (the `axis` attribute only affects the output
/// shape, which is resolved upstream).
pub struct FlattenFactory;

impl KernelFactory for FlattenFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(FlattenKernel))
    }
}

impl Kernel for FlattenKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn may_produce_views(&self, _input_dtypes: &[DataType]) -> bool {
        true
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Flatten", inputs, outputs, 1, 1, 1)?;
        copy_shape_only("Flatten", &inputs[0], &mut outputs[0])
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }

    fn view_outputs(
        &self,
        inputs: &[TensorView],
        output_shapes: &[Vec<usize>],
        num_outputs: usize,
    ) -> Option<Vec<ViewOutput>> {
        if num_outputs != 1 || inputs.len() != 1 || output_shapes.len() != 1 {
            return None;
        }
        let data = &inputs[0];
        if data.dtype.byte_size() == 0
            || data.dtype.is_sub_byte()
            || !is_contiguous(data.shape, data.strides)
        {
            return None;
        }
        let out_shape = &output_shapes[0];
        if checked_numel(data.shape)? != checked_numel(out_shape)? {
            return None;
        }
        Some(vec![ViewOutput {
            input_index: 0,
            strides: compute_contiguous_strides(out_shape).ok()?,
            shape: out_shape.clone(),
            byte_offset: data.byte_offset,
        }])
    }
}

/// Shape-only Squeeze with immutable attribute axes and concrete validation.
#[derive(Default)]
pub struct SqueezeKernel {
    axes: Option<Vec<i64>>,
}

/// Preserve immutable attribute axes and validate concrete tensor geometry.
pub struct SqueezeFactory;

impl KernelFactory for SqueezeFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let axes = match node.attr("axes") {
            None => None,
            Some(Attribute::Ints(axes)) => Some(axes.clone()),
            Some(_) => return Err(EpError::KernelFailed("Squeeze axes attribute must be INTS; use the attribute for opset <13 or the int64 axes input for opset >=13".into())),
        };
        Ok(Box::new(SqueezeKernel { axes }))
    }
}

impl Kernel for SqueezeKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn may_produce_views(&self, _input_dtypes: &[DataType]) -> bool {
        true
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Squeeze", inputs, outputs, 1, 2, 1)?;
        let runtime_axes;
        let axes = if let Some(input) = inputs.get(1).filter(|v| !v.is_absent()) {
            if self.axes.is_some() {
                return Err(EpError::KernelFailed("Squeeze cannot use both an axes attribute and axes input; select the syntax declared by the model opset".into()));
            }
            if input.dtype != DataType::Int64 || input.shape.len() != 1 {
                return Err(EpError::KernelFailed(format!(
                    "Squeeze axes input must be a rank-1 Int64 tensor, got {:?} {:?}; supply a vector of input dimension indices",
                    input.dtype, input.shape
                )));
            }
            let mut decoded = to_dense_i64(input)?;
            for axis in &mut decoded {
                *axis = i64::from_le(*axis);
            }
            runtime_axes = decoded;
            Some(runtime_axes.as_slice())
        } else {
            self.axes.as_deref()
        };
        let shape = inputs[0].shape;
        let removed = if let Some(axes) = axes {
            let axes = onnx_runtime_ir::squeeze::normalize_axes(axes, shape.len())
                .map_err(|reason| EpError::KernelFailed(format!("Squeeze: {reason}")))?;
            for &axis in &axes {
                onnx_runtime_ir::squeeze::validate_extent(axis, Some(shape[axis] as i128))
                    .map_err(|reason| EpError::KernelFailed(format!("Squeeze: {reason}")))?;
            }
            axes
        } else {
            shape
                .iter()
                .enumerate()
                .filter_map(|(axis, &extent)| (extent == 1).then_some(axis))
                .collect()
        };
        let expected: Vec<_> = shape
            .iter()
            .enumerate()
            .filter_map(|(axis, &extent)| (!removed.contains(&axis)).then_some(extent))
            .collect();
        if outputs[0].shape != expected {
            return Err(EpError::KernelFailed(format!(
                "Squeeze output shape {:?} differs from actual axes result {expected:?} for input {shape:?}; correct the declared output geometry or rerun shape inference",
                outputs[0].shape
            )));
        }
        copy_shape_only("Squeeze", &inputs[0], &mut outputs[0])
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }

    fn view_outputs(
        &self,
        inputs: &[TensorView],
        output_shapes: &[Vec<usize>],
        num_outputs: usize,
    ) -> Option<Vec<ViewOutput>> {
        if num_outputs != 1 || inputs.is_empty() || inputs.len() > 2 || output_shapes.len() != 1 {
            return None;
        }
        let data = &inputs[0];
        if data.dtype.byte_size() == 0
            || data.dtype.is_sub_byte()
            || !is_contiguous(data.shape, data.strides)
        {
            return None;
        }
        let runtime_axes;
        let axes = if let Some(input) = inputs.get(1).filter(|v| !v.is_absent()) {
            if self.axes.is_some() || input.dtype != DataType::Int64 || input.shape.len() != 1 {
                return None;
            }
            if cfg!(target_endian = "little")
                && input.is_contiguous()
                && input.data_ptr::<i64>().is_aligned()
                && crate::strided::validate_host_storage::<i64>("Squeeze", "axes", input).is_ok()
            {
                let n = input.numel();
                // SAFETY: validated host-accessible contiguous aligned Int64 slice.
                let slice = if n == 0 {
                    &[][..]
                } else {
                    unsafe { std::slice::from_raw_parts(input.data_ptr::<i64>(), n) }
                };
                Some(slice)
            } else {
                let mut decoded = to_dense_i64(input).ok()?;
                for axis in &mut decoded {
                    *axis = i64::from_le(*axis);
                }
                runtime_axes = decoded;
                Some(runtime_axes.as_slice())
            }
        } else {
            self.axes.as_deref()
        };
        let shape = data.shape;
        let rank = shape.len();
        if rank > 8 {
            return None;
        }
        let mut removed = [false; 8];
        if let Some(axes) = axes {
            for &raw in axes {
                let idx = super::try_resolve_axis(raw, rank)?;
                if removed[idx] || shape[idx] != 1 {
                    return None;
                }
                removed[idx] = true;
            }
        } else {
            for (idx, &extent) in shape.iter().enumerate() {
                if extent == 1 {
                    removed[idx] = true;
                }
            }
        }
        let out_shape = &output_shapes[0];
        let mut oi = 0usize;
        for (idx, &extent) in shape.iter().enumerate() {
            if !removed[idx] {
                if out_shape.get(oi) != Some(&extent) {
                    return None;
                }
                oi += 1;
            }
        }
        if oi != out_shape.len() {
            return None;
        }
        Some(vec![ViewOutput {
            input_index: 0,
            strides: compute_contiguous_strides(out_shape).ok()?,
            shape: out_shape.clone(),
            byte_offset: data.byte_offset,
        }])
    }
}

/// Stateless `Size` kernel: input element count as a rank-0 `int64` scalar.
pub struct SizeKernel;

/// Factory for [`SizeKernel`] (no attributes).
pub struct SizeFactory;

impl KernelFactory for SizeFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(SizeKernel))
    }
}

impl Kernel for SizeKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Size", inputs, outputs, 1, 1, 1)?;
        // `Size` reads only `inputs[0].shape` metadata, so `inputs[0]` may live on
        // any device while `outputs[0]` must be valid host-accessible scalar Int64 storage.
        inputs[0].validate()?;
        validate_host_output("Size", &outputs[0])?;
        if outputs[0].dtype != DataType::Int64 {
            return Err(EpError::KernelFailed(format!(
                "Size: output must be Int64, got {:?}. WHY: ONNX Size yields an int64 scalar. \
                 HOW: allocate the output as Int64.",
                outputs[0].dtype
            )));
        }
        if !outputs[0].shape.is_empty() {
            return Err(EpError::KernelFailed(format!(
                "Size: output must be a rank-0 scalar, got shape {:?}",
                outputs[0].shape
            )));
        }
        let count = checked_numel(inputs[0].shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Size: element count overflows usize for shape {:?}",
                inputs[0].shape
            ))
        })?;
        let n = i64::try_from(count).map_err(|_| {
            EpError::KernelFailed(format!(
                "Size: element count {count} exceeds i64::MAX for shape {:?}",
                inputs[0].shape
            ))
        })?;
        if output_direct_write_eligible_typed::<i64>(&outputs[0], 1, &[]) {
            // SAFETY: validated aligned contiguous host Int64 scalar slot.
            unsafe {
                outputs[0]
                    .data_ptr_mut::<MaybeUninit<i64>>()
                    .write(MaybeUninit::new(n.to_le()))
            };
            return Ok(());
        }
        write_dense::<i64>(&mut outputs[0], &[n.to_le()])
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

/// Triangular matrix masking over the final two dimensions.
pub struct TriluKernel {
    upper: bool,
}

pub struct TriluFactory;

impl KernelFactory for TriluFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let upper = match node.attr("upper") {
            None | Some(Attribute::Int(1)) => true,
            Some(Attribute::Int(0)) => false,
            Some(Attribute::Int(value)) => {
                return Err(EpError::KernelFailed(format!(
                    "Trilu: `upper` attribute must be 0 or 1, got {value}"
                )));
            }
            Some(_) => {
                return Err(EpError::KernelFailed(
                    "Trilu: `upper` attribute must be an integer".into(),
                ));
            }
        };
        Ok(Box::new(TriluKernel { upper }))
    }
}

#[inline]
fn trilu_row_bounds(upper: bool, row: usize, cols: usize, k: i64) -> (usize, usize) {
    let cols_i128 = cols as i128;
    if upper {
        let lo = ((row as i128) + i128::from(k)).clamp(0, cols_i128) as usize;
        (lo, cols)
    } else {
        let hi = ((row as i128) + i128::from(k) + 1).clamp(0, cols_i128) as usize;
        (0, hi)
    }
}

fn trilu_fill_rows_disjoint(
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
    rows: usize,
    cols: usize,
    esize: usize,
    upper: bool,
    k: i64,
) {
    let row_bytes = cols * esize;
    let total_rows = dst.len() / row_bytes;
    let fill_chunk = |start_row: usize, out_chunk: &mut [MaybeUninit<u8>]| {
        let chunk_rows = out_chunk.len() / row_bytes;
        let out_base = out_chunk.as_mut_ptr().cast::<u8>();
        let src_base = src.as_ptr();
        for local in 0..chunk_rows {
            let global_row = start_row + local;
            let row_in_mat = global_row % rows;
            let (keep_lo, keep_hi) = trilu_row_bounds(upper, row_in_mat, cols, k);
            let lo_bytes = keep_lo * esize;
            let hi_bytes = keep_hi * esize;
            let src_row = unsafe { src_base.add(global_row * row_bytes) };
            let dst_row = unsafe { out_base.add(local * row_bytes) };
            // SAFETY: `dst` and `src` are disjoint byte buffers of matching
            // `total_rows * row_bytes` length; every byte in `[0, row_bytes)` is
            // written exactly once via `write_bytes(0)` or `copy_nonoverlapping`.
            unsafe {
                if lo_bytes > 0 {
                    std::ptr::write_bytes(dst_row, 0, lo_bytes);
                }
                if hi_bytes > lo_bytes {
                    std::ptr::copy_nonoverlapping(
                        src_row.add(lo_bytes),
                        dst_row.add(lo_bytes),
                        hi_bytes - lo_bytes,
                    );
                }
                if hi_bytes < row_bytes {
                    std::ptr::write_bytes(dst_row.add(hi_bytes), 0, row_bytes - hi_bytes);
                }
            }
        }
    };

    if dst.len() >= MIN_PARALLEL_TRILU_BYTES && total_rows >= 2 {
        let min_rows = (TRILU_TASK_WORK_BYTES / row_bytes.max(1)).clamp(1, total_rows);
        if total_rows / min_rows >= 2 {
            let backend = crate::task_runtime::chunk_runs_mut(dst, row_bytes, min_rows, fill_chunk);
            record_parallel_trilu_dispatch(backend);
            return;
        }
    }
    fill_chunk(0, dst);
}

fn trilu_mask_rows_in_place(
    buf: &mut [u8],
    rows: usize,
    cols: usize,
    esize: usize,
    upper: bool,
    k: i64,
) {
    let row_bytes = cols * esize;
    let total_rows = buf.len() / row_bytes;
    let mask_chunk = |start_row: usize, chunk: &mut [u8]| {
        let chunk_rows = chunk.len() / row_bytes;
        let base = chunk.as_mut_ptr();
        for local in 0..chunk_rows {
            let global_row = start_row + local;
            let row_in_mat = global_row % rows;
            let (keep_lo, keep_hi) = trilu_row_bounds(upper, row_in_mat, cols, k);
            let lo_bytes = keep_lo * esize;
            let hi_bytes = keep_hi * esize;
            let dst_row = unsafe { base.add(local * row_bytes) };
            // SAFETY: exclusive mutable slice covers `chunk_rows * row_bytes`;
            // zeroing the excluded triangle leaves the kept triangle untouched.
            unsafe {
                if lo_bytes > 0 {
                    std::ptr::write_bytes(dst_row, 0, lo_bytes);
                }
                if hi_bytes < row_bytes {
                    std::ptr::write_bytes(dst_row.add(hi_bytes), 0, row_bytes - hi_bytes);
                }
            }
        }
    };

    if buf.len() >= MIN_PARALLEL_TRILU_BYTES && total_rows >= 2 {
        let min_rows = (TRILU_TASK_WORK_BYTES / row_bytes.max(1)).clamp(1, total_rows);
        if total_rows / min_rows >= 2 {
            let backend = crate::task_runtime::chunk_runs_mut(buf, row_bytes, min_rows, mask_chunk);
            record_parallel_trilu_dispatch(backend);
            return;
        }
    }
    mask_chunk(0, buf);
}

impl Kernel for TriluKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Trilu", inputs, outputs, 1, 2, 1)?;
        let input = &inputs[0];
        input.validate()?;
        if !input.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Trilu: input 0 is on non-host device {:?}; transfer it to CPU first",
                    input.device
                ),
            });
        }
        validate_host_output("Trilu", &outputs[0])?;

        let k = match inputs.get(1) {
            Some(k_input) if !k_input.is_absent() => {
                if k_input.dtype != DataType::Int64 || !k_input.shape.is_empty() {
                    return Err(EpError::KernelFailed(
                        "Trilu: k input must be a scalar Int64 tensor".into(),
                    ));
                }
                i64::from_le(to_dense_i64(k_input)?[0])
            }
            _ => 0,
        };
        if input.shape.len() < 2 {
            return Err(EpError::KernelFailed(
                "Trilu: input must have rank of at least 2".into(),
            ));
        }
        if outputs[0].dtype != input.dtype || outputs[0].shape != input.shape {
            return Err(EpError::KernelFailed(
                "Trilu: output must have the input's dtype and shape".into(),
            ));
        }
        let element_size = super::elem_size(input.dtype)?;
        let (total_elems, total_bytes) = checked_dense_byte_len(input.shape, element_size)?;
        if total_elems == 0 {
            return Ok(());
        }
        if total_bytes > isize::MAX as usize {
            return Err(EpError::KernelFailed(format!(
                "Trilu: shape {:?} ({total_bytes} bytes) exceeds addressable slice limit",
                input.shape
            )));
        }
        let rows = input.shape[input.shape.len() - 2];
        let cols = input.shape[input.shape.len() - 1];

        // 1. Exact in-place path: zero only the masked triangle directly in place.
        if input.is_contiguous()
            && outputs[0].is_contiguous()
            && std::ptr::eq(input.data_ptr::<u8>(), outputs[0].data_ptr_mut::<u8>())
        {
            // SAFETY: exact same-origin contiguous host buffer of initialized `total_bytes`.
            let buf = unsafe {
                std::slice::from_raw_parts_mut(outputs[0].data_ptr_mut::<u8>(), total_bytes)
            };
            trilu_mask_rows_in_place(buf, rows, cols, element_size, self.upper, k);
            return Ok(());
        }

        // 2. Disjoint contiguous path: zero-allocation direct write into MaybeUninit<u8>.
        if input.is_contiguous()
            && outputs[0].is_contiguous()
            && !view_may_overlap_output(input, &outputs[0])
        {
            // SAFETY: validated disjoint contiguous host buffers of `total_bytes <= isize::MAX`.
            let (src, dst) = unsafe {
                (
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), total_bytes),
                    std::slice::from_raw_parts_mut(
                        outputs[0].data_ptr_mut::<MaybeUninit<u8>>(),
                        total_bytes,
                    ),
                )
            };
            trilu_fill_rows_disjoint(src, dst, rows, cols, element_size, self.upper, k);
            return Ok(());
        }

        // 3. Strided or partial-overlap fallback: materialize source once and stage output.
        let src = to_dense_bytes(input)?;
        if outputs[0].is_contiguous() {
            // SAFETY: `src` is freshly allocated and disjoint from validated contiguous output.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    outputs[0].data_ptr_mut::<MaybeUninit<u8>>(),
                    total_bytes,
                )
            };
            trilu_fill_rows_disjoint(&src, dst, rows, cols, element_size, self.upper, k);
            return Ok(());
        }
        let mut out = Vec::new();
        out.try_reserve_exact(total_bytes).map_err(|_| {
            EpError::KernelFailed(format!(
                "Trilu: failed to allocate {total_bytes} output bytes; reduce tensor shape"
            ))
        })?;
        trilu_fill_rows_disjoint(
            &src,
            &mut out.spare_capacity_mut()[..total_bytes],
            rows,
            cols,
            element_size,
            self.upper,
            k,
        );
        // SAFETY: `trilu_fill_rows_disjoint` initialized every byte in `0..total_bytes`.
        unsafe { out.set_len(total_bytes) };
        write_dense_bytes(&mut outputs[0], &out)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ir::{DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};

    #[test]
    fn packed_shape_only_rejects_different_counts_in_the_same_byte() {
        let mut input = Owned::zeros(DataType::Int2, &[1, 3]);
        let mut output = Owned::zeros(DataType::Int2, &[1, 4]);
        input.bytes = vec![0x39];
        output.bytes = vec![0];
        let error = FlattenKernel
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Flatten") && error.contains("same element count"),
            "{error}"
        );
    }

    #[test]
    fn packed_shape_only_copies_at_nonzero_byte_origins() {
        for (dtype, raw) in [
            (DataType::Int4, &[0x21, 0x43, 0xf5][..]),
            (DataType::Int2, &[0xe4, 0xfa][..]),
        ] {
            let mut input = Owned::zeros(dtype, &[5, 1, 1]);
            input.bytes = [&[0xa6], raw, &[0xa7]].concat();
            let mut output = Owned::zeros(dtype, &[5, 1]);
            output.bytes = vec![0x5a; raw.len() + 3];
            FlattenKernel
                .execute(
                    &[input.view().with_byte_offset(1)],
                    &mut [output.view_mut().with_byte_offset(2)],
                )
                .unwrap();
            assert_eq!(output.bytes, [&[0x5a, 0x5a], raw, &[0x5a]].concat());
        }
    }

    fn i64_bytes(data: &[i64]) -> Vec<u8> {
        data.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Build a Trilu-14 graph with an initializer-backed optional `k` input.
    fn trilu_model(upper: bool, k: Option<i64>) -> (Graph, NodeId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 14);
        let input = graph.create_named_value("input", DataType::Float32, static_shape([2, 3]));
        graph.add_input(input);
        let mut inputs = vec![Some(input)];
        if let Some(k) = k {
            let k_input =
                graph.create_named_value("k", DataType::Int64, static_shape(std::iter::empty()));
            graph.set_initializer(
                k_input,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Int64, vec![], i64_bytes(&[k])).into(),
                ),
            );
            inputs.push(Some(k_input));
        }
        let output = graph.create_named_value("output", DataType::Float32, static_shape([2, 3]));
        let mut node = Node::new(NodeId(0), "Trilu", inputs, vec![output]);
        node.attributes
            .insert("upper".into(), Attribute::Int(upper as i64));
        let node_id = graph.insert_node(node);
        graph.add_output(output);
        (graph, node_id)
    }

    fn trilu_kernel(upper: bool, k: Option<i64>) -> Box<dyn Kernel> {
        let (graph, node_id) = trilu_model(upper, k);
        TriluFactory
            .create(graph.node(node_id), &[])
            .expect("create Trilu kernel")
    }

    #[test]
    fn flatten_bf16_preserves_element_bits() {
        let a = Owned::bf16(&[2, 3], &[1.5, -2.25, 3.75, -4.0, 5.5, 6.0]);
        let mut out = Owned::zeros(DataType::BFloat16, &[2, 3]);
        FlattenKernel
            .execute(&[a.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_bf16_as_f32(), vec![1.5, -2.25, 3.75, -4.0, 5.5, 6.0]);
    }

    #[test]
    fn flatten_copies_row_major() {
        let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        FlattenKernel
            .execute(&[a.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2., 3., 4., 5., 6.]);
    }

    #[test]
    fn flatten_and_squeeze_view_outputs_validate_geometry() {
        let x = Owned::f32(&[1, 2, 1, 3], &[1., 2., 3., 4., 5., 6.]);
        let flat = FlattenKernel
            .view_outputs(&[x.view()], &[vec![1, 6]], 1)
            .expect("contiguous Flatten produces view");
        assert_eq!(flat[0].shape, vec![1, 6]);
        assert_eq!(flat[0].strides, vec![6, 1]);

        let axes = Owned::i64(&[2], &[0, -2]);
        let sq = SqueezeKernel { axes: None }
            .view_outputs(&[x.view(), axes.view()], &[vec![2, 3]], 1)
            .expect("contiguous Squeeze produces view");
        assert_eq!(sq[0].shape, vec![2, 3]);
        assert_eq!(sq[0].strides, vec![3, 1]);

        // Non-unit axis declines view so execute reports the error.
        let bad_axes = Owned::i64(&[1], &[1]);
        assert!(
            SqueezeKernel { axes: None }
                .view_outputs(&[x.view(), bad_axes.view()], &[vec![1, 1, 3]], 1)
                .is_none()
        );
    }

    #[test]
    fn squeeze_copies_bytes_int64() {
        let a = Owned::i64(&[1, 3, 1], &[7, 8, 9]);
        let mut out = Owned::zeros(DataType::Int64, &[3]);
        SqueezeKernel::default()
            .execute(&[a.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![7, 8, 9]);
    }

    #[test]
    fn squeeze_with_axes_input_validates_actual_axes() {
        let a = Owned::f32(&[1, 2], &[3., 4.]);
        let axes = Owned::i64(&[1], &[0]);
        let mut out = Owned::zeros_f32(&[2]);
        SqueezeKernel::default()
            .execute(&[a.view(), axes.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![3., 4.]);
    }

    #[test]
    fn squeeze_axes_reject_nonunit_extent_before_empty_payload_copy() {
        for attribute in [false, true] {
            let input = Owned::f32(&[2, 0], &[]);
            let axes = Owned::i64(&[1], &[0]);
            let mut output = Owned::zeros_f32(&[0]);
            let mut node = Node::new(onnx_runtime_ir::NodeId(0), "Squeeze", vec![], vec![]);
            if attribute {
                node.attributes
                    .insert("axes".into(), Attribute::Ints(vec![0]));
            }
            let kernel = SqueezeFactory.create(&node, &[vec![2, 0]]).unwrap();
            let inputs = if attribute {
                vec![input.view()]
            } else {
                vec![input.view(), axes.view()]
            };
            let error = kernel
                .execute(&inputs, &mut [output.view_mut()])
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("axis 0 with non-singleton extent 2"),
                "{error}"
            );
        }
    }

    #[test]
    fn squeeze_axes_validate_structure_dtype_rank_and_actual_output_geometry() {
        let input = Owned::f32(&[1, 2, 1], &[3., 4.]);
        for (values, fragment) in [
            (vec![0, 0], "more than once"),
            (vec![0, 1, 2, 0], "more than once"),
            (vec![3], "out of range"),
            (vec![i64::MIN], "out of range"),
        ] {
            let axes = Owned::i64(&[values.len()], &values);
            let mut output = Owned::zeros_f32(&[2]);
            let error = SqueezeKernel::default()
                .execute(&[input.view(), axes.view()], &mut [output.view_mut()])
                .unwrap_err();
            assert!(error.to_string().contains(fragment), "{error}");
        }
        for axes in [Owned::f32(&[1], &[0.]), Owned::i64(&[], &[0])] {
            let mut output = Owned::zeros_f32(&[2]);
            let error = SqueezeKernel::default()
                .execute(&[input.view(), axes.view()], &mut [output.view_mut()])
                .unwrap_err();
            assert!(error.to_string().contains("rank-1 Int64"), "{error}");
        }
        let axes = Owned::i64(&[1], &[0]);
        let mut output = Owned::zeros_f32(&[2]);
        let error = SqueezeKernel::default()
            .execute(&[input.view(), axes.view()], &mut [output.view_mut()])
            .unwrap_err();
        assert!(
            error.to_string().contains("actual axes result [2, 1]"),
            "same element count cannot substitute for the actual geometry: {error}"
        );
    }

    #[test]
    fn squeeze_negative_axes_and_explicit_empty_input_preserve_actual_geometry() {
        let input = Owned::f32(&[1, 2, 1], &[3., 4.]);
        for attribute in [false, true] {
            let axes = Owned::i64(&[2], &[-1, 0]);
            let mut output = Owned::zeros_f32(&[2]);
            let mut node = Node::new(onnx_runtime_ir::NodeId(0), "Squeeze", vec![], vec![]);
            if attribute {
                node.attributes
                    .insert("axes".into(), Attribute::Ints(vec![-1, 0]));
            }
            let kernel = SqueezeFactory.create(&node, &[vec![1, 2, 1]]).unwrap();
            let inputs = if attribute {
                vec![input.view()]
            } else {
                vec![input.view(), axes.view()]
            };
            kernel.execute(&inputs, &mut [output.view_mut()]).unwrap();
            assert_eq!(output.to_f32(), [3., 4.]);
        }
        let axes = Owned::i64(&[0], &[]);
        let mut output = Owned::zeros_f32(&[1, 2, 1]);
        SqueezeKernel::default()
            .execute(&[input.view(), axes.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_f32(), [3., 4.]);
    }

    #[test]
    fn size_reports_element_count() {
        let a = Owned::f32(&[2, 3, 4], &[0.0; 24]);
        let mut out = Owned::zeros(DataType::Int64, &[]);
        SizeKernel
            .execute(&[a.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![24]);
    }

    #[test]
    fn size_of_scalar_is_one() {
        let a = Owned::f32(&[], &[5.0]);
        let mut out = Owned::zeros(DataType::Int64, &[]);
        SizeKernel
            .execute(&[a.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![1]);
    }

    #[test]
    fn trilu_upper_reads_positive_k_input() {
        let input = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let k = Owned::i64(&[], &[1]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        trilu_kernel(true, Some(1))
            .execute(&[input.view(), k.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![0., 2., 3., 0., 0., 6.]);
    }

    #[test]
    fn trilu_lower_reads_negative_k_input() {
        let input = Owned::f32(&[3, 3], &[1., 2., 3., 4., 5., 6., 7., 8., 9.]);
        let k = Owned::i64(&[], &[-1]);
        let mut out = Owned::zeros_f32(&[3, 3]);
        trilu_kernel(false, Some(-1))
            .execute(&[input.view(), k.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![0., 0., 0., 4., 0., 0., 7., 8., 0.]);
    }

    #[test]
    fn trilu_defaults_k_to_zero_when_input_is_absent() {
        let input = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        trilu_kernel(true, None)
            .execute(&[input.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2., 3., 0., 5., 6.]);
    }

    #[test]
    fn trilu_lower_applies_to_each_batched_matrix() {
        let input = Owned::i64(&[2, 2, 2], &[1, 2, 3, 4, 5, 6, 7, 8]);
        let k = Owned::i64(&[], &[0]);
        let mut out = Owned::zeros(DataType::Int64, &[2, 2, 2]);
        trilu_kernel(false, Some(0))
            .execute(&[input.view(), k.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![1, 0, 3, 4, 5, 0, 7, 8]);
    }

    #[test]
    fn copy_shape_only_rejects_string_and_non_host_and_handles_overlapping_packed() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        // Non-empty String tensors have byte_size() == 0 and must error, not silently no-op.
        let str_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::String,
            &[2, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        let mut str_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::String,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        let err = copy_shape_only("Flatten", &str_in, &mut str_out)
            .unwrap_err()
            .to_string();
        assert!(err.contains("fixed-width"), "{err}");

        // Non-host packed tensor must be rejected before dereference.
        let gpu_u4 = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Uint4,
            &[2, 2],
            &[2, 1],
            DeviceId::cuda(0),
        );
        let mut out_bytes = [0u8; 2];
        let mut cpu_u4 = TensorMut::new(
            DevicePtrMut(out_bytes.as_mut_ptr().cast()),
            DataType::Uint4,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        let err = copy_shape_only("Flatten", &gpu_u4, &mut cpu_u4)
            .unwrap_err()
            .to_string();
        assert!(err.contains("non-host"), "{err}");

        // Overlapping packed Uint4 copy uses memmove (sound under Miri Stacked Borrows).
        let mut packed = [0x12u8, 0x34, 0x56, 0x00];
        let base = packed.as_mut_ptr();
        let p_in = TensorView::new(
            DevicePtr(base.cast()),
            DataType::Uint4,
            &[2, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        let mut p_out = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Uint4,
            &[4],
            &[1],
            DeviceId::cpu(),
        )
        .with_byte_offset(1);
        copy_shape_only("Flatten", &p_in, &mut p_out).unwrap();
        assert_eq!(packed, [0x12, 0x12, 0x34, 0x00]);
    }

    #[test]
    fn trilu_and_size_parallel_inplace_uninit_extreme_k_and_host_miri() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel Trilu Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        // Only assert native task-pool dispatch under isolated Miri runs; under
        // concurrent `cargo test`, the global pool may legitimately fall back to
        // inline execution if all dispatch slots are busy.
        let expect_native = cfg!(miri) && pool_width >= 2;

        // 1. Parallel disjoint Trilu into MaybeUninit<f32>.
        let (batch, rows, cols) = if cfg!(miri) {
            (2usize, 4usize, 4usize)
        } else {
            (4usize, 64usize, 64usize)
        };
        let total = batch * rows * cols;
        let data: Vec<f32> = (0..total).map(|i| (i + 1) as f32).collect();
        let shape = [batch, rows, cols];
        let strides = [(rows * cols) as i64, cols as i64, 1];
        let mut uninit = vec![MaybeUninit::<f32>::uninit(); total];
        let k_zero = Owned::i64(&[], &[0]);
        let iv = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let k_upper = TriluKernel { upper: true };
        assert!(!k_upper.uses_workspace());
        assert!(k_upper.can_run_in_place(0));
        let before = PARALLEL_TRILU_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        k_upper
            .execute(&[iv, k_zero.view()], std::slice::from_mut(&mut ov))
            .unwrap();
        let after = PARALLEL_TRILU_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "Trilu disjoint expected Backend::Native dispatch"
            );
        }
        for b in 0..batch {
            for r in 0..rows {
                for c in 0..cols {
                    let idx = (b * rows + r) * cols + c;
                    let got = unsafe { uninit[idx].assume_init() };
                    let want = if c >= r { data[idx] } else { 0.0 };
                    assert_eq!(got, want, "b={b} r={r} c={c}");
                }
            }
        }

        // 2. Parallel exact in-place Trilu (lower, k = -1).
        let mut inplace = data.clone();
        let ptr = inplace.as_mut_ptr();
        let k_neg1 = Owned::i64(&[], &[-1]);
        let before = PARALLEL_TRILU_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        TriluKernel { upper: false }
            .execute(
                &[
                    TensorView::new(
                        DevicePtr(ptr.cast()),
                        DataType::Float32,
                        &shape,
                        &strides,
                        DeviceId::cpu(),
                    ),
                    k_neg1.view(),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(ptr.cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                )],
            )
            .unwrap();
        let after = PARALLEL_TRILU_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "Trilu in-place expected Backend::Native dispatch"
            );
        }
        for b in 0..batch {
            for r in 0..rows {
                for c in 0..cols {
                    let idx = (b * rows + r) * cols + c;
                    let want = if (c as isize - r as isize) <= -1 {
                        data[idx]
                    } else {
                        0.0
                    };
                    assert_eq!(inplace[idx], want, "in-place b={b} r={r} c={c}");
                }
            }
        }

        // 3. Extreme k (i64::MIN / i64::MAX) must never overflow or panic.
        let small = Owned::f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let k_min = Owned::i64(&[], &[i64::MIN]);
        let k_max = Owned::i64(&[], &[i64::MAX]);
        let mut out_small = Owned::zeros_f32(&[2, 2]);
        TriluKernel { upper: true }
            .execute(&[small.view(), k_min.view()], &mut [out_small.view_mut()])
            .unwrap();
        assert_eq!(out_small.to_f32(), [1.0, 2.0, 3.0, 4.0]);
        TriluKernel { upper: true }
            .execute(&[small.view(), k_max.view()], &mut [out_small.view_mut()])
            .unwrap();
        assert_eq!(out_small.to_f32(), [0.0, 0.0, 0.0, 0.0]);
        TriluKernel { upper: false }
            .execute(&[small.view(), k_max.view()], &mut [out_small.view_mut()])
            .unwrap();
        assert_eq!(out_small.to_f32(), [1.0, 2.0, 3.0, 4.0]);
        TriluKernel { upper: false }
            .execute(&[small.view(), k_min.view()], &mut [out_small.view_mut()])
            .unwrap();
        assert_eq!(out_small.to_f32(), [0.0, 0.0, 0.0, 0.0]);

        // 4. Size direct write into uninit scalar Int64 (allowing non-host input) and rejecting non-scalar output.
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[3, 4, 5],
            &[20, 5, 1],
            DeviceId::cuda(0),
        );
        let mut size_uninit = MaybeUninit::<i64>::uninit();
        let mut size_ov = TensorMut::new(
            DevicePtrMut(size_uninit.as_mut_ptr().cast()),
            DataType::Int64,
            &[],
            &[],
            DeviceId::cpu(),
        );
        SizeKernel
            .execute(&[gpu_in], std::slice::from_mut(&mut size_ov))
            .unwrap();
        let raw_le = unsafe {
            std::slice::from_raw_parts(
                size_uninit.as_ptr().cast::<u8>(),
                std::mem::size_of::<i64>(),
            )
        };
        assert_eq!(i64::from_le_bytes(raw_le.try_into().unwrap()), 60);

        let mut bad_size_out = Owned::zeros(DataType::Int64, &[1]);
        assert!(
            SizeKernel
                .execute(&[small.view()], &mut [bad_size_out.view_mut()])
                .is_err()
        );
        let mut bad_upper_node = Node::new(NodeId(0), "Trilu", vec![], vec![]);
        bad_upper_node
            .attributes
            .insert("upper".into(), Attribute::Int(2));
        assert!(TriluFactory.create(&bad_upper_node, &[]).is_err());
    }
}
