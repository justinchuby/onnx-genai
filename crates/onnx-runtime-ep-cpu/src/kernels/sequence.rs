//! Sequence construction and scans: `Tile`, `Range`, `CumSum`, and `CumProd`.

use onnx_runtime_ep_api::standard_math::{Scan, validate};
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::standard_math::Math;
use onnx_runtime_ir::{DataType, Node};

use super::{
    check_arity, elem_size, to_dense_bytes, to_dense_f32, to_dense_i64, view_may_overlap_output,
    write_dense_bytes,
};
use crate::dtype::{ComputeDomain, NumericElem, byte_ranges_overlap, to_dense, write_dense};

const MIN_PARALLEL_SCAN_ELEMENTS: usize = if cfg!(miri) { 64 } else { 16 * 1024 };
const SCAN_TILE_BYTES: usize = if cfg!(miri) { 128 } else { 32 * 1024 };
const SCAN_COL_TILE: usize = 128;

#[cfg(test)]
static PARALLEL_SCAN_NATIVE_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_parallel_scan_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if matches!(backend, crate::task_runtime::Backend::Native) {
        PARALLEL_SCAN_NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

pub struct TileKernel;
pub struct TileFactory;
impl KernelFactory for TileFactory {
    fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(TileKernel))
    }
}

/// Replicate an already-initialized `[dst, dst + tile_bytes)` slab `rep - 1`
/// additional times in place via doubling `copy_nonoverlapping`.
///
/// # Safety
/// `[dst, dst + tile_bytes)` must be initialized and `[dst, dst + tile_bytes * rep)`
/// must be writable.
#[inline]
unsafe fn replicate_in_place(dst: *mut u8, tile_bytes: usize, rep: usize) {
    let full_bytes = tile_bytes * rep;
    let mut copied = tile_bytes;
    while copied < full_bytes {
        let chunk = copied.min(full_bytes - copied);
        // SAFETY: `[dst, dst + chunk)` was already initialized in earlier
        // iterations and is disjoint from `[dst + copied, dst + copied + chunk)`
        // because `chunk <= copied`.
        unsafe { std::ptr::copy_nonoverlapping(dst, dst.add(copied), chunk) };
        copied += chunk;
    }
}

/// Iteratively tile a dense row-major byte source into a disjoint dense
/// row-major byte destination without intermediate allocations, recursion, or
/// per-element divisions.
///
/// # Safety
/// - `src` must be readable for the input byte length.
/// - `dst` must be writable for the output byte length (need not be initialized)
///   and disjoint from `src`.
/// - `in_shape`, `repeats`, `in_stride_bytes`, and `out_stride_bytes` must all
///   have length `active_rank` and accurately match the non-empty collapsed shapes.
unsafe fn tile_dense_into_raw(
    src: *const u8,
    dst: *mut u8,
    in_shape: &[usize],
    repeats: &[usize],
    in_stride_bytes: &[usize],
    out_stride_bytes: &[usize],
    unit_bytes: usize,
) {
    let active_rank = in_shape.len();
    if active_rank == 0 {
        // SAFETY: caller guarantees `src` and `dst` cover `unit_bytes` disjointly.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, unit_bytes) };
        return;
    }

    let mut coords = vec![0usize; active_rank];
    let mut src_ptrs = vec![src; active_rank];
    let mut dst_ptrs = vec![dst; active_rank];
    let mut depth = 0usize;

    loop {
        let cur_src = src_ptrs[depth];
        let cur_dst = dst_ptrs[depth];
        if depth + 1 == active_rank {
            let tile_bytes = in_shape[depth] * out_stride_bytes[depth];
            // SAFETY: innermost active axis's trailing suffix is contiguous in
            // both `src` and the first tile of `dst`.
            unsafe {
                std::ptr::copy_nonoverlapping(cur_src, cur_dst, tile_bytes);
                replicate_in_place(cur_dst, tile_bytes, repeats[depth]);
            }
            loop {
                if depth == 0 {
                    return;
                }
                depth -= 1;
                coords[depth] += 1;
                if coords[depth] < in_shape[depth] {
                    // SAFETY: `coords[depth] < in_shape[depth]` stays within the
                    // validated source and destination slabs.
                    src_ptrs[depth + 1] =
                        unsafe { src_ptrs[depth].add(coords[depth] * in_stride_bytes[depth]) };
                    dst_ptrs[depth + 1] =
                        unsafe { dst_ptrs[depth].add(coords[depth] * out_stride_bytes[depth]) };
                    depth += 1;
                    break;
                }
                let finished_tile = in_shape[depth] * out_stride_bytes[depth];
                // SAFETY: all `in_shape[depth]` sub-slabs of the first tile at
                // `depth` are now materialized.
                unsafe { replicate_in_place(dst_ptrs[depth], finished_tile, repeats[depth]) };
            }
        } else {
            coords[depth] = 0;
            src_ptrs[depth + 1] = cur_src;
            dst_ptrs[depth + 1] = cur_dst;
            depth += 1;
        }
    }
}

impl Kernel for TileKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Tile", inputs, outputs, 2, 2, 1)?;
        let x = &inputs[0];
        let output = &mut outputs[0];
        x.validate()?;
        output.validate()?;
        if !x.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Tile: input tensor is on non-host device {:?}; transfer it to CPU first",
                    x.device
                ),
            });
        }
        if !output.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Tile: output tensor is on non-host device {:?}; allocate the output on CPU",
                    output.device
                ),
            });
        }
        let raw_repeats = to_dense_i64(&inputs[1])?;
        if raw_repeats.len() != x.shape.len() {
            return Err(EpError::KernelFailed(format!(
                "Tile: repeats length {} does not match input rank {}",
                raw_repeats.len(),
                x.shape.len()
            )));
        }
        let mut repeats = Vec::with_capacity(raw_repeats.len());
        for (axis, &r) in raw_repeats.iter().enumerate() {
            let rep = usize::try_from(r).map_err(|_| {
                EpError::KernelFailed(format!(
                    "Tile: repeat {r} on axis {axis} must be a non-negative integer fitting in usize"
                ))
            })?;
            repeats.push(rep);
        }
        if output.dtype != x.dtype {
            return Err(EpError::KernelFailed(format!(
                "Tile: output dtype {:?} must match input dtype {:?}",
                output.dtype, x.dtype
            )));
        }
        let esize = elem_size(x.dtype)?;
        let out_shape = output.shape;
        if out_shape.len() != x.shape.len() {
            return Err(EpError::KernelFailed(format!(
                "Tile: output shape {out_shape:?} rank does not match input shape {:?}",
                x.shape
            )));
        }
        for (axis, ((&o, &d), &r)) in out_shape.iter().zip(x.shape).zip(&repeats).enumerate() {
            let expected = d.checked_mul(r).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Tile: output dimension overflow on axis {axis} ({d} * {r}); reduce repeats or input shape"
                ))
            })?;
            if o != expected {
                return Err(EpError::KernelFailed(format!(
                    "Tile: output shape {out_shape:?} does not match expected extent {expected} on axis {axis} (input {d} * repeat {r})"
                )));
            }
        }
        if out_shape.contains(&0) {
            return Ok(());
        }

        // Verify byte counts fit in addressable memory before pointer math.
        let out_elems = out_shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Tile: output shape {out_shape:?} overflows element count; reduce dimensions"
                ))
            })
        })?;
        let out_bytes = out_elems.checked_mul(esize).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Tile: output byte count overflow ({out_elems} * {esize}); reduce dimensions"
            ))
        })?;
        let _in_bytes = x
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .and_then(|n| n.checked_mul(esize))
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Tile: input shape {:?} byte count overflows; reduce dimensions",
                    x.shape
                ))
            })?;

        // Drop no-op singleton axes (`dim == 1 && rep == 1`) and coalesce
        // trailing `rep == 1` axes into one contiguous `unit_bytes` block.
        let mut eff_in = Vec::with_capacity(x.shape.len());
        let mut eff_rep = Vec::with_capacity(repeats.len());
        let mut eff_out = Vec::with_capacity(out_shape.len());
        for ((&d, &r), &o) in x.shape.iter().zip(&repeats).zip(out_shape) {
            if d == 1 && r == 1 {
                continue;
            }
            eff_in.push(d);
            eff_rep.push(r);
            eff_out.push(o);
        }
        let trailing_ones = eff_rep.iter().rev().take_while(|&&r| r == 1).count();
        let active_rank = eff_in.len() - trailing_ones;
        let unit_elems: usize = eff_in[active_rank..].iter().product();
        let unit_bytes = unit_elems * esize;

        let mut in_stride_bytes = vec![0usize; active_rank];
        let mut out_stride_bytes = vec![0usize; active_rank];
        if active_rank > 0 {
            in_stride_bytes[active_rank - 1] = unit_bytes;
            out_stride_bytes[active_rank - 1] = unit_bytes;
            for d in (0..active_rank - 1).rev() {
                in_stride_bytes[d] = in_stride_bytes[d + 1] * eff_in[d + 1];
                out_stride_bytes[d] = out_stride_bytes[d + 1] * eff_out[d + 1];
            }
        }

        // Borrow `x` zero-copy when contiguous and disjoint from a contiguous
        // `output`; otherwise materialize a single dense source snapshot.
        let direct_output = output.is_contiguous();
        let owned_src =
            if x.is_contiguous() && (!direct_output || !view_may_overlap_output(x, output)) {
                None
            } else {
                Some(to_dense_bytes(x)?)
            };
        let src_ptr = match &owned_src {
            Some(buf) => buf.as_ptr(),
            None => x.data_ptr::<u8>(),
        };

        if direct_output {
            // SAFETY: `src_ptr` covers the validated dense input and is disjoint
            // from `output` (either snapshot-owned or proven by `view_may_overlap_output`);
            // `output` is validated, host-accessible, contiguous, and covers `out_bytes`.
            unsafe {
                tile_dense_into_raw(
                    src_ptr,
                    output.data_ptr_mut::<u8>(),
                    &eff_in[..active_rank],
                    &eff_rep[..active_rank],
                    &in_stride_bytes,
                    &out_stride_bytes,
                    unit_bytes,
                );
            }
            Ok(())
        } else {
            if out_bytes > isize::MAX as usize {
                return Err(EpError::KernelFailed(format!(
                    "Tile: strided output staging buffer ({out_bytes} bytes) exceeds allocation limit"
                )));
            }
            let mut dense_out = Vec::new();
            dense_out.try_reserve_exact(out_bytes).map_err(|_| {
                EpError::KernelFailed(format!(
                    "Tile: failed to allocate {out_bytes} bytes for strided output"
                ))
            })?;
            dense_out.resize(out_bytes, 0u8);
            // SAFETY: `dense_out` is a fresh uniquely-owned buffer of `out_bytes`
            // disjoint from `src_ptr`.
            unsafe {
                tile_dense_into_raw(
                    src_ptr,
                    dense_out.as_mut_ptr(),
                    &eff_in[..active_rank],
                    &eff_rep[..active_rank],
                    &in_stride_bytes,
                    &out_stride_bytes,
                    unit_bytes,
                );
            }
            write_dense_bytes(output, &dense_out)
        }
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

pub struct RangeKernel;
pub struct RangeFactory;
pub struct Range27Factory;

struct Range27Kernel {
    stash_type: i64,
}

impl KernelFactory for Range27Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Range27Kernel {
            stash_type: node
                .attr("stash_type")
                .and_then(|a| a.as_int())
                .unwrap_or(1),
        }))
    }
}

impl Kernel for Range27Kernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        execute_range(inputs, outputs, Some(self.stash_type))
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

impl KernelFactory for RangeFactory {
    fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(RangeKernel))
    }
}
impl Kernel for RangeKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        execute_range(inputs, outputs, None)
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

#[cfg(not(target_endian = "little"))]
trait RangeLeBytes: NumericElem + Copy {
    fn push_le_bytes(self, out: &mut Vec<u8>);
}

#[cfg(not(target_endian = "little"))]
impl RangeLeBytes for f32 {
    fn push_le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
#[cfg(not(target_endian = "little"))]
impl RangeLeBytes for f64 {
    fn push_le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
#[cfg(not(target_endian = "little"))]
impl RangeLeBytes for half::f16 {
    fn push_le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
#[cfg(not(target_endian = "little"))]
impl RangeLeBytes for half::bf16 {
    fn push_le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
#[cfg(not(target_endian = "little"))]
impl RangeLeBytes for i16 {
    fn push_le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
#[cfg(not(target_endian = "little"))]
impl RangeLeBytes for i32 {
    fn push_le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
#[cfg(not(target_endian = "little"))]
impl RangeLeBytes for i64 {
    fn push_le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

#[cfg(target_endian = "little")]
fn write_range_values<T: NumericElem + Copy>(
    output: &mut TensorMut,
    count: usize,
    mut elem: impl FnMut(usize) -> T,
) -> Result<()> {
    if output.shape != [count] {
        return Err(EpError::KernelFailed(format!(
            "Range: output shape {:?} does not match expected [{count}]",
            output.shape
        )));
    }
    if count == 0 {
        return Ok(());
    }
    if crate::dtype::output_direct_write_eligible_typed::<T>(output, count, &[]) {
        // SAFETY: `output_direct_write_eligible_typed::<T>` verified a contiguous,
        // aligned, host-accessible `T` output of `count` elements, and every slot
        // is initialized below.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(output.data_ptr_mut::<std::mem::MaybeUninit<T>>(), count)
        };
        for (i, slot) in dst.iter_mut().enumerate() {
            slot.write(elem(i));
        }
        return Ok(());
    }
    let mut out = alloc_range_output::<T>(count)?;
    for i in 0..count {
        out.push(elem(i));
    }
    write_dense::<T>(output, &out)
}

#[cfg(not(target_endian = "little"))]
fn write_range_values<T: RangeLeBytes>(
    output: &mut TensorMut,
    count: usize,
    mut elem: impl FnMut(usize) -> T,
) -> Result<()> {
    if output.shape != [count] {
        return Err(EpError::KernelFailed(format!(
            "Range: output shape {:?} does not match expected [{count}]",
            output.shape
        )));
    }
    if count == 0 {
        return Ok(());
    }
    let byte_len = count
        .checked_mul(std::mem::size_of::<T>())
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| EpError::KernelFailed("Range output byte length overflow".into()))?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(byte_len).map_err(|_| {
        EpError::KernelFailed(format!(
            "Range output too large: failed to allocate {byte_len} bytes"
        ))
    })?;
    for i in 0..count {
        elem(i).push_le_bytes(&mut bytes);
    }
    write_dense_bytes(output, &bytes)
}

fn execute_range(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    stash_type: Option<i64>,
) -> Result<()> {
    check_arity("Range", inputs, outputs, 3, 3, 1)?;
    for (slot, input) in inputs.iter().enumerate() {
        input.validate()?;
        if !input.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Range: input {slot} is on non-host device {:?}; transfer it to CPU first",
                    input.device
                ),
            });
        }
    }
    crate::dtype::validate_host_output("Range", &outputs[0])?;
    if inputs.iter().any(|v| !v.shape.is_empty()) {
        return Err(EpError::KernelFailed(
            "Range: inputs must be scalars".into(),
        ));
    }
    if inputs.iter().any(|v| v.dtype != inputs[0].dtype) || outputs[0].dtype != inputs[0].dtype {
        return Err(EpError::KernelFailed(
            "Range: input and output dtypes must match".into(),
        ));
    }
    if stash_type.is_some() && outputs[0].shape.len() != 1 {
        return Err(EpError::KernelFailed(
            "Range-27: output must be a rank-1 tensor".into(),
        ));
    }
    match inputs[0].dtype {
        DataType::Float32 => {
            let (start, limit, delta) = (
                to_dense_f32(&inputs[0])?[0],
                to_dense_f32(&inputs[1])?[0],
                to_dense_f32(&inputs[2])?[0],
            );
            if delta == 0. {
                return Err(EpError::KernelFailed(
                    "Range: delta must not be zero".into(),
                ));
            }
            let count = float_range_count(start, limit, delta)?;
            write_range_values::<f32>(&mut outputs[0], count, |i| start + i as f32 * delta)
        }
        DataType::Float16 | DataType::BFloat16 => {
            let start = crate::dtype::to_dense_f32_widen("Range", &inputs[0])?[0];
            let limit = crate::dtype::to_dense_f32_widen("Range", &inputs[1])?[0];
            let delta = crate::dtype::to_dense_f32_widen("Range", &inputs[2])?[0];
            if delta == 0. {
                return Err(EpError::KernelFailed(
                    "Range: delta must not be zero".into(),
                ));
            }
            match stash_type.unwrap_or(1) {
                1 => {
                    let count = float_range_count(start, limit, delta)?;
                    if inputs[0].dtype == DataType::Float16 {
                        write_range_values::<half::f16>(&mut outputs[0], count, |i| {
                            half::f16::from_f32(start + i as f32 * delta)
                        })
                    } else {
                        write_range_values::<half::bf16>(&mut outputs[0], count, |i| {
                            half::bf16::from_f32(start + i as f32 * delta)
                        })
                    }
                }
                11 => {
                    let (start, limit, delta) =
                        (f64::from(start), f64::from(limit), f64::from(delta));
                    let count = double_range_count(start, limit, delta)?;
                    if inputs[0].dtype == DataType::Float16 {
                        write_range_values::<half::f16>(&mut outputs[0], count, |i| {
                            half::f16::from_f64(start + i as f64 * delta)
                        })
                    } else {
                        write_range_values::<half::bf16>(&mut outputs[0], count, |i| {
                            half::bf16::from_f64(start + i as f64 * delta)
                        })
                    }
                }
                invalid => Err(EpError::KernelFailed(format!(
                    "Range-27: stash_type={invalid} is invalid for FP16/BF16; use FLOAT (1) or DOUBLE (11)"
                ))),
            }
        }
        DataType::Float64 => {
            let start = to_dense::<f64>(&inputs[0])?[0];
            let limit = to_dense::<f64>(&inputs[1])?[0];
            let delta = to_dense::<f64>(&inputs[2])?[0];
            let count = double_range_count(start, limit, delta)?;
            write_range_values::<f64>(&mut outputs[0], count, |i| start + i as f64 * delta)
        }
        DataType::Int16 => {
            let start = i64::from(to_dense::<i16>(&inputs[0])?[0]);
            let limit = i64::from(to_dense::<i16>(&inputs[1])?[0]);
            let delta = i64::from(to_dense::<i16>(&inputs[2])?[0]);
            if delta == 0 {
                return Err(EpError::KernelFailed(
                    "Range: delta must not be zero".into(),
                ));
            }
            let count = int_range_count(start, limit, delta)?;
            if count > 0 {
                let last = start as i128 + (count - 1) as i128 * delta as i128;
                i16::try_from(last)
                    .map_err(|_| EpError::KernelFailed("Range: value overflow".into()))?;
            }
            write_range_values::<i16>(&mut outputs[0], count, |i| {
                (start as i128 + i as i128 * delta as i128) as i16
            })
        }
        DataType::Int64 => {
            let (start, limit, delta) = (
                to_dense_i64(&inputs[0])?[0],
                to_dense_i64(&inputs[1])?[0],
                to_dense_i64(&inputs[2])?[0],
            );
            if delta == 0 {
                return Err(EpError::KernelFailed(
                    "Range: delta must not be zero".into(),
                ));
            }
            let count = int_range_count(start, limit, delta)?;
            if count > 0 {
                let last = start as i128 + (count - 1) as i128 * delta as i128;
                i64::try_from(last)
                    .map_err(|_| EpError::KernelFailed("Range: value overflow".into()))?;
            }
            write_range_values::<i64>(&mut outputs[0], count, |i| {
                (start as i128 + i as i128 * delta as i128) as i64
            })
        }
        DataType::Int32 => {
            let (start, limit, delta) = (
                to_dense_i64(&inputs[0])?[0],
                to_dense_i64(&inputs[1])?[0],
                to_dense_i64(&inputs[2])?[0],
            );
            if delta == 0 {
                return Err(EpError::KernelFailed(
                    "Range: delta must not be zero".into(),
                ));
            }
            let count = int_range_count(start, limit, delta)?;
            if count > 0 {
                let last = start as i128 + (count - 1) as i128 * delta as i128;
                i32::try_from(last)
                    .map_err(|_| EpError::KernelFailed("Range: value overflow".into()))?;
            }
            write_range_values::<i32>(&mut outputs[0], count, |i| {
                (start as i128 + i as i128 * delta as i128) as i32
            })
        }
        dtype => Err(EpError::KernelFailed(format!(
            "Range: unsupported dtype {dtype:?}"
        ))),
    }
}

pub struct CumSumKernel {
    exclusive: bool,
    reverse: bool,
}
pub struct CumSumFactory;
impl KernelFactory for CumSumFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(CumSumKernel {
            exclusive: node.attr("exclusive").and_then(|a| a.as_int()).unwrap_or(0) != 0,
            reverse: node.attr("reverse").and_then(|a| a.as_int()).unwrap_or(0) != 0,
        }))
    }
}
impl Kernel for CumSumKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        execute_cumulative(
            "CumSum",
            inputs,
            outputs,
            self.exclusive,
            self.reverse,
            CumulativeOp::Sum,
        )
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }
}

pub struct CumProdKernel {
    exclusive: bool,
    reverse: bool,
}
pub struct CumProdFactory;
impl KernelFactory for CumProdFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let (exclusive, reverse) =
            onnx_runtime_ir::opset26::cum_prod_flags(node).map_err(EpError::KernelFailed)?;
        Ok(Box::new(CumProdKernel { exclusive, reverse }))
    }
}
impl Kernel for CumProdKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        execute_cumulative(
            "CumProd",
            inputs,
            outputs,
            self.exclusive,
            self.reverse,
            CumulativeOp::Product,
        )
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }

    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }
}

#[derive(Clone, Copy)]
enum CumulativeOp {
    Sum,
    Product,
}

fn execute_cumulative(
    op: &str,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    exclusive: bool,
    reverse: bool,
    cumulative_op: CumulativeOp,
) -> Result<()> {
    check_arity(op, inputs, outputs, 2, 2, 1)?;
    inputs[0].validate()?;
    inputs[1].validate()?;
    outputs[0].validate()?;
    if !inputs[0].device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "{op}: input 0 is on non-host device {:?}; transfer it to CPU first",
                inputs[0].device
            ),
        });
    }
    if !inputs[1].device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "{op}: axis input is on non-host device {:?}; transfer it to CPU first",
                inputs[1].device
            ),
        });
    }
    if !outputs[0].device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "{op}: output is on non-host device {:?}; allocate the output on CPU",
                outputs[0].device
            ),
        });
    }
    if matches!(cumulative_op, CumulativeOp::Product)
        && (!inputs[1].shape.is_empty()
            || !matches!(inputs[1].dtype, DataType::Int32 | DataType::Int64))
    {
        return Err(EpError::KernelFailed(format!(
            "CumProd: axis must be an Int32 or Int64 rank-0 tensor, got {:?} {:?}",
            inputs[1].dtype, inputs[1].shape
        )));
    }
    let rank = inputs[0].shape.len();
    let axis = if matches!(cumulative_op, CumulativeOp::Product) {
        let axis = &inputs[1];
        // SAFETY: validated host-accessible scalar of Int32 or Int64.
        let raw = unsafe {
            if axis.dtype == DataType::Int32 {
                i64::from(axis.data_ptr::<i32>().read_unaligned())
            } else {
                axis.data_ptr::<i64>().read_unaligned()
            }
        };
        onnx_runtime_ir::opset26::cum_prod_axis(raw, rank).map_err(EpError::KernelFailed)?
    } else {
        let axis_values = to_dense_i64(&inputs[1])?;
        let [raw] = axis_values[..] else {
            return Err(EpError::KernelFailed(format!(
                "{op}: axis must contain exactly one element"
            )));
        };
        super::resolve_axis(op, raw, rank)?
    };
    if outputs[0].dtype != inputs[0].dtype || outputs[0].shape != inputs[0].shape {
        return Err(EpError::KernelFailed(format!(
            "{op}: expected output {:?} {:?} matching the input, got {:?} {:?}",
            inputs[0].dtype, inputs[0].shape, outputs[0].dtype, outputs[0].shape
        )));
    }

    macro_rules! run {
        ($ty:ty) => {
            execute_cumulative_typed::<$ty>(
                op,
                &inputs[0],
                &mut outputs[0],
                axis,
                exclusive,
                reverse,
                cumulative_op,
            )
        };
    }
    match inputs[0].dtype {
        DataType::Uint32 => run!(u32),
        DataType::Uint64 => run!(u64),
        DataType::Int32 => run!(i32),
        DataType::Int64 => run!(i64),
        DataType::Float16 => run!(half::f16),
        DataType::Float32 => run!(f32),
        DataType::Float64 => run!(f64),
        DataType::BFloat16 => run!(half::bf16),
        dtype => Err(EpError::KernelFailed(format!(
            "{op}: unsupported dtype {dtype:?}"
        ))),
    }
}

fn direct_scan_eligible<T: NumericElem>(
    input: &TensorView,
    output: &TensorMut,
    total_elems: usize,
) -> bool {
    if !input.is_contiguous() || !output.is_contiguous() {
        return false;
    }
    let Ok(layout) = std::alloc::Layout::array::<T>(total_elems) else {
        return false;
    };
    let bytes = layout.size();
    let Some(in_start) = (input.data.0 as usize).checked_add(input.byte_offset) else {
        return false;
    };
    let Some(in_end) = in_start.checked_add(bytes) else {
        return false;
    };
    let Some(out_start) = (output.data.0 as usize).checked_add(output.byte_offset) else {
        return false;
    };
    let Some(out_end) = out_start.checked_add(bytes) else {
        return false;
    };
    // Safe for either fully disjoint buffers or exact same-origin in-place
    // (each lane reads element k before overwriting element k). Partial shifted
    // overlap falls back to a dense snapshot so unread inputs are never clobbered.
    in_start == out_start || !byte_ranges_overlap(&(in_start..in_end), &(out_start..out_end))
}

fn execute_cumulative_typed<T>(
    op: &str,
    input: &TensorView,
    output: &mut TensorMut,
    axis: usize,
    exclusive: bool,
    reverse: bool,
    cumulative_op: CumulativeOp,
) -> Result<()>
where
    T: NumericElem + Send + Sync,
{
    if input.shape.contains(&0) {
        return Ok(());
    }
    let outer = onnx_runtime_ir::checked_numel(&input.shape[..axis]).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{op}: outer shape {:?} overflows element count; reduce tensor dimensions",
            &input.shape[..axis]
        ))
    })?;
    let width = input.shape[axis];
    let inner = onnx_runtime_ir::checked_numel(&input.shape[axis + 1..]).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{op}: inner shape {:?} overflows element count; reduce tensor dimensions",
            &input.shape[axis + 1..]
        ))
    })?;
    let total_elems = outer
        .checked_mul(width)
        .and_then(|n| n.checked_mul(inner))
        .ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{op}: input shape {:?} overflows element count; reduce tensor dimensions",
                input.shape
            ))
        })?;

    if direct_scan_eligible::<T>(input, output, total_elems) {
        let src = input.data_ptr::<T>();
        let dst = output.data_ptr_mut::<T>();
        // SAFETY: validated contiguous host-accessible views of identical shape
        // and dtype that are either disjoint or exact same-origin in-place.
        unsafe {
            match cumulative_op {
                CumulativeOp::Sum => {
                    scan_sum_raw::<T>(src, dst, outer, width, inner, exclusive, reverse);
                }
                CumulativeOp::Product => {
                    scan_product_raw::<T>(src, dst, outer, width, inner, exclusive, reverse);
                }
            }
        }
        return Ok(());
    }

    let mut values = to_dense::<T>(input)?;
    let ptr = values.as_mut_ptr();
    // SAFETY: `values` is a uniquely owned dense buffer of `total_elems` elements.
    unsafe {
        match cumulative_op {
            CumulativeOp::Sum => {
                scan_sum_raw::<T>(
                    ptr.cast_const(),
                    ptr,
                    outer,
                    width,
                    inner,
                    exclusive,
                    reverse,
                );
            }
            CumulativeOp::Product => {
                scan_product_raw::<T>(
                    ptr.cast_const(),
                    ptr,
                    outer,
                    width,
                    inner,
                    exclusive,
                    reverse,
                );
            }
        }
    }
    write_dense::<T>(output, &values)
}

#[inline]
fn is_float_dtype(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
    )
}

/// # Safety
/// `src` and `dst` must cover `outer * width * inner` elements of `T` and be
/// either fully disjoint or exact same-origin in-place (`src == dst`).
unsafe fn scan_sum_row<T: NumericElem>(
    src: *const T,
    dst: *mut T,
    base: usize,
    width: usize,
    exclusive: bool,
    reverse: bool,
) {
    let mut total = T::from_f32_scalar(0.0).to_acc();
    for n in 0..width {
        let d = if reverse { width - 1 - n } else { n };
        let off = base + d;
        // SAFETY: `off < outer * width` within caller's validated dense bounds.
        let value = unsafe { src.add(off).read_unaligned() }.to_acc();
        if exclusive {
            unsafe { dst.add(off).write_unaligned(T::from_acc(total)) };
            total = total.c_add(value);
        } else {
            total = total.c_add(value);
            unsafe { dst.add(off).write_unaligned(T::from_acc(total)) };
        }
    }
}

/// # Safety
/// `src` and `dst` must cover `outer * width * inner` elements of `T` and be
/// either fully disjoint or exact same-origin in-place (`src == dst`).
#[allow(clippy::too_many_arguments)]
unsafe fn scan_sum_tile<T: NumericElem>(
    src: *const T,
    dst: *mut T,
    slab_base: usize,
    col: usize,
    w: usize,
    width: usize,
    inner: usize,
    exclusive: bool,
    reverse: bool,
) {
    debug_assert!(w <= SCAN_COL_TILE);
    let mut totals = [T::from_f32_scalar(0.0).to_acc(); SCAN_COL_TILE];
    let totals_s = &mut totals[..w];
    for n in 0..width {
        let d = if reverse { width - 1 - n } else { n };
        let row_base = slab_base + d * inner + col;
        for (j, total) in totals_s.iter_mut().enumerate() {
            // SAFETY: `row_base + j` is within caller's validated dense bounds.
            let value = unsafe { src.add(row_base + j).read_unaligned() }.to_acc();
            if exclusive {
                unsafe { dst.add(row_base + j).write_unaligned(T::from_acc(*total)) };
                *total = total.c_add(value);
            } else {
                *total = total.c_add(value);
                unsafe { dst.add(row_base + j).write_unaligned(T::from_acc(*total)) };
            }
        }
    }
}

/// # Safety
/// `src` and `dst` must cover `outer * width * inner` elements of `T` and be
/// either fully disjoint or exact same-origin in-place (`src == dst`).
unsafe fn scan_sum_raw<T: NumericElem + Send + Sync>(
    src: *const T,
    dst: *mut T,
    outer: usize,
    width: usize,
    inner: usize,
    exclusive: bool,
    reverse: bool,
) {
    let slab_len = width * inner;
    let can_parallel =
        !is_float_dtype(T::DTYPE) || crate::task_runtime::caller_has_standard_fp_mode();
    let total_elems = outer.saturating_mul(slab_len);

    if inner == 1 {
        if outer >= 2 && total_elems >= MIN_PARALLEL_SCAN_ELEMENTS && can_parallel {
            let row_bytes = width.saturating_mul(size_of::<T>()).max(1);
            let min_rows = (SCAN_TILE_BYTES / row_bytes).clamp(1, outer);
            if outer / min_rows >= 2 {
                let src_sync = crate::strided::SyncConstPtr(src);
                let dst_sync = crate::strided::SyncMutPtr(dst);
                let backend = crate::task_runtime::for_each_range(outer, min_rows, |start, end| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    let sp = src_sync.as_ptr();
                    let dp = dst_sync.as_ptr();
                    for o in start..end {
                        // SAFETY: each worker owns disjoint `[o * width..(o + 1) * width]`.
                        unsafe { scan_sum_row(sp, dp, o * width, width, exclusive, reverse) };
                    }
                });
                record_parallel_scan_dispatch(backend);
                return;
            }
        }
        for o in 0..outer {
            unsafe { scan_sum_row(src, dst, o * width, width, exclusive, reverse) };
        }
        return;
    }

    let tiles_per_outer = inner.div_ceil(SCAN_COL_TILE);
    let total_tiles = outer.saturating_mul(tiles_per_outer);
    if total_tiles >= 2 && total_elems >= MIN_PARALLEL_SCAN_ELEMENTS && can_parallel {
        let tile_bytes = width
            .saturating_mul(inner.min(SCAN_COL_TILE))
            .saturating_mul(size_of::<T>())
            .max(1);
        let min_tiles = (SCAN_TILE_BYTES / tile_bytes).clamp(1, total_tiles);
        if total_tiles / min_tiles >= 2 {
            let src_sync = crate::strided::SyncConstPtr(src);
            let dst_sync = crate::strided::SyncMutPtr(dst);
            let backend =
                crate::task_runtime::for_each_range(total_tiles, min_tiles, |start, end| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    let sp = src_sync.as_ptr();
                    let dp = dst_sync.as_ptr();
                    for tile_idx in start..end {
                        let o = tile_idx / tiles_per_outer;
                        let col = (tile_idx % tiles_per_outer) * SCAN_COL_TILE;
                        let w = (inner - col).min(SCAN_COL_TILE);
                        // SAFETY: `(o, col..col+w)` tiles partition the tensor disjointly.
                        unsafe {
                            scan_sum_tile(
                                sp,
                                dp,
                                o * slab_len,
                                col,
                                w,
                                width,
                                inner,
                                exclusive,
                                reverse,
                            );
                        }
                    }
                });
            record_parallel_scan_dispatch(backend);
            return;
        }
    }
    for o in 0..outer {
        let slab_base = o * slab_len;
        for tile in 0..tiles_per_outer {
            let col = tile * SCAN_COL_TILE;
            let w = (inner - col).min(SCAN_COL_TILE);
            unsafe {
                scan_sum_tile(
                    src, dst, slab_base, col, w, width, inner, exclusive, reverse,
                );
            }
        }
    }
}

/// # Safety
/// `src` and `dst` must cover `outer * width * inner` elements of `T` and be
/// either fully disjoint or exact same-origin in-place (`src == dst`).
unsafe fn scan_product_row<T: NumericElem>(
    src: *const T,
    dst: *mut T,
    base: usize,
    width: usize,
    exclusive: bool,
    reverse: bool,
) {
    let one = T::from_f32_scalar(1.0);
    let d0 = if reverse { width - 1 } else { 0 };
    // SAFETY: `base + d0` is within caller's validated dense bounds.
    let mut total = unsafe { src.add(base + d0).read_unaligned() };
    unsafe {
        dst.add(base + d0)
            .write_unaligned(if exclusive { one } else { total });
    }
    for n in 1..width {
        let d = if reverse { width - 1 - n } else { n };
        let off = base + d;
        let next = unsafe { src.add(off).read_unaligned() };
        // Feed back the product rounded in the input dtype.
        let current = T::from_acc(total.to_acc().c_mul(next.to_acc()));
        unsafe {
            dst.add(off)
                .write_unaligned(if exclusive { total } else { current });
        }
        total = current;
    }
}

/// # Safety
/// `src` and `dst` must cover `outer * width * inner` elements of `T` and be
/// either fully disjoint or exact same-origin in-place (`src == dst`).
#[allow(clippy::too_many_arguments)]
unsafe fn scan_product_tile<T: NumericElem>(
    src: *const T,
    dst: *mut T,
    slab_base: usize,
    col: usize,
    w: usize,
    width: usize,
    inner: usize,
    exclusive: bool,
    reverse: bool,
) {
    debug_assert!(w <= SCAN_COL_TILE);
    let one = T::from_f32_scalar(1.0);
    let mut totals = [one; SCAN_COL_TILE];
    let totals_s = &mut totals[..w];
    let d0 = if reverse { width - 1 } else { 0 };
    let row0 = slab_base + d0 * inner + col;
    for (j, total) in totals_s.iter_mut().enumerate() {
        // SAFETY: `row0 + j` is within caller's validated dense bounds.
        let v = unsafe { src.add(row0 + j).read_unaligned() };
        *total = v;
        unsafe {
            dst.add(row0 + j)
                .write_unaligned(if exclusive { one } else { v });
        }
    }
    for n in 1..width {
        let d = if reverse { width - 1 - n } else { n };
        let row_base = slab_base + d * inner + col;
        for (j, total) in totals_s.iter_mut().enumerate() {
            let next = unsafe { src.add(row_base + j).read_unaligned() };
            let current = T::from_acc(total.to_acc().c_mul(next.to_acc()));
            unsafe {
                dst.add(row_base + j)
                    .write_unaligned(if exclusive { *total } else { current });
            }
            *total = current;
        }
    }
}

/// # Safety
/// `src` and `dst` must cover `outer * width * inner` elements of `T` and be
/// either fully disjoint or exact same-origin in-place (`src == dst`).
unsafe fn scan_product_raw<T: NumericElem + Send + Sync>(
    src: *const T,
    dst: *mut T,
    outer: usize,
    width: usize,
    inner: usize,
    exclusive: bool,
    reverse: bool,
) {
    let slab_len = width * inner;
    let can_parallel =
        !is_float_dtype(T::DTYPE) || crate::task_runtime::caller_has_standard_fp_mode();
    let total_elems = outer.saturating_mul(slab_len);

    if inner == 1 {
        if outer >= 2 && total_elems >= MIN_PARALLEL_SCAN_ELEMENTS && can_parallel {
            let row_bytes = width.saturating_mul(size_of::<T>()).max(1);
            let min_rows = (SCAN_TILE_BYTES / row_bytes).clamp(1, outer);
            if outer / min_rows >= 2 {
                let src_sync = crate::strided::SyncConstPtr(src);
                let dst_sync = crate::strided::SyncMutPtr(dst);
                let backend = crate::task_runtime::for_each_range(outer, min_rows, |start, end| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    let sp = src_sync.as_ptr();
                    let dp = dst_sync.as_ptr();
                    for o in start..end {
                        unsafe { scan_product_row(sp, dp, o * width, width, exclusive, reverse) };
                    }
                });
                record_parallel_scan_dispatch(backend);
                return;
            }
        }
        for o in 0..outer {
            unsafe { scan_product_row(src, dst, o * width, width, exclusive, reverse) };
        }
        return;
    }

    let tiles_per_outer = inner.div_ceil(SCAN_COL_TILE);
    let total_tiles = outer.saturating_mul(tiles_per_outer);
    if total_tiles >= 2 && total_elems >= MIN_PARALLEL_SCAN_ELEMENTS && can_parallel {
        let tile_bytes = width
            .saturating_mul(inner.min(SCAN_COL_TILE))
            .saturating_mul(size_of::<T>())
            .max(1);
        let min_tiles = (SCAN_TILE_BYTES / tile_bytes).clamp(1, total_tiles);
        if total_tiles / min_tiles >= 2 {
            let src_sync = crate::strided::SyncConstPtr(src);
            let dst_sync = crate::strided::SyncMutPtr(dst);
            let backend =
                crate::task_runtime::for_each_range(total_tiles, min_tiles, |start, end| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    let sp = src_sync.as_ptr();
                    let dp = dst_sync.as_ptr();
                    for tile_idx in start..end {
                        let o = tile_idx / tiles_per_outer;
                        let col = (tile_idx % tiles_per_outer) * SCAN_COL_TILE;
                        let w = (inner - col).min(SCAN_COL_TILE);
                        unsafe {
                            scan_product_tile(
                                sp,
                                dp,
                                o * slab_len,
                                col,
                                w,
                                width,
                                inner,
                                exclusive,
                                reverse,
                            );
                        }
                    }
                });
            record_parallel_scan_dispatch(backend);
            return;
        }
    }
    for o in 0..outer {
        let slab_base = o * slab_len;
        for tile in 0..tiles_per_outer {
            let col = tile * SCAN_COL_TILE;
            let w = (inner - col).min(SCAN_COL_TILE);
            unsafe {
                scan_product_tile(
                    src, dst, slab_base, col, w, width, inner, exclusive, reverse,
                );
            }
        }
    }
}

fn float_range_count(start: f32, limit: f32, delta: f32) -> Result<usize> {
    onnx_runtime_ir::range::float32_len(start, limit, delta)
        .map_err(|reason| EpError::KernelFailed(reason.into()))
}

fn double_range_count(start: f64, limit: f64, delta: f64) -> Result<usize> {
    if delta == 0.0 {
        return Err(EpError::KernelFailed(
            "Range: delta must not be zero".into(),
        ));
    }
    let count = ((limit - start) / delta).ceil();
    if !count.is_finite() || count >= usize::MAX as f64 {
        return Err(EpError::KernelFailed(
            "Range: output length is non-finite or exceeds addressable memory".into(),
        ));
    }
    Ok(count.max(0.0) as usize)
}
fn int_range_count(start: i64, limit: i64, delta: i64) -> Result<usize> {
    onnx_runtime_ir::range::integer_len(start, limit, delta)
        .map_err(|reason| EpError::KernelFailed(reason.into()))
}

/// Validate a Range output's element count against byte addressability and
/// pre-allocate its backing buffer without ever panicking.
///
/// `count * size_of::<T>()` must not exceed `isize::MAX` (the largest size any
/// Rust allocation can address); otherwise `Vec` allocation/index math would
/// panic on user-controlled inputs. We check the bound up front and fall back
/// to `try_reserve` so an over-large request fails as a clean kernel error.
fn alloc_range_output<T>(count: usize) -> Result<Vec<T>> {
    let elem = std::mem::size_of::<T>();
    let bytes = count.checked_mul(elem);
    if bytes.is_none_or(|b| b > isize::MAX as usize) {
        return Err(EpError::KernelFailed(format!(
            "Range output too large: {count} elements ({} bytes) exceeds addressable limit",
            bytes.map_or_else(|| "overflow".to_string(), |b| b.to_string()),
        )));
    }
    let mut out = Vec::new();
    out.try_reserve(count).map_err(|_| {
        EpError::KernelFailed(format!(
            "Range output too large: failed to allocate {count} elements ({} bytes)",
            count * elem,
        ))
    })?;
    Ok(out)
}

#[cfg(test)]
fn scan<T, F>(
    values: &mut [T],
    shape: &[usize],
    axis: usize,
    exclusive: bool,
    reverse: bool,
    identity: T::Acc,
    combine: F,
) where
    T: NumericElem,
    F: Fn(T::Acc, T::Acc) -> T::Acc,
{
    let inner = crate::strided::numel(&shape[axis + 1..]);
    let width = shape[axis];
    for outer in 0..crate::strided::numel(&shape[..axis]) {
        for i in 0..inner {
            let mut total = identity;
            for n in 0..width {
                let d = if reverse { width - 1 - n } else { n };
                let offset = (outer * width + d) * inner + i;
                let value = values[offset].to_acc();
                if exclusive {
                    values[offset] = T::from_acc(total);
                    total = combine(total, value);
                } else {
                    total = combine(total, value);
                    values[offset] = T::from_acc(total);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    #[test]
    fn tile_repeats_each_axis() {
        let x = Owned::f32(&[1, 2], &[1., 2.]);
        let r = Owned::i64(&[2], &[2, 3]);
        let mut y = Owned::zeros_f32(&[2, 6]);
        TileKernel
            .execute(&[x.view(), r.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(
            y.to_f32(),
            vec![1., 2., 1., 2., 1., 2., 1., 2., 1., 2., 1., 2.]
        );
    }

    #[test]
    fn tile_coalesced_trailing_ones_scalar_empty_strided_overlap_and_uninit() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        // 3-D with trailing repeat == 1 coalesced + odd repeat == 3 doubling path.
        let x = Owned::i32(&[2, 2, 3], &(1..=12).collect::<Vec<_>>());
        let r = Owned::i64(&[3], &[2, 3, 1]);
        let mut y = Owned::zeros(DataType::Int32, &[4, 6, 3]);
        TileKernel
            .execute(&[x.view(), r.view()], &mut [y.view_mut()])
            .unwrap();
        let row0 = [1, 2, 3, 4, 5, 6];
        let row1 = [7, 8, 9, 10, 11, 12];
        let mut expected = Vec::new();
        for _ in 0..2 {
            for _ in 0..3 {
                expected.extend_from_slice(&row0);
            }
            for _ in 0..3 {
                expected.extend_from_slice(&row1);
            }
        }
        assert_eq!(y.to_i32(), expected);

        // Rank-0 scalar tile.
        let s = Owned::f32(&[], &[42.5]);
        let sr = Owned::i64(&[0], &[]);
        let mut sy = Owned::zeros_f32(&[]);
        TileKernel
            .execute(&[s.view(), sr.view()], &mut [sy.view_mut()])
            .unwrap();
        assert_eq!(sy.to_f32(), vec![42.5]);

        // Zero repeat produces empty output cleanly without dereferencing.
        let zr = Owned::i64(&[3], &[0, 2, 1]);
        let mut zy = Owned::zeros(DataType::Int32, &[0, 4, 3]);
        TileKernel
            .execute(&[x.view(), zr.view()], &mut [zy.view_mut()])
            .unwrap();

        // Overlapping input/output (DeviceIoBinding alias) with reversed strided input.
        // Derive both views from one mutable root pointer for Stacked Borrows soundness.
        let mut storage = [10.0f32, 20.0, 30.0, 40.0, 0.0, 0.0, 0.0, 0.0];
        let base = storage.as_mut_ptr();
        let in_rev = TensorView::new(
            DevicePtr(base.cast()),
            DataType::Float32,
            &[2, 2],
            &[-2, -1],
            DeviceId::cpu(),
        )
        .with_byte_offset(3 * std::mem::size_of::<f32>());
        let out_alias = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Float32,
            &[2, 4],
            &[4, 1],
            DeviceId::cpu(),
        );
        let rep = Owned::i64(&[2], &[1, 2]);
        TileKernel
            .execute(&[in_rev, rep.view()], &mut [out_alias])
            .unwrap();
        assert_eq!(storage, [40.0, 30.0, 40.0, 30.0, 20.0, 10.0, 20.0, 10.0]);

        // Strided output view + uninitialized contiguous output view.
        let src = Owned::f32(&[1, 2], &[3.0, 4.0]);
        let rep2 = Owned::i64(&[2], &[2, 2]);
        let mut strided_buf = vec![99.0f32; 16];
        let strided_out = TensorMut::new(
            DevicePtrMut(strided_buf.as_mut_ptr().cast()),
            DataType::Float32,
            &[2, 4],
            &[8, 2],
            DeviceId::cpu(),
        );
        TileKernel
            .execute(&[src.view(), rep2.view()], &mut [strided_out])
            .unwrap();
        assert_eq!(
            [
                strided_buf[0],
                strided_buf[2],
                strided_buf[4],
                strided_buf[6],
                strided_buf[8],
                strided_buf[10],
                strided_buf[12],
                strided_buf[14],
            ],
            [3.0, 4.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0]
        );

        let mut raw = [MaybeUninit::<u8>::uninit(); 8 * 4];
        let uninit_out = TensorMut::new(
            DevicePtrMut(raw.as_mut_ptr().cast()),
            DataType::Float32,
            &[2, 4],
            &[4, 1],
            DeviceId::cpu(),
        );
        TileKernel
            .execute(&[src.view(), rep2.view()], &mut [uninit_out])
            .unwrap();
        let bytes: Vec<u8> = raw.iter().map(|b| unsafe { b.assume_init() }).collect();
        let vals: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals, vec![3.0, 4.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0]);
    }

    #[test]
    fn tile_rejects_overflow_and_non_host_devices() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        let x = Owned::f32(&[3], &[1.0, 2.0, 3.0]);
        let r_ovf = Owned::i64(&[1], &[i64::MAX]);
        let mut y = Owned::zeros_f32(&[3]);
        let err = TileKernel
            .execute(&[x.view(), r_ovf.view()], &mut [y.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(err.contains("overflow"), "{err}");

        let r_ok = Owned::i64(&[1], &[1]);
        let gpu_x = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[3],
            &[1],
            DeviceId::cuda(0),
        );
        let err = TileKernel
            .execute(&[gpu_x, r_ok.view()], &mut [y.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(err.contains("non-host"), "{err}");

        let gpu_r = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Int64,
            &[1],
            &[1],
            DeviceId::cuda(0),
        );
        let err = TileKernel
            .execute(&[x.view(), gpu_r], &mut [y.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(err.contains("Host-accessible"), "{err}");

        let gpu_y = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[3],
            &[1],
            DeviceId::cuda(0),
        );
        let err = TileKernel
            .execute(&[x.view(), r_ok.view()], &mut [gpu_y])
            .unwrap_err()
            .to_string();
        assert!(err.contains("non-host"), "{err}");
    }
    #[test]
    fn range_descending_int64() {
        let a = Owned::i64(&[], &[5]);
        let b = Owned::i64(&[], &[-1]);
        let d = Owned::i64(&[], &[-2]);
        let mut y = Owned::zeros(DataType::Int64, &[3]);
        RangeKernel
            .execute(&[a.view(), b.view(), d.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_i64(), vec![5, 3, 1]);
    }
    #[test]
    fn range_float32_generates_by_index() {
        let a = Owned::f32(&[], &[0.]);
        let b = Owned::f32(&[], &[1.]);
        let d = Owned::f32(&[], &[0.25]);
        let mut y = Owned::zeros_f32(&[4]);
        RangeKernel
            .execute(&[a.view(), b.view(), d.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_f32(), vec![0., 0.25, 0.5, 0.75]);
    }
    #[test]
    fn range_float32_descending() {
        let a = Owned::f32(&[], &[1.]);
        let b = Owned::f32(&[], &[-0.1]);
        let d = Owned::f32(&[], &[-0.25]);
        let mut y = Owned::zeros_f32(&[5]);
        RangeKernel
            .execute(&[a.view(), b.view(), d.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_f32(), vec![1., 0.75, 0.5, 0.25, 0.]);
    }
    #[test]
    fn range_float32_no_progress_terminates() {
        let a = Owned::f32(&[], &[16_777_216.]);
        let b = Owned::f32(&[], &[16_777_218.]);
        let d = Owned::f32(&[], &[1.]);
        let mut y = Owned::zeros_f32(&[2]);
        RangeKernel
            .execute(&[a.view(), b.view(), d.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_f32().len(), 2);
        assert_eq!(y.to_f32().first(), Some(&16_777_216.));
        assert_eq!(y.to_f32().last(), Some(&16_777_216.));
    }
    #[test]
    fn range_int32_produces_int32_output() {
        // The Muse Glimmer vision tower builds int32 window offsets this way.
        let a = Owned::i32(&[], &[2]);
        let b = Owned::i32(&[], &[8]);
        let d = Owned::i32(&[], &[2]);
        let mut y = Owned::zeros(DataType::Int32, &[3]);
        RangeKernel
            .execute(&[a.view(), b.view(), d.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_i32(), vec![2, 4, 6]);
    }
    #[test]
    fn range_int32_negative_delta_counts_down() {
        let a = Owned::i32(&[], &[5]);
        let b = Owned::i32(&[], &[1]);
        let d = Owned::i32(&[], &[-2]);
        let mut y = Owned::zeros(DataType::Int32, &[2]);
        RangeKernel
            .execute(&[a.view(), b.view(), d.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_i32(), vec![5, 3]);
    }
    #[test]
    fn range_int64_overflow_returns_error() {
        // count ~= i64::MAX elements; count * size_of::<i64>() overflows the
        // addressable-byte limit, so the kernel must return an Err before any
        // allocation is attempted instead of panicking.
        let a = Owned::i64(&[], &[0]);
        let b = Owned::i64(&[], &[i64::MAX]);
        let d = Owned::i64(&[], &[1]);
        let mut y = Owned::zeros(DataType::Int64, &[1]);
        let result = RangeKernel.execute(&[a.view(), b.view(), d.view()], &mut [y.view_mut()]);
        assert!(
            matches!(result, Err(EpError::KernelFailed(_))),
            "expected KernelFailed, got {result:?}"
        );
    }
    #[test]
    fn cumsum_reverse_exclusive() {
        let x = Owned::f32(&[3], &[1., 2., 3.]);
        let a = Owned::i64(&[], &[0]);
        let mut y = Owned::zeros_f32(&[3]);
        CumSumKernel {
            exclusive: true,
            reverse: true,
        }
        .execute(&[x.view(), a.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_f32(), vec![5., 3., 0.]);
    }

    #[test]
    fn cumsum_negative_axis_int32() {
        let x = Owned::i32(&[2, 3], &[1, 2, 3, 4, 5, 6]);
        let axis = Owned::i64(&[1], &[-1]);
        let mut y = Owned::zeros(DataType::Int32, &[2, 3]);
        CumSumKernel {
            exclusive: false,
            reverse: false,
        }
        .execute(&[x.view(), axis.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_i32(), vec![1, 3, 6, 4, 9, 15]);
    }

    #[test]
    fn cumsum_exclusive_axis_zero() {
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let axis = Owned::i64(&[], &[0]);
        let mut y = Owned::zeros_f32(&[2, 3]);
        CumSumKernel {
            exclusive: true,
            reverse: false,
        }
        .execute(&[x.view(), axis.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_f32(), vec![0., 0., 0., 1., 2., 3.]);
    }

    #[test]
    fn cumprod_negative_axis_int32_exclusive() {
        let x = Owned::i32(&[2, 3], &[1, 2, 3, 4, 5, 6]);
        let axis = Owned::i32(&[], &[-1]);
        let mut y = Owned::zeros(DataType::Int32, &[2, 3]);
        CumProdKernel {
            exclusive: true,
            reverse: false,
        }
        .execute(&[x.view(), axis.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_i32(), vec![1, 1, 2, 1, 4, 20]);
    }

    #[test]
    fn cumprod_reverse_exclusive() {
        let x = Owned::f32(&[3], &[2., 3., 4.]);
        let axis = Owned::i64(&[], &[0]);
        let mut y = Owned::zeros_f32(&[3]);
        CumProdKernel {
            exclusive: true,
            reverse: true,
        }
        .execute(&[x.view(), axis.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_f32(), vec![12., 4., 1.]);
    }

    #[test]
    fn cumprod_rejects_vector_and_out_of_range_axes_even_when_empty() {
        let x = Owned::zeros_f32(&[2, 0, 3]);
        let mut y = Owned::zeros_f32(&[2, 0, 3]);
        let k = CumProdKernel {
            exclusive: false,
            reverse: false,
        };
        for (axis, msg) in [
            (Owned::i64(&[1], &[0]), "rank-0"),
            (Owned::i64(&[], &[-4]), "out of range"),
            (Owned::f32(&[], &[1.0]), "Int32 or Int64"),
        ] {
            let err = k
                .execute(&[x.view(), axis.view()], &mut [y.view_mut()])
                .unwrap_err();
            assert!(err.to_string().contains(msg), "{err}");
        }
        let axis = Owned::i64(&[], &[-2]);
        k.execute(&[x.view(), axis.view()], &mut [y.view_mut()])
            .unwrap();
    }

    #[test]
    fn cumprod_preserves_first_nan_bits_and_matches_numpy_step_rounding() {
        let k = CumProdKernel {
            exclusive: false,
            reverse: false,
        };
        let f32_data = Owned::f32(&[2], &[f32::from_bits(0xff81_2345), 1.0]);
        let a = Owned::i32(&[], &[0]);
        let mut f32_out = Owned::zeros_f32(&[2]);
        k.execute(&[f32_data.view(), a.view()], &mut [f32_out.view_mut()])
            .unwrap();
        assert_eq!(f32_out.to_f32()[0].to_bits(), 0xff81_2345);

        let x = Owned::f16(&[5], &[1.13; 5]);
        let mut y = Owned::zeros(DataType::Float16, &[5]);
        k.execute(&[x.view(), a.view()], &mut [y.view_mut()])
            .unwrap();
        let y = to_dense::<half::f16>(&y.view()).unwrap();
        // np.cumprod(np.full(5, 1.13, dtype=np.float16)).view(np.uint16)
        assert_eq!(
            y.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [0x3c85, 0x3d1b, 0x3dc5, 0x3e85, 0x3f5e]
        );
    }
    #[test]
    fn cumprod_2d_axis_zero() {
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let axis = Owned::i64(&[], &[0]);
        let mut y = Owned::zeros_f32(&[2, 3]);
        CumProdKernel {
            exclusive: false,
            reverse: false,
        }
        .execute(&[x.view(), axis.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_f32(), vec![1., 2., 3., 4., 10., 18.]);
    }

    #[test]
    #[ignore = "release microbenchmark; run under the shared host lock"]
    fn cumprod_cpu_microbenchmark() {
        use std::{hint::black_box, time::Instant};

        let axis = Owned::i64(&[], &[-1]);
        let kernel = CumProdKernel {
            exclusive: false,
            reverse: false,
        };
        for (shape, iterations) in [([16, 8], 20_000usize), ([128, 4096], 50)] {
            let [rows, width] = shape;
            let x = Owned::f32(&shape, &vec![1.0001; rows * width]);
            let mut out = Owned::zeros_f32(&shape);
            for strided in [false, true] {
                let mut input = x.view();
                let transposed = [1, rows as i64];
                if strided {
                    input.strides = &transposed;
                }
                let mut baseline = || {
                    let axis_slot = to_dense_i64(&axis.view()).unwrap();
                    let ax = (axis_slot[0] + shape.len() as i64) as usize;
                    let mut data = to_dense::<f32>(black_box(&input)).unwrap();
                    scan(&mut data, &shape, ax, false, false, 1.0, |a, b| a * b);
                    write_dense::<f32>(black_box(&mut out.view_mut()), &data).unwrap();
                };
                baseline();
                let expected = out.to_f32();
                kernel
                    .execute(&[input, axis.view()], &mut [out.view_mut()])
                    .unwrap();
                assert_eq!(out.to_f32(), expected);
                let mut samples = [Vec::new(), Vec::new()];
                for rep in 0..5 {
                    for arm in [rep % 2, 1 - rep % 2] {
                        let start = Instant::now();
                        for _ in 0..iterations {
                            if arm == 0 {
                                let ax = (to_dense_i64(black_box(&axis.view())).unwrap()[0] + 2)
                                    as usize;
                                let mut data = to_dense::<f32>(black_box(&input)).unwrap();
                                scan(&mut data, &shape, ax, false, false, 1.0, |a, b| a * b);
                                write_dense::<f32>(black_box(&mut out.view_mut()), &data).unwrap();
                            } else {
                                kernel
                                    .execute(
                                        black_box(&[input, axis.view()]),
                                        black_box(&mut [out.view_mut()]),
                                    )
                                    .unwrap();
                            }
                        }
                        samples[arm].push(start.elapsed().as_secs_f64() * 1e6 / iterations as f64);
                    }
                }
                for (arm, times) in ["dense-buffer baseline", "native scan"]
                    .into_iter()
                    .zip(&mut samples)
                {
                    times.sort_by(f64::total_cmp);
                    eprintln!(
                        "CumProd CPU {shape:?} strided={strided} {arm}: {:.3} us [{:.3}, {:.3}]",
                        times[2], times[0], times[4]
                    );
                }
            }
        }
    }

    #[test]
    fn range_bf16_matches_widened_f32_reference() {
        let start = Owned::bf16(&[], &[-1.]);
        let limit = Owned::bf16(&[], &[1.]);
        let delta = Owned::bf16(&[], &[0.5]);
        let mut out = Owned::zeros(DataType::BFloat16, &[4]);
        RangeKernel
            .execute(
                &[start.view(), limit.view(), delta.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_bf16_as_f32(), vec![-1., -0.5, 0., 0.5]);
    }

    #[test]
    fn range_v27_stash_precision_controls_low_precision_length() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let make_scalar = |value: f32| {
                let bits = if dtype == DataType::Float16 {
                    half::f16::from_f32(value).to_bits()
                } else {
                    half::bf16::from_f32(value).to_bits()
                };
                (bits, dtype)
            };
            let (start, _) = make_scalar(-2.0_f32.powi(-24));
            let (limit, _) = make_scalar(16.0);
            let (delta, _) = make_scalar(4.0);
            let input = |word: &u16| {
                TensorView::new(
                    onnx_runtime_ep_api::DevicePtr(std::ptr::from_ref(word).cast()),
                    dtype,
                    &[],
                    &[],
                    onnx_runtime_ir::DeviceId::cpu(),
                )
            };
            let inputs = [input(&start), input(&limit), input(&delta)];
            for (stash_type, len) in [(1, 4), (11, 5)] {
                let mut actual = vec![0u16; len];
                let shape = [len];
                let output = TensorMut::new(
                    onnx_runtime_ep_api::DevicePtrMut(actual.as_mut_ptr().cast()),
                    dtype,
                    &shape,
                    &[1],
                    onnx_runtime_ir::DeviceId::cpu(),
                );
                Range27Kernel { stash_type }
                    .execute(&inputs, &mut [output])
                    .unwrap();
                let mut expected = vec![start];
                expected.extend(
                    [4.0, 8.0, 12.0, 16.0][..len - 1]
                        .iter()
                        .map(|&v| make_scalar(v).0),
                );
                assert_eq!(actual, expected);
            }
        }
    }
    #[test]
    fn tile_bf16_preserves_element_bits() {
        let x = Owned::bf16(&[2], &[1., -2.]);
        let repeats = Owned::i64(&[1], &[2]);
        let mut out = Owned::zeros(DataType::BFloat16, &[4]);
        TileKernel
            .execute(&[x.view(), repeats.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            out.to_u16_bits(),
            vec![
                x.to_u16_bits()[0],
                x.to_u16_bits()[1],
                x.to_u16_bits()[0],
                x.to_u16_bits()[1]
            ]
        );
    }

    #[test]
    fn range_direct_uninit_all_dtypes_and_host_guards_miri() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        assert!(!RangeKernel.uses_workspace());
        assert!(!Range27Kernel { stash_type: 1 }.uses_workspace());
        assert!(
            !CumSumKernel {
                exclusive: false,
                reverse: false,
            }
            .uses_workspace()
        );
        assert!(
            !CumProdKernel {
                exclusive: false,
                reverse: false,
            }
            .uses_workspace()
        );

        // Direct MaybeUninit<i64> write with zero intermediate Vec.
        let (s64, l64, d64) = (10i64, 2i64, -3i64);
        let mk_i64 = |p: &i64| {
            TensorView::new(
                DevicePtr((p as *const i64).cast()),
                DataType::Int64,
                &[],
                &[],
                DeviceId::cpu(),
            )
        };
        let mut out_i64 = [MaybeUninit::<i64>::uninit(); 3];
        let ov_i64 = TensorMut::new(
            DevicePtrMut(out_i64.as_mut_ptr().cast()),
            DataType::Int64,
            &[3],
            &[1],
            DeviceId::cpu(),
        );
        RangeKernel
            .execute(&[mk_i64(&s64), mk_i64(&l64), mk_i64(&d64)], &mut [ov_i64])
            .unwrap();
        let got_i64: Vec<i64> = out_i64
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert_eq!(got_i64, [10, 7, 4]);

        // Direct MaybeUninit<f64> write.
        let (sf, lf, df) = (0.5f64, 2.0f64, 0.5f64);
        let mk_f64 = |p: &f64| {
            TensorView::new(
                DevicePtr((p as *const f64).cast()),
                DataType::Float64,
                &[],
                &[],
                DeviceId::cpu(),
            )
        };
        let mut out_f64 = [MaybeUninit::<f64>::uninit(); 3];
        let ov_f64 = TensorMut::new(
            DevicePtrMut(out_f64.as_mut_ptr().cast()),
            DataType::Float64,
            &[3],
            &[1],
            DeviceId::cpu(),
        );
        RangeKernel
            .execute(&[mk_f64(&sf), mk_f64(&lf), mk_f64(&df)], &mut [ov_f64])
            .unwrap();
        let got_f64: Vec<f64> = out_f64
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert_eq!(got_f64, [0.5, 1.0, 1.5]);

        // Mismatched output shape rejected before writing.
        let mut wrong_shape = Owned::zeros(DataType::Int64, &[2]);
        assert!(
            RangeKernel
                .execute(
                    &[mk_i64(&s64), mk_i64(&l64), mk_i64(&d64)],
                    &mut [wrong_shape.view_mut()],
                )
                .is_err()
        );

        // Non-host input / output rejected cleanly.
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<i64>::dangling().as_ptr().cast()),
            DataType::Int64,
            &[],
            &[],
            DeviceId::cuda(0),
        );
        let mut host_out = Owned::zeros(DataType::Int64, &[3]);
        assert!(
            RangeKernel
                .execute(
                    &[gpu_in, mk_i64(&l64), mk_i64(&d64)],
                    &mut [host_out.view_mut()]
                )
                .is_err()
        );
        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<i64>::dangling().as_ptr().cast()),
            DataType::Int64,
            &[3],
            &[1],
            DeviceId::cuda(0),
        );
        assert!(
            RangeKernel
                .execute(
                    &[mk_i64(&s64), mk_i64(&l64), mk_i64(&d64)],
                    std::slice::from_mut(&mut gpu_out),
                )
                .is_err()
        );
    }
}

pub(super) struct LogCumSumExpFactory;

impl KernelFactory for LogCumSumExpFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(LogCumSumExpKernel(
            Math::from_node(node).map_err(EpError::KernelFailed)?,
        )))
    }
}

struct LogCumSumExpKernel(Math);

impl Kernel for LogCumSumExpKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let scan = validate(self.0, inputs, outputs)?.expect("validated scan axis");
        super::unary_math::run_dense_unary(
            self.0.name(),
            &inputs[0],
            &mut outputs[0],
            |x| scan_f32(x, scan),
            |x| scan_f64(x, scan),
        )
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

macro_rules! log_cum_sum_exp {
    ($name:ident, $float:ty) => {
        fn $name(data: &mut [$float], scan: Scan) {
            let Scan {
                lanes,
                length,
                inner,
            } = scan;
            if lanes == 0 || length == 0 || inner == 0 {
                return;
            }
            let outer = lanes / inner;
            let slab_len = length * inner;
            let step = |max: &mut $float, rest: &mut $float, x: &mut $float| {
                if x.is_nan() {
                    *max = *x;
                } else if !max.is_nan() {
                    if *x == <$float>::INFINITY {
                        *max = *x;
                    } else if x.is_finite() && *max != <$float>::INFINITY {
                        if *x > *max {
                            *rest = (1. + *rest) * (*max - *x).exp();
                            *max = *x;
                        } else {
                            *rest += (*x - *max).exp();
                        }
                    }
                }
                *x = if max.is_finite() {
                    *max + rest.ln_1p()
                } else {
                    *max
                };
            };

            if inner == 1 {
                if outer >= 2
                    && data.len() >= MIN_PARALLEL_SCAN_ELEMENTS
                    && crate::task_runtime::caller_has_standard_fp_mode()
                {
                    let row_bytes = length.saturating_mul(size_of::<$float>()).max(1);
                    let min_rows = (SCAN_TILE_BYTES / row_bytes).clamp(1, outer);
                    if outer / min_rows >= 2 {
                        let backend = crate::task_runtime::chunk_runs_mut(
                            data,
                            length,
                            min_rows,
                            |_, run| {
                                let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                                for row in run.chunks_exact_mut(length) {
                                    let mut max = <$float>::NEG_INFINITY;
                                    let mut rest = 0.;
                                    for x in row {
                                        step(&mut max, &mut rest, x);
                                    }
                                }
                            },
                        );
                        record_parallel_scan_dispatch(backend);
                        return;
                    }
                }
                for row in data.chunks_exact_mut(length) {
                    let mut max = <$float>::NEG_INFINITY;
                    let mut rest = 0.;
                    for x in row {
                        step(&mut max, &mut rest, x);
                    }
                }
                return;
            }

            let tiles_per_outer = inner.div_ceil(SCAN_COL_TILE);
            let total_tiles = outer.saturating_mul(tiles_per_outer);
            if total_tiles >= 2
                && data.len() >= MIN_PARALLEL_SCAN_ELEMENTS
                && crate::task_runtime::caller_has_standard_fp_mode()
            {
                let tile_bytes = length
                    .saturating_mul(inner.min(SCAN_COL_TILE))
                    .saturating_mul(size_of::<$float>())
                    .max(1);
                let min_tiles = (SCAN_TILE_BYTES / tile_bytes).clamp(1, total_tiles);
                if total_tiles / min_tiles >= 2 {
                    let ptr_sync = crate::strided::SyncMutPtr(data.as_mut_ptr());
                    let backend = crate::task_runtime::for_each_range(
                        total_tiles,
                        min_tiles,
                        |start, end| {
                            let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                            let dp = ptr_sync.as_ptr();
                            for tile_idx in start..end {
                                let o = tile_idx / tiles_per_outer;
                                let col = (tile_idx % tiles_per_outer) * SCAN_COL_TILE;
                                let w = (inner - col).min(SCAN_COL_TILE);
                                let slab_base = o * slab_len;
                                let mut maxs = [<$float>::NEG_INFINITY; SCAN_COL_TILE];
                                let mut rests = [0. as $float; SCAN_COL_TILE];
                                for k in 0..length {
                                    let row_base = slab_base + k * inner + col;
                                    // SAFETY: `(o, col..col+w)` tiles partition `data` disjointly.
                                    let row = unsafe {
                                        std::slice::from_raw_parts_mut(dp.add(row_base), w)
                                    };
                                    for j in 0..w {
                                        step(&mut maxs[j], &mut rests[j], &mut row[j]);
                                    }
                                }
                            }
                        },
                    );
                    record_parallel_scan_dispatch(backend);
                    return;
                }
            }
            for o in 0..outer {
                let slab_base = o * slab_len;
                for tile in 0..tiles_per_outer {
                    let col = tile * SCAN_COL_TILE;
                    let w = (inner - col).min(SCAN_COL_TILE);
                    let mut maxs = [<$float>::NEG_INFINITY; SCAN_COL_TILE];
                    let mut rests = [0. as $float; SCAN_COL_TILE];
                    for k in 0..length {
                        let row_base = slab_base + k * inner + col;
                        let row = &mut data[row_base..row_base + w];
                        for j in 0..w {
                            step(&mut maxs[j], &mut rests[j], &mut row[j]);
                        }
                    }
                }
            }
        }
    };
}
log_cum_sum_exp!(scan_f32, f32);
log_cum_sum_exp!(scan_f64, f64);

#[cfg(test)]
mod log_cum_sum_exp_tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    #[test]
    fn scan_preserves_small_prefix_and_handles_interleaved_lanes() {
        let x = Owned::f32(&[2, 2], &[0., 1000., -30., 1000.]);
        let mut y = Owned::zeros_f32(&[2, 2]);
        LogCumSumExpKernel(Math::LogCumSumExp { axis: -2 })
            .execute(&[x.view()], &mut [y.view_mut()])
            .unwrap();
        let y = y.to_f32();
        assert_eq!(&y[..2], &[0., 1000.]);
        assert!((y[2] - 9.357_623e-14).abs() < 1e-19);
        assert!((y[3] - 1_000.693_2).abs() < 1e-4);
    }

    #[test]
    fn cumsum_rejects_i64_min_axis_without_overflow() {
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let axis = Owned::i64(&[], &[i64::MIN]);
        let mut y = Owned::zeros_f32(&[2, 2]);
        let err = CumSumKernel {
            exclusive: false,
            reverse: false,
        }
        .execute(&[x.view(), axis.view()], &mut [y.view_mut()])
        .unwrap_err();
        assert!(err.to_string().contains("out of range"), "{err}");
    }

    #[test]
    fn cumsum_and_cumprod_reject_non_host_devices_and_preserve_shifted_overlap_and_tiled_parallel_parity()
     {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        // 1. Non-host device rejection on input, axis, and output before dereference.
        let ok = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let ax = Owned::i64(&[], &[0]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2, 2],
            &[2, 1],
            DeviceId::cuda(0),
        );
        let gpu_ax = TensorView::new(
            DevicePtr(std::ptr::NonNull::<i64>::dangling().as_ptr().cast()),
            DataType::Int64,
            &[],
            &[],
            DeviceId::cuda(0),
        );
        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2, 2],
            &[2, 1],
            DeviceId::cuda(0),
        );
        for k in [
            Box::new(CumSumKernel {
                exclusive: false,
                reverse: false,
            }) as Box<dyn Kernel>,
            Box::new(CumProdKernel {
                exclusive: false,
                reverse: false,
            }) as Box<dyn Kernel>,
        ] {
            assert!(
                k.execute(&[gpu_in, ax.view()], &mut [out.view_mut()])
                    .unwrap_err()
                    .to_string()
                    .contains("non-host")
            );
            assert!(
                k.execute(&[ok.view(), gpu_ax], &mut [out.view_mut()])
                    .unwrap_err()
                    .to_string()
                    .contains("non-host")
            );
            assert!(
                k.execute(&[ok.view(), ax.view()], std::slice::from_mut(&mut gpu_out))
                    .unwrap_err()
                    .to_string()
                    .contains("non-host")
            );
        }

        // 2. Shifted partial overlap (`dst = src + 1`) must NOT corrupt unread inputs.
        //    Derive both views from one mutable root pointer for Miri Stacked Borrows.
        for (is_prod, exclusive, reverse) in [
            (false, false, false),
            (false, true, true),
            (true, false, false),
            (true, true, true),
        ] {
            let mut buf = [2.0f32, 3.0, 4.0, 5.0, 6.0, 7.0, -99.0];
            let base = buf.as_mut_ptr();
            let x_view = TensorView::new(
                DevicePtr(base.cast_const().cast()),
                DataType::Float32,
                &[2, 3],
                &[3, 1],
                DeviceId::cpu(),
            );
            let mut y_view = TensorMut::new(
                DevicePtrMut(unsafe { base.add(1).cast() }),
                DataType::Float32,
                &[2, 3],
                &[3, 1],
                DeviceId::cpu(),
            );
            let ax1 = Owned::i64(&[], &[1]);
            let mut expected = vec![2.0f32, 3.0, 4.0, 5.0, 6.0, 7.0];
            if is_prod {
                CumProdKernel { exclusive, reverse }
                    .execute(&[x_view, ax1.view()], std::slice::from_mut(&mut y_view))
                    .unwrap();
                scan(
                    &mut expected,
                    &[2, 3],
                    1,
                    exclusive,
                    reverse,
                    1.0,
                    |a, b| a * b,
                );
            } else {
                CumSumKernel { exclusive, reverse }
                    .execute(&[x_view, ax1.view()], std::slice::from_mut(&mut y_view))
                    .unwrap();
                scan(
                    &mut expected,
                    &[2, 3],
                    1,
                    exclusive,
                    reverse,
                    0.0,
                    |a, b| a + b,
                );
            }
            assert_eq!(
                &buf[1..7],
                expected.as_slice(),
                "shifted overlap failed for is_prod={is_prod} exclusive={exclusive} reverse={reverse}"
            );
        }

        // 3. Exact in-place & parallel tiled (`inner > SCAN_COL_TILE`, `> 16K` elements)
        //    bit-exact parity for CumSum, CumProd, and LogCumSumExp.
        let (outer, width, inner) = if cfg!(miri) {
            (2usize, 4usize, 132usize)
        } else {
            (4usize, 16usize, 300usize)
        };
        let total = outer * width * inner;
        let data: Vec<f32> = (0..total)
            .map(|i| ((i % 79) as f32 - 39.5) * 0.02 + 1.0)
            .collect();
        let x = Owned::f32(&[outer, width, inner], &data);
        let ax = Owned::i64(&[], &[1]);

        for exclusive in [false, true] {
            for reverse in [false, true] {
                let mut y_sum = Owned::zeros_f32(&[outer, width, inner]);
                CumSumKernel { exclusive, reverse }
                    .execute(&[x.view(), ax.view()], &mut [y_sum.view_mut()])
                    .unwrap();
                let mut exp_sum = data.clone();
                scan(
                    &mut exp_sum,
                    &[outer, width, inner],
                    1,
                    exclusive,
                    reverse,
                    0.0,
                    |a, b| a + b,
                );
                for (i, (&g, &w)) in y_sum.to_f32().iter().zip(&exp_sum).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "CumSum tiled/parallel mismatch at {i}"
                    );
                }

                let mut y_prod = Owned::zeros_f32(&[outer, width, inner]);
                CumProdKernel { exclusive, reverse }
                    .execute(&[x.view(), ax.view()], &mut [y_prod.view_mut()])
                    .unwrap();
                let mut exp_prod = data.clone();
                scan(
                    &mut exp_prod,
                    &[outer, width, inner],
                    1,
                    exclusive,
                    reverse,
                    1.0,
                    |a, b| a * b,
                );
                for (i, (&g, &w)) in y_prod.to_f32().iter().zip(&exp_prod).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "CumProd tiled/parallel mismatch at {i}"
                    );
                }
            }
        }

        // Exact in-place CumSum on the large parallel shape.
        let mut inplace_sum = data.clone();
        let ptr = inplace_sum.as_mut_ptr();
        let shape = [outer, width, inner];
        let strides = [(width * inner) as i64, inner as i64, 1];
        let in_v = TensorView::new(
            DevicePtr(ptr.cast_const().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut out_v = TensorMut::new(
            DevicePtrMut(ptr.cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        CumSumKernel {
            exclusive: false,
            reverse: false,
        }
        .execute(&[in_v, ax.view()], std::slice::from_mut(&mut out_v))
        .unwrap();
        let mut exp_inplace = data.clone();
        scan(&mut exp_inplace, &shape, 1, false, false, 0.0, |a, b| a + b);
        for (i, (&g, &w)) in inplace_sum.iter().zip(&exp_inplace).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "CumSum exact-inplace mismatch at {i}"
            );
        }

        // Tiled/parallel LogCumSumExp parity against lane-wise reference.
        let mut y_lce = Owned::zeros_f32(&shape);
        LogCumSumExpKernel(Math::LogCumSumExp { axis: 1 })
            .execute(&[x.view()], &mut [y_lce.view_mut()])
            .unwrap();
        let got_lce = y_lce.to_f32();
        for o in 0..outer {
            for col in 0..inner {
                let mut max = f32::NEG_INFINITY;
                let mut rest = 0.0f32;
                for k in 0..width {
                    let idx = (o * width + k) * inner + col;
                    let v = data[idx];
                    if v > max {
                        rest = (1.0 + rest) * (max - v).exp();
                        max = v;
                    } else {
                        rest += (v - max).exp();
                    }
                    let want = max + rest.ln_1p();
                    if cfg!(miri) {
                        assert!((got_lce[idx] - want).abs() <= 1e-5);
                    } else {
                        assert_eq!(
                            got_lce[idx].to_bits(),
                            want.to_bits(),
                            "LogCumSumExp tiled/parallel mismatch at {idx}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cumsum_cumprod_logcumsumexp_parallel_row_and_tiled_inplace_aliasing() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use std::sync::atomic::Ordering;

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel scan Miri test requires at least 2 task workers (got {pool_width}); run with -Zmiri-num-cpus=4 and ONNX_GENAI_CPU_TASK_THREADS>=2"
            );
        }
        let expect_native = pool_width >= 2;
        let run_and_assert_native = |label: &str, f: &mut dyn FnMut()| {
            let before = PARALLEL_SCAN_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            f();
            let after = PARALLEL_SCAN_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            if expect_native {
                assert!(
                    after > before,
                    "{label}: expected multi-worker Backend::Native dispatch (before={before}, after={after})"
                );
            }
        };

        // 1. Row-parallel (`inner == 1`) disjoint & exact in-place for CumSum, CumProd, LogCumSumExp.
        let (row_outer, row_width) = if cfg!(miri) {
            (16usize, 8usize)
        } else {
            (1024usize, 32usize)
        };
        let row_shape = [row_outer, row_width];
        let row_strides = [row_width as i64, 1i64];
        let row_data: Vec<f32> = (0..row_outer * row_width)
            .map(|i| ((i % 29) as f32 - 14.5) * 0.03 + 1.0)
            .collect();
        let row_x = Owned::f32(&row_shape, &row_data);
        let ax1 = Owned::i64(&[], &[1]);

        let mut exp_row_sum = row_data.clone();
        scan(
            &mut exp_row_sum,
            &row_shape,
            1,
            false,
            false,
            0.0,
            |a, b| a + b,
        );
        let mut exp_row_prod = row_data.clone();
        scan(&mut exp_row_prod, &row_shape, 1, true, true, 1.0, |a, b| {
            a * b
        });

        let mut row_out_sum = Owned::zeros_f32(&row_shape);
        run_and_assert_native("CumSum row-parallel out-of-place", &mut || {
            CumSumKernel {
                exclusive: false,
                reverse: false,
            }
            .execute(&[row_x.view(), ax1.view()], &mut [row_out_sum.view_mut()])
            .unwrap();
        });
        assert_eq!(row_out_sum.to_f32(), exp_row_sum);

        let mut row_in_sum = row_data.clone();
        run_and_assert_native("CumSum row-parallel in-place", &mut || {
            let base = row_in_sum.as_mut_ptr();
            let iv = TensorView::new(
                DevicePtr(base.cast_const().cast()),
                DataType::Float32,
                &row_shape,
                &row_strides,
                DeviceId::cpu(),
            );
            let mut ov = TensorMut::new(
                DevicePtrMut(base.cast()),
                DataType::Float32,
                &row_shape,
                &row_strides,
                DeviceId::cpu(),
            );
            CumSumKernel {
                exclusive: false,
                reverse: false,
            }
            .execute(&[iv, ax1.view()], std::slice::from_mut(&mut ov))
            .unwrap();
        });
        assert_eq!(row_in_sum, exp_row_sum);

        let mut row_in_prod = row_data.clone();
        run_and_assert_native("CumProd row-parallel in-place", &mut || {
            let base = row_in_prod.as_mut_ptr();
            let iv = TensorView::new(
                DevicePtr(base.cast_const().cast()),
                DataType::Float32,
                &row_shape,
                &row_strides,
                DeviceId::cpu(),
            );
            let mut ov = TensorMut::new(
                DevicePtrMut(base.cast()),
                DataType::Float32,
                &row_shape,
                &row_strides,
                DeviceId::cpu(),
            );
            CumProdKernel {
                exclusive: true,
                reverse: true,
            }
            .execute(&[iv, ax1.view()], std::slice::from_mut(&mut ov))
            .unwrap();
        });
        assert_eq!(row_in_prod, exp_row_prod);

        let mut row_lce = Owned::zeros_f32(&row_shape);
        run_and_assert_native("LogCumSumExp row-parallel", &mut || {
            LogCumSumExpKernel(Math::LogCumSumExp { axis: 1 })
                .execute(&[row_x.view()], &mut [row_lce.view_mut()])
                .unwrap();
        });
        let got_row_lce = row_lce.to_f32();
        for o in 0..row_outer {
            let mut max = f32::NEG_INFINITY;
            let mut rest = 0.0f32;
            for k in 0..row_width {
                let idx = o * row_width + k;
                let v = row_data[idx];
                if v > max {
                    rest = (1.0 + rest) * (max - v).exp();
                    max = v;
                } else {
                    rest += (v - max).exp();
                }
                let want = max + rest.ln_1p();
                if cfg!(miri) {
                    assert!((got_row_lce[idx] - want).abs() <= 1e-5);
                } else {
                    assert_eq!(got_row_lce[idx].to_bits(), want.to_bits());
                }
            }
        }

        // 2. Tile-parallel (`inner > SCAN_COL_TILE`) exact in-place & out-of-place.
        let (outer, width, inner) = if cfg!(miri) {
            (2usize, 4usize, 132usize)
        } else {
            (4usize, 16usize, 300usize)
        };
        let shape = [outer, width, inner];
        let strides = [(width * inner) as i64, inner as i64, 1i64];
        let data: Vec<f32> = (0..outer * width * inner)
            .map(|i| ((i % 41) as f32 - 20.5) * 0.02 + 1.0)
            .collect();
        let x = Owned::f32(&shape, &data);

        let mut exp_sum = data.clone();
        scan(&mut exp_sum, &shape, 1, true, false, 0.0, |a, b| a + b);
        let mut exp_prod = data.clone();
        scan(&mut exp_prod, &shape, 1, false, true, 1.0, |a, b| a * b);

        let mut tile_in_sum = data.clone();
        run_and_assert_native("CumSum tile-parallel in-place", &mut || {
            let base = tile_in_sum.as_mut_ptr();
            let iv = TensorView::new(
                DevicePtr(base.cast_const().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let mut ov = TensorMut::new(
                DevicePtrMut(base.cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            CumSumKernel {
                exclusive: true,
                reverse: false,
            }
            .execute(&[iv, ax1.view()], std::slice::from_mut(&mut ov))
            .unwrap();
        });
        assert_eq!(tile_in_sum, exp_sum);

        let mut tile_in_prod = data.clone();
        run_and_assert_native("CumProd tile-parallel in-place", &mut || {
            let base = tile_in_prod.as_mut_ptr();
            let iv = TensorView::new(
                DevicePtr(base.cast_const().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let mut ov = TensorMut::new(
                DevicePtrMut(base.cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            CumProdKernel {
                exclusive: false,
                reverse: true,
            }
            .execute(&[iv, ax1.view()], std::slice::from_mut(&mut ov))
            .unwrap();
        });
        assert_eq!(tile_in_prod, exp_prod);

        let mut tile_lce = Owned::zeros_f32(&shape);
        run_and_assert_native("LogCumSumExp tile-parallel", &mut || {
            LogCumSumExpKernel(Math::LogCumSumExp { axis: 1 })
                .execute(&[x.view()], &mut [tile_lce.view_mut()])
                .unwrap();
        });
        let got_tile_lce = tile_lce.to_f32();
        for o in 0..outer {
            for col in 0..inner {
                let mut max = f32::NEG_INFINITY;
                let mut rest = 0.0f32;
                for k in 0..width {
                    let idx = (o * width + k) * inner + col;
                    let v = data[idx];
                    if v > max {
                        rest = (1.0 + rest) * (max - v).exp();
                        max = v;
                    } else {
                        rest += (v - max).exp();
                    }
                    let want = max + rest.ln_1p();
                    if cfg!(miri) {
                        assert!((got_tile_lce[idx] - want).abs() <= 1e-5);
                    } else {
                        assert_eq!(got_tile_lce[idx].to_bits(), want.to_bits());
                    }
                }
            }
        }
    }
}
