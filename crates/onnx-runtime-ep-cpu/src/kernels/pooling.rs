//! N-D spatial pooling kernels.

use std::borrow::Cow;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::{check_arity, outputs_actually_overlap, outputs_may_overlap};
use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed,
    to_dense_f32_widen, validate_host_output, write_dense,
};
use crate::strided::{next_index, numel};

const MIN_PARALLEL_POOL_WORK: usize = if cfg!(miri) { 64 } else { 16 * 1024 };
const POOL_TASK_WORK_ITEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };

#[cfg(test)]
static PARALLEL_POOL_NATIVE_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_parallel_pool_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if matches!(backend, crate::task_runtime::Backend::Native) {
        PARALLEL_POOL_NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

/// Dispatch counter for the BNNS pooling fast path (macOS/iOS).
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub static POOL_BNNS_TEST_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Dispatch counter for the scalar fallback path.
pub static POOL_SCALAR_TEST_HITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[derive(Clone, Copy)]
enum AutoPad {
    NotSet,
    SameUpper,
    SameLower,
    Valid,
}

#[derive(Clone)]
struct PoolParams {
    kernel: Vec<usize>,
    strides: Vec<usize>,
    dilations: Vec<usize>,
    pads: Vec<usize>,
}

impl PoolParams {
    fn output_shape(
        &self,
        spatial: &[usize],
        auto_pad: AutoPad,
        ceil_mode: bool,
    ) -> Result<(Vec<usize>, Vec<usize>)> {
        let dims = spatial.len();
        let mut output = Vec::with_capacity(dims);
        let mut pads = self.pads.clone();
        for axis in 0..dims {
            let sp = spatial[axis] as i128;
            let stride = self.strides[axis] as i128;
            let dilation = self.dilations[axis] as i128;
            let kernel = self.kernel[axis] as i128;
            let effective = dilation
                .checked_mul(kernel - 1)
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "Pool: effective kernel size overflows on spatial axis {axis}"
                    ))
                })?;
            let (begin, end, out) = match auto_pad {
                AutoPad::SameUpper | AutoPad::SameLower => {
                    let out = spatial[axis].div_ceil(self.strides[axis]);
                    let needed = (out.saturating_sub(1) as i128)
                        .checked_mul(stride)
                        .and_then(|v| v.checked_add(effective))
                        .ok_or_else(|| {
                            EpError::KernelFailed(format!(
                                "Pool: SAME padding geometry overflows on spatial axis {axis}"
                            ))
                        })?;
                    let total = (needed - sp).max(0);
                    let begin_i = if matches!(auto_pad, AutoPad::SameUpper) {
                        total / 2
                    } else {
                        total - total / 2
                    };
                    let end_i = total - begin_i;
                    let begin = usize::try_from(begin_i).map_err(|_| {
                        EpError::KernelFailed(format!(
                            "Pool: SAME begin pad overflows usize on spatial axis {axis}"
                        ))
                    })?;
                    let end = usize::try_from(end_i).map_err(|_| {
                        EpError::KernelFailed(format!(
                            "Pool: SAME end pad overflows usize on spatial axis {axis}"
                        ))
                    })?;
                    (begin, end, out)
                }
                AutoPad::Valid => {
                    let out_i = ((sp - effective) / stride + 1).max(0);
                    let out = usize::try_from(out_i).map_err(|_| {
                        EpError::KernelFailed(format!(
                            "Pool: VALID output dimension overflows usize on spatial axis {axis}"
                        ))
                    })?;
                    (0, 0, out)
                }
                AutoPad::NotSet => {
                    let p_begin = pads[axis] as i128;
                    let p_end = pads[axis + dims] as i128;
                    let numerator = sp + p_begin + p_end - effective;
                    let mut out_i = (numerator.div_euclid(stride)
                        + i128::from(ceil_mode && numerator.rem_euclid(stride) != 0)
                        + 1)
                    .max(0);
                    if ceil_mode && out_i > 0 && (out_i - 1) * stride >= sp + p_begin {
                        out_i -= 1;
                    }
                    let out = usize::try_from(out_i).map_err(|_| {
                        EpError::KernelFailed(format!(
                            "Pool: output dimension overflows usize on spatial axis {axis}"
                        ))
                    })?;
                    (pads[axis], pads[axis + dims], out)
                }
            };
            pads[axis] = begin;
            pads[axis + dims] = end;
            output.push(out);
        }
        Ok((output, pads))
    }
}

fn auto_pad(node: &Node) -> Result<AutoPad> {
    match node.attr("auto_pad").and_then(Attribute::as_str) {
        None | Some("NOTSET") => Ok(AutoPad::NotSet),
        Some("SAME_UPPER") => Ok(AutoPad::SameUpper),
        Some("SAME_LOWER") => Ok(AutoPad::SameLower),
        Some("VALID") => Ok(AutoPad::Valid),
        Some(value) => Err(EpError::KernelFailed(format!(
            "Pool: unsupported auto_pad {value:?}"
        ))),
    }
}

fn positive_attrs(node: &Node, name: &str, dims: usize, default: usize) -> Result<Vec<usize>> {
    let values = node
        .attr(name)
        .and_then(Attribute::as_ints)
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![default as i64; dims]);
    if values.len() != dims || values.iter().any(|&v| v <= 0) {
        return Err(EpError::KernelFailed(format!(
            "Pool: {name} must contain {dims} positive values"
        )));
    }
    Ok(values.into_iter().map(|v| v as usize).collect())
}

fn pool_params(node: &Node, dims: usize) -> Result<(PoolParams, AutoPad, bool)> {
    let kernel = node
        .attr("kernel_shape")
        .and_then(Attribute::as_ints)
        .ok_or_else(|| EpError::KernelFailed("Pool: kernel_shape is required".into()))?;
    if kernel.len() != dims || kernel.iter().any(|&v| v <= 0) {
        return Err(EpError::KernelFailed(format!(
            "Pool: kernel_shape must contain {dims} positive values"
        )));
    }
    let pads = node
        .attr("pads")
        .and_then(Attribute::as_ints)
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![0; dims * 2]);
    if pads.len() != dims * 2 || pads.iter().any(|&v| v < 0) {
        return Err(EpError::KernelFailed(format!(
            "Pool: pads must contain {dims} * 2 non-negative values"
        )));
    }
    Ok((
        PoolParams {
            kernel: kernel.iter().map(|&v| v as usize).collect(),
            strides: positive_attrs(node, "strides", dims, 1)?,
            dilations: positive_attrs(node, "dilations", dims, 1)?,
            pads: pads.into_iter().map(|v| v as usize).collect(),
        },
        auto_pad(node)?,
        node.attr("ceil_mode")
            .and_then(Attribute::as_int)
            .unwrap_or(0)
            != 0,
    ))
}

#[cfg(test)]
fn coordinates(mut index: usize, shape: &[usize]) -> Vec<usize> {
    let mut coords = vec![0; shape.len()];
    for axis in (0..shape.len()).rev() {
        coords[axis] = index % shape[axis];
        index /= shape[axis];
    }
    coords
}

fn spatial_index(coords: &[usize], shape: &[usize], storage_order: bool) -> usize {
    if storage_order {
        let mut stride = 1;
        let mut index = 0;
        for (&coord, &dim) in coords.iter().zip(shape) {
            index += coord * stride;
            stride *= dim;
        }
        index
    } else {
        coords
            .iter()
            .zip(shape)
            .fold(0, |index, (&coord, &dim)| index * dim + coord)
    }
}

enum PoolKind {
    Average { include_pad: bool },
    Lp { p: i32 },
    Max { storage_order: bool },
}

pub struct PoolKernel {
    params: PoolParams,
    auto_pad: AutoPad,
    ceil_mode: bool,
    kind: PoolKind,
}

trait PoolScalar:
    Copy + Send + Sync + PartialOrd + std::ops::AddAssign + std::ops::Div<Output = Self>
{
    const ZERO: Self;
    const NEG_ZERO: Self;
    const NEG_INFINITY: Self;
    fn from_count(count: usize) -> Self;
    fn lp_power(self, p: i32) -> Self;
    fn lp_root(self, p: i32) -> Self;
    fn fmax(self, other: Self) -> Self;
    fn is_nan_val(self) -> bool;
}

macro_rules! impl_pool_scalar {
    ($t:ty) => {
        impl PoolScalar for $t {
            const ZERO: Self = 0.0;
            const NEG_ZERO: Self = -0.0;
            const NEG_INFINITY: Self = <$t>::NEG_INFINITY;
            #[inline]
            fn from_count(count: usize) -> Self {
                count as Self
            }
            #[inline]
            fn lp_power(self, p: i32) -> Self {
                if p == 1 {
                    self.abs()
                } else {
                    self.abs().powi(p)
                }
            }
            #[inline]
            fn lp_root(self, p: i32) -> Self {
                if p == 1 {
                    self
                } else {
                    self.powf(1.0 / p as Self)
                }
            }
            #[inline]
            fn fmax(self, other: Self) -> Self {
                self.max(other)
            }
            #[inline]
            fn is_nan_val(self) -> bool {
                self.is_nan()
            }
        }
    };
}
impl_pool_scalar!(f32);
impl_pool_scalar!(f64);

pub struct AveragePoolFactory;
pub struct LpPoolFactory;
pub struct MaxPoolFactory;

impl KernelFactory for AveragePoolFactory {
    fn create(&self, node: &Node, shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let dims = shapes
            .first()
            .ok_or_else(|| EpError::KernelFailed("AveragePool: missing input shape".into()))?
            .len()
            .checked_sub(2)
            .ok_or_else(|| {
                EpError::KernelFailed("AveragePool: input must have rank >= 3".into())
            })?;
        let (mut params, mut auto_pad, ceil_mode) = pool_params(node, dims)?;
        if matches!(auto_pad, AutoPad::Valid) {
            // ONNX shape inference resolves VALID to zero pads before
            // applying AveragePool's ceil_mode.
            params.pads.fill(0);
            auto_pad = AutoPad::NotSet;
        }
        Ok(Box::new(PoolKernel {
            params,
            auto_pad,
            ceil_mode,
            kind: PoolKind::Average {
                include_pad: node
                    .attr("count_include_pad")
                    .and_then(Attribute::as_int)
                    .unwrap_or(0)
                    != 0,
            },
        }))
    }
}

impl KernelFactory for LpPoolFactory {
    fn create(&self, node: &Node, shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let dims = shapes
            .first()
            .ok_or_else(|| EpError::KernelFailed("LpPool: missing input shape".into()))?
            .len()
            .checked_sub(2)
            .ok_or_else(|| EpError::KernelFailed("LpPool: input must have rank >= 3".into()))?;
        let p = node
            .attr("p")
            .map_or(Some(2), Attribute::as_int)
            .unwrap_or(0);
        if p <= 0 || p > i32::MAX as i64 {
            return Err(EpError::KernelFailed(
                "LpPool: p must be a positive 32-bit integer".into(),
            ));
        }
        let (mut params, mut auto_pad, ceil_mode) = pool_params(node, dims)?;
        if matches!(auto_pad, AutoPad::Valid) {
            params.pads.fill(0);
            auto_pad = AutoPad::NotSet;
        }
        Ok(Box::new(PoolKernel {
            params,
            auto_pad,
            ceil_mode,
            kind: PoolKind::Lp { p: p as i32 },
        }))
    }
}

impl KernelFactory for MaxPoolFactory {
    fn create(&self, node: &Node, shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let dims = shapes
            .first()
            .ok_or_else(|| EpError::KernelFailed("MaxPool: missing input shape".into()))?
            .len()
            .checked_sub(2)
            .ok_or_else(|| EpError::KernelFailed("MaxPool: input must have rank >= 3".into()))?;
        let (params, auto_pad, ceil_mode) = pool_params(node, dims)?;
        Ok(Box::new(PoolKernel {
            params,
            auto_pad,
            ceil_mode,
            kind: PoolKind::Max {
                storage_order: node
                    .attr("storage_order")
                    .and_then(Attribute::as_int)
                    .unwrap_or(0)
                    != 0,
            },
        }))
    }
}

impl PoolKernel {
    /// Compute one `(n, c)` spatial channel in 2D without heap coordinate buffers.
    #[allow(clippy::too_many_arguments)]
    fn pool_channel_2d<T, OutT>(
        &self,
        x: &[T],
        nc: usize,
        ih: usize,
        iw: usize,
        oh: usize,
        ow: usize,
        pads: &[usize],
        val_dst: &mut [MaybeUninit<OutT>],
        mut idx_dst: Option<&mut [MaybeUninit<i64>]>,
        narrow: impl Copy + Fn(T) -> OutT,
    ) where
        T: PoolScalar,
    {
        let kh = self.params.kernel[0];
        let kw = self.params.kernel[1];
        let sh = self.params.strides[0] as i128;
        let sw = self.params.strides[1] as i128;
        let dh = self.params.dilations[0] as i128;
        let dw = self.params.dilations[1] as i128;
        let pad_h = pads[0] as i128;
        let pad_w = pads[1] as i128;
        let ih_i = ih as i128;
        let iw_i = iw as i128;
        let kernel_size = kh * kw;
        let spatial_size = ih * iw;
        let nc_base = nc * spatial_size;
        let x_ch = &x[nc_base..nc_base + spatial_size];

        for out_y in 0..oh {
            let h_start = (out_y as i128) * sh - pad_h;
            let row_off = out_y * ow;
            for out_x in 0..ow {
                let w_start = (out_x as i128) * sw - pad_w;
                let mut sum = T::ZERO;
                let mut count = 0usize;
                let mut maximum = T::NEG_INFINITY;
                let mut has_max = false;
                let mut maximum_index = 0usize;

                for ky in 0..kh {
                    let iy = h_start + (ky as i128) * dh;
                    if iy < 0 || iy >= ih_i {
                        continue;
                    }
                    let iy_u = iy as usize;
                    let row_in = iy_u * iw;
                    for kx in 0..kw {
                        let ix = w_start + (kx as i128) * dw;
                        if ix < 0 || ix >= iw_i {
                            continue;
                        }
                        let ix_u = ix as usize;
                        let value = x_ch[row_in + ix_u];
                        match self.kind {
                            PoolKind::Average { .. } => {
                                sum += value;
                                count += 1;
                            }
                            PoolKind::Lp { p } => {
                                sum += value.lp_power(p);
                                count += 1;
                            }
                            PoolKind::Max { storage_order } => {
                                if (!has_max && !value.is_nan_val()) || value > maximum {
                                    maximum = value;
                                    has_max = true;
                                    if idx_dst.is_some() {
                                        let sp_idx = if storage_order {
                                            ix_u * ih + iy_u
                                        } else {
                                            row_in + ix_u
                                        };
                                        maximum_index = nc_base + sp_idx;
                                    }
                                }
                            }
                        }
                    }
                }

                let dst_slot = row_off + out_x;
                match self.kind {
                    PoolKind::Average { include_pad } => {
                        let divisor = if include_pad { kernel_size } else { count };
                        let out_val = if divisor == 0 {
                            T::ZERO
                        } else {
                            sum / T::from_count(divisor)
                        };
                        val_dst[dst_slot].write(narrow(out_val));
                    }
                    PoolKind::Lp { p } => {
                        let out_val = if count == 0 { T::ZERO } else { sum.lp_root(p) };
                        val_dst[dst_slot].write(narrow(out_val));
                    }
                    PoolKind::Max { .. } => {
                        val_dst[dst_slot].write(narrow(maximum));
                        if let Some(ref mut idxs) = idx_dst {
                            idxs[dst_slot].write(maximum_index as i64);
                        }
                    }
                }
            }
        }
    }

    /// Compute one `(n, c)` spatial channel for arbitrary N-D pooling.
    #[allow(clippy::too_many_arguments)]
    fn pool_channel_nd<T, OutT>(
        &self,
        x: &[T],
        nc: usize,
        spatial: &[usize],
        output_spatial: &[usize],
        pads: &[usize],
        spatial_size: usize,
        output_size: usize,
        kernel_size: usize,
        val_dst: &mut [MaybeUninit<OutT>],
        mut idx_dst: Option<&mut [MaybeUninit<i64>]>,
        narrow: impl Copy + Fn(T) -> OutT,
        out_coords: &mut [usize],
        starts: &mut [i128],
        kernel_coords: &mut [usize],
        input_coords: &mut [usize],
    ) where
        T: PoolScalar,
    {
        out_coords.fill(0);
        let nc_base = nc * spatial_size;
        for out_flat in 0..output_size {
            for (axis, start) in starts.iter_mut().enumerate() {
                *start = (out_coords[axis] as i128) * (self.params.strides[axis] as i128)
                    - (pads[axis] as i128);
            }
            let mut sum = T::ZERO;
            let mut count = 0usize;
            let mut maximum = T::NEG_INFINITY;
            let mut has_max = false;
            let mut maximum_index = 0usize;
            kernel_coords.fill(0);
            for _ in 0..kernel_size {
                let mut in_bounds = true;
                for axis in 0..spatial.len() {
                    let coordinate = starts[axis]
                        + (kernel_coords[axis] as i128) * (self.params.dilations[axis] as i128);
                    if coordinate < 0 || coordinate >= spatial[axis] as i128 {
                        in_bounds = false;
                        break;
                    }
                    input_coords[axis] = coordinate as usize;
                }
                // Advance even for padding-only samples, preserving the row-major
                // order of floating-point accumulation and ties.
                next_index(&self.params.kernel, kernel_coords);
                if !in_bounds {
                    continue;
                }
                let index = nc_base + spatial_index(input_coords, spatial, false);
                let value = x[index];
                match self.kind {
                    PoolKind::Average { .. } => {
                        sum += value;
                        count += 1;
                    }
                    PoolKind::Lp { p } => {
                        sum += value.lp_power(p);
                        count += 1;
                    }
                    PoolKind::Max { storage_order } => {
                        if (!has_max && !value.is_nan_val()) || value > maximum {
                            maximum = value;
                            has_max = true;
                            if idx_dst.is_some() {
                                maximum_index =
                                    nc_base + spatial_index(input_coords, spatial, storage_order);
                            }
                        }
                    }
                }
            }
            match self.kind {
                PoolKind::Average { include_pad } => {
                    let divisor = if include_pad { kernel_size } else { count };
                    let out_val = if divisor == 0 {
                        T::ZERO
                    } else {
                        sum / T::from_count(divisor)
                    };
                    val_dst[out_flat].write(narrow(out_val));
                }
                PoolKind::Lp { p } => {
                    let out_val = if count == 0 { T::ZERO } else { sum.lp_root(p) };
                    val_dst[out_flat].write(narrow(out_val));
                }
                PoolKind::Max { .. } => {
                    val_dst[out_flat].write(narrow(maximum));
                    if let Some(ref mut idxs) = idx_dst {
                        idxs[out_flat].write(maximum_index as i64);
                    }
                }
            }
            if out_flat + 1 < output_size {
                next_index(output_spatial, out_coords);
            }
        }
    }

    /// Walk the validated dense input into uninitialized value (and optional
    /// index) buffers, dispatching across `(N, C)` channels in parallel when
    /// work exceeds [`MIN_PARALLEL_POOL_WORK`].
    ///
    /// # Safety
    /// `val_dst` must point to `nc_total * output_size` writable `MaybeUninit<OutT>`
    /// slots, and `idx_dst` (when `Some`) must point to `nc_total * output_size`
    /// writable `MaybeUninit<i64>` slots disjoint from `val_dst` and `x`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn pool_into_raw<T, OutT>(
        &self,
        x: &[T],
        x_shape: &[usize],
        output_spatial: &[usize],
        pads: &[usize],
        val_dst: *mut MaybeUninit<OutT>,
        idx_dst: Option<*mut MaybeUninit<i64>>,
        narrow: impl Copy + Fn(T) -> OutT + Sync,
    ) where
        T: PoolScalar,
        OutT: Send + Sync,
    {
        let spatial = &x_shape[2..];
        let nc_total = x_shape[0] * x_shape[1];
        let output_size = onnx_runtime_ir::checked_numel(output_spatial).unwrap_or(0);
        if nc_total == 0 || output_size == 0 {
            return;
        }
        let spatial_size = numel(spatial);
        let kernel_size = numel(&self.params.kernel);
        let total_work = nc_total
            .saturating_mul(output_size)
            .saturating_mul(kernel_size.max(1));

        let run_range = |start_nc: usize,
                         end_nc: usize,
                         vp: *mut MaybeUninit<OutT>,
                         ip: Option<*mut MaybeUninit<i64>>| {
            if spatial.len() == 2 {
                let (ih, iw) = (spatial[0], spatial[1]);
                let (oh, ow) = (output_spatial[0], output_spatial[1]);
                for nc in start_nc..end_nc {
                    let off = nc * output_size;
                    // SAFETY: each worker owns disjoint `[start_nc..end_nc]` channels.
                    let val_slice = unsafe { std::slice::from_raw_parts_mut(vp.add(off), output_size) };
                    let idx_slice = ip.map(|p| unsafe {
                        std::slice::from_raw_parts_mut(p.add(off), output_size)
                    });
                    self.pool_channel_2d(x, nc, ih, iw, oh, ow, pads, val_slice, idx_slice, narrow);
                }
            } else {
                let mut out_coords = vec![0; spatial.len()];
                let mut starts = vec![0i128; spatial.len()];
                let mut kernel_coords = vec![0; spatial.len()];
                let mut input_coords = vec![0; spatial.len()];
                for nc in start_nc..end_nc {
                    let off = nc * output_size;
                    // SAFETY: each worker owns disjoint `[start_nc..end_nc]` channels.
                    let val_slice = unsafe { std::slice::from_raw_parts_mut(vp.add(off), output_size) };
                    let idx_slice = ip.map(|p| unsafe {
                        std::slice::from_raw_parts_mut(p.add(off), output_size)
                    });
                    self.pool_channel_nd(
                        x,
                        nc,
                        spatial,
                        output_spatial,
                        pads,
                        spatial_size,
                        output_size,
                        kernel_size,
                        val_slice,
                        idx_slice,
                        narrow,
                        &mut out_coords,
                        &mut starts,
                        &mut kernel_coords,
                        &mut input_coords,
                    );
                }
            }
        };

        if nc_total >= 2
            && total_work >= MIN_PARALLEL_POOL_WORK
            && crate::task_runtime::caller_has_standard_fp_mode()
        {
            let work_per_nc = output_size.saturating_mul(kernel_size.max(1)).max(1);
            let min_nc = (POOL_TASK_WORK_ITEMS / work_per_nc).clamp(1, nc_total);
            if nc_total / min_nc >= 2 {
                let val_sync = crate::strided::SyncMutPtr(val_dst);
                let idx_sync = idx_dst.map(crate::strided::SyncMutPtr);
                let backend = crate::task_runtime::for_each_range(nc_total, min_nc, |start, end| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    run_range(start, end, val_sync.as_ptr(), idx_sync.map(|p| p.as_ptr()));
                });
                record_parallel_pool_dispatch(backend);
                return;
            }
        }
        run_range(0, nc_total, val_dst, idx_dst);
    }

    #[cfg(test)]
    fn pool_dense<T: PoolScalar>(
        &self,
        x: &[T],
        x_shape: &[usize],
        output_spatial: &[usize],
        pads: &[usize],
        indices_requested: bool,
    ) -> (Vec<T>, Vec<i64>) {
        let output_size = onnx_runtime_ir::checked_numel(output_spatial).unwrap_or(0);
        let elements = x_shape[0] * x_shape[1] * output_size;
        if elements == 0 {
            return (Vec::new(), Vec::new());
        }
        let mut values = Vec::<T>::with_capacity(elements);
        let mut indices = if indices_requested {
            Vec::<i64>::with_capacity(elements)
        } else {
            Vec::new()
        };
        let idx_ptr = indices_requested.then(|| indices.spare_capacity_mut().as_mut_ptr());
        // SAFETY: both spare capacities cover `elements` uninitialized slots.
        unsafe {
            self.pool_into_raw(
                x,
                x_shape,
                output_spatial,
                pads,
                values.spare_capacity_mut().as_mut_ptr(),
                idx_ptr,
                |v| v,
            );
            values.set_len(elements);
            if indices_requested {
                indices.set_len(elements);
            }
        }
        (values, indices)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_typed<T, OutT>(
        &self,
        input: &TensorView,
        outputs: &mut [TensorMut],
        output_spatial: &[usize],
        pads: &[usize],
        out_len: usize,
        force_stage_outputs: bool,
        load_input: impl for<'a> FnOnce(&'a TensorView<'_>) -> Result<Cow<'a, [T]>>,
        narrow: impl Copy + Fn(T) -> OutT + Sync,
    ) -> Result<()>
    where
        T: PoolScalar,
        OutT: NumericElem + Copy + Send + Sync,
    {
        let has_idx = outputs.len() == 2;
        let mut owned_vals: Vec<MaybeUninit<OutT>> = Vec::new();
        let mut owned_idxs: Vec<MaybeUninit<i64>> = Vec::new();
        let val_direct;
        let idx_direct;
        {
            // Keep `x_cow` strictly scoped inside this block (never passed by
            // value as a function argument) so Stacked Borrows does not keep an
            // argument protector alive when staged outputs write into aliased
            // input/output storage.
            let x_cow = load_input(input)?;
            let src_range = match &x_cow {
                Cow::Borrowed(slice) => Some(slice_byte_range(slice)),
                Cow::Owned(_) => None,
            };
            val_direct = !force_stage_outputs
                && output_direct_write_eligible_typed::<OutT>(
                    &outputs[0],
                    out_len,
                    src_range.as_slice(),
                );
            idx_direct = has_idx
                && !force_stage_outputs
                && output_direct_write_eligible_typed::<i64>(
                    &outputs[1],
                    out_len,
                    src_range.as_slice(),
                );

            if !val_direct {
                owned_vals.try_reserve_exact(out_len).map_err(|_| {
                    EpError::KernelFailed(format!(
                        "Pool: failed to allocate {out_len} output elements; reduce tensor dimensions"
                    ))
                })?;
                owned_vals.resize_with(out_len, MaybeUninit::uninit);
            }
            if has_idx && !idx_direct {
                owned_idxs.try_reserve_exact(out_len).map_err(|_| {
                    EpError::KernelFailed(format!(
                        "MaxPool: failed to allocate {out_len} index elements; reduce tensor dimensions"
                    ))
                })?;
                owned_idxs.resize_with(out_len, MaybeUninit::uninit);
            }

            let val_dst = if val_direct {
                outputs[0].data_ptr_mut::<MaybeUninit<OutT>>()
            } else {
                owned_vals.as_mut_ptr()
            };
            let idx_dst = if !has_idx {
                None
            } else if idx_direct {
                Some(outputs[1].data_ptr_mut::<MaybeUninit<i64>>())
            } else {
                Some(owned_idxs.as_mut_ptr())
            };

            // SAFETY: `val_dst` and `idx_dst` point to disjoint, aligned, writable
            // regions of `out_len` elements each, disjoint from `x_cow`.
            unsafe {
                self.pool_into_raw(
                    &x_cow,
                    input.shape,
                    output_spatial,
                    pads,
                    val_dst,
                    idx_dst,
                    narrow,
                );
            }
        }

        if !val_direct {
            // SAFETY: `pool_into_raw` initialized every slot in `0..out_len`.
            let vals =
                unsafe { std::slice::from_raw_parts(owned_vals.as_ptr().cast::<OutT>(), out_len) };
            write_dense(&mut outputs[0], vals)?;
        }
        if has_idx && !idx_direct {
            // SAFETY: `pool_into_raw` initialized every slot in `0..out_len`.
            let idxs =
                unsafe { std::slice::from_raw_parts(owned_idxs.as_ptr().cast::<i64>(), out_len) };
            write_dense(&mut outputs[1], idxs)?;
        }
        Ok(())
    }
}

impl Kernel for PoolKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Pool", inputs, outputs, 1, 1, 1)?;
        inputs[0].validate()?;
        if !inputs[0].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Pool: input 0 is on non-host device {:?}; transfer it to CPU first",
                    inputs[0].device
                ),
            });
        }
        if outputs.len() > 2 {
            return Err(EpError::KernelFailed(
                "MaxPool: supports at most two outputs".into(),
            ));
        }
        if matches!(self.kind, PoolKind::Average { .. } | PoolKind::Lp { .. }) && outputs.len() != 1
        {
            return Err(EpError::KernelFailed(
                "AveragePool and LpPool have exactly one output".into(),
            ));
        }
        validate_host_output("Pool", &outputs[0])?;
        if outputs.len() == 2 {
            validate_host_output("MaxPool", &outputs[1])?;
        }
        if inputs[0].dtype != outputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "Pool: output Y must match input X dtype {:?}, got {:?}",
                inputs[0].dtype, outputs[0].dtype
            )));
        }
        if !matches!(
            inputs[0].dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
        ) {
            return Err(EpError::KernelFailed(format!(
                "Pool: unsupported dtype {:?}; expected Float16, BFloat16, Float32, or Float64",
                inputs[0].dtype
            )));
        }
        let x_shape = inputs[0].shape;
        if x_shape.len() < 3 {
            return Err(EpError::KernelFailed(
                "Pool: input must have rank >= 3".into(),
            ));
        }
        let spatial = &x_shape[2..];
        let (output_spatial, pads) =
            self.params
                .output_shape(spatial, self.auto_pad, self.ceil_mode)?;
        let expected = [x_shape[0], x_shape[1]]
            .into_iter()
            .chain(output_spatial.iter().copied())
            .collect::<Vec<_>>();
        if outputs[0].shape != expected {
            return Err(EpError::KernelFailed(format!(
                "Pool: output shape {:?} does not match expected {expected:?}",
                outputs[0].shape
            )));
        }
        if outputs.len() == 2
            && (outputs[1].dtype != DataType::Int64 || outputs[1].shape != expected)
        {
            return Err(EpError::KernelFailed(
                "MaxPool: Indices must be an Int64 tensor with the output shape".into(),
            ));
        }
        if expected.contains(&0) {
            return Ok(());
        }
        let out_len = onnx_runtime_ir::checked_numel(&expected).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Pool: output shape {expected:?} overflows element count"
            ))
        })?;

        let outputs_span_intersect = outputs.len() == 2 && outputs_may_overlap(&outputs[0], &outputs[1]);
        if outputs_span_intersect && outputs_actually_overlap(&outputs[0], &outputs[1]) {
            return Err(EpError::InvalidTensorView {
                reason: "MaxPool: values output 0 and indices output 1 alias overlapping memory; bind disjoint output buffers".into(),
            });
        }

        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
        if try_bnns_pool(self, inputs, outputs, &expected, &pads)? {
            POOL_BNNS_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
        POOL_SCALAR_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        match inputs[0].dtype {
            DataType::Float64 => self.execute_typed::<f64, f64>(
                &inputs[0],
                outputs,
                &output_spatial,
                &pads,
                out_len,
                outputs_span_intersect,
                |v| to_dense_borrowed::<f64>("Pool", v),
                |v| v,
            ),
            DataType::Float32 => self.execute_typed::<f32, f32>(
                &inputs[0],
                outputs,
                &output_spatial,
                &pads,
                out_len,
                outputs_span_intersect,
                |v| to_dense_borrowed::<f32>("Pool", v),
                |v| v,
            ),
            DataType::Float16 => self.execute_typed::<f32, half::f16>(
                &inputs[0],
                outputs,
                &output_spatial,
                &pads,
                out_len,
                outputs_span_intersect,
                |v| to_dense_f32_widen("Pool", v),
                half::f16::from_f32,
            ),
            DataType::BFloat16 => self.execute_typed::<f32, half::bf16>(
                &inputs[0],
                outputs,
                &output_spatial,
                &pads,
                out_len,
                outputs_span_intersect,
                |v| to_dense_f32_widen("Pool", v),
                half::bf16::from_f32,
            ),
            _ => unreachable!("dtype validated above"),
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

pub struct GlobalPoolKernel {
    kind: GlobalPoolKind,
}

pub struct GlobalAveragePoolFactory;
pub struct GlobalLpPoolFactory;
pub struct GlobalMaxPoolFactory;

enum GlobalPoolKind {
    Average,
    Lp(i32),
    Max,
}

impl KernelFactory for GlobalAveragePoolFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(GlobalPoolKernel {
            kind: GlobalPoolKind::Average,
        }))
    }
}

impl KernelFactory for GlobalLpPoolFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let p = node.attr("p").and_then(Attribute::as_int).unwrap_or(2);
        if p <= 0 || p > i32::MAX as i64 {
            return Err(EpError::KernelFailed(
                "GlobalLpPool: p must be a positive 32-bit integer".into(),
            ));
        }
        Ok(Box::new(GlobalPoolKernel {
            kind: GlobalPoolKind::Lp(p as i32),
        }))
    }
}

impl KernelFactory for GlobalMaxPoolFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(GlobalPoolKernel {
            kind: GlobalPoolKind::Max,
        }))
    }
}

impl GlobalPoolKernel {
    fn reduce_channel<T: PoolScalar>(&self, input: &[T]) -> T {
        let spatial_size = input.len();
        match self.kind {
            GlobalPoolKind::Max => input.iter().copied().fold(T::NEG_INFINITY, T::fmax),
            GlobalPoolKind::Average if spatial_size != 0 => {
                // Seed with `-0.0` (matching `Iterator::sum::<f32/f64>`) so an
                // all-negative-zero channel preserves its `-0.0` sign bit.
                let mut sum = T::NEG_ZERO;
                for &v in input {
                    sum += v;
                }
                sum / T::from_count(spatial_size)
            }
            GlobalPoolKind::Lp(p) if spatial_size != 0 => {
                let mut sum = T::ZERO;
                for &v in input {
                    sum += v.lp_power(p);
                }
                sum.lp_root(p)
            }
            GlobalPoolKind::Average | GlobalPoolKind::Lp(_) => T::ZERO,
        }
    }

    fn execute_typed<T, OutT>(
        &self,
        input: &TensorView,
        output: &mut TensorMut,
        nc_total: usize,
        spatial_size: usize,
        load_input: impl for<'a> FnOnce(&'a TensorView<'_>) -> Result<Cow<'a, [T]>>,
        narrow: impl Copy + Fn(T) -> OutT + Sync,
    ) -> Result<()>
    where
        T: PoolScalar,
        OutT: NumericElem + Copy + Send + Sync,
    {
        let mut staged: Vec<OutT> = Vec::new();
        let direct;
        {
            // Keep `x_cow` strictly scoped inside this block so Stacked Borrows
            // does not retain a function-argument protector during staged writeback.
            let x_cow = load_input(input)?;
            let src_range = match &x_cow {
                Cow::Borrowed(slice) => Some(slice_byte_range(slice)),
                Cow::Owned(_) => None,
            };
            direct =
                output_direct_write_eligible_typed::<OutT>(output, nc_total, src_range.as_slice());

            let fill = |dst: &mut [MaybeUninit<OutT>]| {
                let x: &[T] = &x_cow;
                let total_work = nc_total.saturating_mul(spatial_size.max(1));
                if nc_total >= 2
                    && total_work >= MIN_PARALLEL_POOL_WORK
                    && crate::task_runtime::caller_has_standard_fp_mode()
                {
                    let min_nc = (POOL_TASK_WORK_ITEMS / spatial_size.max(1)).clamp(1, nc_total);
                    if nc_total / min_nc >= 2 {
                        let backend = crate::task_runtime::chunk_runs_mut(
                            dst,
                            1,
                            min_nc,
                            |start_nc, run| {
                                let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                                for (local_nc, slot) in run.iter_mut().enumerate() {
                                    let nc = start_nc + local_nc;
                                    let slice = &x[nc * spatial_size..(nc + 1) * spatial_size];
                                    slot.write(narrow(self.reduce_channel(slice)));
                                }
                            },
                        );
                        record_parallel_pool_dispatch(backend);
                        return;
                    }
                }
                for (nc, slot) in dst.iter_mut().enumerate() {
                    let slice = &x[nc * spatial_size..(nc + 1) * spatial_size];
                    slot.write(narrow(self.reduce_channel(slice)));
                }
            };

            if direct {
                // SAFETY: `output_direct_write_eligible_typed` proved aligned,
                // contiguous host storage of `nc_total` `OutT`s disjoint from `x_cow`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        output.data_ptr_mut::<MaybeUninit<OutT>>(),
                        nc_total,
                    )
                };
                fill(dst);
            } else {
                staged.try_reserve_exact(nc_total).map_err(|_| {
                    EpError::KernelFailed(format!(
                        "GlobalPool: failed to allocate {nc_total} output elements; reduce tensor dimensions"
                    ))
                })?;
                fill(&mut staged.spare_capacity_mut()[..nc_total]);
                // SAFETY: `fill` initializes every slot in `0..nc_total`.
                unsafe { staged.set_len(nc_total) };
            }
        }
        if direct {
            return Ok(());
        }
        write_dense(output, &staged)
    }
}

impl Kernel for GlobalPoolKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("GlobalPool", inputs, outputs, 1, 1, 1)?;
        inputs[0].validate()?;
        if !inputs[0].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "GlobalPool: input 0 is on non-host device {:?}; transfer it to CPU first",
                    inputs[0].device
                ),
            });
        }
        validate_host_output("GlobalPool", &outputs[0])?;
        if inputs[0].dtype != outputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "GlobalPool: output Y must match input X dtype {:?}, got {:?}",
                inputs[0].dtype, outputs[0].dtype
            )));
        }
        if !matches!(
            inputs[0].dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
        ) {
            return Err(EpError::KernelFailed(format!(
                "GlobalPool: unsupported dtype {:?}; expected Float16, BFloat16, Float32, or Float64",
                inputs[0].dtype
            )));
        }
        let shape = inputs[0].shape;
        if shape.len() < 3 {
            return Err(EpError::KernelFailed(
                "GlobalPool: input must have rank >= 3".into(),
            ));
        }
        let expected = [shape[0], shape[1]]
            .into_iter()
            .chain(std::iter::repeat_n(1, shape.len() - 2))
            .collect::<Vec<_>>();
        if outputs[0].shape != expected {
            return Err(EpError::KernelFailed(format!(
                "GlobalPool: output shape {:?} does not match expected {expected:?}",
                outputs[0].shape
            )));
        }
        let nc_total = shape[0].checked_mul(shape[1]).ok_or_else(|| {
            EpError::KernelFailed("GlobalPool: batch*channel count overflowed".into())
        })?;
        if nc_total == 0 {
            return Ok(());
        }
        let spatial_size = onnx_runtime_ir::checked_numel(&shape[2..]).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "GlobalPool: spatial shape {:?} overflows element count",
                &shape[2..]
            ))
        })?;

        match inputs[0].dtype {
            DataType::Float64 => self.execute_typed::<f64, f64>(
                &inputs[0],
                &mut outputs[0],
                nc_total,
                spatial_size,
                |v| to_dense_borrowed::<f64>("GlobalPool", v),
                |v| v,
            ),
            DataType::Float32 => self.execute_typed::<f32, f32>(
                &inputs[0],
                &mut outputs[0],
                nc_total,
                spatial_size,
                |v| to_dense_borrowed::<f32>("GlobalPool", v),
                |v| v,
            ),
            DataType::Float16 => self.execute_typed::<f32, half::f16>(
                &inputs[0],
                &mut outputs[0],
                nc_total,
                spatial_size,
                |v| to_dense_f32_widen("GlobalPool", v),
                half::f16::from_f32,
            ),
            DataType::BFloat16 => self.execute_typed::<f32, half::bf16>(
                &inputs[0],
                &mut outputs[0],
                nc_total,
                spatial_size,
                |v| to_dense_f32_widen("GlobalPool", v),
                half::bf16::from_f32,
            ),
            _ => unreachable!("dtype validated above"),
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Apple Silicon fast path: BNNS 2D spatial pooling (macOS/iOS)
// ═══════════════════════════════════════════════════════════════════════════════

/// Attempt BNNS-accelerated 2D spatial pooling for MaxPool and AveragePool.
/// Returns `Ok(true)` when the fast path ran, `Ok(false)` when conditions
/// are not met (rank ≠ 4, non-f32, dilations, LpPool, indices output).
#[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
fn try_bnns_pool(
    kernel: &PoolKernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    expected: &[usize],
    pads: &[usize],
) -> Result<bool> {
    // Only 2D spatial (rank-4 input: N,C,H,W).
    if inputs[0].shape.len() != 4 {
        return Ok(false);
    }
    // Only f32.
    if inputs[0].dtype != DataType::Float32 || outputs[0].dtype != DataType::Float32 {
        return Ok(false);
    }
    // Only max or average; not Lp.
    let bnns_kind = match kernel.kind {
        PoolKind::Max { .. } => BnnsPoolKind::Max,
        PoolKind::Average { .. } => BnnsPoolKind::Average,
        PoolKind::Lp { .. } => return Ok(false),
    };
    // BNNS doesn't support dilated pooling or MaxPool with indices output.
    if kernel.params.dilations.iter().any(|&d| d != 1) {
        return Ok(false);
    }
    if outputs.len() > 1 {
        return Ok(false);
    }
    let x_shape = inputs[0].shape;
    let (batch, channels, ih, iw) = (x_shape[0], x_shape[1], x_shape[2], x_shape[3]);
    let (oh, ow) = (expected[2], expected[3]);
    let (kh, kw) = (kernel.params.kernel[0], kernel.params.kernel[1]);
    let (sh, sw) = (kernel.params.strides[0], kernel.params.strides[1]);
    let (pad_top, pad_left) = (pads[0], pads[1]);
    let (pad_bottom, pad_right) = (pads[2], pads[3]);
    // BNNS's simple pooling layer only accepts symmetric x/y padding and assumes
    // every output window fits inside the symmetrically padded input; asymmetric
    // trailing pads or ceil_mode windows extending past the padded input either
    // leave trailing outputs unwritten or disagree on AveragePool divisors.
    if pad_top != pad_bottom || pad_left != pad_right {
        return Ok(false);
    }
    let window_fits_h = oh == 0
        || (oh - 1)
            .checked_mul(sh)
            .and_then(|s| s.checked_add(kh))
            .zip(ih.checked_add(pad_top).and_then(|v| v.checked_add(pad_bottom)))
            .is_some_and(|(end, bound)| end <= bound);
    let window_fits_w = ow == 0
        || (ow - 1)
            .checked_mul(sw)
            .and_then(|s| s.checked_add(kw))
            .zip(iw.checked_add(pad_left).and_then(|v| v.checked_add(pad_right)))
            .is_some_and(|(end, bound)| end <= bound);
    if !window_fits_h || !window_fits_w {
        return Ok(false);
    }

    let Some(n) = onnx_runtime_ir::checked_numel(expected) else {
        return Ok(false);
    };
    if n == 0 {
        return Ok(false);
    }
    let x = to_dense_f32_widen("Pool", &inputs[0])?;
    crate::dtype::validate_host_output("Pool", &outputs[0])?;
    let x_range = crate::dtype::slice_byte_range(&x);
    if !crate::dtype::output_direct_write_eligible(
        &outputs[0],
        n,
        std::slice::from_ref(&x_range),
    ) {
        return Ok(false);
    }
    // SAFETY: `validate_host_output` + `output_direct_write_eligible` proved
    // `outputs[0]` is a validated, aligned, contiguous, host-accessible Float32
    // buffer of `n` elements disjoint from `x`. Passing the raw pointer directly
    // to BNNS stays sound on uninitialized `HostAllocator` outputs.
    let out_ptr = outputs[0].data_ptr_mut::<f32>();

    bnns_pool_execute(
        bnns_kind, &x, out_ptr, batch, channels, ih, iw, oh, ow, kh, kw, sh, sw, pad_top,
        pad_left, pad_bottom, pad_right,
    )
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
#[derive(Clone, Copy)]
enum BnnsPoolKind {
    Max,
    Average,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
#[allow(clippy::too_many_arguments)]
fn bnns_pool_execute(
    kind: BnnsPoolKind,
    input: &[f32],
    output_ptr: *mut f32,
    batch: usize,
    channels: usize,
    ih: usize,
    iw: usize,
    oh: usize,
    ow: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    pad_bottom: usize,
    pad_right: usize,
) -> Result<bool> {
    use std::ffi::c_void;

    const BNNS_DATA_TYPE_FLOAT32: u32 = 0x10020;
    const BNNS_DATA_LAYOUT_IMAGE_CHW: u32 = 0x30000;

    #[repr(C)]
    struct BNNSNDArrayDescriptor {
        flags: u32,
        layout: u32,
        size: [usize; 8],
        stride: [usize; 8],
        data: *mut c_void,
        data_type: u32,
        _pad0: u32,
        table_data: *mut c_void,
        table_data_type: u32,
        data_scale: f32,
        data_bias: f32,
        _pad1: u32,
    }

    #[repr(C)]
    struct BNNSActivation {
        function: u32,
        alpha: f32,
        beta: f32,
        iscale: i32,
        ioffset: i32,
        ishift: i32,
        iscale_per_channel: *const i32,
        ioffset_per_channel: *const i32,
        ishift_per_channel: *const i32,
    }

    #[repr(C)]
    struct BNNSLayerParametersPooling {
        i_desc: BNNSNDArrayDescriptor,
        o_desc: BNNSNDArrayDescriptor,
        bias: BNNSNDArrayDescriptor,
        activation: BNNSActivation,
        pooling_function: u32,
        k_width: usize,
        k_height: usize,
        x_stride: usize,
        y_stride: usize,
        x_dilation_stride: usize,
        y_dilation_stride: usize,
        x_padding: usize,
        y_padding: usize,
        pad: [usize; 8],
    }

    type BNNSFilter = *mut c_void;
    #[repr(C)]
    struct BNNSFilterParameters {
        _opaque: [u8; 0],
    }

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn BNNSFilterCreateLayerPooling(
            params: *const BNNSLayerParametersPooling,
            filter_params: *const BNNSFilterParameters,
        ) -> BNNSFilter;
        fn BNNSFilterApply(filter: BNNSFilter, input: *const c_void, output: *mut c_void) -> i32;
        fn BNNSFilterDestroy(filter: BNNSFilter);
    }

    fn make_nd(
        layout: u32,
        sz: &[usize],
        st: &[usize],
        data: *mut c_void,
    ) -> BNNSNDArrayDescriptor {
        let mut size = [0usize; 8];
        let mut stride = [0usize; 8];
        for (i, (&s, &t)) in sz.iter().zip(st.iter()).enumerate() {
            size[i] = s;
            stride[i] = t;
        }
        BNNSNDArrayDescriptor {
            flags: 0,
            layout,
            size,
            stride,
            data,
            data_type: BNNS_DATA_TYPE_FLOAT32,
            _pad0: 0,
            table_data: std::ptr::null_mut(),
            table_data_type: 0,
            data_scale: 0.0,
            data_bias: 0.0,
            _pad1: 0,
        }
    }

    // BNNS pooling function constants.
    // 0 = max, 1 = average (divides by full kernel area — equivalent to
    // include_pad=true). For AveragePool with `include_pad=false` and non-zero
    // padding, the semantics differ (BNNS always divides by kH*kW, but the ONNX
    // spec divides by the count of valid input positions). Fall back to scalar.
    let pooling_function = match kind {
        BnnsPoolKind::Max => 0u32,
        BnnsPoolKind::Average => {
            // When padding is non-zero and include_pad is false, the divisor
            // differs between BNNS and ONNX — fall back.
            let has_padding = pad_top != 0 || pad_left != 0 || pad_bottom != 0 || pad_right != 0;
            if has_padding {
                return Ok(false);
            }
            1u32
        }
    };

    // BNNS asymmetric padding: the framework supports it via separate
    // x_padding / y_padding as "begin" padding. However the BNNS API doesn't
    // directly expose separate begin/end padding in the simple pooling layer.
    // For symmetric padding and cases where the output shape already accounts
    // for asymmetry, we use the begin padding and rely on the output shape
    // being correct.
    let _ = (pad_bottom, pad_right); // Used only for output shape computation above.

    let in_stride = channels * ih * iw;
    let out_stride = channels * oh * ow;

    let params = BNNSLayerParametersPooling {
        i_desc: make_nd(
            BNNS_DATA_LAYOUT_IMAGE_CHW,
            &[iw, ih, channels],
            &[1, iw, iw * ih],
            std::ptr::null_mut(),
        ),
        o_desc: make_nd(
            BNNS_DATA_LAYOUT_IMAGE_CHW,
            &[ow, oh, channels],
            &[1, ow, ow * oh],
            std::ptr::null_mut(),
        ),
        bias: make_nd(0, &[0], &[0], std::ptr::null_mut()),
        activation: BNNSActivation {
            function: 0,
            alpha: 0.0,
            beta: 0.0,
            iscale: 0,
            ioffset: 0,
            ishift: 0,
            iscale_per_channel: std::ptr::null(),
            ioffset_per_channel: std::ptr::null(),
            ishift_per_channel: std::ptr::null(),
        },
        pooling_function,
        k_width: kw,
        k_height: kh,
        x_stride: sw,
        y_stride: sh,
        x_dilation_stride: 1,
        y_dilation_stride: 1,
        x_padding: pad_left,
        y_padding: pad_top,
        pad: [0; 8],
    };

    let filter = unsafe { BNNSFilterCreateLayerPooling(&params, std::ptr::null()) };
    if filter.is_null() {
        return Ok(false);
    }
    // Apply per-image. BNNSFilterApplyBatch with batch>1 crashes (SIGSEGV
    // inside libBNNS) for convolution filters and may be unsafe for pooling
    // as well. The single-image BNNSFilterApply avoids this.
    let mut ok = true;
    for b in 0..batch {
        let rc = unsafe {
            BNNSFilterApply(
                filter,
                input.as_ptr().add(b * in_stride) as *const c_void,
                output_ptr.add(b * out_stride) as *mut c_void,
            )
        };
        if rc != 0 {
            ok = false;
            break;
        }
    }
    unsafe {
        BNNSFilterDestroy(filter);
    }
    Ok(ok)
}

pub(super) struct Pool2dBackFactory;

struct Pool2dBack {
    window: onnx_runtime_ir::pooling::Window2d,
    x_shape: Vec<usize>,
    dy_shape: Vec<usize>,
}

fn pool_back_error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("Pool2dBack: {detail}"))
}

impl KernelFactory for Pool2dBackFactory {
    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let [dy, x] = input_shapes else {
            return Err(pool_back_error("bind DY and X"));
        };
        let (window, dy_shape) =
            onnx_runtime_ir::ai_ggml::pooling::backward_window(node, x).map_err(pool_back_error)?;
        if *dy != dy_shape {
            return Err(pool_back_error(format!(
                "bind DY with shape {dy_shape:?}, got {dy:?}"
            )));
        }
        Ok(Box::new(Pool2dBack {
            window,
            x_shape: x.clone(),
            dy_shape,
        }))
    }
}

impl Kernel for Pool2dBack {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([dy, x], [dx]) = (inputs, outputs) else {
            return Err(pool_back_error("bind DY, X and DX"));
        };
        if [dy.dtype, x.dtype, dx.dtype] != [DataType::Float32; 3]
            || dy.shape != self.dy_shape
            || x.shape != self.x_shape
            || dx.shape != self.x_shape
        {
            return Err(pool_back_error(format!(
                "bind FLOAT DY {:?} and FLOAT X and DX {:?}",
                self.dy_shape, self.x_shape,
            )));
        }
        let [.., height, width] = self.x_shape.as_slice() else {
            return Err(pool_back_error("X must include height and width"));
        };
        let [.., oh, ow] = self.dy_shape.as_slice() else {
            return Err(pool_back_error("DY must include output height and width"));
        };
        let dy = to_dense_f32_widen("Pool2dBack", dy)?;
        let x = to_dense_f32_widen("Pool2dBack", x)?;
        let mut grad = Vec::new();
        grad.try_reserve_exact(x.len())
            .map_err(|_| pool_back_error("cannot allocate DX; reduce the input shape"))?;
        grad.resize(x.len(), 0.0_f32);
        let w = self.window;
        let area = (w.kernel[0] * w.kernel[1]) as f32;
        let clip = |index: usize, axis: usize, extent: usize| {
            let first = index as i64 * i64::from(w.strides[axis]) - i64::from(w.pads[axis]);
            let last = first + i64::from(w.kernel[axis]);
            first.clamp(0, extent as i64) as usize..last.clamp(0, extent as i64) as usize
        };
        for ((dy, x), dx) in dy
            .chunks_exact(oh * ow)
            .zip(x.chunks_exact(height * width))
            .zip(grad.chunks_exact_mut(height * width))
        {
            for (i, &upstream) in dy.iter().enumerate() {
                let window = clip(i / ow, 0, *height)
                    .flat_map(|y| clip(i % ow, 1, *width).map(move |x| y * width + x));
                if w.max {
                    let mut max = -f32::MAX;
                    let mut winner = None;
                    for lane in window {
                        if x[lane] <= max {
                            continue;
                        }
                        max = x[lane];
                        winner = Some(lane);
                    }
                    if let Some(lane) = winner {
                        dx[lane] += upstream;
                    }
                } else {
                    let share = upstream / area;
                    for lane in window {
                        dx[lane] += share;
                    }
                }
            }
        }
        write_dense(dx, &grad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    // Exact allocating window walk before workspace reuse. Test-only oracle;
    // keeps summation order, nonfinite/tie policy and both index storage orders.
    fn historical_pool_values(
        kernel: &PoolKernel,
        x: &[f32],
        x_shape: &[usize],
        output_spatial: &[usize],
        pads: &[usize],
    ) -> (Vec<f32>, Vec<i64>) {
        let spatial = &x_shape[2..];
        let expected = [x_shape[0], x_shape[1]]
            .into_iter()
            .chain(output_spatial.iter().copied())
            .collect::<Vec<_>>();
        let spatial_size = numel(spatial);
        let kernel_size = numel(&kernel.params.kernel);
        let mut values = Vec::with_capacity(numel(&expected));
        let mut indices = Vec::with_capacity(numel(&expected));
        for nc in 0..x_shape[0] * x_shape[1] {
            for out_flat in 0..numel(output_spatial) {
                let out_coords = coordinates(out_flat, output_spatial);
                let starts: Vec<isize> = out_coords
                    .iter()
                    .enumerate()
                    .map(|(axis, &coord)| {
                        (coord * kernel.params.strides[axis]) as isize - pads[axis] as isize
                    })
                    .collect();
                let mut sum = 0.0;
                let mut count = 0usize;
                let mut maximum = f32::NEG_INFINITY;
                let mut has_max = false;
                let mut maximum_index = 0usize;
                for kernel_flat in 0..kernel_size {
                    let kernel_coords = coordinates(kernel_flat, &kernel.params.kernel);
                    let mut input_coords = Vec::with_capacity(spatial.len());
                    let mut in_bounds = true;
                    for axis in 0..spatial.len() {
                        let coordinate = starts[axis]
                            + (kernel_coords[axis] * kernel.params.dilations[axis]) as isize;
                        if coordinate < 0 || coordinate >= spatial[axis] as isize {
                            in_bounds = false;
                            break;
                        }
                        input_coords.push(coordinate as usize);
                    }
                    if !in_bounds {
                        continue;
                    }
                    let index = nc * spatial_size + spatial_index(&input_coords, spatial, false);
                    let value = x[index];
                    match kernel.kind {
                        PoolKind::Average { .. } => {
                            sum += value;
                            count += 1;
                        }
                        PoolKind::Lp { p } => {
                            sum += if p == 1 {
                                value.abs()
                            } else {
                                value.abs().powi(p)
                            };
                            count += 1;
                        }
                        PoolKind::Max { storage_order } => {
                            if (!has_max && !value.is_nan()) || value > maximum {
                                maximum = value;
                                has_max = true;
                                maximum_index = nc * spatial_size
                                    + spatial_index(&input_coords, spatial, storage_order);
                            }
                        }
                    }
                }
                match kernel.kind {
                    PoolKind::Average { include_pad } => {
                        let divisor = if include_pad { kernel_size } else { count };
                        values.push(if divisor == 0 {
                            0.0
                        } else {
                            sum / divisor as f32
                        });
                    }
                    PoolKind::Lp { p } => {
                        values.push(if count == 0 {
                            0.0
                        } else {
                            sum.powf(1.0 / p as f32)
                        });
                    }
                    PoolKind::Max { .. } => {
                        values.push(maximum);
                        indices.push(maximum_index as i64);
                    }
                }
            }
        }
        (values, indices)
    }

    fn average(kernel: &PoolKernel, x: &Owned, shape: &[usize]) -> Vec<f32> {
        let mut out = Owned::zeros_f32(shape);
        kernel.execute(&[x.view()], &mut [out.view_mut()]).unwrap();
        out.to_f32()
    }

    fn params(
        kernel: &[usize],
        strides: &[usize],
        pads: &[usize],
        dilations: &[usize],
    ) -> PoolParams {
        PoolParams {
            kernel: kernel.to_vec(),
            strides: strides.to_vec(),
            pads: pads.to_vec(),
            dilations: dilations.to_vec(),
        }
    }

    #[test]
    fn reused_window_coordinates_preserve_values_and_indices_across_ranks() {
        let mut cases = 0;
        for rank in 1..=5 {
            for variant in 0..4 {
                let spatial: Vec<_> = (0..rank).map(|axis| 3 + (axis + variant) % 2).collect();
                let shape: Vec<_> = [2, 2].into_iter().chain(spatial.iter().copied()).collect();
                let parameters = PoolParams {
                    kernel: (0..rank).map(|axis| 1 + (axis + variant) % 2).collect(),
                    strides: vec![1 + variant % 2; rank],
                    dilations: (0..rank).map(|axis| 1 + (axis + variant / 2) % 2).collect(),
                    pads: (0..2 * rank).map(|axis| (axis + variant) % 2).collect(),
                };
                for special in [false, true] {
                    let mut x: Vec<_> = (0..numel(&shape))
                        .map(|i| {
                            // Cancellation and ties expose any change in traversal.
                            [1.0e20, 1.0, -1.0e20, -0.0, 0.0, 7.0, 7.0, -3.5][(i + variant) % 8]
                        })
                        .collect();
                    if special {
                        for (i, value) in x.iter_mut().enumerate().step_by(19) {
                            *value = [
                                f32::from_bits(0x7f80_1234),
                                f32::INFINITY,
                                f32::NEG_INFINITY,
                                f32::from_bits(1),
                            ][(i / 19) % 4];
                        }
                    }
                    for auto_pad in [
                        AutoPad::NotSet,
                        AutoPad::Valid,
                        AutoPad::SameUpper,
                        AutoPad::SameLower,
                    ] {
                        for ceil_mode in [false, true] {
                            let (out, pads) =
                                parameters.output_shape(&spatial, auto_pad, ceil_mode).unwrap();
                            for kind in [
                                PoolKind::Average { include_pad: false },
                                PoolKind::Average { include_pad: true },
                                PoolKind::Lp { p: 1 },
                                PoolKind::Lp { p: 2 },
                                PoolKind::Max {
                                    storage_order: false,
                                },
                                PoolKind::Max {
                                    storage_order: true,
                                },
                            ] {
                                let kernel = PoolKernel {
                                    params: parameters.clone(),
                                    auto_pad,
                                    ceil_mode,
                                    kind,
                                };
                                let wants_indices = matches!(kernel.kind, PoolKind::Max { .. });
                                let expected =
                                    historical_pool_values(&kernel, &x, &shape, &out, &pads);
                                let actual =
                                    kernel.pool_dense(&x, &shape, &out, &pads, wants_indices);
                                assert_eq!(actual.0.len(), numel(&out) * 4);
                                assert!(
                                    actual
                                        .0
                                        .iter()
                                        .zip(&expected.0)
                                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                                    "values changed: rank={rank} variant={variant} special={special} ceil={ceil_mode}"
                                );
                                assert_eq!(
                                    actual.1, expected.1,
                                    "MaxPool storage-order indices changed"
                                );
                                if wants_indices {
                                    let omitted = kernel.pool_dense(&x, &shape, &out, &pads, false);
                                    assert!(
                                        omitted.1.is_empty(),
                                        "indices must not be staged when absent"
                                    );
                                    assert!(
                                        omitted
                                            .0
                                            .iter()
                                            .zip(&actual.0)
                                            .all(|(a, b)| a.to_bits() == b.to_bits())
                                    );
                                }
                                cases += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            cases, 1920,
            "the complete rank/geometry/value/kind matrix must run"
        );
    }

    #[test]
    fn reused_window_coordinates_preserve_empty_and_padding_only_windows() {
        for (shape, parameters) in [
            (vec![1, 1, 0], params(&[1], &[1], &[0, 0], &[1])),
            (vec![0, 2, 4], params(&[2], &[1], &[1, 1], &[1])),
            (vec![1, 1, 1], params(&[1], &[1], &[2, 2], &[1])),
        ] {
            let x = vec![-0.0; numel(&shape)];
            let (out, pads) = parameters
                .output_shape(&shape[2..], AutoPad::NotSet, false)
                .unwrap();
            for kind in [
                PoolKind::Average { include_pad: false },
                PoolKind::Average { include_pad: true },
                PoolKind::Lp { p: 2 },
                PoolKind::Max {
                    storage_order: true,
                },
            ] {
                let kernel = PoolKernel {
                    params: parameters.clone(),
                    auto_pad: AutoPad::NotSet,
                    ceil_mode: false,
                    kind,
                };
                let expected = historical_pool_values(&kernel, &x, &shape, &out, &pads);
                let actual = kernel.pool_dense(
                    &x,
                    &shape,
                    &out,
                    &pads,
                    matches!(kernel.kind, PoolKind::Max { .. }),
                );
                assert_eq!(actual.0.len(), expected.0.len());
                assert!(
                    actual
                        .0
                        .iter()
                        .zip(&expected.0)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(actual.1, expected.1);
            }
        }
    }

    #[test]
    fn pool_bf16_matches_widened_f32_reference() {
        let vals: Vec<f32> = (1..=16).map(|v| v as f32).collect();
        let base = PoolKernel {
            params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: false,
            kind: PoolKind::Average { include_pad: false },
        };
        let x = Owned::f32(&[1, 1, 4, 4], &vals);
        let reference = average(&base, &x, &[1, 1, 2, 2]);

        let x = Owned::bf16(&[1, 1, 4, 4], &vals);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[1, 1, 2, 2]);
        base.execute(&[x.view()], &mut [out.view_mut()]).unwrap();
        for (&r, &g) in reference.iter().zip(out.to_bf16_as_f32().iter()) {
            assert!(
                (r - g).abs() <= 0.03 * r.abs().max(1.0),
                "pool bf16 {g} vs f32 {r}"
            );
        }
    }

    #[test]
    fn average_pool_stride_padding_and_ceil_mode() {
        let x = Owned::f32(
            &[1, 1, 4, 4],
            &(1..=16).map(|v| v as f32).collect::<Vec<_>>(),
        );
        let base = PoolKernel {
            params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: false,
            kind: PoolKind::Average { include_pad: false },
        };
        assert_eq!(
            average(&base, &x, &[1, 1, 2, 2]),
            vec![3.5, 5.5, 11.5, 13.5]
        );

        let padded = PoolKernel {
            params: params(&[2, 2], &[2, 2], &[1, 1, 1, 1], &[1, 1]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: false,
            kind: PoolKind::Average { include_pad: false },
        };
        assert_eq!(average(&padded, &x, &[1, 1, 3, 3])[0], 1.0);
        let include_pad = PoolKernel {
            kind: PoolKind::Average { include_pad: true },
            ..padded
        };
        assert_eq!(average(&include_pad, &x, &[1, 1, 3, 3])[0], 0.25);

        let ceil = PoolKernel {
            params: params(&[2, 2], &[3, 3], &[0, 0, 0, 0], &[1, 1]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: true,
            kind: PoolKind::Average { include_pad: false },
        };
        assert_eq!(
            average(&ceil, &x, &[1, 1, 2, 2]),
            vec![3.5, 6.0, 13.5, 16.0]
        );
    }

    #[test]
    fn max_pool_indices_and_dilations() {
        let x = Owned::f32(
            &[1, 1, 4, 4],
            &(1..=16).map(|v| v as f32).collect::<Vec<_>>(),
        );
        let kernel = PoolKernel {
            params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: false,
            kind: PoolKind::Max {
                storage_order: false,
            },
        };
        let mut out = Owned::zeros_f32(&[1, 1, 2, 2]);
        let mut indices = Owned::i64(&[1, 1, 2, 2], &[0; 4]);
        kernel
            .execute(&[x.view()], &mut [out.view_mut(), indices.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![6., 8., 14., 16.]);
        assert_eq!(indices.to_i64(), vec![5, 7, 13, 15]);

        let dilated = PoolKernel {
            params: params(&[2, 2], &[1, 1], &[0, 0, 0, 0], &[2, 2]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: false,
            kind: PoolKind::Max {
                storage_order: false,
            },
        };
        let mut dilated_out = Owned::zeros_f32(&[1, 1, 2, 2]);
        dilated
            .execute(&[x.view()], &mut [dilated_out.view_mut()])
            .unwrap();
        assert_eq!(dilated_out.to_f32(), vec![11., 12., 15., 16.]);
    }

    #[test]
    fn max_pool_indices_include_nc_base_for_both_storage_orders() {
        let x = Owned::f32(
            &[1, 2, 4, 4],
            &(1..=32).map(|v| v as f32).collect::<Vec<_>>(),
        );
        for (storage_order, expected_indices) in [
            (false, vec![5, 7, 13, 15, 21, 23, 29, 31]),
            (true, vec![5, 13, 7, 15, 21, 29, 23, 31]),
        ] {
            let kernel = PoolKernel {
                params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
                auto_pad: AutoPad::NotSet,
                ceil_mode: false,
                kind: PoolKind::Max { storage_order },
            };
            let mut out = Owned::zeros_f32(&[1, 2, 2, 2]);
            let mut indices = Owned::i64(&[1, 2, 2, 2], &[0; 8]);
            kernel
                .execute(&[x.view()], &mut [out.view_mut(), indices.view_mut()])
                .unwrap();

            assert_eq!(indices.to_i64(), expected_indices);
        }
    }

    #[test]
    fn global_pool_and_same_upper_match_explicit_padding() {
        let x = Owned::f32(
            &[1, 2, 3, 3],
            &[
                1., 2., 3., 4., 5., 6., 7., 8., 9., -1., -2., -3., -4., -5., -6., -7., -8., -9.,
            ],
        );
        let mut avg = Owned::zeros_f32(&[1, 2, 1, 1]);
        GlobalPoolKernel {
            kind: GlobalPoolKind::Average,
        }
        .execute(&[x.view()], &mut [avg.view_mut()])
        .unwrap();
        assert_eq!(avg.to_f32(), vec![5., -5.]);
        let mut max = Owned::zeros_f32(&[1, 2, 1, 1]);
        GlobalPoolKernel {
            kind: GlobalPoolKind::Max,
        }
        .execute(&[x.view()], &mut [max.view_mut()])
        .unwrap();
        assert_eq!(max.to_f32(), vec![9., -1.]);

        let same = PoolKernel {
            params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
            auto_pad: AutoPad::SameUpper,
            ceil_mode: false,
            kind: PoolKind::Average { include_pad: false },
        };
        let explicit = PoolKernel {
            params: params(&[2, 2], &[2, 2], &[0, 0, 1, 1], &[1, 1]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: false,
            kind: PoolKind::Average { include_pad: false },
        };
        assert_eq!(
            average(&same, &x, &[1, 2, 2, 2]),
            average(&explicit, &x, &[1, 2, 2, 2])
        );
    }

    fn lp(kernel: PoolKernel, x: &Owned, shape: &[usize]) -> Vec<f32> {
        let mut out = Owned::zeros_f32(shape);
        kernel.execute(&[x.view()], &mut [out.view_mut()]).unwrap();
        out.to_f32()
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-5,
                "expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn lp_pool_1d_default_p() {
        let x = Owned::f32(&[1, 1, 3], &[1., -2., 3.]);
        let mut node = Node::new(onnx_runtime_ir::NodeId(0), "LpPool", vec![], vec![]);
        node.attributes
            .insert("kernel_shape".into(), Attribute::Ints(vec![2]));
        let kernel = LpPoolFactory.create(&node, &[vec![1, 1, 3]]).unwrap();
        let mut output = Owned::zeros_f32(&[1, 1, 2]);
        kernel
            .execute(&[x.view()], &mut [output.view_mut()])
            .unwrap();
        assert_close(&output.to_f32(), &[5.0_f32.sqrt(), 13.0_f32.sqrt()]);
    }

    #[test]
    fn lp_pool_ceil_mode_drops_trailing_padding_window() {
        let x = Owned::f32(&[1, 1, 4], &[1., 2., 3., 4.]);
        let values = lp(
            PoolKernel {
                params: params(&[2], &[3], &[0, 2], &[1]),
                auto_pad: AutoPad::NotSet,
                ceil_mode: true,
                kind: PoolKind::Lp { p: 2 },
            },
            &x,
            &[1, 1, 2],
        );
        assert_close(&values, &[5.0_f32.sqrt(), 4.]);
    }

    #[test]
    fn lp_pool_2d_pads_strides_and_p_one() {
        let x = Owned::f32(&[1, 1, 2, 2], &[1., 2., 3., 4.]);
        let values = lp(
            PoolKernel {
                params: params(&[2, 2], &[1, 1], &[1, 1, 1, 1], &[1, 1]),
                auto_pad: AutoPad::NotSet,
                ceil_mode: false,
                kind: PoolKind::Lp { p: 1 },
            },
            &x,
            &[1, 1, 3, 3],
        );
        assert_eq!(values, vec![1., 3., 2., 4., 10., 6., 3., 7., 4.]);

        let strided = lp(
            PoolKernel {
                params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
                auto_pad: AutoPad::NotSet,
                ceil_mode: false,
                kind: PoolKind::Lp { p: 2 },
            },
            &Owned::f32(
                &[1, 1, 4, 4],
                &(1..=16).map(|value| value as f32).collect::<Vec<_>>(),
            ),
            &[1, 1, 2, 2],
        );
        assert_close(
            &strided,
            &[
                66.0_f32.sqrt(),
                138.0_f32.sqrt(),
                546.0_f32.sqrt(),
                746.0_f32.sqrt(),
            ],
        );
    }

    #[test]
    fn lp_pool_2d_dilations() {
        let x = Owned::f32(
            &[1, 1, 3, 3],
            &(1..=9).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let values = lp(
            PoolKernel {
                params: params(&[2, 2], &[1, 1], &[0, 0, 0, 0], &[2, 2]),
                auto_pad: AutoPad::NotSet,
                ceil_mode: false,
                kind: PoolKind::Lp { p: 2 },
            },
            &x,
            &[1, 1, 1, 1],
        );
        assert_close(&values, &[140.0_f32.sqrt()]);
    }

    #[test]
    fn lp_pool_2d_same_upper_and_lower() {
        let x = Owned::f32(
            &[1, 1, 3, 3],
            &(1..=9).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let make_kernel = |auto_pad| PoolKernel {
            params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
            auto_pad,
            ceil_mode: false,
            kind: PoolKind::Lp { p: 2 },
        };
        assert_close(
            &lp(make_kernel(AutoPad::SameUpper), &x, &[1, 1, 2, 2]),
            &[46.0_f32.sqrt(), 45.0_f32.sqrt(), 113.0_f32.sqrt(), 9.],
        );
        assert_close(
            &lp(make_kernel(AutoPad::SameLower), &x, &[1, 1, 2, 2]),
            &[1., 13.0_f32.sqrt(), 65.0_f32.sqrt(), 206.0_f32.sqrt()],
        );
    }

    #[test]
    fn lp_pool_3d_and_global_lp_pool() {
        let x = Owned::f32(
            &[1, 1, 2, 2, 2],
            &(1..=8).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let values = lp(
            PoolKernel {
                params: params(&[2, 2, 2], &[1, 1, 1], &[0, 0, 0, 0, 0, 0], &[1, 1, 1]),
                auto_pad: AutoPad::NotSet,
                ceil_mode: false,
                kind: PoolKind::Lp { p: 2 },
            },
            &x,
            &[1, 1, 1, 1, 1],
        );
        assert_close(&values, &[204.0_f32.sqrt()]);

        let global_input = Owned::f32(&[1, 1, 3], &[-1., 2., -2.]);
        let mut global_output = Owned::zeros_f32(&[1, 1, 1]);
        GlobalPoolKernel {
            kind: GlobalPoolKind::Lp(3),
        }
        .execute(&[global_input.view()], &mut [global_output.view_mut()])
        .unwrap();
        assert_close(&global_output.to_f32(), &[17.0_f32.cbrt()]);
    }

    // ─── Dispatch reachability ───────────────────────────────────────────

    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
    #[test]
    fn max_pool_2d_no_padding_uses_selected_backend() {
        use std::sync::atomic::Ordering;

        let read_hits = || super::POOL_BNNS_TEST_HITS.load(Ordering::Relaxed);
        let before = read_hits();
        let x = Owned::f32(
            &[1, 1, 4, 4],
            &(1..=16).map(|v| v as f32).collect::<Vec<_>>(),
        );
        let kernel = PoolKernel {
            params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: false,
            kind: PoolKind::Max {
                storage_order: false,
            },
        };
        let mut out = Owned::zeros_f32(&[1, 1, 2, 2]);
        kernel.execute(&[x.view()], &mut [out.view_mut()]).unwrap();
        let after = read_hits();
        assert!(
            after > before,
            "MaxPool 2D undilated did not reach the BNNS path"
        );
        assert_eq!(out.to_f32(), vec![6.0, 8.0, 14.0, 16.0]);
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
    #[test]
    fn max_pool_2d_with_padding_uses_selected_backend() {
        use std::sync::atomic::Ordering;

        let read_hits = || super::POOL_BNNS_TEST_HITS.load(Ordering::Relaxed);
        let before = read_hits();
        let x = Owned::f32(
            &[1, 1, 4, 4],
            &(1..=16).map(|v| v as f32).collect::<Vec<_>>(),
        );
        let kernel = PoolKernel {
            params: params(&[3, 3], &[2, 2], &[1, 1, 1, 1], &[1, 1]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: false,
            kind: PoolKind::Max {
                storage_order: false,
            },
        };
        let mut out = Owned::zeros_f32(&[1, 1, 2, 2]);
        kernel.execute(&[x.view()], &mut [out.view_mut()]).unwrap();
        let after = read_hits();
        assert!(
            after > before,
            "MaxPool 2D with padding did not reach the BNNS path"
        );
        // Top-left: max of [pad pad pad; pad 1 2; pad 5 6] = 6
        assert_eq!(out.to_f32()[0], 6.0);
    }

    #[test]
    fn asymmetric_padding_ceil_mode_and_huge_empty_pool_match_onnx_semantics() {
        // 1. Asymmetric trailing padding on MaxPool must write every output slot
        //    (regresses BNNS silently leaving the final slot untouched).
        let x = Owned::f32(&[1, 1, 3, 3], &[-1., -2., -3., -4., -5., -6., -7., -8., -9.]);
        let kernel = PoolKernel {
            params: params(&[2, 2], &[2, 1], &[0, 0, 1, 1], &[1, 1]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: false,
            kind: PoolKind::Max {
                storage_order: false,
            },
        };
        let mut out = Owned::f32(&[1, 1, 2, 3], &[1234.0; 6]);
        kernel.execute(&[x.view()], &mut [out.view_mut()]).unwrap();
        assert_eq!(out.to_f32(), vec![-1.0, -2.0, -3.0, -7.0, -8.0, -9.0]);

        // 2. AveragePool with ceil_mode=true and count_include_pad=true must
        //    divide partial boundary windows by full kernel area (4).
        let ones = Owned::f32(&[1, 1, 3, 3], &[1.0; 9]);
        let avg_kernel = PoolKernel {
            params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: true,
            kind: PoolKind::Average { include_pad: true },
        };
        let mut avg_out = Owned::f32(&[1, 1, 2, 2], &[999.0; 4]);
        avg_kernel
            .execute(&[ones.view()], &mut [avg_out.view_mut()])
            .unwrap();
        assert_eq!(avg_out.to_f32(), vec![1.0, 0.5, 0.5, 0.25]);

        // 3. Valid empty shape whose leading dims would overflow if multiplied
        //    before checking the zero axis must succeed cleanly.
        let big = i64::MAX as usize;
        let shape = [big, 3, 0, 1];
        let strides = [0i64, 0, 1, 1];
        let empty_in = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let mut empty_out = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let pool_1x1 = PoolKernel {
            params: params(&[1, 1], &[1, 1], &[0, 0, 0, 0], &[1, 1]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: false,
            kind: PoolKind::Max {
                storage_order: false,
            },
        };
        pool_1x1
            .execute(&[empty_in], std::slice::from_mut(&mut empty_out))
            .unwrap();
    }

    #[test]
    fn dilated_pool_uses_scalar_fallback() {
        use std::sync::atomic::Ordering;
        let before = super::POOL_SCALAR_TEST_HITS.load(Ordering::Relaxed);
        let x = Owned::f32(
            &[1, 1, 5, 5],
            &(1..=25).map(|v| v as f32).collect::<Vec<_>>(),
        );
        let kernel = PoolKernel {
            params: params(&[2, 2], &[1, 1], &[0, 0, 0, 0], &[2, 2]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: false,
            kind: PoolKind::Max {
                storage_order: false,
            },
        };
        let mut out = Owned::zeros_f32(&[1, 1, 3, 3]);
        kernel.execute(&[x.view()], &mut [out.view_mut()]).unwrap();
        let after = super::POOL_SCALAR_TEST_HITS.load(Ordering::Relaxed);
        assert!(after > before, "Dilated pool did not reach scalar fallback");
    }

    #[test]
    fn pooling_f64_precision_validation_overlap_2d_and_parallel_miri_aliasing() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use std::sync::atomic::Ordering;

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel Pool Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        // 1. Float64 full 53-bit precision & > f32::MAX range across AveragePool,
        //    MaxPool, GlobalAveragePool, GlobalMaxPool, and GlobalLpPool.
        {
            let big = 1.0e100_f64;
            let vals = [big + 1.0e85, big + 3.0e85, big + 2.0e85, big + 4.0e85];
            let x64 = Owned {
                bytes: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
                shape: vec![1, 1, 2, 2],
                strides: vec![4, 4, 2, 1],
                dtype: DataType::Float64,
            };
            let avg = PoolKernel {
                params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
                auto_pad: AutoPad::NotSet,
                ceil_mode: false,
                kind: PoolKind::Average { include_pad: false },
            };
            let mut y_avg = Owned::zeros(DataType::Float64, &[1, 1, 1, 1]);
            avg.execute(&[x64.view()], &mut [y_avg.view_mut()]).unwrap();
            let got_avg = crate::dtype::to_dense::<f64>(&y_avg.view()).unwrap();
            assert_eq!(got_avg[0], (vals[0] + vals[1] + vals[2] + vals[3]) / 4.0);
            assert!(got_avg[0].is_finite());

            let maxp = PoolKernel {
                params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
                auto_pad: AutoPad::NotSet,
                ceil_mode: false,
                kind: PoolKind::Max {
                    storage_order: false,
                },
            };
            let mut y_max = Owned::zeros(DataType::Float64, &[1, 1, 1, 1]);
            let mut y_idx = Owned::zeros(DataType::Int64, &[1, 1, 1, 1]);
            maxp.execute(&[x64.view()], &mut [y_max.view_mut(), y_idx.view_mut()])
                .unwrap();
            assert_eq!(
                crate::dtype::to_dense::<f64>(&y_max.view()).unwrap()[0],
                vals[3]
            );
            assert_eq!(y_idx.to_i64(), vec![3]);

            // GlobalAveragePool / GlobalMaxPool / GlobalLpPool with distinct f64 bits
            // that collapse under f32 rounding (`1.0 + 1e-12`).
            let fine = [1.0_f64, 1.0 + 1e-12_f64, 1.0 + 2e-12_f64, 1.0 + 3e-12_f64];
            let x_fine = Owned {
                bytes: fine.iter().flat_map(|v| v.to_le_bytes()).collect(),
                shape: vec![1, 1, 2, 2],
                strides: vec![4, 4, 2, 1],
                dtype: DataType::Float64,
            };
            let mut g_max = Owned::zeros(DataType::Float64, &[1, 1, 1, 1]);
            GlobalPoolKernel {
                kind: GlobalPoolKind::Max,
            }
            .execute(&[x_fine.view()], &mut [g_max.view_mut()])
            .unwrap();
            assert_eq!(
                crate::dtype::to_dense::<f64>(&g_max.view()).unwrap()[0].to_bits(),
                fine[3].to_bits()
            );

            let mut g_avg = Owned::zeros(DataType::Float64, &[1, 1, 1, 1]);
            GlobalPoolKernel {
                kind: GlobalPoolKind::Average,
            }
            .execute(&[x_fine.view()], &mut [g_avg.view_mut()])
            .unwrap();
            assert_eq!(
                crate::dtype::to_dense::<f64>(&g_avg.view()).unwrap()[0].to_bits(),
                ((fine[0] + fine[1] + fine[2] + fine[3]) / 4.0).to_bits()
            );

            let mut g_lp = Owned::zeros(DataType::Float64, &[1, 1, 1, 1]);
            GlobalPoolKernel {
                kind: GlobalPoolKind::Lp(1),
            }
            .execute(&[x_fine.view()], &mut [g_lp.view_mut()])
            .unwrap();
            assert_eq!(
                crate::dtype::to_dense::<f64>(&g_lp.view()).unwrap()[0].to_bits(),
                (fine[0] + fine[1] + fine[2] + fine[3]).to_bits()
            );
        }

        // 2. Host-device & dtype validation (including empty outputs) and MaxPool
        //    overlapping-outputs rejection + input/output overlap staging.
        {
            let gpu_x = TensorView::new(
                DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
                DataType::Float32,
                &[1, 0, 2, 2],
                &[0, 4, 2, 1],
                DeviceId::cuda(0),
            );
            let mut empty_y = Owned::zeros_f32(&[1, 0, 1, 1]);
            let k_max = PoolKernel {
                params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
                auto_pad: AutoPad::NotSet,
                ceil_mode: false,
                kind: PoolKind::Max {
                    storage_order: false,
                },
            };
            assert!(
                k_max
                    .execute(&[gpu_x], &mut [empty_y.view_mut()])
                    .unwrap_err()
                    .to_string()
                    .contains("non-host")
            );
            assert!(
                GlobalPoolKernel {
                    kind: GlobalPoolKind::Average
                }
                .execute(&[gpu_x], &mut [empty_y.view_mut()])
                .unwrap_err()
                .to_string()
                .contains("non-host")
            );

            // Overlapping MaxPool values & indices (Float64 + Int64 sharing 8-byte slots).
            let x_f64 = Owned {
                bytes: [1.0f64, 5.0, 2.0, 4.0, 3.0, 7.0, 6.0, 8.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
                shape: vec![1, 1, 2, 4],
                strides: vec![8, 8, 4, 1],
                dtype: DataType::Float64,
            };
            let mut shared = [0u64; 4];
            let base = shared.as_mut_ptr();
            let v_ov = TensorMut::new(
                DevicePtrMut(base.cast()),
                DataType::Float64,
                &[1, 1, 1, 2],
                &[2, 2, 2, 1],
                DeviceId::cpu(),
            );
            let i_ov = TensorMut::new(
                DevicePtrMut(unsafe { base.add(1).cast() }),
                DataType::Int64,
                &[1, 1, 1, 2],
                &[2, 2, 2, 1],
                DeviceId::cpu(),
            );
            assert!(
                k_max
                    .execute(&[x_f64.view()], &mut [v_ov, i_ov])
                    .unwrap_err()
                    .to_string()
                    .contains("overlapping")
            );
            assert_eq!(shared, [0u64; 4]);

            // Disjoint interleaved strided outputs ({0, 3} vs {1, 2}) succeed cleanly.
            let v_inter = TensorMut::new(
                DevicePtrMut(base.cast()),
                DataType::Float64,
                &[1, 1, 1, 2],
                &[4, 4, 4, 3],
                DeviceId::cpu(),
            );
            let i_inter = TensorMut::new(
                DevicePtrMut(unsafe { base.add(1).cast() }),
                DataType::Int64,
                &[1, 1, 1, 2],
                &[2, 2, 2, 1],
                DeviceId::cpu(),
            );
            k_max
                .execute(&[x_f64.view()], &mut [v_inter, i_inter])
                .unwrap();
            assert_eq!(f64::from_bits(shared[0]), 7.0);
            assert_eq!(shared[1] as i64, 5);
            assert_eq!(shared[2] as i64, 7);
            assert_eq!(f64::from_bits(shared[3]), 8.0);
        }

        // 3. Parallel 2D MaxPool (with uninitialized MaybeUninit values & indices),
        //    parallel 3D AveragePool, and parallel GlobalAveragePool under Miri.
        let (c, h, w) = if cfg!(miri) {
            (4usize, 4usize, 4usize)
        } else {
            (32usize, 32usize, 32usize)
        };
        let x_data: Vec<f32> = (0..c * h * w)
            .map(|i| ((i * 17 + 3) % 41) as f32 - 20.0)
            .collect();
        let x = Owned::f32(&[1, c, h, w], &x_data);
        let k_max2d = PoolKernel {
            params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
            auto_pad: AutoPad::NotSet,
            ceil_mode: false,
            kind: PoolKind::Max {
                storage_order: true,
            },
        };
        let (oh, ow) = (h / 2, w / 2);
        let out_shape = [1, c, oh, ow];
        let out_strides = [(c * oh * ow) as i64, (oh * ow) as i64, ow as i64, 1];
        let mut uninit_v: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); c * oh * ow];
        let mut uninit_i: Vec<MaybeUninit<i64>> = vec![MaybeUninit::uninit(); c * oh * ow];
        let v_mut = TensorMut::new(
            DevicePtrMut(uninit_v.as_mut_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        let i_mut = TensorMut::new(
            DevicePtrMut(uninit_i.as_mut_ptr().cast()),
            DataType::Int64,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        let before = PARALLEL_POOL_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        k_max2d.execute(&[x.view()], &mut [v_mut, i_mut]).unwrap();
        let after = PARALLEL_POOL_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "2D MaxPool expected Backend::Native parallel dispatch"
            );
        }
        let (exp_v, exp_i) = historical_pool_values(
            &k_max2d,
            &x_data,
            &[1, c, h, w],
            &[oh, ow],
            &[0, 0, 0, 0],
        );
        for k in 0..c * oh * ow {
            let gv = unsafe { uninit_v[k].assume_init() };
            let gi = unsafe { uninit_i[k].assume_init() };
            assert_eq!(gv.to_bits(), exp_v[k].to_bits());
            assert_eq!(gi, exp_i[k]);
        }

        // Parallel GlobalAveragePool into uninitialized MaybeUninit<f32>.
        let g_shape = [1, c, 1, 1];
        let g_strides = [c as i64, 1, 1, 1];
        let mut uninit_g: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); c];
        let g_mut = TensorMut::new(
            DevicePtrMut(uninit_g.as_mut_ptr().cast()),
            DataType::Float32,
            &g_shape,
            &g_strides,
            DeviceId::cpu(),
        );
        let before = PARALLEL_POOL_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        GlobalPoolKernel {
            kind: GlobalPoolKind::Average,
        }
        .execute(&[x.view()], &mut [g_mut])
        .unwrap();
        let after = PARALLEL_POOL_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "GlobalAveragePool expected Backend::Native parallel dispatch"
            );
        }
        for ch in 0..c {
            let gv = unsafe { uninit_g[ch].assume_init() };
            let want = x_data[ch * h * w..(ch + 1) * h * w].iter().sum::<f32>() / (h * w) as f32;
            assert_eq!(gv.to_bits(), want.to_bits());
        }

        // 4. Parallel 3D (rank-5) AveragePool exercises the parallel N-D path.
        {
            let (c3, d3, h3, w3) = if cfg!(miri) {
                (4usize, 4usize, 2usize, 2usize)
            } else {
                (32usize, 8usize, 8usize, 8usize)
            };
            let x3_data: Vec<f32> = (0..c3 * d3 * h3 * w3)
                .map(|i| ((i * 13 + 5) % 29) as f32 - 14.0)
                .collect();
            let x3 = Owned::f32(&[1, c3, d3, h3, w3], &x3_data);
            let k_avg3d = PoolKernel {
                params: params(&[2, 2, 2], &[2, 2, 2], &[0, 0, 0, 0, 0, 0], &[1, 1, 1]),
                auto_pad: AutoPad::NotSet,
                ceil_mode: false,
                kind: PoolKind::Average { include_pad: false },
            };
            let (od, oh3, ow3) = (d3 / 2, h3 / 2, w3 / 2);
            let mut y3 = Owned::zeros_f32(&[1, c3, od, oh3, ow3]);
            let before = PARALLEL_POOL_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            k_avg3d.execute(&[x3.view()], &mut [y3.view_mut()]).unwrap();
            let after = PARALLEL_POOL_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            if expect_native {
                assert!(
                    after > before,
                    "3D AveragePool expected Backend::Native parallel dispatch"
                );
            }
            let (exp3, _) = historical_pool_values(
                &k_avg3d,
                &x3_data,
                &[1, c3, d3, h3, w3],
                &[od, oh3, ow3],
                &[0, 0, 0, 0, 0, 0],
            );
            for (g, w) in y3.to_f32().iter().zip(&exp3) {
                assert_eq!(g.to_bits(), w.to_bits());
            }
        }

        // 5. Aliased input/output staging under Miri Stacked Borrows (no
        //    function-argument protector conflict when writing back into input).
        {
            let mut aliased = [1.0f32, 5.0, 3.0, 2.0, 9.0, 4.0, 6.0, 8.0];
            let base = aliased.as_mut_ptr();
            let in_v = TensorView::new(
                DevicePtr(base.cast_const().cast()),
                DataType::Float32,
                &[1, 2, 2, 2],
                &[8, 4, 2, 1],
                DeviceId::cpu(),
            );
            let out_v = TensorMut::new(
                DevicePtrMut(base.cast()),
                DataType::Float32,
                &[1, 2, 1, 1],
                &[2, 1, 1, 1],
                DeviceId::cpu(),
            );
            let mut idx_o = Owned::zeros(DataType::Int64, &[1, 2, 1, 1]);
            PoolKernel {
                params: params(&[2, 2], &[2, 2], &[0, 0, 0, 0], &[1, 1]),
                auto_pad: AutoPad::NotSet,
                ceil_mode: false,
                kind: PoolKind::Max {
                    storage_order: false,
                },
            }
            .execute(&[in_v], &mut [out_v, idx_o.view_mut()])
            .unwrap();
            assert_eq!(&aliased[..2], &[5.0, 9.0]);
            assert_eq!(idx_o.to_i64(), vec![1, 4]);

            // Same-buffer aliased GlobalAveragePool + negative-zero sign parity.
            let mut g_alias = [-0.0f32; 8];
            let gb = g_alias.as_mut_ptr();
            let gin = TensorView::new(
                DevicePtr(gb.cast_const().cast()),
                DataType::Float32,
                &[1, 2, 2, 2],
                &[8, 4, 2, 1],
                DeviceId::cpu(),
            );
            let mut gout = TensorMut::new(
                DevicePtrMut(gb.cast()),
                DataType::Float32,
                &[1, 2, 1, 1],
                &[2, 1, 1, 1],
                DeviceId::cpu(),
            );
            GlobalPoolKernel {
                kind: GlobalPoolKind::Average,
            }
            .execute(&[gin], std::slice::from_mut(&mut gout))
            .unwrap();
            assert_eq!(g_alias[0].to_bits(), (-0.0f32).to_bits());
            assert_eq!(g_alias[1].to_bits(), (-0.0f32).to_bits());
        }

        // 6. All-(-inf) MaxPool window returns valid in-window index per channel,
        //    and huge dilation with SAME_UPPER does not overflow signed coords.
        {
            let neg_inf = Owned::f32(&[1, 2, 1, 1], &[f32::NEG_INFINITY, f32::NEG_INFINITY]);
            let mut mv = Owned::zeros_f32(&[1, 2, 1, 1]);
            let mut mi = Owned::zeros(DataType::Int64, &[1, 2, 1, 1]);
            PoolKernel {
                params: params(&[1, 1], &[1, 1], &[0, 0, 0, 0], &[1, 1]),
                auto_pad: AutoPad::NotSet,
                ceil_mode: false,
                kind: PoolKind::Max {
                    storage_order: false,
                },
            }
            .execute(&[neg_inf.view()], &mut [mv.view_mut(), mi.view_mut()])
            .unwrap();
            assert_eq!(mv.to_f32(), vec![f32::NEG_INFINITY, f32::NEG_INFINITY]);
            assert_eq!(mi.to_i64(), vec![0, 1]);

            let one = Owned::f32(&[1, 1, 1, 1], &[42.0]);
            let mut out_huge = Owned::zeros_f32(&[1, 1, 1, 1]);
            PoolKernel {
                params: params(&[5, 1], &[1, 1], &[0, 0, 0, 0], &[(1 << 62) + 1, 1]),
                auto_pad: AutoPad::SameUpper,
                ceil_mode: false,
                kind: PoolKind::Max {
                    storage_order: false,
                },
            }
            .execute(&[one.view()], &mut [out_huge.view_mut()])
            .unwrap();
            assert_eq!(out_huge.to_f32(), vec![42.0]);
        }
    }
}
