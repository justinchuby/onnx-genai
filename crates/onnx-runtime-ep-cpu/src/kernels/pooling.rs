//! N-D spatial pooling kernels.

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::{check_arity, write_dense_bytes};
use crate::dtype::{to_dense, to_dense_f32_widen, write_dense, write_dense_f32_narrow};
use crate::strided::{next_index, numel};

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
    ) -> (Vec<usize>, Vec<usize>) {
        let dims = spatial.len();
        let mut output = Vec::with_capacity(dims);
        let mut pads = self.pads.clone();
        for axis in 0..dims {
            let effective = self.dilations[axis] * (self.kernel[axis] - 1) + 1;
            let (begin, end, out) = match auto_pad {
                AutoPad::SameUpper | AutoPad::SameLower => {
                    let out = spatial[axis].div_ceil(self.strides[axis]);
                    let total = ((out.saturating_sub(1)) * self.strides[axis] + effective)
                        .saturating_sub(spatial[axis]);
                    let begin = if matches!(auto_pad, AutoPad::SameUpper) {
                        total / 2
                    } else {
                        total - total / 2
                    };
                    (begin, total - begin, out)
                }
                AutoPad::Valid => (
                    0,
                    0,
                    (((spatial[axis] as i64 - effective as i64) / self.strides[axis] as i64) + 1)
                        .max(0) as usize,
                ),
                AutoPad::NotSet => {
                    let numerator =
                        spatial[axis] as i64 + pads[axis] as i64 + pads[axis + dims] as i64
                            - effective as i64;
                    let stride = self.strides[axis] as i64;
                    let mut out = (numerator.div_euclid(stride)
                        + i64::from(ceil_mode && numerator.rem_euclid(stride) != 0)
                        + 1)
                    .max(0) as usize;
                    if ceil_mode
                        && out > 0
                        && (out - 1) * self.strides[axis] >= spatial[axis] + pads[axis]
                    {
                        out -= 1;
                    }
                    (pads[axis], pads[axis + dims], out)
                }
            };
            pads[axis] = begin;
            pads[axis + dims] = end;
            output.push(out);
        }
        (output, pads)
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

trait PoolScalar: Copy + PartialOrd + std::ops::AddAssign + std::ops::Div<Output = Self> {
    const ZERO: Self;
    const NEG_INFINITY: Self;
    fn from_count(count: usize) -> Self;
    fn lp_power(self, p: i32) -> Self;
    fn lp_root(self, p: i32) -> Self;
}

macro_rules! impl_pool_scalar {
    ($t:ty) => {
        impl PoolScalar for $t {
            const ZERO: Self = 0.0;
            const NEG_INFINITY: Self = <$t>::NEG_INFINITY;
            fn from_count(count: usize) -> Self {
                count as Self
            }
            fn lp_power(self, p: i32) -> Self {
                self.abs().powi(p)
            }
            fn lp_root(self, p: i32) -> Self {
                self.powf(1.0 / p as Self)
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
    /// Walk the validated dense input in row-major kernel order. Output staging
    /// remains call-local so strided/aliased tensor boundaries keep their prior
    /// materialization semantics; only the window-coordinate scratch is reused.
    fn pool_dense<T: PoolScalar>(
        &self,
        x: &[T],
        x_shape: &[usize],
        output_spatial: &[usize],
        pads: &[usize],
        indices_requested: bool,
    ) -> (Vec<T>, Vec<i64>) {
        let spatial = &x_shape[2..];
        let output_size = onnx_runtime_ir::checked_numel(output_spatial).unwrap_or(0);
        if x_shape[0] == 0 || x_shape[1] == 0 || output_size == 0 {
            return (Vec::new(), Vec::new());
        }
        let spatial_size = numel(spatial);
        let kernel_size = numel(&self.params.kernel);
        let elements = x_shape[0] * x_shape[1] * output_size;
        let mut values = Vec::with_capacity(elements);
        let mut indices = if indices_requested {
            Vec::with_capacity(elements)
        } else {
            Vec::new()
        };
        // One invocation owns its rank-sized workspace. Neither output windows
        // nor kernel samples allocate coordinates; no retained cache is needed.
        let mut out_coords = vec![0; spatial.len()];
        let mut starts = vec![0isize; spatial.len()];
        let mut kernel_coords = vec![0; spatial.len()];
        let mut input_coords = vec![0; spatial.len()];
        for nc in 0..x_shape[0] * x_shape[1] {
            out_coords.fill(0);
            for _ in 0..output_size {
                for (axis, start) in starts.iter_mut().enumerate() {
                    *start = (out_coords[axis] * self.params.strides[axis]) as isize
                        - pads[axis] as isize;
                }
                let mut sum = T::ZERO;
                let mut count = 0usize;
                let mut maximum = T::NEG_INFINITY;
                let mut maximum_index = 0usize;
                kernel_coords.fill(0);
                for _ in 0..kernel_size {
                    let mut in_bounds = true;
                    for axis in 0..spatial.len() {
                        let coordinate = starts[axis]
                            + (kernel_coords[axis] * self.params.dilations[axis]) as isize;
                        if coordinate < 0 || coordinate >= spatial[axis] as isize {
                            in_bounds = false;
                            break;
                        }
                        input_coords[axis] = coordinate as usize;
                    }
                    // Advance even for padding-only samples, preserving the old
                    // row-major order of floating-point accumulation and ties.
                    next_index(&self.params.kernel, &mut kernel_coords);
                    if !in_bounds {
                        continue;
                    }
                    let index = nc * spatial_size + spatial_index(&input_coords, spatial, false);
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
                            if value > maximum {
                                maximum = value;
                                if indices_requested {
                                    maximum_index = nc * spatial_size
                                        + spatial_index(&input_coords, spatial, storage_order);
                                }
                            }
                        }
                    }
                }
                match self.kind {
                    PoolKind::Average { include_pad } => {
                        let divisor = if include_pad { kernel_size } else { count };
                        values.push(if divisor == 0 {
                            T::ZERO
                        } else {
                            sum / T::from_count(divisor)
                        });
                    }
                    PoolKind::Lp { p } => {
                        values.push(if count == 0 { T::ZERO } else { sum.lp_root(p) });
                    }
                    PoolKind::Max { .. } => {
                        values.push(maximum);
                        if indices_requested {
                            indices.push(maximum_index as i64);
                        }
                    }
                }
                next_index(output_spatial, &mut out_coords);
            }
        }
        (values, indices)
    }
}

impl Kernel for PoolKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Pool", inputs, outputs, 1, 1, 1)?;
        let x_shape = inputs[0].shape;
        if x_shape.len() < 3 {
            return Err(EpError::KernelFailed(
                "Pool: input must have rank >= 3".into(),
            ));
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
        let spatial = &x_shape[2..];
        let (output_spatial, pads) =
            self.params
                .output_shape(spatial, self.auto_pad, self.ceil_mode);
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

        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
        if try_bnns_pool(self, inputs, outputs, &expected, &pads)? {
            POOL_BNNS_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
        POOL_SCALAR_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        if matches!(self.kind, PoolKind::Lp { .. }) {
            if inputs[0].dtype != outputs[0].dtype {
                return Err(EpError::KernelFailed(format!(
                    "LpPool: output Y must match input X dtype {:?}, got {:?}",
                    inputs[0].dtype, outputs[0].dtype
                )));
            }
            if inputs[0].dtype == DataType::Float64 {
                let x = to_dense::<f64>(&inputs[0])?;
                let (values, _) = self.pool_dense(&x, x_shape, &output_spatial, &pads, false);
                return write_dense(&mut outputs[0], &values);
            }
        }
        let x = to_dense_f32_widen("Pool", &inputs[0])?;
        let (values, indices) =
            self.pool_dense(&x, x_shape, &output_spatial, &pads, outputs.len() == 2);
        write_dense_f32_narrow("Pool", &mut outputs[0], &values)?;
        if outputs.len() == 2 {
            write_dense_bytes(
                &mut outputs[1],
                &indices
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
        }
        Ok(())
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

impl Kernel for GlobalPoolKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("GlobalPool", inputs, outputs, 1, 1, 1)?;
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

        let x = to_dense_f32_widen("GlobalPool", &inputs[0])?;
        let spatial_size = numel(&shape[2..]);
        let mut values = Vec::with_capacity(shape[0] * shape[1]);
        for nc in 0..shape[0] * shape[1] {
            let input = &x[nc * spatial_size..(nc + 1) * spatial_size];
            let value = match self.kind {
                GlobalPoolKind::Max => input.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                GlobalPoolKind::Average if spatial_size != 0 => {
                    input.iter().sum::<f32>() / spatial_size as f32
                }
                GlobalPoolKind::Lp(p) if spatial_size != 0 => input
                    .iter()
                    .map(|value| value.abs().powi(p))
                    .sum::<f32>()
                    .powf(1.0 / p as f32),
                GlobalPoolKind::Average | GlobalPoolKind::Lp(_) => 0.0,
            };
            values.push(value);
        }
        write_dense_f32_narrow("GlobalPool", &mut outputs[0], &values)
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
                            sum += value.abs().powi(p);
                            count += 1;
                        }
                        PoolKind::Max { storage_order } => {
                            if value > maximum {
                                maximum = value;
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
                                parameters.output_shape(&spatial, auto_pad, ceil_mode);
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
            let (out, pads) = parameters.output_shape(&shape[2..], AutoPad::NotSet, false);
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
}
