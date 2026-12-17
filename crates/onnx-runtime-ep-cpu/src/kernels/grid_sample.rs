//! `GridSample`: 2-D and volumetric sampling over normalized coordinate grids.

use std::borrow::Cow;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::check_arity;
use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed,
    to_dense_f32_widen, validate_host_output, write_dense,
};

const MIN_PARALLEL_GRIDSAMPLE_ELEMS: usize = if cfg!(miri) { 64 } else { 16 * 1024 };
const GRIDSAMPLE_TASK_WORK_ELEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };

#[cfg(test)]
static PARALLEL_GRIDSAMPLE_NATIVE_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_parallel_gridsample_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if matches!(backend, crate::task_runtime::Backend::Native) {
        PARALLEL_GRIDSAMPLE_NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

trait GridSampleScalar:
    Copy
    + Send
    + Sync
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::AddAssign
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Rem<Output = Self>
{
    const ZERO: Self;
    const HALF: Self;
    const NEG_HALF: Self;
    const ONE: Self;
    const TWO: Self;
    const CUBIC_A: Self;
    const THREE: Self;
    const FOUR: Self;
    const FIVE: Self;
    const EIGHT: Self;

    fn from_usize(v: usize) -> Self;
    fn from_i128(v: i128) -> Self;
    fn mul_add_val(self, a: Self, b: Self) -> Self;
    fn abs_val(self) -> Self;
    fn floor_val(self) -> Self;
    fn round_ties_even_val(self) -> Self;
    fn clamp_val(self, lo: Self, hi: Self) -> Self;
    fn is_finite_val(self) -> bool;
    fn is_nan_val(self) -> bool;
    fn to_i128_checked(self) -> Option<i128>;
    fn to_usize_clamped(self, max: usize) -> usize;
    fn pow2(self) -> Self {
        self * self
    }
    fn pow3(self) -> Self {
        self * self * self
    }
}

macro_rules! impl_grid_sample_scalar {
    ($t:ty) => {
        impl GridSampleScalar for $t {
            const ZERO: Self = 0.0;
            const HALF: Self = 0.5;
            const NEG_HALF: Self = -0.5;
            const ONE: Self = 1.0;
            const TWO: Self = 2.0;
            const CUBIC_A: Self = -0.75;
            const THREE: Self = 3.0;
            const FOUR: Self = 4.0;
            const FIVE: Self = 5.0;
            const EIGHT: Self = 8.0;

            #[inline]
            fn from_usize(v: usize) -> Self {
                v as Self
            }
            #[inline]
            fn from_i128(v: i128) -> Self {
                v as Self
            }
            #[inline]
            fn mul_add_val(self, a: Self, b: Self) -> Self {
                self.mul_add(a, b)
            }
            #[inline]
            fn abs_val(self) -> Self {
                self.abs()
            }
            #[inline]
            fn floor_val(self) -> Self {
                self.floor()
            }
            #[inline]
            fn round_ties_even_val(self) -> Self {
                self.round_ties_even()
            }
            #[inline]
            fn clamp_val(self, lo: Self, hi: Self) -> Self {
                self.clamp(lo, hi)
            }
            #[inline]
            fn is_finite_val(self) -> bool {
                self.is_finite()
            }
            #[inline]
            fn is_nan_val(self) -> bool {
                self.is_nan()
            }
            #[inline]
            fn to_i128_checked(self) -> Option<i128> {
                if !self.is_finite() {
                    return None;
                }
                // Keep comfortable headroom for stencil offsets (-2..=+2).
                const LIMIT: f64 = 1.0e30;
                let v = self as f64;
                if v.abs() > LIMIT {
                    return None;
                }
                Some(self as i128)
            }
            #[inline]
            fn to_usize_clamped(self, max: usize) -> usize {
                if !self.is_finite() || self <= 0.0 {
                    0
                } else {
                    (self as usize).min(max)
                }
            }
        }
    };
}
impl_grid_sample_scalar!(f32);
impl_grid_sample_scalar!(f64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Linear,
    Nearest,
    Cubic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PaddingMode {
    Zeros,
    Border,
    Reflection,
}

pub struct GridSampleKernel {
    mode: Mode,
    padding_mode: PaddingMode,
    align_corners: bool,
    since_version: u32,
}

pub struct GridSampleFactory {
    pub since_version: u32,
}

impl KernelFactory for GridSampleFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let mode = match node
            .attr("mode")
            .and_then(Attribute::as_str)
            .unwrap_or("linear")
        {
            "linear" | "bilinear" => Mode::Linear,
            "nearest" => Mode::Nearest,
            "cubic" | "bicubic" => Mode::Cubic,
            other => {
                return Err(EpError::KernelFailed(format!(
                    "GridSample: unsupported mode {other:?}; expected linear, nearest, or cubic"
                )));
            }
        };
        let padding_mode = match node
            .attr("padding_mode")
            .and_then(Attribute::as_str)
            .unwrap_or("zeros")
        {
            "zeros" => PaddingMode::Zeros,
            "border" => PaddingMode::Border,
            "reflection" => PaddingMode::Reflection,
            other => {
                return Err(EpError::KernelFailed(format!(
                    "GridSample: unsupported padding_mode {other:?}; expected zeros, border, or reflection"
                )));
            }
        };
        Ok(Box::new(GridSampleKernel {
            mode,
            padding_mode,
            align_corners: node
                .attr("align_corners")
                .and_then(Attribute::as_int)
                .unwrap_or(0)
                != 0,
            since_version: self.since_version,
        }))
    }
}

impl GridSampleKernel {
    #[inline]
    fn unnormalize<T: GridSampleScalar>(&self, coordinate: T, size: usize) -> T {
        if self.align_corners {
            let half = T::from_usize(size.saturating_sub(1)) / T::TWO;
            coordinate.mul_add_val(half, half)
        } else {
            let s = T::from_usize(size);
            coordinate.mul_add_val(s / T::TWO, (s - T::ONE) / T::TWO)
        }
    }

    #[inline]
    fn reflect<T: GridSampleScalar>(&self, coordinate: T, size: usize) -> T {
        if size <= 1 || !coordinate.is_finite_val() {
            return T::ZERO;
        }
        let max_idx = T::from_usize(size - 1);
        let (low, high) = if self.align_corners {
            (T::ZERO, max_idx)
        } else {
            (T::NEG_HALF, T::from_usize(size) - T::HALF)
        };
        let span = high - low;
        let period = T::TWO * span;
        let mut offset = (coordinate - low) % period;
        if offset < T::ZERO {
            offset += period;
        }
        (if offset <= span {
            low + offset
        } else {
            high - (offset - span)
        })
        .clamp_val(T::ZERO, max_idx)
    }

    #[inline]
    fn source_coordinate<T: GridSampleScalar>(&self, coordinate: T, size: usize) -> T {
        let coordinate = self.unnormalize(coordinate, size);
        match self.padding_mode {
            PaddingMode::Zeros => coordinate,
            PaddingMode::Border => {
                if coordinate.is_nan_val() {
                    coordinate
                } else {
                    coordinate.clamp_val(T::ZERO, T::from_usize(size.saturating_sub(1)))
                }
            }
            PaddingMode::Reflection => self.reflect(coordinate, size),
        }
    }

    #[inline]
    fn map_index<T: GridSampleScalar>(&self, index: i128, size: usize) -> Option<usize> {
        if size == 0 {
            return None;
        }
        let max_i = (size - 1) as i128;
        match self.padding_mode {
            PaddingMode::Zeros => (0..=max_i).contains(&index).then_some(index as usize),
            PaddingMode::Border => Some(index.clamp(0, max_i) as usize),
            PaddingMode::Reflection => {
                if size == 1 {
                    return Some(0);
                }
                // Exact integer reflection for both align_corners=true (period 2*(size-1))
                // and align_corners=false (bounds -0.5..size-0.5 -> period 2*size).
                let reflected = if self.align_corners {
                    let span = max_i;
                    let period = 2 * span;
                    let m = index.rem_euclid(period);
                    if m <= span { m } else { period - m }
                } else {
                    let period = 2 * (size as i128);
                    let m = index.rem_euclid(period);
                    if m < size as i128 {
                        m
                    } else {
                        period - 1 - m
                    }
                };
                Some(reflected.clamp(0, max_i) as usize)
            }
        }
    }

    #[inline]
    fn sample_2d<T: GridSampleScalar>(
        &self,
        input: &[T],
        offset: usize,
        height: usize,
        width: usize,
        y: i128,
        x: i128,
    ) -> T {
        let Some(y) = self.map_index::<T>(y, height) else {
            return T::ZERO;
        };
        let Some(x) = self.map_index::<T>(x, width) else {
            return T::ZERO;
        };
        input[offset + y * width + x]
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn sample_3d<T: GridSampleScalar>(
        &self,
        input: &[T],
        offset: usize,
        depth: usize,
        height: usize,
        width: usize,
        z: i128,
        y: i128,
        x: i128,
    ) -> T {
        let Some(z) = self.map_index::<T>(z, depth) else {
            return T::ZERO;
        };
        let Some(y) = self.map_index::<T>(y, height) else {
            return T::ZERO;
        };
        let Some(x) = self.map_index::<T>(x, width) else {
            return T::ZERO;
        };
        input[offset + (z * height + y) * width + x]
    }

    #[inline]
    fn coord_stencil_outside_zeros<T: GridSampleScalar>(
        &self,
        coord: T,
        size: usize,
        margin: i128,
    ) -> bool {
        self.padding_mode == PaddingMode::Zeros
            && (coord < T::from_i128(-margin) || coord > T::from_i128((size as i128 - 1) + margin))
    }

    #[inline]
    fn cubic_weight<T: GridSampleScalar>(distance: T) -> T {
        let a = T::CUBIC_A;
        let d = distance.abs_val();
        if d <= T::ONE {
            (a + T::TWO) * d.pow3() - (a + T::THREE) * d.pow2() + T::ONE
        } else if d < T::TWO {
            a * d.pow3() - T::FIVE * a * d.pow2() + T::EIGHT * a * d - T::FOUR * a
        } else {
            T::ZERO
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_channel_2d<T, OutT>(
        &self,
        input: &[T],
        grid: &[T],
        n: usize,
        c: usize,
        channels: usize,
        height: usize,
        width: usize,
        out_height: usize,
        out_width: usize,
        dst: &mut [MaybeUninit<OutT>],
        narrow: impl Copy + Fn(T) -> OutT,
    ) where
        T: GridSampleScalar,
    {
        let offset = (n * channels + c) * height * width;
        let mut slot = 0usize;
        for oy in 0..out_height {
            for ox in 0..out_width {
                let grid_offset = ((n * out_height + oy) * out_width + ox) * 2;
                let x = self.source_coordinate(grid[grid_offset], width);
                let y = self.source_coordinate(grid[grid_offset + 1], height);
                let value = if !x.is_finite_val() || !y.is_finite_val() {
                    T::ZERO
                } else {
                    match self.mode {
                        Mode::Nearest => {
                            if self.coord_stencil_outside_zeros(x, width, 1)
                                || self.coord_stencil_outside_zeros(y, height, 1)
                            {
                                T::ZERO
                            } else {
                                match (
                                    y.round_ties_even_val().to_i128_checked(),
                                    x.round_ties_even_val().to_i128_checked(),
                                ) {
                                    (Some(yi), Some(xi)) => {
                                        let yi = if self.padding_mode == PaddingMode::Reflection {
                                            y.round_ties_even_val().to_usize_clamped(height - 1)
                                                as i128
                                        } else {
                                            yi
                                        };
                                        let xi = if self.padding_mode == PaddingMode::Reflection {
                                            x.round_ties_even_val().to_usize_clamped(width - 1)
                                                as i128
                                        } else {
                                            xi
                                        };
                                        self.sample_2d(input, offset, height, width, yi, xi)
                                    }
                                    _ => T::ZERO,
                                }
                            }
                        }
                        Mode::Linear => {
                            if self.coord_stencil_outside_zeros(x, width, 1)
                                || self.coord_stencil_outside_zeros(y, height, 1)
                            {
                                T::ZERO
                            } else if let (Some(x0), Some(y0)) = (
                                x.floor_val().to_i128_checked(),
                                y.floor_val().to_i128_checked(),
                            ) {
                                let dx = x - T::from_i128(x0);
                                let dy = y - T::from_i128(y0);
                                let top = self.sample_2d(input, offset, height, width, y0, x0)
                                    * (T::ONE - dx)
                                    + self.sample_2d(input, offset, height, width, y0, x0 + 1) * dx;
                                let bottom =
                                    self.sample_2d(input, offset, height, width, y0 + 1, x0)
                                        * (T::ONE - dx)
                                        + self.sample_2d(
                                            input,
                                            offset,
                                            height,
                                            width,
                                            y0 + 1,
                                            x0 + 1,
                                        ) * dx;
                                top * (T::ONE - dy) + bottom * dy
                            } else {
                                T::ZERO
                            }
                        }
                        Mode::Cubic => {
                            if self.coord_stencil_outside_zeros(x, width, 2)
                                || self.coord_stencil_outside_zeros(y, height, 2)
                            {
                                T::ZERO
                            } else if let (Some(x0), Some(y0)) = (
                                x.floor_val().to_i128_checked(),
                                y.floor_val().to_i128_checked(),
                            ) {
                                let mut value = T::ZERO;
                                for iy in -1i128..=2 {
                                    let wy = Self::cubic_weight(y - T::from_i128(y0 + iy));
                                    for ix in -1i128..=2 {
                                        let wx = Self::cubic_weight(x - T::from_i128(x0 + ix));
                                        value += wy
                                            * wx
                                            * self.sample_2d(
                                                input,
                                                offset,
                                                height,
                                                width,
                                                y0 + iy,
                                                x0 + ix,
                                            );
                                    }
                                }
                                value
                            } else {
                                T::ZERO
                            }
                        }
                    }
                };
                dst[slot].write(narrow(value));
                slot += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_channel_3d<T, OutT>(
        &self,
        input: &[T],
        grid: &[T],
        n: usize,
        c: usize,
        channels: usize,
        depth: usize,
        height: usize,
        width: usize,
        out_depth: usize,
        out_height: usize,
        out_width: usize,
        dst: &mut [MaybeUninit<OutT>],
        narrow: impl Copy + Fn(T) -> OutT,
    ) where
        T: GridSampleScalar,
    {
        let offset = (n * channels + c) * depth * height * width;
        let mut slot = 0usize;
        for oz in 0..out_depth {
            for oy in 0..out_height {
                for ox in 0..out_width {
                    let grid_offset =
                        (((n * out_depth + oz) * out_height + oy) * out_width + ox) * 3;
                    let x = self.source_coordinate(grid[grid_offset], width);
                    let y = self.source_coordinate(grid[grid_offset + 1], height);
                    let z = self.source_coordinate(grid[grid_offset + 2], depth);
                    let value = if !x.is_finite_val() || !y.is_finite_val() || !z.is_finite_val() {
                        T::ZERO
                    } else {
                        match self.mode {
                            Mode::Nearest => {
                                if self.coord_stencil_outside_zeros(x, width, 1)
                                    || self.coord_stencil_outside_zeros(y, height, 1)
                                    || self.coord_stencil_outside_zeros(z, depth, 1)
                                {
                                    T::ZERO
                                } else {
                                    match (
                                        z.round_ties_even_val().to_i128_checked(),
                                        y.round_ties_even_val().to_i128_checked(),
                                        x.round_ties_even_val().to_i128_checked(),
                                    ) {
                                        (Some(zi), Some(yi), Some(xi)) => self.sample_3d(
                                            input, offset, depth, height, width, zi, yi, xi,
                                        ),
                                        _ => T::ZERO,
                                    }
                                }
                            }
                            Mode::Linear => {
                                if self.coord_stencil_outside_zeros(x, width, 1)
                                    || self.coord_stencil_outside_zeros(y, height, 1)
                                    || self.coord_stencil_outside_zeros(z, depth, 1)
                                {
                                    T::ZERO
                                } else if let (Some(x0), Some(y0), Some(z0)) = (
                                    x.floor_val().to_i128_checked(),
                                    y.floor_val().to_i128_checked(),
                                    z.floor_val().to_i128_checked(),
                                ) {
                                    let dx = x - T::from_i128(x0);
                                    let dy = y - T::from_i128(y0);
                                    let dz = z - T::from_i128(z0);
                                    let mut value = T::ZERO;
                                    for (z_index, wz) in [(z0, T::ONE - dz), (z0 + 1, dz)] {
                                        for (y_index, wy) in [(y0, T::ONE - dy), (y0 + 1, dy)] {
                                            for (x_index, wx) in [(x0, T::ONE - dx), (x0 + 1, dx)] {
                                                value += wz
                                                    * wy
                                                    * wx
                                                    * self.sample_3d(
                                                        input, offset, depth, height, width,
                                                        z_index, y_index, x_index,
                                                    );
                                            }
                                        }
                                    }
                                    value
                                } else {
                                    T::ZERO
                                }
                            }
                            Mode::Cubic => unreachable!("cubic rank-5 input was rejected"),
                        }
                    };
                    dst[slot].write(narrow(value));
                    slot += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_typed<T, OutT>(
        &self,
        inputs: &[TensorView],
        output: &mut TensorMut,
        out_len: usize,
        load_x: impl for<'a> FnOnce(&'a TensorView<'_>) -> Result<Cow<'a, [T]>>,
        load_grid: impl for<'a> FnOnce(&'a TensorView<'_>) -> Result<Cow<'a, [T]>>,
        narrow: impl Copy + Fn(T) -> OutT + Sync,
    ) -> Result<()>
    where
        T: GridSampleScalar,
        OutT: NumericElem + Copy + Send + Sync,
    {
        let x_shape = inputs[0].shape;
        let grid_shape = inputs[1].shape;
        let rank = x_shape.len();
        let batch = x_shape[0];
        let channels = x_shape[1];
        let nc_total = batch * channels;
        let out_spatial_elems = if rank == 4 {
            grid_shape[1] * grid_shape[2]
        } else {
            grid_shape[1] * grid_shape[2] * grid_shape[3]
        };

        let mut staged: Vec<OutT> = Vec::new();
        let direct;
        {
            // Keep both borrowed inputs strictly local so Stacked Borrows ends
            // their borrows before staged writeback into aliased output memory.
            let x_cow = load_x(&inputs[0])?;
            let g_cow = load_grid(&inputs[1])?;
            let mut read_ranges = Vec::with_capacity(2);
            if let Cow::Borrowed(s) = &x_cow {
                read_ranges.push(slice_byte_range(s));
            }
            if let Cow::Borrowed(s) = &g_cow {
                read_ranges.push(slice_byte_range(s));
            }
            direct = output_direct_write_eligible_typed::<OutT>(output, out_len, &read_ranges);

            let fill = |dst_all: &mut [MaybeUninit<OutT>]| {
                let x: &[T] = &x_cow;
                let g: &[T] = &g_cow;
                let run_channel = |nc: usize, ch_dst: &mut [MaybeUninit<OutT>]| {
                    let n = nc / channels;
                    let c = nc % channels;
                    if rank == 4 {
                        self.sample_channel_2d(
                            x,
                            g,
                            n,
                            c,
                            channels,
                            x_shape[2],
                            x_shape[3],
                            grid_shape[1],
                            grid_shape[2],
                            ch_dst,
                            narrow,
                        );
                    } else {
                        self.sample_channel_3d(
                            x,
                            g,
                            n,
                            c,
                            channels,
                            x_shape[2],
                            x_shape[3],
                            x_shape[4],
                            grid_shape[1],
                            grid_shape[2],
                            grid_shape[3],
                            ch_dst,
                            narrow,
                        );
                    }
                };

                if nc_total >= 2
                    && out_len >= MIN_PARALLEL_GRIDSAMPLE_ELEMS
                    && crate::task_runtime::caller_has_standard_fp_mode()
                {
                    let min_nc =
                        (GRIDSAMPLE_TASK_WORK_ELEMS / out_spatial_elems.max(1)).clamp(1, nc_total);
                    if nc_total / min_nc >= 2 {
                        let backend = crate::task_runtime::chunk_runs_mut(
                            dst_all,
                            out_spatial_elems,
                            min_nc,
                            |start_nc, run| {
                                let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                                for (local_nc, ch_dst) in
                                    run.chunks_exact_mut(out_spatial_elems).enumerate()
                                {
                                    run_channel(start_nc + local_nc, ch_dst);
                                }
                            },
                        );
                        record_parallel_gridsample_dispatch(backend);
                        return;
                    }
                }
                for (nc, ch_dst) in dst_all.chunks_exact_mut(out_spatial_elems).enumerate() {
                    run_channel(nc, ch_dst);
                }
            };

            if direct {
                // SAFETY: `output_direct_write_eligible_typed` proved aligned,
                // contiguous host storage of `out_len` `OutT`s disjoint from reads.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        output.data_ptr_mut::<MaybeUninit<OutT>>(),
                        out_len,
                    )
                };
                fill(dst);
            } else {
                staged.try_reserve_exact(out_len).map_err(|_| {
                    EpError::KernelFailed(format!(
                        "GridSample: failed to allocate {out_len} output elements; reduce tensor dimensions"
                    ))
                })?;
                fill(&mut staged.spare_capacity_mut()[..out_len]);
                // SAFETY: `fill` initializes every slot in `0..out_len`.
                unsafe { staged.set_len(out_len) };
            }
        }
        if direct {
            return Ok(());
        }
        write_dense(output, &staged)
    }
}

fn load_grid_f64<'a>(view: &'a TensorView<'_>) -> Result<Cow<'a, [f64]>> {
    if view.dtype == DataType::Float64 {
        to_dense_borrowed::<f64>("GridSample", view)
    } else {
        Ok(Cow::Owned(
            to_dense_f32_widen("GridSample", view)?
                .iter()
                .map(|&v| f64::from(v))
                .collect(),
        ))
    }
}

impl Kernel for GridSampleKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("GridSample", inputs, outputs, 2, 2, 1)?;
        for (slot, input) in inputs.iter().enumerate() {
            input.validate()?;
            if !input.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "GridSample: input {slot} is on non-host device {:?}; transfer it to CPU first",
                        input.device
                    ),
                });
            }
        }
        validate_host_output("GridSample", &outputs[0])?;
        if inputs[0].dtype != outputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "GridSample: output dtype {:?} must match X dtype {:?}",
                outputs[0].dtype, inputs[0].dtype
            )));
        }
        if !matches!(
            inputs[0].dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
        ) {
            return Err(EpError::KernelFailed(format!(
                "GridSample: unsupported X dtype {:?}; expected Float16, BFloat16, Float32, or Float64",
                inputs[0].dtype
            )));
        }
        if !matches!(
            inputs[1].dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
        ) {
            return Err(EpError::KernelFailed(format!(
                "GridSample: unsupported grid dtype {:?}; expected Float16, BFloat16, Float32, or Float64",
                inputs[1].dtype
            )));
        }
        let x_shape = inputs[0].shape;
        let grid_shape = inputs[1].shape;
        let rank = x_shape.len();
        if !matches!(rank, 4 | 5) {
            return Err(EpError::KernelFailed(
                "GridSample: X must have rank 4 (2-D) or 5 (volumetric)".into(),
            ));
        }
        if rank == 5 && self.since_version < 20 {
            return Err(EpError::KernelFailed(
                "GridSample: 3D input requires opset 20 or later".into(),
            ));
        }
        if grid_shape.len() != rank
            || grid_shape[0] != x_shape[0]
            || grid_shape[rank - 1] != rank - 2
        {
            return Err(EpError::KernelFailed(format!(
                "GridSample: grid must have shape [N, spatial..., {}] with the same batch as X",
                rank - 2
            )));
        }
        if rank == 5 && self.mode == Mode::Cubic {
            return Err(EpError::KernelFailed(
                "GridSample: cubic mode is defined only for 2-D input".into(),
            ));
        }

        let expected_output = if rank == 4 {
            vec![x_shape[0], x_shape[1], grid_shape[1], grid_shape[2]]
        } else {
            vec![
                x_shape[0],
                x_shape[1],
                grid_shape[1],
                grid_shape[2],
                grid_shape[3],
            ]
        };
        if outputs[0].shape != expected_output {
            return Err(EpError::KernelFailed(format!(
                "GridSample: output shape {:?}, expected {expected_output:?}",
                outputs[0].shape
            )));
        }
        if expected_output.contains(&0) {
            return Ok(());
        }
        if x_shape[2..].contains(&0) {
            return Err(EpError::KernelFailed(
                "GridSample: input spatial dimensions must be non-zero".into(),
            ));
        }
        let out_len = onnx_runtime_ir::checked_numel(&expected_output).ok_or_else(|| {
            EpError::KernelFailed("GridSample: output element count overflows usize".into())
        })?;

        let use_f64 = inputs[0].dtype == DataType::Float64
            || inputs[1].dtype == DataType::Float64
            || x_shape[2..].iter().any(|&d| d > (1usize << 24));
        if use_f64 {
            match inputs[0].dtype {
                DataType::Float64 => self.execute_typed::<f64, f64>(
                    inputs,
                    &mut outputs[0],
                    out_len,
                    load_grid_f64,
                    load_grid_f64,
                    |v| v,
                ),
                DataType::Float32 => self.execute_typed::<f64, f32>(
                    inputs,
                    &mut outputs[0],
                    out_len,
                    load_grid_f64,
                    load_grid_f64,
                    |v| v as f32,
                ),
                DataType::Float16 => self.execute_typed::<f64, half::f16>(
                    inputs,
                    &mut outputs[0],
                    out_len,
                    load_grid_f64,
                    load_grid_f64,
                    half::f16::from_f64,
                ),
                DataType::BFloat16 => self.execute_typed::<f64, half::bf16>(
                    inputs,
                    &mut outputs[0],
                    out_len,
                    load_grid_f64,
                    load_grid_f64,
                    half::bf16::from_f64,
                ),
                _ => unreachable!("dtype validated above"),
            }
        } else {
            match inputs[0].dtype {
                DataType::Float32 => self.execute_typed::<f32, f32>(
                    inputs,
                    &mut outputs[0],
                    out_len,
                    |v| to_dense_borrowed::<f32>("GridSample", v),
                    |v| to_dense_f32_widen("GridSample", v),
                    |v| v,
                ),
                DataType::Float16 => self.execute_typed::<f32, half::f16>(
                    inputs,
                    &mut outputs[0],
                    out_len,
                    |v| to_dense_f32_widen("GridSample", v),
                    |v| to_dense_f32_widen("GridSample", v),
                    half::f16::from_f32,
                ),
                DataType::BFloat16 => self.execute_typed::<f32, half::bf16>(
                    inputs,
                    &mut outputs[0],
                    out_len,
                    |v| to_dense_f32_widen("GridSample", v),
                    |v| to_dense_f32_widen("GridSample", v),
                    half::bf16::from_f32,
                ),
                _ => unreachable!("dtype validated above"),
            }
        }
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        input_idx < 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{build_cpu_registry, testutil::Owned};
    use onnx_runtime_ir::{Node, NodeId};

    #[test]
    fn grid_sample_bf16_matches_widened_f32_reference() {
        let x_vals = [1.0f32, 2.0, 3.0, 4.0];
        let grid_vals = [-1.0f32, -1.0, 0.0, 0.0];
        let x_f32 = Owned::f32(&[1, 1, 2, 2], &x_vals);
        let grid_f32 = Owned::f32(&[1, 1, 2, 2], &grid_vals);
        let mut ref_out = Owned::zeros_f32(&[1, 1, 1, 2]);
        kernel(16, Mode::Linear, PaddingMode::Zeros, true)
            .execute(&[x_f32.view(), grid_f32.view()], &mut [ref_out.view_mut()])
            .unwrap();

        let x_bf16 = Owned::bf16(&[1, 1, 2, 2], &x_vals);
        let grid_bf16 = Owned::bf16(&[1, 1, 2, 2], &grid_vals);
        let mut bf16_out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[1, 1, 1, 2]);
        kernel(16, Mode::Linear, PaddingMode::Zeros, true)
            .execute(
                &[x_bf16.view(), grid_bf16.view()],
                &mut [bf16_out.view_mut()],
            )
            .unwrap();

        for (&r, &g) in ref_out
            .to_f32()
            .iter()
            .zip(bf16_out.to_bf16_as_f32().iter())
        {
            assert!(
                (r - g).abs() <= 0.03 * r.abs().max(1.0),
                "grid_sample bf16 {g} vs f32 {r}"
            );
        }
    }

    fn kernel(
        since_version: u32,
        mode: Mode,
        padding_mode: PaddingMode,
        align_corners: bool,
    ) -> GridSampleKernel {
        GridSampleKernel {
            mode,
            padding_mode,
            align_corners,
            since_version,
        }
    }

    #[test]
    fn nearest_and_linear_2d_sample_expected_pixels() {
        let x = Owned::f32(&[1, 1, 2, 2], &[1., 2., 3., 4.]);
        let grid = Owned::f32(&[1, 1, 2, 2], &[-1., -1., 0., 0.]);
        let mut nearest = Owned::zeros_f32(&[1, 1, 1, 2]);
        kernel(16, Mode::Nearest, PaddingMode::Zeros, true)
            .execute(&[x.view(), grid.view()], &mut [nearest.view_mut()])
            .unwrap();
        assert_eq!(nearest.to_f32(), vec![1., 1.]);

        let mut linear = Owned::zeros_f32(&[1, 1, 1, 2]);
        kernel(16, Mode::Linear, PaddingMode::Zeros, true)
            .execute(&[x.view(), grid.view()], &mut [linear.view_mut()])
            .unwrap();
        assert_eq!(linear.to_f32(), vec![1., 2.5]);
    }

    #[test]
    fn padding_modes_and_align_corners_map_coordinates_differently() {
        let x = Owned::f32(&[1, 1, 1, 3], &[10., 20., 30.]);
        let grid = Owned::f32(&[1, 1, 3, 2], &[-2., 0., 2., 0., -1.5, 0.]);
        let mut zeros = Owned::zeros_f32(&[1, 1, 1, 3]);
        kernel(16, Mode::Nearest, PaddingMode::Zeros, true)
            .execute(&[x.view(), grid.view()], &mut [zeros.view_mut()])
            .unwrap();
        assert_eq!(zeros.to_f32(), vec![0., 0., 10.]);

        let mut border = Owned::zeros_f32(&[1, 1, 1, 3]);
        kernel(16, Mode::Nearest, PaddingMode::Border, true)
            .execute(&[x.view(), grid.view()], &mut [border.view_mut()])
            .unwrap();
        assert_eq!(border.to_f32(), vec![10., 30., 10.]);

        let mut reflection = Owned::zeros_f32(&[1, 1, 1, 3]);
        kernel(16, Mode::Nearest, PaddingMode::Reflection, true)
            .execute(&[x.view(), grid.view()], &mut [reflection.view_mut()])
            .unwrap();
        assert_eq!(reflection.to_f32(), vec![20., 20., 10.]);

        let edge = Owned::f32(&[1, 1, 1, 2], &[4., 8.]);
        let grid = Owned::f32(&[1, 1, 1, 2], &[-1., 0.]);
        let mut unaligned = Owned::zeros_f32(&[1, 1, 1, 1]);
        kernel(16, Mode::Linear, PaddingMode::Zeros, false)
            .execute(&[edge.view(), grid.view()], &mut [unaligned.view_mut()])
            .unwrap();
        assert_eq!(unaligned.to_f32(), vec![2.]);
        let mut aligned = Owned::zeros_f32(&[1, 1, 1, 1]);
        kernel(16, Mode::Linear, PaddingMode::Zeros, true)
            .execute(&[edge.view(), grid.view()], &mut [aligned.view_mut()])
            .unwrap();
        assert_eq!(aligned.to_f32(), vec![4.]);
    }

    #[test]
    fn cubic_uses_onnx_cubic_coefficient() {
        let x = Owned::f32(&[1, 1, 1, 4], &[0., 10., 20., 30.]);
        let grid = Owned::f32(&[1, 1, 1, 2], &[-0.25, 0.]);
        let mut out = Owned::zeros_f32(&[1, 1, 1, 1]);
        kernel(16, Mode::Cubic, PaddingMode::Border, true)
            .execute(&[x.view(), grid.view()], &mut [out.view_mut()])
            .unwrap();
        assert!((out.to_f32()[0] - 11.660_156).abs() < 1e-5);
    }

    #[test]
    fn volumetric_nearest_and_trilinear_sample_expected_values() {
        let x = Owned::f32(&[1, 1, 2, 2, 2], &[0., 1., 2., 3., 4., 5., 6., 7.]);
        let grid = Owned::f32(&[1, 1, 2, 1, 3], &[-1., -1., -1., 0., 0., 0.]);
        let mut nearest = Owned::zeros_f32(&[1, 1, 1, 2, 1]);
        kernel(20, Mode::Nearest, PaddingMode::Zeros, true)
            .execute(&[x.view(), grid.view()], &mut [nearest.view_mut()])
            .unwrap();
        assert_eq!(nearest.to_f32(), vec![0., 0.]);
        let mut linear = Owned::zeros_f32(&[1, 1, 1, 2, 1]);
        kernel(20, Mode::Linear, PaddingMode::Zeros, true)
            .execute(&[x.view(), grid.view()], &mut [linear.view_mut()])
            .unwrap();
        assert_eq!(linear.to_f32(), vec![0., 3.5]);
    }

    #[test]
    fn registry_gates_volumetric_input_to_opset20() {
        let registry = build_cpu_registry().unwrap();
        let node = Node::new(NodeId(0), "GridSample", vec![], vec![]);
        let input_2d = Owned::f32(&[1, 1, 1, 1], &[1.]);
        let grid_2d = Owned::f32(&[1, 1, 1, 2], &[0., 0.]);
        let input_3d = Owned::f32(&[1, 1, 1, 1, 1], &[1.]);
        let grid_3d = Owned::f32(&[1, 1, 1, 1, 3], &[0., 0., 0.]);

        for opset in [16, 20] {
            let mut output = Owned::zeros_f32(&[1, 1, 1, 1]);
            registry
                .lookup("GridSample", "", opset)
                .unwrap()
                .create(&node, &[])
                .unwrap()
                .execute(&[input_2d.view(), grid_2d.view()], &mut [output.view_mut()])
                .unwrap();
            assert_eq!(output.to_f32(), vec![1.]);
        }

        let mut output = Owned::zeros_f32(&[1, 1, 1, 1, 1]);
        let err = registry
            .lookup("GridSample", "", 16)
            .unwrap()
            .create(&node, &[])
            .unwrap()
            .execute(&[input_3d.view(), grid_3d.view()], &mut [output.view_mut()])
            .unwrap_err();
        assert!(err.to_string().contains("3D input requires opset 20"));

        registry
            .lookup("GridSample", "", 20)
            .unwrap()
            .create(&node, &[])
            .unwrap()
            .execute(&[input_3d.view(), grid_3d.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_f32(), vec![1.]);
    }

    #[test]
    fn grid_sample_f64_precision_aliased_staging_and_parallel_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use std::sync::atomic::Ordering;

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel GridSample Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        // 1. Float64 preserves 53-bit precision & > f32::MAX range.
        let big = 1.0e100_f64;
        let x64 = Owned::f64(
            &[1, 1, 2, 2],
            &[big + 1.0e85, big + 3.0e85, big + 5.0e85, big + 7.0e85],
        );
        let g64 = Owned::f64(&[1, 1, 1, 2], &[0.0, 0.0]);
        let mut y64 = Owned::zeros(DataType::Float64, &[1, 1, 1, 1]);
        kernel(20, Mode::Linear, PaddingMode::Zeros, true)
            .execute(&[x64.view(), g64.view()], &mut [y64.view_mut()])
            .unwrap();
        let got64 = crate::dtype::to_dense::<f64>(&y64.view()).unwrap();
        assert_eq!(got64[0], big + 4.0e85);

        // 2. Parallel 2D & 3D GridSample into uninitialized MaybeUninit<f32> + aliased staging.
        let (c, h, w) = if cfg!(miri) {
            (4usize, 4usize, 4usize)
        } else {
            (32usize, 32usize, 32usize)
        };
        let x_data: Vec<f32> = (0..c * h * w).map(|i| ((i % 37) as f32 - 18.0) * 0.5).collect();
        let g_data: Vec<f32> = (0..h * w)
            .flat_map(|i| {
                let ox = (i % w) as f32 / (w as f32) * 2.0 - 1.0;
                let oy = (i / w) as f32 / (h as f32) * 2.0 - 1.0;
                [ox, oy]
            })
            .collect();
        let x = Owned::f32(&[1, c, h, w], &x_data);
        let g = Owned::f32(&[1, h, w, 2], &g_data);
        let out_shape = [1, c, h, w];
        let out_strides = [(c * h * w) as i64, (h * w) as i64, w as i64, 1];
        let mut uninit_out: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); c * h * w];
        let mut out_view = TensorMut::new(
            DevicePtrMut(uninit_out.as_mut_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        let before = PARALLEL_GRIDSAMPLE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        kernel(20, Mode::Linear, PaddingMode::Border, false)
            .execute(&[x.view(), g.view()], std::slice::from_mut(&mut out_view))
            .unwrap();
        let after = PARALLEL_GRIDSAMPLE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "GridSample expected Backend::Native parallel dispatch"
            );
        }
        // Check channel 0 matches single-channel serial execution bit-identically.
        let x0 = Owned::f32(&[1, 1, h, w], &x_data[..h * w]);
        let mut y0 = Owned::zeros_f32(&[1, 1, h, w]);
        kernel(20, Mode::Linear, PaddingMode::Border, false)
            .execute(&[x0.view(), g.view()], &mut [y0.view_mut()])
            .unwrap();
        for (i, &want) in y0.to_f32().iter().enumerate() {
            let got = unsafe { uninit_out[i].assume_init() };
            assert_eq!(got.to_bits(), want.to_bits());
        }

        // Same-buffer aliased X/output staging under Miri Stacked Borrows.
        let mut alias = [1.0f32, 2.0, 3.0, 4.0];
        let base = alias.as_mut_ptr();
        let in_v = TensorView::new(
            DevicePtr(base.cast_const().cast()),
            DataType::Float32,
            &[1, 1, 2, 2],
            &[4, 4, 2, 1],
            DeviceId::cpu(),
        );
        let mut out_v = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Float32,
            &[1, 1, 2, 2],
            &[4, 4, 2, 1],
            DeviceId::cpu(),
        );
        let flip_grid = Owned::f32(&[1, 2, 2, 2], &[1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0]);
        kernel(20, Mode::Nearest, PaddingMode::Zeros, true)
            .execute(
                &[in_v, flip_grid.view()],
                std::slice::from_mut(&mut out_v),
            )
            .unwrap();
        assert_eq!(alias, [4.0, 3.0, 2.0, 1.0]);

        // 3. Mixed Float32 X + Float64 grid preserves double-precision coordinate
        //    tie-breaking (`-0.5 + 2^-53` maps just above 0.5 -> selects pixel 1).
        {
            let x32 = Owned::f32(&[1, 1, 1, 3], &[10.0, 20.0, 30.0]);
            let g64 = Owned::f64(&[1, 1, 1, 2], &[-0.5 + 2.0_f64.powi(-53), 0.0]);
            let mut y32 = Owned::zeros_f32(&[1, 1, 1, 1]);
            kernel(20, Mode::Nearest, PaddingMode::Zeros, true)
                .execute(&[x32.view(), g64.view()], &mut [y32.view_mut()])
                .unwrap();
            assert_eq!(y32.to_f32(), vec![20.0]);
        }

        // 4. Extreme/non-finite coordinates under zero padding do not overflow
        //    stencil offsets, and empty outputs bypass zero-spatial input rejection.
        {
            let x2 = Owned::f32(&[1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0]);
            let extreme_g = Owned::f32(
                &[1, 1, 3, 2],
                &[1.0e20, 0.0, f32::INFINITY, 0.0, f32::NAN, 0.0],
            );
            for mode in [Mode::Nearest, Mode::Linear, Mode::Cubic] {
                let mut y = Owned::f32(&[1, 1, 1, 3], &[-9.0; 3]);
                kernel(20, mode, PaddingMode::Zeros, true)
                    .execute(&[x2.view(), extreme_g.view()], &mut [y.view_mut()])
                    .unwrap();
                assert_eq!(y.to_f32(), vec![0.0, 0.0, 0.0]);
            }

            let empty_x = Owned::zeros_f32(&[1, 1, 0, 2]);
            let empty_g = Owned::zeros_f32(&[1, 0, 2, 2]);
            let mut empty_y = Owned::zeros_f32(&[1, 1, 0, 2]);
            kernel(20, Mode::Linear, PaddingMode::Zeros, false)
                .execute(&[empty_x.view(), empty_g.view()], &mut [empty_y.view_mut()])
                .unwrap();
        }
    }
}
