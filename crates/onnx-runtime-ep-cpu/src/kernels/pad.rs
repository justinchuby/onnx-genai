//! `Pad`: enlarge (or crop) a tensor along each axis (`docs/architecture/ORT2.md` §4.4).
//!
//! The `pads` amounts come from the opset-11+ **input** (`int64`, laid out as
//! `[begin_0..begin_{k-1}, end_0..end_{k-1}]`) or the legacy opset-2 `pads`
//! **attribute**. Four modes are supported: `constant` (default; fill value from
//! the `constant_value` input, else the legacy `value` attribute, else zero),
//! `reflect`, `edge`, and `wrap`. The optional opset-18 `axes` input restricts
//! the pads to a subset of axes (the rest pad by zero); negative axes and
//! negative pads (which crop) follow the ONNX reference. The op copies raw
//! element bytes or packed lane codes without converting the data.

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::pad::{self, Mode as PadMode};
use onnx_runtime_ir::{Attribute, DataType, Node, compute_contiguous_strides};

use super::{
    checked_dense_byte_len, elem_size, to_dense_bytes, to_dense_i64, view_may_overlap_output,
    write_dense_bytes,
};
use crate::strided::next_index;

/// `Pad` kernel carrying the resolved `mode` and the legacy compile-time
/// `pads` / `value` attributes (used only when the corresponding inputs are
/// absent).
pub struct PadKernel {
    opset: u64,
    mode: PadMode,
    pads_attr: Option<Vec<i64>>,
    value_attr: Option<f32>,
}

/// Factory reading `mode`, the legacy `pads` attribute, and the legacy `value`
/// attribute.
pub struct PadFactory;

impl KernelFactory for PadFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let mode = match node.attr("mode").and_then(Attribute::as_str) {
            None | Some("constant") => PadMode::Constant,
            Some("reflect") => PadMode::Reflect,
            Some("edge") => PadMode::Edge,
            Some("wrap") => PadMode::Wrap,
            Some(other) => {
                return Err(EpError::KernelFailed(format!(
                    "Pad: WHAT: unknown mode {other:?}. \
                     WHY: only constant/reflect/edge/wrap are defined. \
                     HOW: use one of those four modes."
                )));
            }
        };
        let pads_attr = node
            .attr("pads")
            .and_then(Attribute::as_ints)
            .map(<[i64]>::to_vec);
        let value_attr = node.attr("value").and_then(Attribute::as_float);
        Ok(Box::new(PadKernel {
            opset: node.local_opset().unwrap_or(1),
            mode,
            pads_attr,
            value_attr,
        }))
    }
}

/// numpy-style `reflect` index mapping (edge not repeated).
fn reflect_index(i: i64, n: i64) -> i64 {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let mut m = i % period;
    if m < 0 {
        m += period;
    }
    if m >= n { period - m } else { m }
}

/// Encode `val` into little-endian bytes for `dtype` (legacy `value` attribute
/// fill). Covers the common numeric dtypes; anything else falls back to zero.
fn scalar_bytes(dtype: DataType, val: f64) -> Vec<u8> {
    match dtype {
        DataType::Float32 => (val as f32).to_le_bytes().to_vec(),
        DataType::Float64 => val.to_le_bytes().to_vec(),
        DataType::Float16 => half::f16::from_f32(val as f32).to_le_bytes().to_vec(),
        DataType::BFloat16 => half::bf16::from_f32(val as f32).to_le_bytes().to_vec(),
        DataType::Int64 => (val as i64).to_le_bytes().to_vec(),
        DataType::Int32 => (val as i32).to_le_bytes().to_vec(),
        DataType::Int16 => (val as i16).to_le_bytes().to_vec(),
        DataType::Int8 => vec![val as i8 as u8],
        DataType::Uint64 => (val as u64).to_le_bytes().to_vec(),
        DataType::Uint32 => (val as u32).to_le_bytes().to_vec(),
        DataType::Uint16 => (val as u16).to_le_bytes().to_vec(),
        DataType::Uint8 => vec![val as u8],
        DataType::Bool => vec![u8::from(val != 0.0)],
        other => vec![0u8; other.byte_size().max(1)],
    }
}

/// Fill `count` consecutive elements at `dst` with repeated copies of `fill`
/// using doubling `copy_nonoverlapping`.
///
/// # Safety
/// `dst` must be writable for `count * fill.len()` bytes (need not be initialized)
/// and disjoint from `fill`.
unsafe fn fill_slab(dst: *mut u8, count: usize, fill: &[u8]) {
    if count == 0 || fill.is_empty() {
        return;
    }
    let esize = fill.len();
    let total_bytes = count * esize;
    // SAFETY: `dst` covers at least `esize` writable bytes disjoint from `fill`.
    unsafe { std::ptr::copy_nonoverlapping(fill.as_ptr(), dst, esize) };
    let mut filled = esize;
    while filled < total_bytes {
        let chunk = filled.min(total_bytes - filled);
        // SAFETY: `[dst, dst + chunk)` is initialized and disjoint from
        // `[dst + filled, dst + filled + chunk)` because `chunk <= filled`.
        unsafe { std::ptr::copy_nonoverlapping(dst, dst.add(filled), chunk) };
        filled += chunk;
    }
}

/// Iteratively write a `PadMode::Constant` output straight into a contiguous
/// disjoint destination using bulk interior row copies and doubling fill slabs.
///
/// # Safety
/// - `src` must cover the validated dense `in_shape` (ignored when `n_out` is
///   pure fill, i.e. any axis has `lo[d] == hi[d]`).
/// - `dst` must be writable for `n_out * esize` bytes (need not be initialized)
///   and disjoint from `src` and `fill`.
#[allow(clippy::too_many_arguments)]
unsafe fn pad_constant_dense_into_raw(
    src: *const u8,
    dst: *mut u8,
    in_shape: &[usize],
    out_shape: &[usize],
    begin: &[i64],
    fill: &[u8],
    n_out: usize,
) {
    let rank = out_shape.len();
    let esize = fill.len();
    if rank == 0 {
        // Scalar: 1 element copied directly.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, esize) };
        return;
    }

    let mut lo = Vec::with_capacity(rank);
    let mut hi = Vec::with_capacity(rank);
    let mut src_start = Vec::with_capacity(rank);
    let mut all_fill = false;
    for d in 0..rank {
        let out_dim = out_shape[d] as i128;
        let in_dim = in_shape[d] as i128;
        let b = i128::from(begin[d]);
        let l = b.clamp(0, out_dim) as usize;
        let h = (b + in_dim).clamp(0, out_dim).max(l as i128) as usize;
        if l == h {
            all_fill = true;
        }
        lo.push(l);
        hi.push(h);
        src_start.push(if h > l { (l as i128 - b) as usize } else { 0 });
    }
    if all_fill {
        unsafe { fill_slab(dst, n_out, fill) };
        return;
    }

    let mut in_stride_bytes = vec![esize; rank];
    let mut out_stride_elems = vec![1usize; rank];
    let mut out_stride_bytes = vec![esize; rank];
    for d in (0..rank - 1).rev() {
        in_stride_bytes[d] = in_stride_bytes[d + 1] * in_shape[d + 1];
        out_stride_elems[d] = out_stride_elems[d + 1] * out_shape[d + 1];
        out_stride_bytes[d] = out_stride_elems[d] * esize;
    }

    let mut coords = vec![0usize; rank];
    let mut src_ptrs = vec![src; rank];
    let mut dst_ptrs = vec![dst; rank];
    let mut depth = 0usize;

    loop {
        let cur_src = src_ptrs[depth];
        let cur_dst = dst_ptrs[depth];
        let l = lo[depth];
        let h = hi[depth];
        let out_dim = out_shape[depth];

        if depth + 1 == rank {
            unsafe {
                if l > 0 {
                    fill_slab(cur_dst, l, fill);
                }
                std::ptr::copy_nonoverlapping(
                    cur_src.add(src_start[depth] * esize),
                    cur_dst.add(l * esize),
                    (h - l) * esize,
                );
                if h < out_dim {
                    fill_slab(cur_dst.add(h * esize), out_dim - h, fill);
                }
            }
            loop {
                if depth == 0 {
                    return;
                }
                depth -= 1;
                coords[depth] += 1;
                if coords[depth] < hi[depth] {
                    let delta = coords[depth] - lo[depth];
                    src_ptrs[depth + 1] = unsafe {
                        src_ptrs[depth].add((src_start[depth] + delta) * in_stride_bytes[depth])
                    };
                    dst_ptrs[depth + 1] =
                        unsafe { dst_ptrs[depth].add(coords[depth] * out_stride_bytes[depth]) };
                    depth += 1;
                    break;
                }
                if hi[depth] < out_shape[depth] {
                    unsafe {
                        fill_slab(
                            dst_ptrs[depth].add(hi[depth] * out_stride_bytes[depth]),
                            (out_shape[depth] - hi[depth]) * out_stride_elems[depth],
                            fill,
                        );
                    }
                }
            }
        } else {
            if l > 0 {
                unsafe { fill_slab(cur_dst, l * out_stride_elems[depth], fill) };
            }
            coords[depth] = l;
            src_ptrs[depth + 1] = unsafe { cur_src.add(src_start[depth] * in_stride_bytes[depth]) };
            dst_ptrs[depth + 1] = unsafe { cur_dst.add(l * out_stride_bytes[depth]) };
            depth += 1;
        }
    }
}

impl Kernel for PadKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.is_empty() || inputs.len() > 4 {
            return Err(EpError::KernelFailed(format!(
                "Pad: WHAT: expected 1..=4 inputs, got {}. \
                 WHY: Pad takes data, and optional pads/constant_value/axes. \
                 HOW: connect the data (and optionally pads, constant_value, axes).",
                inputs.len()
            )));
        }
        if outputs.is_empty() {
            return Err(EpError::KernelFailed(
                "Pad: WHAT: no output view. WHY: Pad writes into the executor-provided output. \
                 HOW: allocate one Pad output."
                    .into(),
            ));
        }

        let dtype = inputs[0].dtype;
        pad::validate_dtype(dtype, self.opset).map_err(EpError::KernelFailed)?;
        let in_shape = inputs[0].shape.to_vec();
        let rank = in_shape.len();

        // `pads`: input 1 (opset 11+) else the legacy attribute.
        let pads: Vec<i64> = if inputs.len() >= 2 && !inputs[1].is_absent() {
            to_dense_i64(&inputs[1])?
        } else {
            self.pads_attr.clone().ok_or_else(|| {
                EpError::KernelFailed(
                    "Pad: WHAT: no `pads` input or attribute. WHY: Pad needs the per-axis \
                     amounts. HOW: supply a `pads` input (opset 11+) or attribute (opset 2)."
                        .into(),
                )
            })?
        };

        // Optional `axes` input (opset 18+); default is all axes in order.
        let axes: Option<Vec<i64>> = if inputs.len() >= 4 && !inputs[3].is_absent() {
            Some(to_dense_i64(&inputs[3])?)
        } else {
            None
        };
        let num_axes = axes.as_ref().map_or(rank, Vec::len);
        if pads.len() != 2 * num_axes {
            return Err(EpError::KernelFailed(format!(
                "Pad: WHAT: `pads` has {} entries but {num_axes} axes need {}. \
                 WHY: `pads` is [begin.., end..], two per padded axis. \
                 HOW: provide {} pad values.",
                pads.len(),
                2 * num_axes,
                2 * num_axes
            )));
        }

        let mut begin = vec![0i64; rank];
        let mut end = vec![0i64; rank];
        for j in 0..num_axes {
            let raw = axes.as_ref().map_or(j as i64, |a| a[j]);
            let ax = if raw < 0 { raw + rank as i64 } else { raw };
            if ax < 0 || ax as usize >= rank {
                return Err(EpError::KernelFailed(format!(
                    "Pad: WHAT: axis {raw} is out of range for rank {rank}. \
                     WHY: each padded axis must exist. HOW: use axes in [-{rank}, {rank})."
                )));
            }
            begin[ax as usize] = pads[j];
            end[ax as usize] = pads[num_axes + j];
        }

        if dtype.is_sub_byte() {
            return self.execute_packed(inputs, &mut outputs[0], &begin, &end);
        }
        let esize = elem_size(dtype)?;
        inputs[0].validate()?;
        outputs[0].validate()?;
        if !inputs[0].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Pad: input tensor is on non-host device {:?}; transfer it to CPU first",
                    inputs[0].device
                ),
            });
        }
        if !outputs[0].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Pad: output tensor is on non-host device {:?}; allocate the output on CPU",
                    outputs[0].device
                ),
            });
        }
        let mut out_shape = Vec::with_capacity(rank);
        for d in 0..rank {
            let dim = i128::from(in_shape[d] as u64)
                + i128::from(begin[d])
                + i128::from(end[d]);
            if dim < 0 {
                return Err(EpError::KernelFailed(format!(
                    "Pad: WHAT: axis {d} pads {begin:?}/{end:?} crop past extent {}. \
                     WHY: the padded extent {dim} is negative. \
                     HOW: use pads whose crop does not exceed the input extent.",
                    in_shape[d]
                )));
            }
            let dim_usize = usize::try_from(dim).map_err(|_| {
                EpError::KernelFailed(format!(
                    "Pad: WHAT: axis {d} padded extent {dim} exceeds usize::MAX. \
                     WHY: the padded tensor cannot be addressed on this platform. \
                     HOW: reduce the pad amounts or input shape."
                ))
            })?;
            if self.mode != PadMode::Constant && dim_usize > 0 && in_shape[d] == 0 {
                return Err(EpError::KernelFailed(format!(
                    "Pad: WHAT: {:?} mode needs a non-empty axis {d} to sample from. \
                     WHY: reflect/edge/wrap read existing elements. \
                     HOW: use constant mode for empty axes.",
                    self.mode
                )));
            }
            out_shape.push(dim_usize);
        }
        if outputs[0].dtype != dtype {
            return Err(EpError::KernelFailed(format!(
                "Pad: output dtype {:?} must match input dtype {dtype:?}",
                outputs[0].dtype
            )));
        }
        if outputs[0].shape != out_shape {
            return Err(EpError::KernelFailed(format!(
                "Pad: output shape {:?} does not match expected padded shape {out_shape:?}",
                outputs[0].shape
            )));
        }

        // Constant fill: constant_value input, else legacy `value` attribute,
        // else zero.
        let fill: Vec<u8> = if inputs.len() >= 3 && !inputs[2].is_absent() {
            if inputs[2].dtype != dtype {
                return Err(EpError::KernelFailed(format!(
                    "Pad: WHAT: constant_value has dtype {:?}, expected data dtype {dtype:?}. \
                     WHY: Pad fills with raw elements of the data tensor's dtype. \
                     HOW: cast constant_value to {dtype:?}.",
                    inputs[2].dtype
                )));
            }
            let cv = to_dense_bytes(&inputs[2])?;
            if cv.len() != esize {
                return Err(EpError::KernelFailed(format!(
                    "Pad: WHAT: constant_value holds {} bytes, expected exactly one {dtype:?} element ({esize} bytes). \
                     WHY: constant_value must be a single scalar element of the data dtype. \
                     HOW: provide a scalar constant_value.",
                    cv.len()
                )));
            }
            cv
        } else if let Some(v) = self.value_attr {
            scalar_bytes(inputs[0].dtype, v as f64)
        } else {
            vec![pad::default_fill_byte(dtype); esize]
        };

        let (n_out, out_bytes) = checked_dense_byte_len(&out_shape, esize)?;
        if n_out == 0 {
            return Ok(());
        }

        // Constant mode: unified iterative bulk row/slab implementation for both
        // contiguous outputs (zero-copy direct write) and strided outputs (staged
        // dense buffer -> `write_dense_bytes`), avoiding duplicate coordinate math.
        if self.mode == PadMode::Constant {
            let direct_output = outputs[0].is_contiguous();
            let all_fill = (0..rank).any(|d| {
                let out_dim = out_shape[d] as i128;
                let in_dim = in_shape[d] as i128;
                let b = i128::from(begin[d]);
                let l = b.clamp(0, out_dim);
                let h = (b + in_dim).clamp(0, out_dim).max(l);
                l == h
            });
            let owned_src = if all_fill
                || (inputs[0].is_contiguous()
                    && (!direct_output || !view_may_overlap_output(&inputs[0], &outputs[0])))
            {
                None
            } else {
                Some(to_dense_bytes(&inputs[0])?)
            };
            let src_ptr = match &owned_src {
                Some(buf) => buf.as_ptr(),
                None => inputs[0].data_ptr::<u8>(),
            };
            if direct_output {
                // SAFETY: `inputs[0]` and `outputs[0]` are validated host-accessible
                // views proven disjoint (or `owned_src` is a fresh snapshot / `all_fill`
                // never reads `src_ptr`); `outputs[0]` is contiguous and covers `out_bytes`.
                unsafe {
                    pad_constant_dense_into_raw(
                        src_ptr,
                        outputs[0].data_ptr_mut::<u8>(),
                        &in_shape,
                        &out_shape,
                        &begin,
                        &fill,
                        n_out,
                    );
                }
                return Ok(());
            }
            if out_bytes > isize::MAX as usize {
                return Err(EpError::KernelFailed(format!(
                    "Pad: output shape {out_shape:?} ({out_bytes} bytes) exceeds allocation limit; reduce pads or shape"
                )));
            }
            let mut out = Vec::new();
            out.try_reserve_exact(out_bytes).map_err(|_| {
                EpError::KernelFailed(format!(
                    "Pad: failed to allocate {out_bytes} bytes for output shape {out_shape:?}"
                ))
            })?;
            out.resize(out_bytes, 0u8);
            // SAFETY: `out` is a fresh uniquely-owned buffer of `out_bytes` disjoint from `src_ptr`.
            unsafe {
                pad_constant_dense_into_raw(
                    src_ptr,
                    out.as_mut_ptr(),
                    &in_shape,
                    &out_shape,
                    &begin,
                    &fill,
                    n_out,
                );
            }
            return write_dense_bytes(&mut outputs[0], &out);
        }

        let axes: Vec<_> = in_shape
            .iter()
            .enumerate()
            .map(|(d, &dim)| {
                pad::packed_axis(self.mode, d, dim, begin[d], end[d]).map_err(EpError::KernelFailed)
            })
            .collect::<Result<_>>()?;
        let src = to_dense_bytes(&inputs[0])?;
        let in_strides = compute_contiguous_strides(&in_shape)?;
        if out_bytes > isize::MAX as usize {
            return Err(EpError::KernelFailed(format!(
                "Pad: output shape {out_shape:?} ({out_bytes} bytes) exceeds allocation limit; reduce pads or shape"
            )));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(out_bytes).map_err(|_| {
            EpError::KernelFailed(format!(
                "Pad: failed to allocate {out_bytes} bytes for output shape {out_shape:?}"
            ))
        })?;
        out.resize(out_bytes, 0u8);

        let mut idx = vec![0usize; rank];
        let mut w = 0usize;
        loop {
            let mut in_off = 0i64;
            for (d, axis) in axes.iter().enumerate() {
                let coord = idx[d] as i64 - axis.pad_begin;
                let n = axis.cropped as i64;
                let mapped = match self.mode {
                    PadMode::Constant => unreachable!("handled above"),
                    PadMode::Reflect if (0..n).contains(&coord) => coord,
                    PadMode::Reflect => reflect_index(coord, n),
                    PadMode::Edge => coord.clamp(0, n - 1),
                    PadMode::Wrap => coord.rem_euclid(n),
                };
                in_off += in_strides[d] * (axis.crop_start as i64 + mapped);
            }
            let s = in_off as usize * esize;
            out[w..w + esize].copy_from_slice(&src[s..s + esize]);
            w += esize;
            if !next_index(&out_shape, &mut idx) {
                break;
            }
        }
        write_dense_bytes(&mut outputs[0], &out)
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        input_idx == 0
    }
}

impl PadKernel {
    fn execute_packed(
        &self,
        inputs: &[TensorView],
        output: &mut TensorMut,
        begin: &[i64],
        end: &[i64],
    ) -> Result<()> {
        let data = &inputs[0];
        let dtype = data.dtype;
        let axes = data
            .shape
            .iter()
            .enumerate()
            .map(|(i, &dim)| {
                pad::packed_axis(self.mode, i, dim, begin[i], end[i]).map_err(EpError::KernelFailed)
            })
            .collect::<Result<Vec<_>>>()?;
        let shape: Vec<_> = axes.iter().map(|axis| axis.output).collect();
        if output.dtype != dtype || output.shape != shape {
            return Err(EpError::KernelFailed(format!(
                "Pad: packed output must have data dtype {dtype:?} and inferred shape {shape:?}; got {:?} {:?}",
                output.dtype, output.shape
            )));
        }
        data.validate()?;
        output.validate()?;
        if !data.device.is_host_accessible() || !output.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Pad: packed {dtype:?} requires Host-accessible input ({:?}) and output ({:?}) buffers",
                    data.device, output.device
                ),
            });
        }
        if !output.is_contiguous() {
            return Err(EpError::KernelFailed(
                "Pad: packed output must be contiguous; allocate a dense output".into(),
            ));
        }
        let (elements, bytes) = packed_size(dtype, &shape)?;
        if bytes == 0 {
            return Ok(());
        }
        let bits = dtype.bit_size();
        let lanes = 8 / bits;
        let mask = (1u8 << bits) - 1;
        let fill = if self.mode == PadMode::Constant
            && let Some(value) = inputs.get(2).filter(|input| !input.is_absent())
        {
            if value.dtype != dtype || !value.shape.is_empty() {
                return Err(EpError::KernelFailed(format!(
                    "Pad: constant_value must be a scalar with the data dtype {dtype:?}"
                )));
            }
            value.validate()?;
            if !value.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "Pad: packed constant_value must be Host-accessible, got {:?}",
                        value.device
                    ),
                });
            }
            packed_lane(value, 0, lanes, bits, mask)?
        } else {
            0
        };
        let has_source = axes.iter().all(|axis| axis.cropped != 0);
        let mut idx = vec![0; shape.len()];
        let mut dense = Vec::new();
        dense.try_reserve_exact(bytes).map_err(|_| {
            EpError::KernelFailed(format!(
                "Pad: failed to allocate {bytes} bytes for packed output shape {shape:?}"
            ))
        })?;
        dense.resize(bytes, 0u8);
        for i in 0..elements {
            let mut offset = 0i128;
            let mut present = has_source;
            if present {
                for (d, axis) in axes.iter().enumerate() {
                    let coord = idx[d] as i64 - axis.pad_begin;
                    let n = axis.cropped as i64;
                    let mapped = match self.mode {
                        PadMode::Constant if !(0..n).contains(&coord) => {
                            present = false;
                            break;
                        }
                        PadMode::Constant => coord,
                        PadMode::Reflect if (0..n).contains(&coord) => coord,
                        PadMode::Reflect => reflect_index(coord, n),
                        PadMode::Edge => coord.clamp(0, n - 1),
                        PadMode::Wrap => coord.rem_euclid(n),
                    };
                    let source = axis.crop_start as i128 + i128::from(mapped);
                    offset = offset
                        .checked_add(source * i128::from(data.strides[d]))
                        .ok_or_else(packed_offset_error)?;
                }
            }
            let code = if present {
                packed_lane(data, offset, lanes, bits, mask)?
            } else {
                fill
            };
            dense[i / lanes] |= code << ((i % lanes) * bits);
            next_index(&shape, &mut idx);
        }
        // SAFETY: the validated contiguous output provides `bytes` writable bytes
        // at its byte origin. The temporary packed result does not alias it.
        unsafe {
            std::ptr::copy_nonoverlapping(dense.as_ptr(), output.data_ptr_mut::<u8>(), bytes);
        }
        Ok(())
    }
}

fn packed_size(dtype: DataType, shape: &[usize]) -> Result<(usize, usize)> {
    let elements = if shape.contains(&0) {
        Some(0)
    } else {
        onnx_runtime_ir::checked_numel(shape)
    };
    elements
                .filter(|&n| n <= isize::MAX as usize)
                .and_then(|n| Some((n, dtype.checked_storage_bytes(n)?)))
                .ok_or_else(|| EpError::KernelFailed(format!(
                    "Pad: packed tensor shape {shape:?} with dtype {dtype:?} exceeds addressable storage; reduce the shape"
                )))
}

fn packed_offset_error() -> EpError {
    EpError::KernelFailed(
        "Pad: packed source offset exceeds addressable storage; reduce the view strides or shape"
            .into(),
    )
}

fn packed_lane(view: &TensorView, offset: i128, lanes: usize, bits: usize, mask: u8) -> Result<u8> {
    let byte =
        isize::try_from(offset.div_euclid(lanes as i128)).map_err(|_| packed_offset_error())?;
    let shift = offset.rem_euclid(lanes as i128) as usize * bits;
    // SAFETY: offset selects an in-shape logical lane (or the scalar at zero).
    // The owning EP guarantees backing bounds for the view, including negative
    // strides; Euclidean division selects the containing byte relative to its origin.
    let raw = unsafe { view.data_ptr::<u8>().offset(byte).read() };
    Ok((raw >> shift) & mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    fn constant_kernel(value: Option<f32>) -> PadKernel {
        PadKernel {
            opset: 25,
            mode: PadMode::Constant,
            pads_attr: None,
            value_attr: value,
        }
    }

    #[test]
    fn pad_low_bit_constant_and_e8m0_reference_bytes() {
        for (dtype, opset, raw, expected, late) in [
            (
                DataType::Int4,
                21,
                vec![0xf8, 0xe7],
                vec![0x80, 0x7f, 0],
                false,
            ),
            (DataType::Uint2, 25, vec![0xf2], vec![0xc8, 0], false),
            (
                DataType::Float8E8M0,
                24,
                vec![0x7f, 0x80, 0],
                vec![0xff, 0x7f, 0x80, 0, 0xff],
                true,
            ),
        ] {
            let x = Owned {
                bytes: raw,
                shape: vec![3],
                strides: vec![1],
                dtype,
            };
            let pads = Owned::i64(&[2], &[1, 1]);
            let mut out = Owned {
                bytes: vec![0xa5; expected.len()],
                shape: vec![5],
                strides: vec![1],
                dtype,
            };
            let inputs = [x.view(), pads.view()];
            let kernel = PadKernel {
                opset,
                ..constant_kernel(None)
            };
            let rejected = PadKernel {
                opset: opset - 1,
                ..constant_kernel(None)
            }
            .execute(&inputs, &mut [out.view_mut()])
            .unwrap_err()
            .to_string();
            assert!(
                rejected.contains(&format!("requires opset {opset}")),
                "{rejected}"
            );
            kernel.execute(&inputs, &mut [out.view_mut()]).unwrap();
            assert_eq!(out.bytes, expected, "{dtype:?} (byte-aligned: {late})");
        }
    }

    #[test]
    fn pad_packed_fill_crosses_rows_and_masks_unused_fill_bits() {
        // [1,2,3], [4,5,6] become [d,d,1,2,3], [d,d,4,5,6].
        let dtype = DataType::Uint4;
        let x = Owned {
            bytes: vec![0x21, 0x43, 0x65],
            shape: vec![2, 3],
            strides: vec![3, 1],
            dtype,
        };
        let pads = Owned::i64(&[2], &[2, 0]);
        let fill = Owned {
            bytes: vec![0xfd],
            shape: vec![],
            strides: vec![],
            dtype,
        };
        let axes = Owned::i32(&[1], &[-1]);
        let mut out = Owned {
            bytes: vec![0xa5; 5],
            shape: vec![2, 5],
            strides: vec![5, 1],
            dtype,
        };
        constant_kernel(None)
            .execute(
                &[x.view(), pads.view(), fill.view(), axes.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.bytes, [0xdd, 0x21, 0xd3, 0x4d, 0x65]);
    }

    #[test]
    fn pad_packed_reads_transposed_and_reversed_strides_at_byte_origin() {
        // Backing lanes [1,2,3,4,5,6]. Start at the low lane of byte 1 (3)
        // and use strides [1,-2] to get rows [3,1], [4,2].
        let dtype = DataType::Uint4;
        let backing = Owned {
            bytes: vec![0x21, 0x43, 0x65],
            shape: vec![2, 2],
            strides: vec![1, -2],
            dtype,
        };
        let pads = Owned::i64(&[4], &[0, 1, 0, 0]);
        let mut out = Owned {
            bytes: vec![0xa5; 3],
            shape: vec![2, 3],
            strides: vec![3, 1],
            dtype,
        };
        constant_kernel(None)
            .execute(
                &[backing.view().with_byte_offset(1), pads.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.bytes, [0x30, 0x01, 0x24]);
    }

    #[test]
    fn pad_packed_indexed_modes_sample_the_cropped_domain() {
        for (dtype, mode, raw, count, pads, size, expected) in [
            (
                DataType::Float4E2M1,
                PadMode::Reflect,
                vec![0x28, 0x6d],
                4,
                [-1, 2],
                5,
                [0xd2, 0xd6, 0x02].as_slice(),
            ),
            (
                DataType::Int2,
                PadMode::Wrap,
                vec![0xe4, 0xfd],
                5,
                [3, -1],
                7,
                &[0x39, 0x39],
            ),
            (
                DataType::Uint2,
                PadMode::Edge,
                vec![0xf2],
                3,
                [-1, 3],
                5,
                &[0xfc, 0x03],
            ),
            (
                DataType::Uint2,
                PadMode::Constant,
                vec![0xf2],
                3,
                [-4, 6],
                5,
                &[0, 0],
            ),
        ] {
            let x = Owned {
                bytes: raw,
                shape: vec![count],
                strides: vec![1],
                dtype,
            };
            let pads = Owned::i64(&[2], &pads);
            let mut out = Owned {
                bytes: vec![0xa5; expected.len()],
                shape: vec![size],
                strides: vec![1],
                dtype,
            };
            PadKernel {
                mode,
                ..constant_kernel(None)
            }
            .execute(&[x.view(), pads.view()], &mut [out.view_mut()])
            .unwrap();
            assert_eq!(out.bytes, expected, "{dtype:?}, {mode:?}");
        }
    }

    #[test]
    fn pad_constant_pads_as_input() {
        // [2,2] padded by 1 on each side of axis 0 → [4,2], zeros around.
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let pads = Owned::i64(&[4], &[1, 0, 1, 0]);
        let mut out = Owned::zeros_f32(&[4, 2]);
        constant_kernel(None)
            .execute(&[x.view(), pads.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![0., 0., 1., 2., 3., 4., 0., 0.]);
    }

    #[test]
    fn pad_constant_nonzero_value_both_axes() {
        // Pad [1,2] to [3,4] with begin/end 1 on both axes, fill 9.
        let x = Owned::f32(&[1, 2], &[1., 2.]);
        let pads = Owned::i64(&[4], &[1, 1, 1, 1]);
        let cv = Owned::f32(&[], &[9.]);
        let mut out = Owned::zeros_f32(&[3, 4]);
        constant_kernel(None)
            .execute(&[x.view(), pads.view(), cv.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            out.to_f32(),
            vec![
                9., 9., 9., 9., //
                9., 1., 2., 9., //
                9., 9., 9., 9.,
            ]
        );
    }

    #[test]
    fn pad_constant_value_via_legacy_attribute() {
        let x = Owned::f32(&[2], &[5., 6.]);
        let pads = Owned::i64(&[2], &[1, 1]);
        let mut out = Owned::zeros_f32(&[4]);
        constant_kernel(Some(7.0))
            .execute(&[x.view(), pads.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![7., 5., 6., 7.]);
    }

    #[test]
    fn pad_reflect_1d() {
        // [1,2,3,4] reflect pad 2 before, 2 after → [3,2,1,2,3,4,3,2].
        let x = Owned::f32(&[4], &[1., 2., 3., 4.]);
        let pads = Owned::i64(&[2], &[2, 2]);
        let mut out = Owned::zeros_f32(&[8]);
        PadKernel {
            opset: 25,
            mode: PadMode::Reflect,
            pads_attr: None,
            value_attr: None,
        }
        .execute(&[x.view(), pads.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![3., 2., 1., 2., 3., 4., 3., 2.]);
    }

    #[test]
    fn pad_edge_1d() {
        // edge pad repeats the boundary element.
        let x = Owned::f32(&[3], &[1., 2., 3.]);
        let pads = Owned::i64(&[2], &[2, 1]);
        let mut out = Owned::zeros_f32(&[6]);
        PadKernel {
            opset: 25,
            mode: PadMode::Edge,
            pads_attr: None,
            value_attr: None,
        }
        .execute(&[x.view(), pads.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![1., 1., 1., 2., 3., 3.]);
    }

    #[test]
    fn pad_wrap_1d() {
        // wrap pad tiles the input periodically.
        let x = Owned::f32(&[3], &[1., 2., 3.]);
        let pads = Owned::i64(&[2], &[2, 2]);
        let mut out = Owned::zeros_f32(&[7]);
        PadKernel {
            opset: 25,
            mode: PadMode::Wrap,
            pads_attr: None,
            value_attr: None,
        }
        .execute(&[x.view(), pads.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![2., 3., 1., 2., 3., 1., 2.]);
    }

    #[test]
    fn pad_negative_crops() {
        // Negative pads crop: [1..4] of a length-5 axis → [2,3,4].
        let x = Owned::f32(&[5], &[1., 2., 3., 4., 5.]);
        let pads = Owned::i64(&[2], &[-1, -1]);
        let mut out = Owned::zeros_f32(&[3]);
        constant_kernel(None)
            .execute(&[x.view(), pads.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![2., 3., 4.]);
    }

    #[test]
    fn pad_with_axes_input_subset() {
        // Pad only axis 1 (of a [2,2]) by 1/1 via the axes input → [2,4].
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let pads = Owned::i64(&[2], &[1, 1]);
        let cv = Owned::f32(&[], &[0.]);
        let axes = Owned::i64(&[1], &[1]);
        let mut out = Owned::zeros_f32(&[2, 4]);
        constant_kernel(None)
            .execute(
                &[x.view(), pads.view(), cv.view(), axes.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_f32(), vec![0., 1., 2., 0., 0., 3., 4., 0.]);
    }

    #[test]
    fn pad_int64_dtype_agnostic() {
        let x = Owned::i64(&[2], &[10, 20]);
        let pads = Owned::i64(&[2], &[1, 0]);
        let cv = Owned::i64(&[], &[99]);
        let mut out = Owned::zeros(DataType::Int64, &[3]);
        constant_kernel(None)
            .execute(&[x.view(), pads.view(), cv.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![99, 10, 20]);
    }
    #[test]
    fn pad_bf16_preserves_input_element_bits() {
        let x = Owned::bf16(&[2], &[1., -2.]);
        let pads = Owned::i64(&[2], &[1, 1]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[4]);
        constant_kernel(None)
            .execute(&[x.view(), pads.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            out.to_u16_bits(),
            vec![0, x.to_u16_bits()[0], x.to_u16_bits()[1], 0]
        );
    }

    #[test]
    fn pad_constant_fast_path_covers_3d_crop_empty_input_alias_uninit_and_non_host() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        // 3-D mixed pad + negative crop + custom fill value.
        let x = Owned::i32(&[2, 2, 3], &(1..=12).collect::<Vec<_>>());
        // axis 0: +1 before, 0 after -> 3; axis 1: -1 before (crop row 0), +1 after -> 2;
        // axis 2: +1 before, -1 after (crop col 2) -> 3.
        let pads = Owned::i64(&[6], &[1, -1, 1, 0, 1, -1]);
        let cv = Owned::i32(&[], &[-7]);
        let mut out = Owned::zeros(DataType::Int32, &[3, 2, 3]);
        constant_kernel(None)
            .execute(&[x.view(), pads.view(), cv.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            out.to_i32(),
            vec![
                // plane 0: all fill
                -7, -7, -7, -7, -7, -7,
                // plane 1 (in plane 0): row 0 is in row 1 [4, 5], row 1 is fill
                -7, 4, 5, -7, -7, -7,
                // plane 2 (in plane 1): row 0 is in row 1 [10, 11], row 1 is fill
                -7, 10, 11, -7, -7, -7,
            ]
        );

        // Padding an empty axis with constant fill produces pure fill cleanly.
        let empty_x = Owned::zeros_f32(&[0, 2]);
        let empty_pads = Owned::i64(&[4], &[1, 0, 1, 0]);
        let fill_f32 = Owned::f32(&[], &[5.5]);
        let mut filled = Owned::zeros_f32(&[2, 2]);
        constant_kernel(None)
            .execute(
                &[empty_x.view(), empty_pads.view(), fill_f32.view()],
                &mut [filled.view_mut()],
            )
            .unwrap();
        assert_eq!(filled.to_f32(), vec![5.5; 4]);

        // Overlapping input/output (single root pointer for Stacked Borrows soundness).
        let mut buf = [1.0f32, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0];
        let base = buf.as_mut_ptr();
        let alias_in = TensorView::new(
            DevicePtr(base.cast()),
            DataType::Float32,
            &[2, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        let alias_out = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Float32,
            &[2, 4],
            &[4, 1],
            DeviceId::cpu(),
        );
        let alias_pads = Owned::i64(&[4], &[0, 1, 0, 1]);
        let alias_cv = Owned::f32(&[], &[9.0]);
        constant_kernel(None)
            .execute(&[alias_in, alias_pads.view(), alias_cv.view()], &mut [alias_out])
            .unwrap();
        assert_eq!(buf, [9.0, 1.0, 2.0, 9.0, 9.0, 3.0, 4.0, 9.0]);

        // Uninitialized output buffer.
        let mut raw = [MaybeUninit::<u8>::uninit(); 4 * 4];
        let uninit_out = TensorMut::new(
            DevicePtrMut(raw.as_mut_ptr().cast()),
            DataType::Float32,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        let s = Owned::f32(&[2], &[10.0, 20.0]);
        let sp = Owned::i64(&[2], &[1, 1]);
        constant_kernel(None)
            .execute(&[s.view(), sp.view(), alias_cv.view()], &mut [uninit_out])
            .unwrap();
        let bytes: Vec<u8> = raw.iter().map(|b| unsafe { b.assume_init() }).collect();
        let vals: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals, vec![9.0, 10.0, 20.0, 9.0]);

        // Non-host input/output rejection (standard and packed).
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2],
            &[1],
            DeviceId::cuda(0),
        );
        let mut cpu_out = Owned::zeros_f32(&[4]);
        let err = constant_kernel(None)
            .execute(&[gpu_in, sp.view()], &mut [cpu_out.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(err.contains("non-host"), "{err}");

        let gpu_packed = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Uint4,
            &[2],
            &[1],
            DeviceId::cuda(0),
        );
        let mut packed_out_buf = [0u8; 2];
        let packed_out = TensorMut::new(
            DevicePtrMut(packed_out_buf.as_mut_ptr().cast()),
            DataType::Uint4,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        let err = constant_kernel(None)
            .execute(&[gpu_packed, sp.view()], &mut [packed_out])
            .unwrap_err()
            .to_string();
        assert!(err.contains("Host-accessible"), "{err}");

        // Byte-wide Wrap with negative crop wraps over the cropped extent (matches ONNX & packed).
        let wx = Owned::i32(&[4], &[10, 20, 30, 40]);
        let wp = Owned::i64(&[2], &[-1, 2]);
        let mut wy = Owned::zeros(DataType::Int32, &[5]);
        PadKernel {
            opset: 25,
            mode: PadMode::Wrap,
            pads_attr: None,
            value_attr: None,
        }
        .execute(&[wx.view(), wp.view()], &mut [wy.view_mut()])
        .unwrap();
        assert_eq!(wy.to_i32(), vec![20, 30, 40, 20, 30]);

        // Mismatched constant_value dtype must be rejected.
        let bad_cv = Owned::f32(&[], &[1.0]);
        let mut bad_out = Owned::zeros(DataType::Int32, &[6]);
        let err = constant_kernel(None)
            .execute(&[wx.view(), sp.view(), bad_cv.view()], &mut [bad_out.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(err.contains("dtype"), "{err}");

        // Strided output with extreme i64::MIN / i64::MAX all-fill pads must succeed without overflow.
        let ex_in = Owned::f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let ex_pads = Owned::i64(&[4], &[i64::MIN, 0, i64::MAX, 0]);
        let mut strided_buf = vec![0.0f32; 4];
        let strided_out = TensorMut::new(
            DevicePtrMut(strided_buf.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, 2],
            &[4, 2],
            DeviceId::cpu(),
        );
        constant_kernel(None)
            .execute(&[ex_in.view(), ex_pads.view(), alias_cv.view()], &mut [strided_out])
            .unwrap();
        assert_eq!([strided_buf[0], strided_buf[2]], [9.0, 9.0]);
    }
}
