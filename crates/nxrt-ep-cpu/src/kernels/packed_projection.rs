//! Shared explicit packed-projection arithmetic and caller-lane demand.
use super::block_quantized_matmul::{BlockFormat, linear_packed_prepared, projection_plan};
use super::decoded_projection::{DecodedProjectionPlan, ProjectionScratch};
use nxrt_ep_api::{EpError, Result, WorkspaceLayout};
use nxrt_ir::packed_arithmetic::ActivationArithmetic;

const QK: usize = 32;
const ACTIVATION_BYTES: usize = 34;
fn error(message: impl Into<String>) -> EpError {
    EpError::KernelFailed(message.into())
}

#[derive(Clone, Copy, Debug)]
pub(super) enum PackedProjectionPlan {
    Float32(DecodedProjectionPlan),
    #[cfg(target_arch = "aarch64")]
    Strips(ArmStrips),
    Q8_0,
    Q8K,
}
impl PackedProjectionPlan {
    pub(super) fn for_current_pool(arithmetic: ActivationArithmetic) -> Self {
        match arithmetic {
            ActivationArithmetic::Float32 => Self::Float32(projection_plan()),
            ActivationArithmetic::Q8_0 => Self::Q8_0,
            ActivationArithmetic::Q8K => Self::Q8K,
        }
    }
    /// Only an exact matrix shape can omit the transpose region. Routed
    /// groups can be shorter at execution and keep the general plan.
    pub(super) fn for_matrix(
        arithmetic: ActivationArithmetic,
        rows: usize,
        k: usize,
        n: usize,
    ) -> Self {
        let plan = Self::for_current_pool(arithmetic);
        #[cfg(target_arch = "aarch64")]
        if let Self::Float32(decoded) = plan
            && rows >= 8
            && n >= 4
            && k > 0
        {
            return Self::Strips(ArmStrips::new(decoded.shard_limit(), rows, k, n));
        }
        #[cfg(not(target_arch = "aarch64"))]
        let _ = (rows, k, n);
        plan
    }
    pub(super) fn layout(self, rows: usize, k: usize, n: usize) -> Result<WorkspaceLayout<2>> {
        match self {
            Self::Float32(plan) => plan.layout(rows, k, n),
            #[cfg(target_arch = "aarch64")]
            Self::Strips(plan) => WorkspaceLayout::new([
                std::alloc::Layout::new::<()>(),
                std::alloc::Layout::array::<f32>(plan.elements()?).map_err(|_| {
                    error("Arm projection scratch exceeds addressable space; reduce dimensions")
                })?,
            ]),
            Self::Q8_0 | Self::Q8K => {
                let (columns, bytes) = if matches!(self, Self::Q8K) {
                    q8_k::geometry(rows, k, n)?
                } else {
                    q8_geometry(rows, k, n)?
                };
                let invalid = || {
                    error(format!(
                        "packed integer projection workspace exceeds addressable capacity for rows={rows} K={k} N={n}; reduce projection dimensions"
                    ))
                };
                WorkspaceLayout::new([
                    std::alloc::Layout::array::<f32>(columns).map_err(|_| invalid())?,
                    std::alloc::Layout::array::<f32>(bytes.div_ceil(4)).map_err(|_| invalid())?,
                ])
            }
        }
    }
    pub(super) fn maximum_layout(
        self,
        rows: usize,
        projections: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<std::alloc::Layout> {
        match self {
            Self::Float32(plan) => plan.maximum_layout(rows, projections),
            _ => {
                let mut bytes = 0;
                let mut alignment = 1;
                for (k, n) in projections {
                    let layout = self.layout(rows, k, n)?;
                    bytes = bytes.max(layout.bytes());
                    alignment = alignment.max(layout.alignment());
                }
                std::alloc::Layout::from_size_align(bytes,alignment).map_err(|_|error("packed integer serial projection workspace exceeds addressable capacity; reduce batch dimensions"))
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        self,
        format: BlockFormat,
        packed: &[u8],
        input: &[f32],
        rows: usize,
        k: usize,
        n: usize,
        bias: Option<&[f32]>,
        scratch: &mut ProjectionScratch<'_>,
        output: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::Float32(plan) => linear_packed_prepared(
                format, packed, input, rows, k, n, bias, plan, scratch, output,
            ),
            #[cfg(target_arch = "aarch64")]
            Self::Strips(plan) => {
                plan.project(format, packed, input, rows, k, n, bias, scratch, output)
            }
            Self::Q8_0 => project_q8(format, packed, input, rows, k, n, bias, scratch, output),
            Self::Q8K => q8_k::project(format, packed, input, rows, k, n, bias, scratch, output),
        }
    }
}

/// Precompute the same bounded strip schedule and scratch demand for
/// admission and execution. No full column-major result is materialized.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, Debug)]
pub(super) struct ArmStrips {
    chunk: usize,
    shards: usize,
    width: usize,
}

#[cfg(target_arch = "aarch64")]
impl ArmStrips {
    fn new(limit: usize, rows: usize, k: usize, n: usize) -> Self {
        let chunk =
            super::block_quantized_matmul::choose_fused_col_chunk(n, rows, k, limit).unwrap_or(n);
        Self {
            chunk,
            shards: limit.min(n.div_ceil(chunk)),
            width: super::block_quantized_matmul::strip_scratch_width(rows, k),
        }
    }

    fn elements(self) -> Result<usize> {
        self.width.checked_mul(self.shards).ok_or_else(|| {
            error("Arm projection scratch overflow; reduce worker count or input width")
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn project(
        self,
        format: BlockFormat,
        packed: &[u8],
        input: &[f32],
        rows: usize,
        k: usize,
        n: usize,
        bias: Option<&[f32]>,
        scratch: &mut ProjectionScratch<'_>,
        output: &mut [f32],
    ) -> Result<()> {
        use super::block_quantized_matmul::{
            PackedProjectionRows, project_col_strip_serial, run_indexed_tiles,
        };
        use crate::scoped_scratch::{DispatchFailure, ScratchSlots};
        let meta = PackedProjectionRows::new(format, packed, input, rows, k, n, bias)?;
        if n < 4 || rows < 8 || rows.checked_mul(n) != Some(output.len()) {
            return Err(error(format!(
                "Arm projection destination geometry mismatch for {rows} rows and {n} columns; reprepare the current projection"
            )));
        }
        let slots = ScratchSlots::new(
            "Arm projection",
            scratch.initialized_prefix(self.elements()?)?,
            self.width,
            self.shards,
        )?;
        let dst = crate::strided::SyncMutPtr(output.as_mut_ptr());
        let failure = DispatchFailure::new();
        // Keep a final one-to-three column remainder in the previous strip
        // so every call uses the allocation-free four-column window.
        let tiles = (n - 4) / self.chunk + 1;
        run_indexed_tiles(self.shards, tiles, |shard, tile| {
            let start = tile * self.chunk;
            let len = if tile + 1 == tiles {
                n - start
            } else {
                self.chunk
            };
            // SAFETY: each shard drains tiles sequentially with one exclusive
            // slot. Tiles partition [0,n) in every output row, the checked
            // slice covers rows*n values, and all workers join before return.
            failure.record(unsafe {
                slots.with_slot(shard, |weights| {
                    project_col_strip_serial(
                        format,
                        meta,
                        input,
                        rows,
                        false,
                        weights,
                        bias,
                        start,
                        len,
                        n,
                        start,
                        dst.as_ptr(),
                    )
                })
            });
        });
        failure.finish()
    }
}

/// Persistent-weight rows8 support for explicit `q8_k` (`Q4_K`) and `q8_0`
/// (`Q8_0`, `Q5_0`, `Q4_0`) projections.
pub(super) mod q8_k_rows8 {
    use super::*;

    #[cfg(test)]
    pub(in crate::kernels) fn bytes(format: BlockFormat, k: usize, n: usize) -> Option<usize> {
        bytes_for(ActivationArithmetic::Q8K, format, k, n)
    }

    #[cfg(test)]
    pub(in crate::kernels) fn repack(
        packed: &[u8],
        k: usize,
        n: usize,
        target: &mut [u8],
    ) -> Result<()> {
        q8_k::repack_q4_k_rows8(packed, k, n, target)
    }

    /// Repacked byte count when `arithmetic`/`format`/`n` admit rows8, else `None`.
    pub(in crate::kernels) fn bytes_for(
        arithmetic: ActivationArithmetic,
        format: BlockFormat,
        k: usize,
        n: usize,
    ) -> Option<usize> {
        match arithmetic {
            ActivationArithmetic::Q8K => match q8_k::KFormat::from_format(format).ok()? {
                q8_k::KFormat::Q2K => None,
                q8_k::KFormat::Q4K => (n >= q8_k::ROWS8 && k != 0)
                    .then(|| q8_k::q4_k_rows8_bytes(k, n))
                    .flatten(),
                q8_k::KFormat::Q5K => q5_k_rows8::q5_k_rows8_bytes(k, n),
                q8_k::KFormat::Q6K => q6_k_rows8::q6_k_rows8_bytes(k, n),
            },
            ActivationArithmetic::Q8_0 => DotFormat::from_format(format)
                .ok()
                .and_then(|fmt| q8_0_rows8::rows8_bytes(fmt, k, n)),
            ActivationArithmetic::Float32 => None,
        }
    }

    pub(in crate::kernels) fn repack_for(
        arithmetic: ActivationArithmetic,
        format: BlockFormat,
        packed: &[u8],
        k: usize,
        n: usize,
        target: &mut [u8],
    ) -> Result<()> {
        match arithmetic {
            ActivationArithmetic::Q8K => match q8_k::KFormat::from_format(format)? {
                q8_k::KFormat::Q2K => Err(error(
                    "gguf:q2_k has no rows8 repack; supply the original packed Q2_K blocks",
                )),
                q8_k::KFormat::Q4K => q8_k::repack_q4_k_rows8(packed, k, n, target),
                q8_k::KFormat::Q5K => q5_k_rows8::repack_q5_k_rows8(packed, k, n, target),
                q8_k::KFormat::Q6K => q6_k_rows8::repack_q6_k_rows8(packed, k, n, target),
            },
            ActivationArithmetic::Q8_0 => {
                let fmt = DotFormat::from_format(format)?;
                q8_0_rows8::repack(fmt, packed, k, n, target)
            }
            ActivationArithmetic::Float32 => Err(error(
                "rows8 repack requires explicit integer activation arithmetic ('q8_k' or 'q8_0')",
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::kernels) fn project_for(
        arithmetic: ActivationArithmetic,
        format: BlockFormat,
        packed: &[u8],
        rows8: &[u8],
        input: &[f32],
        rows: usize,
        k: usize,
        n: usize,
        bias: Option<&[f32]>,
        scratch: &mut ProjectionScratch<'_>,
        output: &mut [f32],
    ) -> Result<()> {
        match arithmetic {
            ActivationArithmetic::Q8K => q8_k::project_rows8(
                format, packed, rows8, input, rows, k, n, bias, scratch, output,
            ),
            ActivationArithmetic::Q8_0 => q8_0_rows8::project_rows8(
                format, packed, rows8, input, rows, k, n, bias, scratch, output,
            ),
            ActivationArithmetic::Float32 => Err(error(
                "rows8 projection requires explicit integer activation arithmetic ('q8_k' or 'q8_0')",
            )),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum DotFormat {
    Q8_0,
    Q4_0,
    Q5_0,
}
impl DotFormat {
    pub(super) fn from_format(format: BlockFormat) -> Result<Self> {
        use nxrt_ir::dequantize_packed::Format;
        match format {
            BlockFormat::Q8_0 | BlockFormat::Onnx(Format::Q8_0) => Ok(Self::Q8_0),
            BlockFormat::Onnx(Format::Q4_0) => Ok(Self::Q4_0),
            BlockFormat::Onnx(Format::Q5_0) => Ok(Self::Q5_0),
            _ => Err(error(format!(
                "activation_arithmetic='q8_0' does not implement weight format {format:?}; use Q8_0, gguf:q4_0, or gguf:q5_0 weights, or select activation_arithmetic='float32' with block_layout_version=1"
            ))),
        }
    }
    fn bytes(self) -> usize {
        match self {
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
            Self::Q5_0 => 22,
        }
    }
    fn dot(self, w: &[u8], a: &[u8]) -> i32 {
        match self {
            Self::Q8_0 => w[2..]
                .iter()
                .zip(&a[2..])
                .map(|(&w, &a)| i32::from(w as i8) * i32::from(a as i8))
                .sum(),
            Self::Q4_0 => w[2..]
                .iter()
                .enumerate()
                .map(|(i, &w)| {
                    (i32::from(w & 15) - 8) * i32::from(a[2 + i] as i8)
                        + (i32::from(w >> 4) - 8) * i32::from(a[18 + i] as i8)
                })
                .sum(),
            Self::Q5_0 => {
                let qh = u32::from_le_bytes([w[2], w[3], w[4], w[5]]);
                w[6..]
                    .iter()
                    .enumerate()
                    .map(|(i, &byte)| {
                        let lo = i32::from(byte & 15) + (((qh >> i) & 1) as i32 * 16) - 16;
                        let hi = i32::from(byte >> 4) + (((qh >> (i + 16)) & 1) as i32 * 16) - 16;
                        lo * i32::from(a[2 + i] as i8) + hi * i32::from(a[18 + i] as i8)
                    })
                    .sum()
            }
        }
    }
}
pub(super) fn validate_format(arithmetic: ActivationArithmetic, format: BlockFormat) -> Result<()> {
    match arithmetic {
        ActivationArithmetic::Float32 => {}
        ActivationArithmetic::Q8_0 => {
            DotFormat::from_format(format)?;
        }
        ActivationArithmetic::Q8K => {
            q8_k::KFormat::from_format(format)?;
        }
    }
    Ok(())
}
fn q8_geometry(rows: usize, k: usize, n: usize) -> Result<(usize, usize)> {
    if rows == 0 || n == 0 {
        return Ok((0, 0));
    }
    let invalid = || {
        error(format!(
            "q8_0 projection dimensions rows={rows}, K={k}, N={n} overflow workspace sizing; reduce batch or projection dimensions"
        ))
    };
    let columns = if rows > 1 && n > 1 {
        rows.checked_mul(n).ok_or_else(invalid)?
    } else {
        0
    };
    let bytes = rows
        .checked_mul(k.div_ceil(QK))
        .and_then(|n| n.checked_mul(ACTIVATION_BYTES))
        .ok_or_else(invalid)?;
    Ok((columns, bytes))
}

/// Publishes a packed view only after every activation block was overwritten,
/// including partial-K padding. Failures leave scratch private to this call.
fn prepare_activations<'a>(
    input: &[f32],
    rows: usize,
    k: usize,
    bytes: &'a mut [u8],
) -> Result<&'a [u8]> {
    let stride = k.div_ceil(QK) * ACTIVATION_BYTES;
    for row in 0..rows {
        quantize_q8_0_row(
            row,
            &input[row * k..(row + 1) * k],
            &mut bytes[row * stride..(row + 1) * stride],
        )?;
    }
    Ok(bytes)
}

fn quantize_q8_0_row(row: usize, values: &[f32], bytes: &mut [u8]) -> Result<()> {
    let k = values.len();
    for block in 0..k.div_ceil(QK) {
        let values = &values[block * QK..(block * QK + QK).min(k)];
        let target = &mut bytes[block * ACTIVATION_BYTES..(block + 1) * ACTIVATION_BYTES];
        quantize_activation_block(values, target, row, block)?;
        #[cfg(test)]
        ACTIVATION_CONVERSIONS.with(|v| v.set(v.get() + 1));
    }
    Ok(())
}

pub(super) fn quantize_activation_block(
    values: &[f32],
    target: &mut [u8],
    row: usize,
    block: usize,
) -> Result<()> {
    let mut maximum = 0f32;
    for &value in values {
        if !value.is_finite() {
            return Err(error(format!(
                "q8_0 projection activation grouped row {row} block {block} contains non-finite values; select activation_arithmetic='float32' with block_layout_version=1"
            )));
        }
        maximum = maximum.max(value.abs());
    }
    let scale = maximum / 127.;
    let stored = half::f16::from_f32(scale);
    if !stored.is_finite() || (maximum != 0. && stored == half::f16::ZERO) {
        return Err(error(format!(
            "q8_0 projection activation grouped row {row} block {block} scale {scale} cannot be stored as finite nonzero f16; select activation_arithmetic='float32' with block_layout_version=1"
        )));
    }
    target[..2].copy_from_slice(&stored.to_le_bytes());
    target[2..].fill(0);
    if maximum != 0. {
        // ggml's reference quantizer rounds the FLOAT product with a
        // reciprocal computed once per block. A division per lane can
        // move values across a rounding boundary.
        let inverse = scale.recip();
        #[cfg(target_arch = "x86_64")]
        if values.len() == QK && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified above; `values.len() == 32` and `target[2..].len() == 32`.
            unsafe { quantize_activation_block_32_avx2(values, inverse, &mut target[2..]) };
            return Ok(());
        }
        for (target, &value) in target[2..].iter_mut().zip(values) {
            *target = ((value * inverse).round().clamp(-127., 127.) as i8) as u8;
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_activation_block_32_avx2(values: &[f32], inverse: f32, out: &mut [u8]) {
    use std::arch::x86_64::*;
    let v_inv = _mm256_set1_ps(inverse);
    // Exact ties-away-from-zero (`f32::round`) for all finite values in
    // `[-127.5, 127.5]`: `trunc(x + copysign(0.5 - 1 ULP, x))`.
    let half_minus_ulp = _mm256_set1_ps(f32::from_bits(0x3eff_ffff));
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let min_v = _mm256_set1_ps(-127.0);
    let max_v = _mm256_set1_ps(127.0);
    let p = values.as_ptr();
    let quant8 = |off: usize| -> __m256i {
        let x = _mm256_mul_ps(unsafe { _mm256_loadu_ps(p.add(off)) }, v_inv);
        let bias = _mm256_or_ps(_mm256_and_ps(x, sign_mask), half_minus_ulp);
        let rounded =
            _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(_mm256_add_ps(x, bias));
        let clamped = _mm256_min_ps(_mm256_max_ps(rounded, min_v), max_v);
        _mm256_cvttps_epi32(clamped)
    };
    let q0 = quant8(0);
    let q1 = quant8(8);
    let q2 = quant8(16);
    let q3 = quant8(24);
    let p01 = _mm256_packs_epi32(q0, q1); // [0..4, 8..12 | 4..8, 12..16]
    let p23 = _mm256_packs_epi32(q2, q3); // [16..20, 24..28 | 20..24, 28..32]
    let bytes = _mm256_packs_epi16(p01, p23); // [0..4, 8..12, 16..20, 24..28 | 4..8, 12..16, 20..24, 28..32]
    // Fix cross-lane ordering produced by AVX2 `vpackssdw` + `vpacksswb`:
    // 32-bit chunks are currently [0, 2, 4, 6 | 1, 3, 5, 7].
    let fixed = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), fixed) };
}

/// One output feature: scaled i32 block dots accumulated in block order from
/// +0, before any bias. AVX2 hosts compute the same exact block integers.
fn q8_0_row_dot(
    format: DotFormat,
    feature: usize,
    weights: &[u8],
    activations: &[u8],
) -> Result<f32> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was detected at runtime.
        return unsafe { q8_0_avx2::row_dot(format, feature, weights, activations) };
    }
    q8_0_row_dot_scalar(format, feature, weights, activations)
}

/// Activation rows per Q8_0/Q4_0 weight-row tile (tinyBLAS-style GEMM reuse).
const TILE_ROWS: usize = 4;

/// [`TILE_ROWS`] outputs for one weight row, each bit-identical to
/// [`q8_0_row_dot`] on the same activation row.
fn q8_0_rows4_dot(
    format: DotFormat,
    feature: usize,
    weights: &[u8],
    activations: [&[u8]; TILE_ROWS],
) -> Result<[f32; TILE_ROWS]> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was detected at runtime.
        return unsafe { q8_0_avx2::rows4_dot(format, feature, weights, activations) };
    }
    let mut sums = [0f32; TILE_ROWS];
    for (sum, activation) in sums.iter_mut().zip(activations) {
        *sum = q8_0_row_dot_scalar(format, feature, weights, activation)?;
    }
    Ok(sums)
}
fn q8_0_row_dot_scalar(
    format: DotFormat,
    feature: usize,
    weights: &[u8],
    activations: &[u8],
) -> Result<f32> {
    let mut sum = 0.;
    for (block, (weight, activation)) in weights
        .chunks_exact(format.bytes())
        .zip(activations.chunks_exact(ACTIVATION_BYTES))
        .enumerate()
    {
        let scale = half::f16::from_le_bytes([weight[0], weight[1]]).to_f32();
        if !scale.is_finite() {
            return Err(error(format!(
                "q8_0 projection weight output {feature} block {block} has non-finite scale; select activation_arithmetic='float32' with block_layout_version=1"
            )));
        }
        let activation_scale = half::f16::from_le_bytes([activation[0], activation[1]]).to_f32();
        sum += format.dot(weight, activation) as f32 * (scale * activation_scale);
    }
    Ok(sum)
}

#[derive(Clone, Copy, Debug)]
enum IntegerKind {
    Q8_0(DotFormat),
    Q8K(q8_k::KFormat),
}

/// Quantize-once activation rows and per-output-row integer dots for one
/// explicit activation arithmetic and weight format. Consumers outside
/// BlockQuantizedMatMul (grouped selected-bank heads, fused projections) reuse
/// exactly these primitives, so each output equals the corresponding
/// BlockQuantizedMatMul integer result bit for bit (bias excluded).
#[derive(Clone, Copy, Debug)]
pub(super) struct IntegerRowDot {
    kind: IntegerKind,
}
impl IntegerRowDot {
    /// `None` for float32; an actionable error when the arithmetic does not
    /// implement `format`.
    pub(super) fn new(
        arithmetic: ActivationArithmetic,
        format: BlockFormat,
    ) -> Result<Option<Self>> {
        let kind = match arithmetic {
            ActivationArithmetic::Float32 => return Ok(None),
            ActivationArithmetic::Q8_0 => IntegerKind::Q8_0(DotFormat::from_format(format)?),
            ActivationArithmetic::Q8K => IntegerKind::Q8K(q8_k::KFormat::from_format(format)?),
        };
        Ok(Some(Self { kind }))
    }
    pub(super) fn arithmetic(self) -> ActivationArithmetic {
        match self.kind {
            IntegerKind::Q8_0(_) => ActivationArithmetic::Q8_0,
            IntegerKind::Q8K(_) => ActivationArithmetic::Q8K,
        }
    }
    /// Quantized bytes for one activation row of depth `k`.
    pub(super) fn activation_bytes(self, k: usize) -> Option<usize> {
        match self.kind {
            IntegerKind::Q8_0(_) => k.div_ceil(QK).checked_mul(ACTIVATION_BYTES),
            IntegerKind::Q8K(_) => k.div_ceil(q8_k::QK_K).checked_mul(q8_k::ACTIVATION_BYTES),
        }
    }
    /// Quantize one activation row; `target` has exactly
    /// [`Self::activation_bytes`] bytes and is fully overwritten on success.
    pub(super) fn quantize(self, row: usize, values: &[f32], target: &mut [u8]) -> Result<()> {
        if Some(target.len()) != self.activation_bytes(values.len()) {
            return Err(error(format!(
                "{} activation row {row} has {} quantized bytes for K={}; bind the exact quantized row workspace",
                self.arithmetic().name(),
                target.len(),
                values.len()
            )));
        }
        match self.kind {
            IntegerKind::Q8_0(_) => quantize_q8_0_row(row, values, target),
            IntegerKind::Q8K(_) => q8_k::quantize_row(row, values, target),
        }
    }
    /// Integer dot of one encoded weight row with one quantized activation row.
    #[cfg(test)]
    pub(super) fn dot(self, feature: usize, weights: &[u8], activation: &[u8]) -> Result<f32> {
        match self.kind {
            IntegerKind::Q8_0(format) => q8_0_row_dot(format, feature, weights, activation),
            IntegerKind::Q8K(format) => Ok(format.row_dot()(weights, activation)),
        }
    }
    /// Integer outputs for features `features` over `rows` quantized
    /// activation rows, reusing the same register tiles as
    /// BlockQuantizedMatMul (q8_k: 4 weight rows per activation load; q8_0:
    /// 4 activation rows per weight row). Every `emit(row, feature, dot)`
    /// value is bit-identical to [`Self::dot`] (bias excluded).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn strip(
        self,
        packed: &[u8],
        row_bytes: usize,
        activations: &[u8],
        activation_stride: usize,
        rows: usize,
        features: std::ops::Range<usize>,
        mut emit: impl FnMut(usize, usize, f32),
    ) -> Result<()> {
        let weights = |feature: usize| &packed[feature * row_bytes..(feature + 1) * row_bytes];
        let activation =
            |row: usize| &activations[row * activation_stride..(row + 1) * activation_stride];
        match self.kind {
            IntegerKind::Q8K(format) => {
                // Keep a 64-row slice of quantized activations L2-resident across
                // all output features in the strip (eliminates repeated L3/DRAM
                // streaming on long prefill chunks when `rows > 64`).
                const ROW_TILE: usize = 64;
                let tile_gemm16 = format.tile_gemm16_dot();
                let tile_gemm8 = format.tile_gemm8_dot();
                let tile_gemm4 = format.tile_gemm4_dot();
                let tile_dot = format.tile_dot();
                let row_dot = format.row_dot();
                for row_start in (0..rows).step_by(ROW_TILE) {
                    let row_end = (row_start + ROW_TILE).min(rows);
                    let mut feature = features.start;
                    while feature + q8_k::TILE <= features.end {
                        let tile = std::array::from_fn(|lane| weights(feature + lane));
                        let mut row = row_start;
                        if let Some(gemm16) = tile_gemm16 {
                            while row + q8_k::GEMM_ROWS16 <= row_end {
                                let a16 = std::array::from_fn(|offset| activation(row + offset));
                                for (offset, dots) in gemm16(tile, a16).into_iter().enumerate() {
                                    for (lane, dot) in dots.into_iter().enumerate() {
                                        emit(row + offset, feature + lane, dot);
                                    }
                                }
                                row += q8_k::GEMM_ROWS16;
                            }
                        }
                        if let Some(gemm8) = tile_gemm8 {
                            while row + q8_k::GEMM_ROWS8 <= row_end {
                                let a8 = std::array::from_fn(|offset| activation(row + offset));
                                for (offset, dots) in gemm8(tile, a8).into_iter().enumerate() {
                                    for (lane, dot) in dots.into_iter().enumerate() {
                                        emit(row + offset, feature + lane, dot);
                                    }
                                }
                                row += q8_k::GEMM_ROWS8;
                            }
                        }
                        if let Some(gemm4) = tile_gemm4 {
                            while row + q8_k::GEMM_ROWS <= row_end {
                                let a4 = std::array::from_fn(|offset| activation(row + offset));
                                for (offset, dots) in gemm4(tile, a4).into_iter().enumerate() {
                                    for (lane, dot) in dots.into_iter().enumerate() {
                                        emit(row + offset, feature + lane, dot);
                                    }
                                }
                                row += q8_k::GEMM_ROWS;
                            }
                        }
                        for row in row..row_end {
                            for (lane, dot) in
                                tile_dot(tile, activation(row)).into_iter().enumerate()
                            {
                                emit(row, feature + lane, dot);
                            }
                        }
                        feature += q8_k::TILE;
                    }
                    for feature in feature..features.end {
                        for row in row_start..row_end {
                            emit(row, feature, row_dot(weights(feature), activation(row)));
                        }
                    }
                }
            }
            IntegerKind::Q8_0(format) => {
                #[cfg(target_arch = "x86_64")]
                let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
                #[cfg(not(target_arch = "x86_64"))]
                let has_avx2 = false;

                #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
                let mut feature = features.start;
                if has_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if rows == 1 {
                            let act = activation(0);
                            while feature + q8_0_avx2::FEATURES8 <= features.end {
                                let w8 = std::array::from_fn(|i| weights(feature + i));
                                let dots = q8_0_avx2::features8_dot(format, feature, w8, act)?;
                                for (i, dot) in dots.into_iter().enumerate() {
                                    emit(0, feature + i, dot);
                                }
                                feature += q8_0_avx2::FEATURES8;
                            }
                            while feature + q8_0_avx2::FEATURES4 <= features.end {
                                let w4 = std::array::from_fn(|i| weights(feature + i));
                                let dots = q8_0_avx2::features4_dot(format, feature, w4, act)?;
                                for (i, dot) in dots.into_iter().enumerate() {
                                    emit(0, feature + i, dot);
                                }
                                feature += q8_0_avx2::FEATURES4;
                            }
                        } else {
                            const ROW_TILE: usize = 64;
                            let use_rows8 =
                                q8_0_avx2::has_rows8_features8() && rows >= q8_0_avx2::ROWS8;
                            for row_start in (0..rows).step_by(ROW_TILE) {
                                let row_end = (row_start + ROW_TILE).min(rows);
                                let mut feat = features.start;
                                if use_rows8 {
                                    while feat + q8_0_avx2::FEATURES8 <= features.end {
                                        let w8 = std::array::from_fn(|i| weights(feat + i));
                                        let mut row = row_start;
                                        while row + q8_0_avx2::ROWS8 <= row_end {
                                            let a8 = std::array::from_fn(|r| activation(row + r));
                                            let tile = q8_0_avx2::rows8_features8_dot(
                                                format, feat, w8, a8,
                                            )?;
                                            for (r, row_dots) in tile.into_iter().enumerate() {
                                                for (i, dot) in row_dots.into_iter().enumerate() {
                                                    emit(row + r, feat + i, dot);
                                                }
                                            }
                                            row += q8_0_avx2::ROWS8;
                                        }
                                        for row in row..row_end {
                                            let dots = q8_0_avx2::features8_dot(
                                                format,
                                                feat,
                                                w8,
                                                activation(row),
                                            )?;
                                            for (i, dot) in dots.into_iter().enumerate() {
                                                emit(row, feat + i, dot);
                                            }
                                        }
                                        feat += q8_0_avx2::FEATURES8;
                                    }
                                }
                                while feat + q8_0_avx2::FEATURES4 <= features.end {
                                    let w4 = std::array::from_fn(|i| weights(feat + i));
                                    let mut row = row_start;
                                    while row + TILE_ROWS <= row_end {
                                        let a4 = std::array::from_fn(|r| activation(row + r));
                                        let tile =
                                            q8_0_avx2::rows4_features4_dot(format, feat, w4, a4)?;
                                        for (r, row_dots) in tile.into_iter().enumerate() {
                                            for (i, dot) in row_dots.into_iter().enumerate() {
                                                emit(row + r, feat + i, dot);
                                            }
                                        }
                                        row += TILE_ROWS;
                                    }
                                    for row in row..row_end {
                                        let dots = q8_0_avx2::features4_dot(
                                            format,
                                            feat,
                                            w4,
                                            activation(row),
                                        )?;
                                        for (i, dot) in dots.into_iter().enumerate() {
                                            emit(row, feat + i, dot);
                                        }
                                    }
                                    feat += q8_0_avx2::FEATURES4;
                                }
                                feature = feat;
                            }
                        }
                    }
                }
                for feature in feature..features.end {
                    let w = weights(feature);
                    let mut row = 0;
                    while row + TILE_ROWS <= rows {
                        let tile = std::array::from_fn(|offset| activation(row + offset));
                        for (offset, dot) in q8_0_rows4_dot(format, feature, w, tile)?
                            .into_iter()
                            .enumerate()
                        {
                            emit(row + offset, feature, dot);
                        }
                        row += TILE_ROWS;
                    }
                    for row in row..rows {
                        emit(
                            row,
                            feature,
                            q8_0_row_dot(format, feature, w, activation(row))?,
                        );
                    }
                }
            }
        }
        Ok(())
    }
    /// Attempt fused M=1 `gate` + `up` + `SiLU(gate) * up` over a contiguous
    /// 8-aligned column strip using paired `q8_0 rows8` AVX-512 VNNI dots.
    /// Returns `Ok(true)` if handled, `Ok(false)` to fall back to the generic path.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_swiglu_strip_m1_rows8(
        self,
        dot_up: Self,
        packed_gate: &[u8],
        rows8_gate: &[u8],
        packed_up: &[u8],
        rows8_up: &[u8],
        row_bytes: usize,
        n_ff: usize,
        bias_gate: Option<&[f32]>,
        bias_up: Option<&[f32]>,
        activation: &[u8],
        activation_stride: usize,
        col_start: usize,
        col_len: usize,
        dst: *mut f32,
    ) -> Result<bool> {
        #[cfg(target_arch = "x86_64")]
        {
            q8_0_rows8::try_swiglu_strip_m1_rows8(
                self,
                dot_up,
                packed_gate,
                rows8_gate,
                packed_up,
                rows8_up,
                row_bytes,
                n_ff,
                bias_gate,
                bias_up,
                activation,
                activation_stride,
                col_start,
                col_len,
                dst,
            )
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (
                dot_up,
                packed_gate,
                rows8_gate,
                packed_up,
                rows8_up,
                row_bytes,
                n_ff,
                bias_gate,
                bias_up,
                activation,
                activation_stride,
                col_start,
                col_len,
                dst,
            );
            Ok(false)
        }
    }

    /// [`Self::strip`] for a q8_k Q4_K weight with its persistent
    /// [`q8_k_rows8::repack`] form `rows8` (`n` total output features): full
    /// 8-aligned groups inside `features` use the rows8 kernel (4-activation-row
    /// GEMM tiles, single-row tails), every other feature uses [`Self::strip`]
    /// up to the next group boundary, exactly as standalone
    /// BlockQuantizedMatMul `project_rows8`. Every emitted value is
    /// bit-identical to [`Self::dot`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn strip_rows8(
        self,
        packed: &[u8],
        rows8: &[u8],
        row_bytes: usize,
        n: usize,
        activations: &[u8],
        activation_stride: usize,
        rows: usize,
        features: std::ops::Range<usize>,
        mut emit: impl FnMut(usize, usize, f32),
    ) -> Result<()> {
        if let IntegerKind::Q8_0(format) = self.kind {
            return q8_0_rows8::strip_rows8(
                self,
                format,
                packed,
                rows8,
                row_bytes,
                n,
                activations,
                activation_stride,
                rows,
                features,
                emit,
            );
        }
        if matches!(self.kind, IntegerKind::Q8K(q8_k::KFormat::Q5K)) {
            return q5_k_rows8::strip_rows8(
                self,
                packed,
                rows8,
                row_bytes,
                n,
                activations,
                activation_stride,
                rows,
                features,
                emit,
            );
        }
        if matches!(self.kind, IntegerKind::Q8K(q8_k::KFormat::Q6K)) {
            return q6_k_rows8::strip_rows8(
                self,
                packed,
                rows8,
                row_bytes,
                n,
                activations,
                activation_stride,
                rows,
                features,
                emit,
            );
        }
        use q8_k::{GEMM_ROWS, GEMM_ROWS8, GEMM_ROWS16, ROWS8};
        let blocks = activation_stride / q8_k::ACTIVATION_BYTES;
        let group_stride = blocks * q8_k::Q4_K_ROWS8_BYTES;
        if !matches!(self.kind, IntegerKind::Q8K(q8_k::KFormat::Q4K))
            || blocks == 0
            || activation_stride != blocks * q8_k::ACTIVATION_BYTES
            || (n / ROWS8).checked_mul(group_stride) != Some(rows8.len())
            || features.end > n
        {
            return Err(error(format!(
                "rows8 strip requires q8_k activations against a gguf:q4_k weight and its {}-byte repack for N={n}, features {features:?}; got {} arithmetic over {} repacked bytes with activation stride {activation_stride}; repack with q8_k_rows8::repack or use IntegerRowDot::strip",
                (n / ROWS8).saturating_mul(group_stride),
                self.arithmetic().name(),
                rows8.len()
            )));
        }
        const ROW_TILE: usize = 64;
        let rows8_dot = q8_k::rows8_dot();
        let rows16_dot = q8_k::rows16_dot();
        let rows8_gemm_dot = q8_k::rows8_gemm_dot();
        let rows8_gemm8_dot = q8_k::rows8_gemm8_dot();
        let rows8_gemm16_dot = q8_k::rows8_gemm16_dot();
        let rows16_gemm8_dot = q8_k::rows16_gemm8_dot();
        let rows16_gemm4_dot = q8_k::rows16_gemm4_dot();
        let grouped = n / ROWS8 * ROWS8;
        let activation =
            |row: usize| &activations[row * activation_stride..(row + 1) * activation_stride];
        if rows == 1
            && let Some(r16) = rows16_dot
        {
            let act = activation(0);
            let mut feature = features.start;
            while feature < features.end {
                if feature.is_multiple_of(ROWS8) && feature + 2 * ROWS8 <= features.end.min(grouped)
                {
                    let g0 = &rows8[feature / ROWS8 * group_stride..][..group_stride];
                    let g1 = &rows8[(feature / ROWS8 + 1) * group_stride..][..group_stride];
                    let (d0, d1) = r16(g0, g1, act);
                    for (lane, dot) in d0.into_iter().enumerate() {
                        emit(0, feature + lane, dot);
                    }
                    for (lane, dot) in d1.into_iter().enumerate() {
                        emit(0, feature + ROWS8 + lane, dot);
                    }
                    feature += 2 * ROWS8;
                    continue;
                }
                if feature.is_multiple_of(ROWS8) && feature + ROWS8 <= features.end.min(grouped) {
                    let group = &rows8[feature / ROWS8 * group_stride..][..group_stride];
                    for (lane, dot) in rows8_dot(group, act).into_iter().enumerate() {
                        emit(0, feature + lane, dot);
                    }
                    feature += ROWS8;
                    continue;
                }
                let stop = features.end.min((feature / ROWS8 + 1) * ROWS8);
                self.strip(
                    packed,
                    row_bytes,
                    act,
                    activation_stride,
                    1,
                    feature..stop,
                    &mut emit,
                )?;
                feature = stop;
            }
            return Ok(());
        }
        for row_start in (0..rows).step_by(ROW_TILE) {
            let row_end = (row_start + ROW_TILE).min(rows);
            let mut feature = features.start;
            while feature < features.end {
                if feature.is_multiple_of(ROWS8)
                    && feature + 2 * ROWS8 <= features.end.min(grouped)
                    && row_end - row_start >= GEMM_ROWS
                    && (rows16_gemm8_dot.is_some() || rows16_gemm4_dot.is_some())
                {
                    let g0 = &rows8[feature / ROWS8 * group_stride..][..group_stride];
                    let g1 = &rows8[(feature / ROWS8 + 1) * group_stride..][..group_stride];
                    let mut row = row_start;
                    if let Some(gemm16_8) = rows16_gemm8_dot {
                        while row + GEMM_ROWS8 <= row_end {
                            let tile = std::array::from_fn(|offset| activation(row + offset));
                            for (offset, dots) in gemm16_8(g0, g1, tile).into_iter().enumerate() {
                                for (lane, dot) in dots.into_iter().enumerate() {
                                    emit(row + offset, feature + lane, dot);
                                }
                            }
                            row += GEMM_ROWS8;
                        }
                    }
                    if let Some(gemm16_4) = rows16_gemm4_dot {
                        while row + GEMM_ROWS <= row_end {
                            let tile = std::array::from_fn(|offset| activation(row + offset));
                            for (offset, dots) in gemm16_4(g0, g1, tile).into_iter().enumerate() {
                                for (lane, dot) in dots.into_iter().enumerate() {
                                    emit(row + offset, feature + lane, dot);
                                }
                            }
                            row += GEMM_ROWS;
                        }
                    }
                    for row in row..row_end {
                        let act = activation(row);
                        for (lane, dot) in rows8_dot(g0, act).into_iter().enumerate() {
                            emit(row, feature + lane, dot);
                        }
                        for (lane, dot) in rows8_dot(g1, act).into_iter().enumerate() {
                            emit(row, feature + ROWS8 + lane, dot);
                        }
                    }
                    feature += 2 * ROWS8;
                    continue;
                }
                if feature.is_multiple_of(ROWS8) && feature + ROWS8 <= features.end.min(grouped) {
                    let group = &rows8[feature / ROWS8 * group_stride..][..group_stride];
                    let mut row = row_start;
                    if let Some(gemm16) = rows8_gemm16_dot {
                        while row + GEMM_ROWS16 <= row_end {
                            let tile = std::array::from_fn(|offset| activation(row + offset));
                            for (offset, dots) in gemm16(group, tile).into_iter().enumerate() {
                                for (lane, dot) in dots.into_iter().enumerate() {
                                    emit(row + offset, feature + lane, dot);
                                }
                            }
                            row += GEMM_ROWS16;
                        }
                    }
                    if let Some(gemm8) = rows8_gemm8_dot {
                        while row + GEMM_ROWS8 <= row_end {
                            let tile = std::array::from_fn(|offset| activation(row + offset));
                            for (offset, dots) in gemm8(group, tile).into_iter().enumerate() {
                                for (lane, dot) in dots.into_iter().enumerate() {
                                    emit(row + offset, feature + lane, dot);
                                }
                            }
                            row += GEMM_ROWS8;
                        }
                    }
                    while row + GEMM_ROWS <= row_end {
                        let tile = std::array::from_fn(|offset| activation(row + offset));
                        for (offset, dots) in rows8_gemm_dot(group, tile).into_iter().enumerate() {
                            for (lane, dot) in dots.into_iter().enumerate() {
                                emit(row + offset, feature + lane, dot);
                            }
                        }
                        row += GEMM_ROWS;
                    }
                    for row in row..row_end {
                        for (lane, dot) in rows8_dot(group, activation(row)).into_iter().enumerate()
                        {
                            emit(row, feature + lane, dot);
                        }
                    }
                    feature += ROWS8;
                    continue;
                }
                let stop = features.end.min((feature / ROWS8 + 1) * ROWS8);
                let sub_acts =
                    &activations[row_start * activation_stride..row_end * activation_stride];
                self.strip(
                    packed,
                    row_bytes,
                    sub_acts,
                    activation_stride,
                    row_end - row_start,
                    feature..stop,
                    |r, f, v| emit(row_start + r, f, v),
                )?;
                feature = stop;
            }
        }
        Ok(())
    }
}

/// Dispatch disjoint column strips `[first..first+count]` writing directly into
/// row-major `output[rows, n]` without allocating or transposing a column-major
/// staging buffer. Aligns shard boundaries to multiples of 8 (or 16 for wide N)
/// so rows8 groups and cache lines never split across workers.
pub(super) fn dispatch_row_major_columns(
    output: &mut [f32],
    rows: usize,
    n: usize,
    compute: &(dyn Fn(usize, usize, *mut f32) -> Result<()> + Sync),
) -> Result<()> {
    if output.is_empty() || rows == 0 || n == 0 {
        return Ok(());
    }
    let width = crate::kernels::decoded_projection::active_projection_pool_width();
    if width <= 1 || n <= 8 {
        return compute(0, n, output.as_mut_ptr());
    }
    let target_shards = if n >= 65_536 {
        width.saturating_mul(4)
    } else {
        width
    };
    let per_shard = n.div_ceil(target_shards).next_multiple_of(16).min(n);
    let shards = n.div_ceil(per_shard);
    if shards <= 1 {
        return compute(0, n, output.as_mut_ptr());
    }
    #[derive(Clone, Copy)]
    struct SendPtr(*mut f32);
    // SAFETY: each shard writes exclusively to disjoint columns `first..first+count`
    // in every row `0..rows` of `output`.
    unsafe impl Send for SendPtr {}
    unsafe impl Sync for SendPtr {}

    let ptr = SendPtr(output.as_mut_ptr());
    if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
        use rayon::prelude::*;
        return (0..shards).into_par_iter().try_for_each(|shard| {
            let first = shard * per_shard;
            let count = (n - first).min(per_shard);
            let p = ptr;
            compute(first, count, p.0)
        });
    }
    let failure = std::sync::Mutex::new(None);
    crate::task_runtime::for_each_range(shards, 1, |start, end| {
        let p = ptr;
        for shard in start..end {
            let first = shard * per_shard;
            let count = (n - first).min(per_shard);
            if let Err(err) = compute(first, count, p.0) {
                failure.lock().unwrap().get_or_insert(err);
                return;
            }
        }
    });
    match failure.into_inner().unwrap() {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

#[allow(clippy::too_many_arguments)]
fn project_q8(
    format: BlockFormat,
    packed: &[u8],
    input: &[f32],
    rows: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    scratch: &mut ProjectionScratch<'_>,
    output: &mut [f32],
) -> Result<()> {
    let format = DotFormat::from_format(format)?;
    let blocks = k.div_ceil(QK);
    let stride = blocks
        .checked_mul(format.bytes())
        .ok_or_else(|| error("q8_0 packed weight row byte count overflows; reduce K"))?;
    if rows.checked_mul(k) != Some(input.len())
        || n.checked_mul(stride) != Some(packed.len())
        || rows.checked_mul(n) != Some(output.len())
        || bias.is_some_and(|b| b.len() != n)
    {
        return Err(error(format!(
            "q8_0 projection storage does not match rows={rows}, K={k}, N={n}; supply exact activation, packed weight, output and bias lengths"
        )));
    }
    let (_, activation_bytes) = q8_geometry(rows, k, n)?;
    let (_, activation_storage) = scratch.split_initialized_bytes(0, activation_bytes)?;
    if output.is_empty() {
        return Ok(());
    }
    let activations = prepare_activations(input, rows, k, activation_storage)?;
    let activation_stride = blocks * ACTIVATION_BYTES;
    let dot = IntegerRowDot {
        kind: IntegerKind::Q8_0(format),
    };
    dispatch_row_major_columns(output, rows, n, &|first, count, out_ptr| {
        dot.strip(
            packed,
            stride,
            activations,
            activation_stride,
            rows,
            first..first + count,
            |row, feature, val| {
                let b = bias.map_or(0., |b| b[feature]);
                // SAFETY: disjoint columns `first..first+count` across `0..rows`.
                unsafe {
                    *out_ptr.add(row * n + feature) = val + b;
                }
            },
        )
    })?;
    nxrt_ep_api::record_kernel_variant!(
        "packed_projection.q8_0",
        "grouped Q8 activation integer dots (direct row-major): rows={rows}, K={k}, N={n}"
    );
    Ok(())
}

#[cfg(test)]
thread_local! { static ACTIVATION_CONVERSIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
mod q5_k_rows8;
mod q6_k_rows8;
#[cfg(target_arch = "x86_64")]
mod q8_0_avx2;
mod q8_0_rows8;
mod q8_k;
mod rows8_common;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod loop_order_study;
