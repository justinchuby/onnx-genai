//! Borrowed canonical packed expert rows. Descriptor validation is read-free;
//! callers bind their complete operation arena before borrowing payload bytes.
use nxrt_ep_api::{EpError, Result, TensorView};
use nxrt_ir::dequantize_packed::Metadata;
use rayon::prelude::*;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;

#[cfg(target_arch = "aarch64")]
pub(super) use neon::{FactoredQ4kBatch, Split21Q4kBatch};

/// Exact E2M1 codebook multiplied by 2 so every value fits in signed `i8` for
/// 1-cycle `vpshufb`/`vqtbl1q_s8` LUT decoding (`decode_e2m1(code) * 2.0`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) const E2M1_DOUBLED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Half-scale `2^(exponent - 128)` for normal, overflow-free MXFP4 blocks
/// (`exponent in 2..=252`, where `12 * 2^(exponent - 128) <= 1.5 * 2^127 < f32::MAX`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
pub(super) fn e8m0_normal_half_scale(exponent: u8) -> f32 {
    debug_assert!((2..=252).contains(&exponent));
    f32::from_bits(u32::from(exponent - 1) << 23)
}

/// Computes the maximum E8M0 block exponent `max_exp <= 252` for which every
/// activation is `±0.0` or in `[2^-111, 2^109]` AND the conservative absolute
/// row sum `12 * input.len() * max(|x|) * 2^(max_exp - 128)` stays strictly
/// below `2^127 < f32::MAX`. Any block with `exp < 2 || exp > max_exp` triggers
/// a full-row canonical `Bank::dot` fallback, proving that neither scalar nor
/// SIMD regrouping can hide or induce overflow on admitted rows.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
pub(super) fn mxfp4_safe_max_exp(input: &[f32]) -> Option<u8> {
    let mut max_abs_bits = 0u32;
    for &x in input {
        let abs = x.to_bits() & 0x7fff_ffff;
        if abs != 0 && !(0x0800_0000..=0x7600_0000).contains(&abs) {
            return None;
        }
        if abs > max_abs_bits {
            max_abs_bits = abs;
        }
    }
    if max_abs_bits == 0 || input.is_empty() {
        return Some(252);
    }
    let bound = 12.0f64 * (input.len() as f64) * f64::from(f32::from_bits(max_abs_bits));
    if !bound.is_finite() {
        return None;
    }
    // `bound < 2^(unbiased_exp + 1)`, so `bound * 2^(exp - 128) < 2^127` holds
    // whenever `exp <= 253 - unbiased_exp`.
    let unbiased_exp = ((bound.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let max_exp = (253 - unbiased_exp).min(252);
    if max_exp < 2 {
        None
    } else {
        Some(max_exp as u8)
    }
}

pub(super) struct Prepared<'a> {
    view: &'a TensorView<'a>,
    metadata: &'a Metadata,
}
pub(super) struct Bank<'a> {
    pub(super) data: &'a [u8],
    pub(super) depth: usize,
    pub(super) width: usize,
    pub(super) block_bytes: usize,
    pub(super) format: Option<nxrt_ir::dequantize_packed::Format>,
    decode: fn(&[u8], &mut [f32]),
}
impl<'a> Prepared<'a> {
    pub(super) fn new(
        op: &str,
        role: &str,
        view: &'a TensorView<'a>,
        metadata: &'a Metadata,
    ) -> Result<Self> {
        let fail = |e: String| EpError::KernelFailed(format!("{op}: {role}: {e}"));
        metadata
            .validate_input(view.dtype, view.shape)
            .map_err(fail)?;
        if !view.is_contiguous() {
            return Err(fail(
                "packed weights must be contiguous; bind a contiguous encoded bank".into(),
            ));
        }
        crate::strided::validate_host_storage::<u8>(op, role, view)?;
        Ok(Self { view, metadata })
    }
    pub(super) fn read(self) -> Bank<'a> {
        let (width, block_bytes) = self.metadata.format().block();
        // SAFETY: exact UINT8 geometry, Host/span validation and TensorView's
        // live backing contract prove the immutable extent. No output is yet
        // published; aliases remain protected by the caller's output staging.
        let data = if self.metadata.packed_bytes() == 0 {
            &[]
        } else {
            unsafe {
                std::slice::from_raw_parts(self.view.data_ptr::<u8>(), self.metadata.packed_bytes())
            }
        };
        Bank {
            data,
            depth: *self
                .metadata
                .shape()
                .last()
                .expect("validated nonempty shape"),
            width,
            block_bytes,
            format: Some(self.metadata.format()),
            decode: super::dequantize_packed::decoder(self.metadata.format()),
        }
    }
}
impl Bank<'_> {
    pub(super) fn block_width(&self) -> usize {
        self.width
    }

    /// Contiguous packed weight backing across all rows.
    #[inline]
    pub(super) fn bytes(&self) -> &[u8] {
        self.data
    }

    /// Byte stride of one complete output row (all K blocks).
    #[inline]
    pub(super) fn row_stride(&self) -> usize {
        self.depth / self.width * self.block_bytes
    }

    fn encoded_block(&self, row: usize, block: usize) -> &[u8] {
        let source = (row * (self.depth / self.width) + block) * self.block_bytes;
        &self.data[source..source + self.block_bytes]
    }

    /// Borrow one canonical decoded block in caller-owned scratch. The row and
    /// block indices come from validated route/projection geometry.
    #[inline]
    pub(super) fn decode_block<'scratch>(
        &self,
        row: usize,
        block: usize,
        scratch: &'scratch mut [f32; 256],
    ) -> &'scratch [f32] {
        (self.decode)(self.encoded_block(row, block), &mut scratch[..self.width]);
        &scratch[..self.width]
    }

    /// Independent output rows share immutable encoded weights and activation.
    /// Each task has private block scratch, and each dot retains the original
    /// sequential K reduction. The caller still owns final output publication.
    pub(super) fn project(&self, first: usize, input: &[f32], output: &mut [f32]) {
        let compute = |start: usize, output: &mut [f32]| {
            self.project_serial(first + start, input, output);
        };
        let substantial = output.len().saturating_mul(self.depth) >= 64 * 1024;
        if substantial && crate::kernels::decoded_projection::in_explicit_rayon_pool() {
            if rayon::current_num_threads() > 1 {
                output
                    .par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk, out)| {
                        compute(chunk * 64, out);
                    });
            } else {
                compute(0, output);
            }
        } else if substantial
            && !crate::task_runtime::in_task()
            && crate::task_runtime::planning_width() > 1
        {
            crate::task_runtime::chunks_mut(output, 64, 1, |chunk, out| {
                compute(chunk * 64, out);
            });
        } else {
            compute(0, output);
        }
    }

    pub(super) fn project_serial(&self, first: usize, input: &[f32], output: &mut [f32]) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if output.len() >= 4 && std::arch::is_x86_feature_detected!("avx2") {
            assert_eq!(
                input.len(),
                self.depth,
                "packed bank dot depth must match validated activation row"
            );
            // SAFETY: runtime AVX2 detection, validated bank geometry, exact
            // activation depth, and exclusive output staging. Every decoder
            // writes at most 256 lanes into private stack scratch.
            unsafe { avx2::project(self, first, input, output) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if output.len() >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
            assert_eq!(
                input.len(),
                self.depth,
                "packed bank dot depth must match validated activation row"
            );
            // SAFETY: runtime NEON detection, original validated bank geometry,
            // exact activation depth and the caller's exclusive output staging.
            // Every decoder writes at most 256 lanes into private stack scratch.
            unsafe { neon::project(self, first, input, output) };
            return;
        }
        let mut scratch = [0.; 256];
        for (column, value) in output.iter_mut().enumerate() {
            *value = self.dot(first + column, input, &mut scratch);
        }
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn is_q4_k(&self) -> bool {
        self.format == Some(nxrt_ir::dequantize_packed::Format::Q4K)
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn project_q4_k_sdot21_serial(
        &self,
        first: usize,
        batch: &Split21Q4kBatch,
        batch_row: usize,
        input: &[f32],
        output: &mut [f32],
    ) {
        debug_assert!(self.is_q4_k());
        assert_eq!(
            input.len(),
            self.depth,
            "packed bank dot depth must match validated activation row"
        );
        // SAFETY: `Split21Q4kBatch::prepare_into` verified NEON+FP16+dotprod and
        // `self.is_q4_k()` guarantees width=256 and block_bytes=144.
        unsafe { neon::project_q4_k_sdot21_fp16(self, first, batch, batch_row, input, output) };
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn project_q4_k_factored_serial(
        &self,
        first: usize,
        batch: &FactoredQ4kBatch,
        batch_row: usize,
        input: &[f32],
        output: &mut [f32],
    ) {
        debug_assert!(self.is_q4_k());
        assert_eq!(
            input.len(),
            self.depth,
            "packed bank dot depth must match validated activation row"
        );
        // SAFETY: `FactoredQ4kBatch::prepare` verified NEON+FP16 and
        // `self.is_q4_k()` guarantees width=256 and block_bytes=144.
        unsafe { neon::project_q4_k_factored_fp16(self, first, batch, batch_row, input, output) };
    }

    pub(super) fn dot(&self, row: usize, input: &[f32], scratch: &mut [f32; 256]) -> f32 {
        assert_eq!(
            input.len(),
            self.depth,
            "packed bank dot depth must match validated activation row"
        );
        let blocks = self.depth / self.width;
        let mut sum = 0f32;
        for block in 0..blocks {
            let weights = self.decode_block(row, block, scratch);
            for (&a, &weight) in input[block * self.width..(block + 1) * self.width]
                .iter()
                .zip(weights)
            {
                sum += a * weight;
            }
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::dequantize_packed::Format;

    #[test]
    fn parallel_projection_preserves_each_dot_and_partial_output_chunk() {
        let depth = 512;
        let first = 5;
        let columns = 137;
        for format in [Format::Q4K, Format::Q8_0] {
            let (width, block_bytes) = format.block();
            let mut data = vec![0u8; (first + columns) * (depth / width) * block_bytes];
            for (i, block) in data.chunks_exact_mut(block_bytes).enumerate() {
                for (lane, byte) in block.iter_mut().enumerate() {
                    *byte = (i * 37 + lane * 19) as u8;
                }
                block[..2].copy_from_slice(&0x3000u16.to_le_bytes());
                if format == Format::Q4K {
                    block[2..4].copy_from_slice(&0x2800u16.to_le_bytes());
                }
            }
            let bank = Bank {
                data: &data,
                depth,
                width,
                block_bytes,
                format: Some(format),
                decode: super::super::dequantize_packed::decoder(format),
            };
            let input: Vec<_> = (0..depth).map(|i| (i as f32 - 257.) / 512.).collect();
            let mut scratch = [0.; 256];
            let expected: Vec<_> = (0..columns)
                .map(|i| bank.dot(first + i, &input, &mut scratch).to_bits())
                .collect();
            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let mut actual = vec![f32::NAN; columns];
                pool.install(|| bank.project(first, &input, &mut actual));
                assert_eq!(
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected
                );
                // The serial size threshold and empty output must also agree.
                pool.install(|| bank.project(first, &input, &mut actual[..3]));
                pool.install(|| bank.project(first, &input, &mut []));
                assert_eq!(
                    actual[..3].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected[..3]
                );
            }
        }
    }

    fn decode_test_f32_block(source: &[u8], output: &mut [f32]) {
        for (bytes, value) in source.chunks_exact(4).zip(output) {
            *value = f32::from_le_bytes(bytes.try_into().unwrap());
        }
    }

    #[test]
    fn projection_keeps_one_accumulator_across_blocks_without_fused_multiply_add() {
        let eps = f32::EPSILON;
        for (input, weights, want) in [
            ([1e20, 1., -1e20, 1., 1e20, 1., -1e20, 1.], [1.; 8], 1.),
            (
                [-1., 1. + eps, 0., 0., 0., 0., 0., 0.],
                [1., 1. - eps, 0., 0., 0., 0., 0., 0.],
                0.,
            ),
        ] {
            // Exact f32 fixture blocks isolate the reduction contract from any
            // quantizer's representable values. Test 7 rows (4-row tile + 3 tail),
            // 15 rows (8-row AVX2 + 4-row SSE + 3 tail), and 19 rows (2x8 AVX2 + 3 tail).
            for row_count in [7usize, 15, 19] {
                let data: Vec<_> = weights
                    .repeat(row_count)
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                let bank = Bank {
                    data: &data,
                    depth: 8,
                    width: 4,
                    block_bytes: 16,
                    format: None,
                    decode: decode_test_f32_block,
                };
                for threads in [1, 4] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let mut output = vec![f32::NAN; row_count];
                    pool.install(|| bank.project(0, &input, &mut output));
                    assert!(
                        output.iter().all(|v| v.to_bits() == f32::to_bits(want)),
                        "row_count={row_count} threads={threads}: {output:?}"
                    );
                }
                // Also verify outside Rayon (native task_runtime path).
                let mut native_out = vec![f32::NAN; row_count];
                bank.project(0, &input, &mut native_out);
                assert!(
                    native_out.iter().all(|v| v.to_bits() == f32::to_bits(want)),
                    "row_count={row_count} task_runtime: {native_out:?}"
                );
            }
        }
    }

    #[test]
    fn q2_k_projection_preserves_sequential_fp32_across_blocks_and_tiles() {
        let (width, block_bytes) = Format::Q2K.block();
        let depth = 2 * width;
        let first = 3;
        // Cross the parallel threshold and leave both a SIMD and a scalar tail.
        let columns = 131;
        let mut data = vec![0u8; (first + columns) * (depth / width) * block_bytes];
        let mut seed = 41_u32;
        let scales = [0, 0x8000, 1, 0x8001, 0x3400, 0xbc00, 0x7bff, 0x2301];
        for (index, block) in data.chunks_exact_mut(block_bytes).enumerate() {
            for byte in &mut block[..block_bytes - 4] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *byte = (seed >> 24) as u8;
            }
            for (dst, bits) in block[block_bytes - 4..]
                .chunks_exact_mut(2)
                .zip([scales[index % 8], scales[(index / 8 + 5) % 8]])
            {
                dst.copy_from_slice(&u16::to_le_bytes(bits));
            }
        }
        let bank = Bank {
            data: &data,
            depth,
            width,
            block_bytes,
            format: Some(Format::Q2K),
            decode: super::super::dequantize_packed::decoder(Format::Q2K),
        };
        let input: Vec<f32> = (0..depth)
            .map(|k| match k % 5 {
                0 => 1.0e8,
                1 => -0.0,
                2 => -1.0e8,
                _ => (k as f32 - 200.) / 107.,
            })
            .collect();
        let mut scratch = [0.0f32; 256];
        let expected: Vec<_> = (first..first + columns)
            .map(|row| bank.dot(row, &input, &mut scratch).to_bits())
            .collect();
        for rows in [3, 5, columns] {
            let mut out = vec![f32::NAN; rows];
            bank.project_serial(first, &input, &mut out);
            assert!(
                out.iter()
                    .map(|x| x.to_bits())
                    .eq(expected[..rows].iter().copied())
            );
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(|| {
                let mut out = vec![f32::NAN; columns];
                bank.project(first, &input, &mut out);
                assert!(out.iter().map(|x| x.to_bits()).eq(expected));
            });
    }

    #[test]
    fn mxfp4_simd_projection_matches_scalar_including_subnormal_and_nan_blocks() {
        let depth = 512;
        let (width, block_bytes) = Format::Mxfp4.block();
        let blocks = depth / width;
        let first = 3;
        let columns = 21; // exercises 8-row, 4-row, and scalar tail paths
        let mut data = vec![0u8; (first + columns) * blocks * block_bytes];
        for (idx, block) in data.chunks_exact_mut(block_bytes).enumerate() {
            block[0] = match idx % 17 {
                0 => 0,   // subnormal E8M0
                1 => 1,   // subnormal half-scale
                2 => 127, // scale = 1.0
                3 => 255, // NaN scale (0 * NaN must stay 0.0)
                _ => 120 + (idx % 14) as u8,
            };
            let is_nan = block[0] == 255;
            for (j, byte) in block[1..].iter_mut().enumerate() {
                if is_nan {
                    // All-zero nibbles with NaN scale must produce finite 0.0.
                    *byte = if idx % 2 == 0 { 0x00 } else { 0x88 };
                } else {
                    *byte = ((idx * 37 + j * 19) & 0xff) as u8;
                }
            }
        }
        let bank = Bank {
            data: &data,
            depth,
            width,
            block_bytes,
            format: Some(Format::Mxfp4),
            decode: super::super::dequantize_packed::decoder(Format::Mxfp4),
        };
        let input: Vec<f32> = (0..depth)
            .map(|i| ((i * 23 % 97) as f32 - 48.0) * 0.05)
            .collect();
        let mut scratch = [0.0f32; 256];
        let expected: Vec<f32> = (0..columns)
            .map(|c| bank.dot(first + c, &input, &mut scratch))
            .collect();
        let mut actual = vec![f32::NAN; columns];
        bank.project_serial(first, &input, &mut actual);
        for (c, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
            let tol = 1e-4 * want.abs().max(1.0);
            assert!(
                got.is_finite() && (got - want).abs() <= tol,
                "mxfp4 col {c}: got={got}, want={want}, tol={tol}"
            );
        }
    }

    #[test]
    fn mxfp4_simd_projection_handles_exp_253_overflow_and_extreme_activations() {
        let (width, block_bytes) = Format::Mxfp4.block();
        let depth = 64; // 2 blocks per row
        let blocks = depth / width;
        let columns = 15; // exercises 8-row, 4-row, and scalar tail paths

        // Case 1: exp == 253 produces `12 * 2^125 = +inf` in canonical decode_lanes::<39>.
        // Both `0.25 * +inf = +inf` and `0.0 * +inf = NaN` must match Bank::dot.
        let mut data_253 = vec![0u8; columns * blocks * block_bytes];
        for (idx, block) in data_253.chunks_exact_mut(block_bytes).enumerate() {
            if idx % 2 == 0 {
                block[0] = 253;
                block[1] = 0x07; // lane 0 = +12 (overflows to +inf), lane 16 = 0
            } else {
                block[0] = 127;
                block[1..].fill(0x11);
            }
        }
        let bank_253 = Bank {
            data: &data_253,
            depth,
            width,
            block_bytes,
            format: Some(Format::Mxfp4),
            decode: super::super::dequantize_packed::decoder(Format::Mxfp4),
        };
        for (label, lane0) in [("pos", 0.25f32), ("zero", 0.0f32)] {
            let mut input = vec![0.125f32; depth];
            input[0] = lane0;
            let mut scratch = [0.0f32; 256];
            let expected: Vec<f32> = (0..columns)
                .map(|c| bank_253.dot(c, &input, &mut scratch))
                .collect();
            let mut actual = vec![0.0f32; columns];
            bank_253.project_serial(0, &input, &mut actual);
            for (c, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
                    "exp=253 {label} col {c}: got={got:?}, want={want:?}"
                );
            }
        }

        // Case 2: huge/subnormal/non-finite activations must not spuriously overflow or
        // lose precision in the factored fast path.
        let mut data_normal = vec![0u8; columns * blocks * block_bytes];
        for (idx, block) in data_normal.chunks_exact_mut(block_bytes).enumerate() {
            block[0] = if idx % 2 == 0 { 2 } else { 250 };
            for (j, byte) in block[1..].iter_mut().enumerate() {
                *byte = (((idx + j) % 16) as u8) | ((((idx + j + 7) % 16) as u8) << 4);
            }
        }
        let bank_normal = Bank {
            data: &data_normal,
            depth,
            width,
            block_bytes,
            format: Some(Format::Mxfp4),
            decode: super::super::dequantize_packed::decoder(Format::Mxfp4),
        };
        let huge_input = {
            let mut v = vec![0.0f32; depth];
            v[0] = 1e38; // 1e38 * 12 overflows f32 if factored before exp=2 (2^-126) scale
            v
        };
        let subnormal_input = {
            let mut v = vec![0.0f32; depth];
            v[32] = f32::from_bits(1); // smallest subnormal paired with exp=250 (2^122)
            v
        };
        let inf_input = {
            let mut v = vec![0.0f32; depth];
            v[0] = f32::INFINITY;
            v
        };
        let nan_input = {
            let mut v = vec![0.5f32; depth];
            v[17] = f32::NAN;
            v
        };
        for (label, input) in [
            ("huge", huge_input),
            ("subnormal", subnormal_input),
            ("inf", inf_input),
            ("nan", nan_input),
        ] {
            let mut scratch = [0.0f32; 256];
            let expected: Vec<f32> = (0..columns)
                .map(|c| bank_normal.dot(c, &input, &mut scratch))
                .collect();
            let mut actual = vec![0.0f32; columns];
            bank_normal.project(0, &input, &mut actual);
            for (c, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
                    "extreme activation {label} col {c}: got={got:?}, want={want:?}"
                );
            }
        }

        // Case 3: scaled grouping overflow (exp=252, nibble 1 at lanes 0,1,16,17
        // with activations +8,-8,+8,-8) must fall back and return 0.0 instead of NaN.
        let mut data_252_cancel = vec![0u8; columns * blocks * block_bytes];
        for (idx, block) in data_252_cancel.chunks_exact_mut(block_bytes).enumerate() {
            if idx % 2 == 0 {
                block[0] = 252;
                block[1] = 0x11; // lanes 0, 16 = +1
                block[2] = 0x11; // lanes 1, 17 = +1
            } else {
                block[0] = 127;
            }
        }
        let bank_252_cancel = Bank {
            data: &data_252_cancel,
            depth,
            width,
            block_bytes,
            format: Some(Format::Mxfp4),
            decode: super::super::dequantize_packed::decoder(Format::Mxfp4),
        };
        let mut cancel_in = vec![0.0f32; depth];
        cancel_in[0] = 8.0;
        cancel_in[1] = -8.0;
        cancel_in[16] = 8.0;
        cancel_in[17] = -8.0;
        let mut actual = vec![f32::NAN; columns];
        bank_252_cancel.project_serial(0, &cancel_in, &mut actual);
        for (c, &got) in actual.iter().enumerate() {
            assert_eq!(got, 0.0, "exp=252 cancellation col {c}: got={got:?}");
        }

        // Case 3b: reverse cancellation hiding scalar overflow (exp=252, nibble 1
        // at lanes 0 and 16 with +16/-16: scalar overflows lane 0 to +Inf and lane 16
        // to -Inf -> NaN, while unguarded SIMD cancels +16 + -16 = 0 before scaling).
        let mut data_rev_cancel = vec![0u8; columns * blocks * block_bytes];
        for (idx, block) in data_rev_cancel.chunks_exact_mut(block_bytes).enumerate() {
            if idx % 2 == 0 {
                block[0] = 252;
                block[1] = 0x11; // lanes 0 and 16 = +1 -> 2^124
            } else {
                block[0] = 127;
            }
        }
        let bank_rev_cancel = Bank {
            data: &data_rev_cancel,
            depth,
            width,
            block_bytes,
            format: Some(Format::Mxfp4),
            decode: super::super::dequantize_packed::decoder(Format::Mxfp4),
        };
        let mut rev_in = vec![0.0f32; depth];
        rev_in[0] = 16.0;
        rev_in[16] = -16.0;
        let mut scratch = [0.0f32; 256];
        let expected_rev: Vec<f32> = (0..columns)
            .map(|c| bank_rev_cancel.dot(c, &rev_in, &mut scratch))
            .collect();
        let mut actual_rev = vec![0.0f32; columns];
        bank_rev_cancel.project_serial(0, &rev_in, &mut actual_rev);
        for (c, (&got, &want)) in actual_rev.iter().zip(&expected_rev).enumerate() {
            assert!(
                got.is_nan() && want.is_nan(),
                "exp=252 reverse-cancellation col {c}: got={got:?}, want={want:?}"
            );
        }

        // Case 4: cross-block cancellation between a normal block (-2.5521178e38)
        // and an exp=253 block (+2.5521178e38 twice) must stay finite by falling
        // back for the whole row rather than summing special blocks separately.
        let mut data_cross = vec![0u8; columns * blocks * block_bytes];
        for (idx, block) in data_cross.chunks_exact_mut(block_bytes).enumerate() {
            if idx % 2 == 0 {
                block[0] = 252;
                block[1] = 0x0f; // lane 0 = -12 -> -12 * 2^124 = -2.5521177e38
            } else {
                block[0] = 253;
                block[1] = 0x05; // lane 0 = +6 -> 6 * 2^125 = +2.5521177e38
                block[2] = 0x05; // lane 1 = +6 -> 6 * 2^125 = +2.5521177e38
            }
        }
        let bank_cross = Bank {
            data: &data_cross,
            depth,
            width,
            block_bytes,
            format: Some(Format::Mxfp4),
            decode: super::super::dequantize_packed::decoder(Format::Mxfp4),
        };
        let mut cross_in = vec![0.0f32; depth];
        cross_in[0] = 1.0;
        cross_in[32] = 1.0;
        cross_in[33] = 1.0;
        let mut scratch = [0.0f32; 256];
        let expected_cross: Vec<f32> = (0..columns)
            .map(|c| bank_cross.dot(c, &cross_in, &mut scratch))
            .collect();
        let mut actual_cross = vec![f32::NAN; columns];
        bank_cross.project_serial(0, &cross_in, &mut actual_cross);
        for (c, (&got, &want)) in actual_cross.iter().zip(&expected_cross).enumerate() {
            assert!(
                want.is_finite() && got.to_bits() == want.to_bits(),
                "cross-block cancellation col {c}: got={got:?}, want={want:?}"
            );
        }

        // Case 5: exp=254 and exp=255 with nonzero nibbles on both sides of the
        // decode_lanes::<39> overflow threshold (finite, +Inf, and 0.0 * +Inf = NaN).
        for (exp, finite_nibble, inf_nibble) in [(254u8, 0x03u8, 0x04u8), (255u8, 0x01u8, 0x02u8)] {
            let mut data_hi = vec![0u8; columns * blocks * block_bytes];
            for (idx, block) in data_hi.chunks_exact_mut(block_bytes).enumerate() {
                if idx % 2 == 0 {
                    block[0] = exp;
                    block[1] = finite_nibble; // lane 0 finite, lane 16 zero
                } else {
                    block[0] = exp;
                    block[1] = inf_nibble; // lane 32 overflows to +Inf
                }
            }
            let bank_hi = Bank {
                data: &data_hi,
                depth,
                width,
                block_bytes,
                format: Some(Format::Mxfp4),
                decode: super::super::dequantize_packed::decoder(Format::Mxfp4),
            };
            // Finite lane 0 only when lane 32 has 0.0 produces NaN (0.0 * +Inf),
            // and finite +Inf when lane 32 is 0.25.
            for (label, lane32, expect_nan) in [
                ("zero_times_inf", 0.0f32, true),
                ("pos_inf", 0.25f32, false),
            ] {
                let mut hi_in = vec![0.0f32; depth];
                hi_in[0] = 0.5;
                hi_in[32] = lane32;
                let mut scratch = [0.0f32; 256];
                let expected_hi: Vec<f32> = (0..columns)
                    .map(|c| bank_hi.dot(c, &hi_in, &mut scratch))
                    .collect();
                let mut actual_hi = vec![0.0f32; columns];
                bank_hi.project_serial(0, &hi_in, &mut actual_hi);
                for (c, (&got, &want)) in actual_hi.iter().zip(&expected_hi).enumerate() {
                    if expect_nan {
                        assert!(
                            got.is_nan() && want.is_nan(),
                            "exp={exp} {label} col {c}: got={got:?}, want={want:?}"
                        );
                    } else {
                        assert!(
                            got.is_infinite() && got.to_bits() == want.to_bits(),
                            "exp={exp} {label} col {c}: got={got:?}, want={want:?}"
                        );
                    }
                }
            }
            // Also verify finite-only block at exp=254/255 stays finite (not NaN!).
            let mut data_fin = vec![0u8; columns * blocks * block_bytes];
            for block in data_fin.chunks_exact_mut(block_bytes) {
                block[0] = exp;
                block[1] = finite_nibble;
            }
            let bank_fin = Bank {
                data: &data_fin,
                depth,
                width,
                block_bytes,
                format: Some(Format::Mxfp4),
                decode: super::super::dequantize_packed::decoder(Format::Mxfp4),
            };
            let mut fin_in = vec![0.0f32; depth];
            fin_in[0] = 0.25;
            let mut scratch = [0.0f32; 256];
            let expected_fin: Vec<f32> = (0..columns)
                .map(|c| bank_fin.dot(c, &fin_in, &mut scratch))
                .collect();
            let mut actual_fin = vec![f32::NAN; columns];
            bank_fin.project_serial(0, &fin_in, &mut actual_fin);
            for (c, (&got, &want)) in actual_fin.iter().zip(&expected_fin).enumerate() {
                assert!(
                    want.is_finite() && got.to_bits() == want.to_bits(),
                    "exp={exp} finite col {c}: got={got:?}, want={want:?}"
                );
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q4_k_factored_fp16_matches_reference_dot_and_rejects_nonfinite() {
        let depth = 512;
        let first = 3;
        let columns = 21; // exercises 8-row, 4-row, and scalar tail paths
        let (width, block_bytes) = Format::Q4K.block();
        let mut data = vec![0u8; (first + columns) * (depth / width) * block_bytes];
        for (i, block) in data.chunks_exact_mut(block_bytes).enumerate() {
            for (lane, byte) in block.iter_mut().enumerate() {
                *byte = (i * 37 + lane * 19) as u8;
            }
            block[..2].copy_from_slice(&0x3000u16.to_le_bytes());
            block[2..4].copy_from_slice(&0x2800u16.to_le_bytes());
        }
        let bank = Bank {
            data: &data,
            depth,
            width,
            block_bytes,
            format: Some(Format::Q4K),
            decode: super::super::dequantize_packed::decoder(Format::Q4K),
        };
        let input: Vec<f32> = (0..depth).map(|i| (i as f32 - 257.0) / 128.0).collect();
        let mut scratch = [0.0f32; 256];
        let expected: Vec<f32> = (0..columns)
            .map(|i| bank.dot(first + i, &input, &mut scratch))
            .collect();
        if let Some(batch) = FactoredQ4kBatch::prepare(&[&input]) {
            let mut actual = vec![f32::NAN; columns];
            bank.project_q4_k_factored_serial(first, &batch, 0, &input, &mut actual);
            for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
                let err = (got - want).abs();
                let tol = 1e-4 + 1e-4 * want.abs();
                assert!(
                    err <= tol,
                    "row {i}: got={got}, want={want}, err={err}, tol={tol}"
                );
            }
        }
        let mut sdot_batch = Split21Q4kBatch::new();
        if sdot_batch.prepare_into(&[&input]) {
            let mut actual = vec![f32::NAN; columns];
            bank.project_q4_k_sdot21_serial(first, &sdot_batch, 0, &input, &mut actual);
            for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
                let err = (got - want).abs();
                let tol = 1e-4 + 1e-4 * want.abs();
                assert!(
                    err <= tol,
                    "sdot21 row {i}: got={got}, want={want}, err={err}, tol={tol}"
                );
            }
        }
        let mut bad = input;
        bad[37] = f32::NAN;
        assert!(FactoredQ4kBatch::prepare(&[&bad]).is_none());
        assert!(!sdot_batch.prepare_into(&[&bad]));
        bad[37] = f32::INFINITY;
        assert!(FactoredQ4kBatch::prepare(&[&bad]).is_none());
        assert!(!sdot_batch.prepare_into(&[&bad]));
    }

    #[test]
    fn projection_preserves_nonfinite_classes_zeros_and_subnormals() {
        let first = 3;
        let columns = 137;
        let depth = 512;
        let scales = [0u16, 0x8000, 1, 0x3000, 0x7c00, 0xfc00, 0x7e00];
        for format in [Format::Q4K, Format::Q8_0] {
            let (width, block_bytes) = format.block();
            let blocks = depth / width;
            let mut data = vec![0; (first + columns) * blocks * block_bytes];
            for (i, block) in data.chunks_exact_mut(block_bytes).enumerate() {
                for (lane, byte) in block.iter_mut().enumerate() {
                    *byte = (i * 11 + lane * 29) as u8;
                }
                let row = i / blocks;
                block[..2].copy_from_slice(&scales[row % scales.len()].to_le_bytes());
                if format == Format::Q4K {
                    block[2..4].copy_from_slice(&scales[(row + 1) % scales.len()].to_le_bytes());
                }
            }
            let bank = Bank {
                data: &data,
                depth,
                width,
                block_bytes,
                format: Some(format),
                decode: super::super::dequantize_packed::decoder(format),
            };
            let values = [0., -0., f32::from_bits(1), -f32::from_bits(1), 1., -1.];
            let input: Vec<_> = (0..depth).map(|i| values[i % values.len()]).collect();
            let mut scratch = [0.; 256];
            let expected: Vec<_> = (0..columns)
                .map(|i| bank.dot(first + i, &input, &mut scratch))
                .collect();
            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let mut guarded = vec![29.; columns + 2];
                pool.install(|| bank.project(first, &input, &mut guarded[1..1 + columns]));
                assert_eq!((guarded[0], guarded[columns + 1]), (29., 29.));
                for (i, (&actual, &expected)) in
                    guarded[1..1 + columns].iter().zip(&expected).enumerate()
                {
                    assert!(
                        actual.to_bits() == expected.to_bits()
                            || actual.is_nan() && expected.is_nan(),
                        "{format:?} threads={threads} output={i}: {actual:?} versus {expected:?}"
                    );
                }
            }
        }
    }
}
