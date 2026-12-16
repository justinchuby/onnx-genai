//! Borrowed canonical packed expert rows. Descriptor validation is read-free;
//! callers bind their complete operation arena before borrowing payload bytes.
use onnx_runtime_ep_api::{EpError, Result, TensorView};
use onnx_runtime_ir::dequantize_packed::Metadata;
use rayon::prelude::*;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;

#[cfg(target_arch = "aarch64")]
pub(super) use neon::{FactoredQ4kBatch, Split21Q4kBatch};

pub(super) struct Prepared<'a> {
    view: &'a TensorView<'a>,
    metadata: &'a Metadata,
}
pub(super) struct Bank<'a> {
    pub(super) data: &'a [u8],
    pub(super) depth: usize,
    pub(super) width: usize,
    pub(super) block_bytes: usize,
    pub(super) format: Option<onnx_runtime_ir::dequantize_packed::Format>,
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
        self.format == Some(onnx_runtime_ir::dequantize_packed::Format::Q4K)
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
    use onnx_runtime_ir::dequantize_packed::Format;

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
