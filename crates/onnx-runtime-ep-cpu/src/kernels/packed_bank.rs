//! Borrowed canonical packed expert rows. Descriptor validation is read-free;
//! callers bind their complete operation arena before borrowing payload bytes.
use onnx_runtime_ep_api::{EpError, Result, TensorView};
use onnx_runtime_ir::dequantize_packed::Metadata;
use rayon::prelude::*;

pub(super) struct Prepared<'a> {
    view: &'a TensorView<'a>,
    metadata: &'a Metadata,
}
pub(super) struct Bank<'a> {
    data: &'a [u8],
    depth: usize,
    width: usize,
    block_bytes: usize,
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
            decode: super::dequantize_packed::decoder(self.metadata.format()),
        }
    }
}
impl Bank<'_> {
    pub(super) fn block_width(&self) -> usize {
        self.width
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
        let blocks = self.depth / self.width;
        let source = (row * blocks + block) * self.block_bytes;
        (self.decode)(
            &self.data[source..source + self.block_bytes],
            &mut scratch[..self.width],
        );
        &scratch[..self.width]
    }

    /// Independent output rows share immutable encoded weights and activation.
    /// Each task has private block scratch, and each dot retains the original
    /// sequential K reduction. The caller still owns final output publication.
    pub(super) fn project(&self, first: usize, input: &[f32], output: &mut [f32]) {
        let compute = |start: usize, output: &mut [f32]| {
            let mut scratch = [0.; 256];
            for (column, value) in output.iter_mut().enumerate() {
                *value = self.dot(first + start + column, input, &mut scratch);
            }
        };
        // Partition only substantial projections. Use the existing bounded
        // caller pool, without creating workers or nesting a parallel dot.
        if output.len().saturating_mul(self.depth) >= 64 * 1024 && rayon::current_num_threads() > 1
        {
            output
                .par_chunks_mut(64)
                .enumerate()
                .for_each(|(chunk, out)| {
                    compute(chunk * 64, out);
                });
        } else {
            compute(0, output);
        }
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
}
