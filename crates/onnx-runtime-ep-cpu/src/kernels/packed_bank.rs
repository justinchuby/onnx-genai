//! Borrowed canonical packed expert rows. Descriptor validation is read-free;
//! callers bind their complete operation arena before borrowing payload bytes.
use onnx_runtime_ep_api::{EpError, Result, TensorView};
use onnx_runtime_ir::dequantize_packed::Metadata;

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
