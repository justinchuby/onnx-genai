//! Shared GGML Q8_0 scalar semantics. The saved block contains a little-endian
//! F16 scale followed by 32 signed i8 lanes; decoding does not quantize inputs.
//! Derived from llama.cpp ggml-quants.c under the retained GGML_LICENSE.
pub const Q8_0_BLOCK_ELEMENTS: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Decode one exact block directly into its caller-owned destination. No
/// temporary decoded array or allocation. NaN/Inf behavior is preserved;
/// consumers requiring finite values must enforce that separate contract.
#[inline]
pub fn dequantize_q8_0_block(
    block: &[u8; Q8_0_BLOCK_BYTES],
    output: &mut [f32; Q8_0_BLOCK_ELEMENTS],
) {
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    for (value, &quant) in output.iter_mut().zip(&block[2..]) {
        *value = scale * f32::from(quant as i8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GgufDecodeError, dequantize_gguf_rows};
    use onnx_runtime_ir::dequantize_packed::Format;
    #[test]
    fn independently_authored_blocks_preserve_signed_lanes_scales_and_row_boundaries() {
        let mut first = [0_u8; Q8_0_BLOCK_BYTES];
        first[..2].copy_from_slice(&0x3800_u16.to_le_bytes()); // scale 0.5
        first[2..7].copy_from_slice(&[128, 255, 0, 1, 127]);
        let mut second = [0_u8; Q8_0_BLOCK_BYTES];
        second[..2].copy_from_slice(&0xc000_u16.to_le_bytes()); // scale -2
        second[2] = 3;
        second[33] = 252;
        let source = [first.as_slice(), second.as_slice()].concat();
        let mut output = [99_f32; 64];
        dequantize_gguf_rows(Format::Q8_0, &source, 2, 32, &mut output).unwrap();
        assert_eq!(&output[..5], &[-64.0, -0.5, 0.0, 0.5, 63.5]);
        assert!(output[5..32].iter().all(|v| *v == 0.0));
        assert_eq!(output[32], -6.0);
        assert_eq!(output[63], 8.0);
        assert!(output[33..63].iter().all(|v| *v == 0.0));
        dequantize_gguf_rows(Format::Q8_0, &source, 1, 64, &mut output).unwrap();
        assert_eq!(output[32], -6.0);
    }
    #[test]
    fn bad_shapes_and_spans_reject_before_writes_and_empty_matrices_work() {
        let mut output = [17_f32; 32];
        for (source, rows, columns) in [
            (&[0_u8; 33][..], 1, 32),
            (&[0; 34][..], 1, 31),
            (&[0; 34][..], 2, 32),
            (&[][..], usize::MAX, 32),
        ] {
            assert!(
                dequantize_gguf_rows(Format::Q8_0, source, rows, columns, &mut output).is_err()
            );
            assert_eq!(output, [17.0; 32]);
        }
        assert!(matches!(
            dequantize_gguf_rows(Format::Q8_0, &[0; 34], 1, 32, &mut []),
            Err(GgufDecodeError::OutputValues { .. })
        ));
        dequantize_gguf_rows(Format::Q8_0, &[], 0, 32, &mut []).unwrap();
    }
    #[test]
    fn canonical_decoder_preserves_nonfinite_values_for_consumer_specific_policy() {
        let mut block = [0_u8; 34];
        block[..2].copy_from_slice(&0x7c00_u16.to_le_bytes());
        block[2] = 1;
        let mut values = [0_f32; 32];
        dequantize_q8_0_block(&block, &mut values);
        assert_eq!(values[0], f32::INFINITY);
        assert!(values[1].is_nan());
    }
}
