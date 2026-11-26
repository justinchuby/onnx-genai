//! Shared GGML Q8_0 scalar semantics. The saved block contains a little-endian
//! F16 scale followed by 32 signed i8 lanes; decoding does not quantize inputs.
//! Derived from llama.cpp ggml-quants.c under the retained GGML_LICENSE.
pub const Q8_0_BLOCK_ELEMENTS: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Decode one exact block without allocations. NaN/Inf behavior is preserved;
/// consumers requiring finite values must enforce that separate contract.
pub fn dequantize_q8_0_block(block: &[u8; Q8_0_BLOCK_BYTES]) -> [f32; Q8_0_BLOCK_ELEMENTS] {
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    std::array::from_fn(|lane| scale * f32::from(block[lane + 2] as i8))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Q8_0DecodeError {
    RowWidth { columns: usize },
    ShapeOverflow { rows: usize, columns: usize },
    PackedBytes { expected: usize, actual: usize },
    OutputValues { expected: usize, actual: usize },
}
impl std::fmt::Display for Q8_0DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RowWidth { columns } => write!(
                f,
                "Q8_0 contiguous row width {columns} must be divisible by {Q8_0_BLOCK_ELEMENTS}; export complete row blocks"
            ),
            Self::ShapeOverflow { rows, columns } => write!(
                f,
                "Q8_0 matrix {rows}x{columns} exceeds addressable storage; reduce tensor geometry"
            ),
            Self::PackedBytes { expected, actual } => write!(
                f,
                "Q8_0 packed span has {actual} bytes, expected {expected}; provide the exact complete matrix payload"
            ),
            Self::OutputValues { expected, actual } => write!(
                f,
                "Q8_0 decoded destination has {actual} F32 values, expected {expected}; allocate the exact logical matrix shape"
            ),
        }
    }
}
impl std::error::Error for Q8_0DecodeError {}

/// Decode row-major blocks into an already-admitted exact F32 destination.
/// All shape/span errors precede writes; no source or destination allocation.
pub fn dequantize_q8_0_rows(
    source: &[u8],
    rows: usize,
    columns: usize,
    destination: &mut [f32],
) -> Result<(), Q8_0DecodeError> {
    if !columns.is_multiple_of(Q8_0_BLOCK_ELEMENTS) {
        return Err(Q8_0DecodeError::RowWidth { columns });
    }
    let overflow = || Q8_0DecodeError::ShapeOverflow { rows, columns };
    let elements = rows.checked_mul(columns).ok_or_else(overflow)?;
    let bytes = rows
        .checked_mul(columns / Q8_0_BLOCK_ELEMENTS)
        .and_then(|n| n.checked_mul(Q8_0_BLOCK_BYTES))
        .ok_or_else(overflow)?;
    if source.len() != bytes {
        return Err(Q8_0DecodeError::PackedBytes {
            expected: bytes,
            actual: source.len(),
        });
    }
    if destination.len() != elements {
        return Err(Q8_0DecodeError::OutputValues {
            expected: elements,
            actual: destination.len(),
        });
    }
    for (block, target) in source
        .chunks_exact(Q8_0_BLOCK_BYTES)
        .zip(destination.chunks_exact_mut(Q8_0_BLOCK_ELEMENTS))
    {
        target.copy_from_slice(&dequantize_q8_0_block(
            block.try_into().expect("exact validated Q8_0 block"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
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
        dequantize_q8_0_rows(&source, 2, 32, &mut output).unwrap();
        assert_eq!(&output[..5], &[-64.0, -0.5, 0.0, 0.5, 63.5]);
        assert!(output[5..32].iter().all(|v| *v == 0.0));
        assert_eq!(output[32], -6.0);
        assert_eq!(output[63], 8.0);
        assert!(output[33..63].iter().all(|v| *v == 0.0));
        dequantize_q8_0_rows(&source, 1, 64, &mut output).unwrap();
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
            assert!(dequantize_q8_0_rows(source, rows, columns, &mut output).is_err());
            assert_eq!(output, [17.0; 32]);
        }
        assert!(matches!(
            dequantize_q8_0_rows(&[0; 34], 1, 32, &mut []),
            Err(Q8_0DecodeError::OutputValues { .. })
        ));
        dequantize_q8_0_rows(&[], 0, 32, &mut []).unwrap();
    }
    #[test]
    fn canonical_decoder_preserves_nonfinite_values_for_consumer_specific_policy() {
        let mut block = [0_u8; 34];
        block[..2].copy_from_slice(&0x7c00_u16.to_le_bytes());
        block[2] = 1;
        let values = dequantize_q8_0_block(&block);
        assert_eq!(values[0], f32::INFINITY);
        assert!(values[1].is_nan());
    }
}
