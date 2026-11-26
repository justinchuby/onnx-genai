//! Allocation-free canonical GGUF block decoding shared by CPU kernels and
//! adapter normalization. Scalar arithmetic is extracted from the CPU decoder;
//! GGML provenance and license remain in GGML_LICENSE.
use onnx_runtime_ir::dequantize_packed::Format;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufDecodeError {
    UnsupportedFormat {
        format: Format,
    },
    RowWidth {
        format: Format,
        columns: usize,
        block: usize,
    },
    ShapeOverflow {
        rows: usize,
        columns: usize,
    },
    PackedBytes {
        expected: usize,
        actual: usize,
    },
    OutputValues {
        expected: usize,
        actual: usize,
    },
}
impl std::fmt::Display for GgufDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedFormat { format } => write!(
                f,
                "{} has no shared scalar decoder; implement and verify its exact encoding before admission",
                format.name()
            ),
            Self::RowWidth {
                format,
                columns,
                block,
            } => write!(
                f,
                "{} contiguous row width {columns} must be divisible by {block}; export complete row blocks",
                format.name()
            ),
            Self::ShapeOverflow { rows, columns } => write!(
                f,
                "GGUF matrix {rows}x{columns} exceeds addressable storage; reduce tensor geometry"
            ),
            Self::PackedBytes { expected, actual } => write!(
                f,
                "GGUF packed span has {actual} bytes, expected {expected}; provide the exact complete payload"
            ),
            Self::OutputValues { expected, actual } => write!(
                f,
                "GGUF destination has {actual} F32 values, expected {expected}; allocate the exact logical shape"
            ),
        }
    }
}
impl std::error::Error for GgufDecodeError {}

#[inline]
fn supported(format: Format) -> Result<(), GgufDecodeError> {
    match format {
        Format::Q4_0 | Format::Q4_1 | Format::Q5_0 | Format::Q5_1 | Format::Q8_0 => Ok(()),
        _ => Err(GgufDecodeError::UnsupportedFormat { format }),
    }
}
/// Decode an exact block. All validation precedes writes. NaN/Inf behavior is
/// preserved; finite-only consumers must enforce that separate policy.
#[inline]
pub fn dequantize_gguf_block(
    format: Format,
    source: &[u8],
    destination: &mut [f32],
) -> Result<(), GgufDecodeError> {
    supported(format)?;
    let (elements, bytes) = format.block();
    if source.len() != bytes {
        return Err(GgufDecodeError::PackedBytes {
            expected: bytes,
            actual: source.len(),
        });
    }
    if destination.len() != elements {
        return Err(GgufDecodeError::OutputValues {
            expected: elements,
            actual: destination.len(),
        });
    }
    decode_validated(format, source, destination);
    Ok(())
}
/// Decode row-major blocks directly into an already-admitted final destination.
/// Geometry comes from the canonical IR format; no allocation or inferred shape.
pub fn dequantize_gguf_rows(
    format: Format,
    source: &[u8],
    rows: usize,
    columns: usize,
    destination: &mut [f32],
) -> Result<(), GgufDecodeError> {
    supported(format)?;
    let (block, block_bytes) = format.block();
    if !columns.is_multiple_of(block) {
        return Err(GgufDecodeError::RowWidth {
            format,
            columns,
            block,
        });
    }
    let overflow = || GgufDecodeError::ShapeOverflow { rows, columns };
    let elements = rows.checked_mul(columns).ok_or_else(overflow)?;
    let bytes = rows
        .checked_mul(columns / block)
        .and_then(|n| n.checked_mul(block_bytes))
        .ok_or_else(overflow)?;
    if source.len() != bytes {
        return Err(GgufDecodeError::PackedBytes {
            expected: bytes,
            actual: source.len(),
        });
    }
    if destination.len() != elements {
        return Err(GgufDecodeError::OutputValues {
            expected: elements,
            actual: destination.len(),
        });
    }
    for (source, destination) in source
        .chunks_exact(block_bytes)
        .zip(destination.chunks_exact_mut(block))
    {
        decode_validated(format, source, destination);
    }
    Ok(())
}
#[inline]
fn decode_validated(format: Format, b: &[u8], values: &mut [f32]) {
    if format == Format::Q8_0 {
        values.copy_from_slice(&crate::dequantize_q8_0_block(
            b.try_into().expect("validated Q8_0 block"),
        ));
        return;
    }
    let affine = matches!(format, Format::Q4_1 | Format::Q5_1);
    let five = matches!(format, Format::Q5_0 | Format::Q5_1);
    let h = if affine { 4 } else { 2 };
    let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
    for (j, value) in values.iter_mut().enumerate() {
        // Preserve the original CPU plane order, high-bit placement and
        // multiplication/addition order rather than re-quantizing inputs.
        let low = b[h + if five { 4 } else { 0 } + j % 16];
        let q = i32::from((low >> (4 * (j / 16))) & 15)
            + if five {
                16 * i32::from((b[h + j / 8] >> (j % 8)) & 1)
            } else {
                0
            };
        *value = if affine {
            d * q as f32 + half::f16::from_le_bytes([b[2], b[3]]).to_f32()
        } else {
            d * (q - if five { 16 } else { 8 }) as f32
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_q4_q5_planes_affine_minima_and_rows_match_wire_goldens() {
        for (format, header, expected) in [
            (Format::Q4_0, vec![0x00, 0x38], [-4.0, 3.5, 0.0, -0.5]),
            (
                Format::Q4_1,
                vec![0x00, 0x38, 0x00, 0xbc],
                [-1.0, 6.5, 3.0, 2.5],
            ),
            (
                Format::Q5_0,
                vec![0x00, 0x38, 0x02, 0x00, 0x01, 0x00],
                [-8.0, 7.5, 4.0, -4.5],
            ),
            (
                Format::Q5_1,
                vec![0x00, 0x38, 0x00, 0xbc, 0x02, 0x00, 0x01, 0x00],
                [-1.0, 14.5, 11.0, 2.5],
            ),
        ] {
            let mut block = header;
            block.extend([0x80, 0x7f]);
            block.extend([0x88; 14]);
            let mut output = [99_f32; 32];
            dequantize_gguf_block(format, &block, &mut output).unwrap();
            assert_eq!(
                [output[0], output[1], output[16], output[17]],
                expected,
                "{format:?}"
            );
            let mut negative = block.clone();
            negative[..2].copy_from_slice(&0xb800_u16.to_le_bytes());
            let source = [block, negative].concat();
            let mut rows = [99_f32; 64];
            dequantize_gguf_rows(format, &source, 2, 32, &mut rows).unwrap();
            assert_eq!(&rows[..32], &output);
            let minimum = if matches!(format, Format::Q4_1 | Format::Q5_1) {
                -1.0
            } else {
                0.0
            };
            for (actual, baseline) in rows[32..].iter().zip(&output) {
                assert_eq!(*actual, 2.0 * minimum - baseline);
            }
        }
    }
    #[test]
    fn exact_encodings_shapes_and_spans_reject_without_writes() {
        for format in [Format::Q4_0, Format::Q4_1, Format::Q5_0, Format::Q5_1] {
            let (_, bytes) = format.block();
            let source = vec![0; bytes];
            let mut output = [17_f32; 32];
            for (rows, columns) in [(1, 31), (2, 32), (usize::MAX, 32)] {
                assert!(dequantize_gguf_rows(format, &source, rows, columns, &mut output).is_err());
                assert_eq!(output, [17.0; 32]);
            }
            assert!(dequantize_gguf_block(format, &source[..bytes - 1], &mut output).is_err());
            assert!(dequantize_gguf_block(format, &source, &mut output[..31]).is_err());
            assert_eq!(output, [17.0; 32]);
        }
        assert!(matches!(
            dequantize_gguf_rows(Format::Q8_1, &[], 0, 32, &mut []),
            Err(GgufDecodeError::UnsupportedFormat { .. })
        ));
    }
    #[test]
    fn nonfinite_scale_and_affine_minimum_remain_consumer_policy() {
        for format in [Format::Q4_0, Format::Q4_1, Format::Q5_0, Format::Q5_1] {
            let mut source = vec![0; format.block().1];
            source[..2].copy_from_slice(&0x7c00_u16.to_le_bytes());
            let mut output = [0_f32; 32];
            dequantize_gguf_block(format, &source, &mut output).unwrap();
            assert!(output.iter().any(|v| !v.is_finite()));
            if matches!(format, Format::Q4_1 | Format::Q5_1) {
                source[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
                source[2..4].copy_from_slice(&0x7e00_u16.to_le_bytes());
                dequantize_gguf_block(format, &source, &mut output).unwrap();
                assert!(output.iter().all(|v| v.is_nan()));
            }
        }
    }
}
