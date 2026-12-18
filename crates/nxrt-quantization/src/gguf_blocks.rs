//! Allocation-free canonical GGUF block decoding shared by CPU kernels and
//! adapter normalization. Scalar arithmetic is extracted from the CPU decoder;
//! GGML provenance and license remain in GGML_LICENSE.
use nxrt_ir::dequantize_packed::Format;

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
pub fn validate_gguf_format(format: Format) -> Result<(), GgufDecodeError> {
    match format {
        Format::Q4_0
        | Format::Q4_1
        | Format::Q5_0
        | Format::Q5_1
        | Format::Q8_0
        | Format::Q2K
        | Format::Q3K
        | Format::Q4K
        | Format::Q5K
        | Format::Q6K => Ok(()),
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
    validate_gguf_format(format)?;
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
    validate_gguf_format(format)?;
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
fn f16_le_to_f32(bytes: [u8; 2]) -> f32 {
    let val = half::f16::from_le_bytes(bytes);
    #[cfg(miri)]
    {
        val.to_f32_const()
    }
    #[cfg(not(miri))]
    {
        val.to_f32()
    }
}

/// Split one Q4_0 block into its original scale and signed two's-complement
/// INT4 codes in logical column order, low nibble first. No requantization.
#[inline]
pub fn q4_0_signed_codes(block: &[u8; 18]) -> (f32, [u8; 16]) {
    let mut packed = [0; 16];
    for (i, pair) in block[2..].chunks_exact(2).enumerate() {
        packed[i] = ((pair[0] & 15) | (pair[1] << 4)) ^ 0x88;
        packed[8 + i] = ((pair[0] >> 4) | (pair[1] & 0xf0)) ^ 0x88;
    }
    (f16_le_to_f32([block[0], block[1]]), packed)
}

#[inline]
fn decode_validated(format: Format, b: &[u8], values: &mut [f32]) {
    if format == Format::Q8_0 {
        crate::dequantize_q8_0_block(
            b.try_into().expect("validated Q8_0 block"),
            values.try_into().expect("validated Q8_0 destination"),
        );
        return;
    }
    match format {
        Format::Q2K => return decode_q2_k_block(b, values),
        Format::Q3K => return decode_q3_k_block(b, values),
        Format::Q4K => return decode_q4_k_block(b, values),
        Format::Q5K => return decode_q5_k_block(b, values),
        Format::Q6K => return decode_q6_k_block(b, values),
        _ => {}
    }
    let affine = matches!(format, Format::Q4_1 | Format::Q5_1);
    let five = matches!(format, Format::Q5_0 | Format::Q5_1);
    let h = if affine { 4 } else { 2 };
    let d = f16_le_to_f32([b[0], b[1]]);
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
            d * q as f32 + f16_le_to_f32([b[2], b[3]])
        } else {
            d * (q - if five { 16 } else { 8 }) as f32
        };
    }
}

fn decode_q2_k_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), Format::Q2K.block().1);
    debug_assert_eq!(output.len(), 256);
    let scales = &block[..16];
    let quants = &block[16..80];
    let d = half::f16::from_le_bytes([block[80], block[81]]).to_f32();
    let dmin = half::f16::from_le_bytes([block[82], block[83]]).to_f32();

    for half in 0..2 {
        for lane in 0..32 {
            let quant = quants[half * 32 + lane];
            let scale_base = 8 * half + lane / 16;
            for quarter in 0..4 {
                let scale = scales[scale_base + 2 * quarter];
                output[128 * half + 32 * quarter + lane] =
                    d * f32::from(scale & 0x0f) * f32::from((quant >> (2 * quarter)) & 3)
                        - dmin * f32::from(scale >> 4);
            }
        }
    }
}

fn q3_k_scale(scales: &[u8], index: usize) -> i8 {
    let unpacked = if index < 4 {
        (scales[index] & 0x0f) | ((scales[index + 8] & 3) << 4)
    } else if index < 8 {
        (scales[index] & 0x0f) | (((scales[index + 4] >> 2) & 3) << 4)
    } else if index < 12 {
        (scales[index - 8] >> 4) | (((scales[index] >> 4) & 3) << 4)
    } else {
        (scales[index - 8] >> 4) | (((scales[index - 4] >> 6) & 3) << 4)
    };
    unpacked as i8 - 32
}

fn decode_q3_k_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), Format::Q3K.block().1);
    debug_assert_eq!(output.len(), 256);
    let high_mask = &block[..32];
    let quants = &block[32..96];
    let scales = &block[96..108];
    let d = half::f16::from_le_bytes([block[108], block[109]]).to_f32();

    for half in 0..2 {
        for quarter in 0..4 {
            for lane in 0..32 {
                let scale_index = 8 * half + 2 * quarter + lane / 16;
                let low = ((quants[32 * half + lane] >> (2 * quarter)) & 3) as i8;
                let high = high_mask[lane] & (1 << (4 * half + quarter)) != 0;
                let quant = if high { low } else { low - 4 };
                output[128 * half + 32 * quarter + lane] =
                    d * f32::from(q3_k_scale(scales, scale_index)) * f32::from(quant);
            }
        }
    }
}

fn q4_k_scale_min(scales: &[u8], index: usize) -> (u8, u8) {
    if index < 4 {
        (scales[index] & 63, scales[index + 4] & 63)
    } else {
        (
            (scales[index + 4] & 0x0f) | ((scales[index - 4] >> 6) << 4),
            (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4),
        )
    }
}

fn decode_q5_k_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), Format::Q5K.block().1);
    debug_assert_eq!(output.len(), 256);
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let dmin = half::f16::from_le_bytes([block[2], block[3]]).to_f32();
    let scales = &block[4..16];
    let high_bits = &block[16..48];
    let quants = &block[48..176];

    for quarter in 0..4 {
        let (scale0, min0) = q4_k_scale_min(scales, 2 * quarter);
        let (scale1, min1) = q4_k_scale_min(scales, 2 * quarter + 1);
        for lane in 0..32 {
            let packed = quants[32 * quarter + lane];
            let high = high_bits[lane];
            let low_quant = (packed & 0x0f)
                + if high & (1 << (2 * quarter)) != 0 {
                    16
                } else {
                    0
                };
            let high_quant = (packed >> 4)
                + if high & (1 << (2 * quarter + 1)) != 0 {
                    16
                } else {
                    0
                };
            output[64 * quarter + lane] =
                d * f32::from(scale0) * f32::from(low_quant) - dmin * f32::from(min0);
            output[64 * quarter + 32 + lane] =
                d * f32::from(scale1) * f32::from(high_quant) - dmin * f32::from(min1);
        }
    }
}

fn decode_q6_k_block(block: &[u8], output: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime detection establishes the specialized function's ISA.
        unsafe { decode_q6_k_block_avx2(block, output) };
        return;
    }
    decode_q6_k_block_portable(block, output);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_q6_k_block_avx2(block: &[u8], output: &mut [f32]) {
    decode_q6_k_block_portable(block, output);
}

#[inline(always)]
fn decode_q6_k_block_portable(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), Format::Q6K.block().1);
    debug_assert_eq!(output.len(), 256);
    let low_bits = &block[..128];
    let high_bits = &block[128..192];
    let scales = &block[192..208];
    let d = half::f16::from_le_bytes([block[208], block[209]]).to_f32();

    for half in 0..2 {
        for quarter in 0..4 {
            for group in 0..2 {
                let scale = d * f32::from(scales[8 * half + 2 * quarter + group] as i8);
                let low = &low_bits[64 * half + 32 * (quarter & 1) + 16 * group..][..16];
                let high = &high_bits[32 * half + 16 * group..][..16];
                let values = &mut output[128 * half + 32 * quarter + 16 * group..][..16];
                let low_shift = if quarter < 2 { 0 } else { 4 };
                let high_shift = 2 * quarter;
                for ((value, &low), &high) in values.iter_mut().zip(low).zip(high) {
                    let quant = ((low >> low_shift) & 15) | (((high >> high_shift) & 3) << 4);
                    *value = scale * f32::from(quant as i8 - 32);
                }
            }
        }
    }
}

fn decode_q4_k_block(block: &[u8], output: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime detection establishes the specialized function's ISA.
        unsafe { decode_q4_k_block_avx2(block, output) };
        return;
    }
    decode_q4_k_block_portable(block, output);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_q4_k_block_avx2(block: &[u8], output: &mut [f32]) {
    decode_q4_k_block_portable(block, output);
}

#[inline(always)]
fn decode_q4_k_block_portable(block: &[u8], output: &mut [f32]) {
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let dmin = half::f16::from_le_bytes([block[2], block[3]]).to_f32();
    // Each 32-lane subblock shares its scale, minimum and nibble plane.
    // Hoist that metadata work out of the lane loop and leave contiguous,
    // independent outputs for the compiler to vectorize. Keep both multiply
    // roundings and the final subtraction in their original order.
    for (subblock, values) in output.chunks_exact_mut(32).enumerate() {
        let (scale, minimum) = q4_k_scale_min(&block[4..16], subblock);
        let scale = d * f32::from(scale);
        let minimum = dmin * f32::from(minimum);
        let quants = &block[16 + subblock / 2 * 32..][..32];
        let shift = 4 * (subblock % 2);
        for (value, &packed) in values.iter_mut().zip(quants) {
            let quant = (packed >> shift) & 15;
            *value = scale * f32::from(quant) - minimum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q6_k_original_lane_order(block: &[u8], output: &mut [f32]) {
        let low_bits = &block[..128];
        let high_bits = &block[128..192];
        let scales = &block[192..208];
        let d = half::f16::from_le_bytes([block[208], block[209]]).to_f32();
        for half in 0..2 {
            for lane in 0..32 {
                let low = &low_bits[64 * half..][..64];
                let high = high_bits[32 * half + lane];
                let scale_base = 8 * half + lane / 16;
                for quarter in 0..4 {
                    let packed = low[32 * (quarter & 1) + lane];
                    let packed_low = if quarter < 2 {
                        packed & 15
                    } else {
                        packed >> 4
                    };
                    let quant = (packed_low | (((high >> (2 * quarter)) & 3) << 4)) as i8 - 32;
                    output[128 * half + 32 * quarter + lane] =
                        d * f32::from(scales[scale_base + 2 * quarter] as i8) * f32::from(quant);
                }
            }
        }
    }

    #[test]
    fn q6_k_contiguous_groups_preserve_original_lane_order_and_scale_rounding() {
        let scale_classes = [0u16, 0x8000, 1, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0x7e00];
        for seed in 0..256u32 {
            let mut state = seed + 1;
            let mut block = [0u8; 210];
            for byte in &mut block {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *byte = (state >> 24) as u8;
            }
            block[208..].copy_from_slice(&scale_classes[seed as usize % 8].to_le_bytes());
            let mut reference = [0.; 256];
            q6_k_original_lane_order(&block, &mut reference);
            for decode in [
                decode_q6_k_block_portable as fn(&[u8], &mut [f32]),
                decode_q6_k_block,
            ] {
                let mut actual = [0.; 256];
                decode(&block, &mut actual);
                for (lane, (&value, &expected)) in actual.iter().zip(&reference).enumerate() {
                    assert!(
                        value.to_bits() == expected.to_bits()
                            || value.is_nan() && expected.is_nan(),
                        "Q6_K seed={seed} lane={lane}: {value:?} versus {expected:?}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "bounded cached-block decoder diagnostic; run through an owned host-lock harness"]
    fn profile_original_k_blocks_reference_and_runtime_dispatch() {
        use std::{hint::black_box, time::Instant};

        type Decode = fn(&[u8], &mut [f32]);
        let kind = std::env::var("NXRT_K_DIAGNOSTIC_FORMAT")
            .expect("set NXRT_K_DIAGNOSTIC_FORMAT to q4_k or q6_k");
        let (bytes, reference_decode, runtime_decode): (usize, Decode, Decode) = match kind.as_str()
        {
            "q4_k" => (144, decode_q4_k_block_portable, decode_q4_k_block),
            "q6_k" => (210, q6_k_original_lane_order, decode_q6_k_block),
            _ => panic!("NXRT_K_DIAGNOSTIC_FORMAT={kind:?}: select q4_k or q6_k"),
        };
        let path = std::env::var("NXRT_K_DIAGNOSTIC_BLOCKS")
            .expect("set NXRT_K_DIAGNOSTIC_BLOCKS to extracted original K-format blocks");
        let blocks = std::fs::read(&path)
            .unwrap_or_else(|error| panic!("read K-format diagnostic blocks {path:?}: {error}"));
        assert!(
            !blocks.is_empty()
                && blocks.len() <= 4 * 1024 * 1024
                && blocks.len().is_multiple_of(bytes),
            "K-format diagnostic needs nonempty complete {bytes}-byte blocks, at most 4MiB"
        );
        let mut reference = [0.; 256];
        let mut output = [0.; 256];
        for block in blocks.chunks_exact(bytes) {
            reference_decode(block, &mut reference);
            runtime_decode(block, &mut output);
            assert_eq!(reference.map(f32::to_bits), output.map(f32::to_bits));
        }
        for (arm, decode) in [
            ("reference", reference_decode),
            ("runtime", runtime_decode),
            ("runtime", runtime_decode),
            ("reference", reference_decode),
            ("reference", reference_decode),
            ("runtime", runtime_decode),
        ] {
            let decode = black_box(decode);
            let start = Instant::now();
            // Synchronous decoder calls only: no disk, allocation, GEMM,
            // scheduling or model inference is included in this window.
            for _ in 0..64 {
                for block in blocks.chunks_exact(bytes) {
                    decode(black_box(block), black_box(&mut output));
                }
            }
            let elapsed = start.elapsed().as_secs_f64();
            eprintln!(
                "K_DECODE_DIAGNOSTIC format={kind} arm={arm} blocks={} elapsed_s={elapsed:.9}",
                64 * blocks.len() / bytes
            );
            black_box(output);
        }
    }

    #[test]
    fn q4_k_subblocks_preserve_scalar_rounding_and_all_scale_bits() {
        // Exercise every packed scale/minimum bit, both nibble planes, signed
        // zeros, subnormals and nonfinite scale classes against the original
        // per-lane wire equation, independent of the optimized loop geometry.
        for seed in 0..256u32 {
            let mut block = [0u8; 144];
            let mut state = seed + 1;
            for byte in &mut block {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *byte = (state >> 24) as u8;
            }
            let scales = [0u16, 0x8000, 1, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0x7e00];
            block[..2].copy_from_slice(&scales[seed as usize % scales.len()].to_le_bytes());
            block[2..4].copy_from_slice(&scales[seed as usize / 8 % scales.len()].to_le_bytes());
            let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            let dmin = half::f16::from_le_bytes([block[2], block[3]]).to_f32();
            let mut actual = [0.; 256];
            dequantize_gguf_block(Format::Q4K, &block, &mut actual).unwrap();
            let mut portable = [0.; 256];
            decode_q4_k_block_portable(&block, &mut portable);
            for (lane, (&value, &reference)) in actual.iter().zip(&portable).enumerate() {
                assert!(
                    value.to_bits() == reference.to_bits() || value.is_nan() && reference.is_nan(),
                    "runtime/portable mismatch seed={seed} lane={lane}: {value:?} versus {reference:?}"
                );
            }
            for (j, actual) in actual.into_iter().enumerate() {
                let (scale, minimum) = q4_k_scale_min(&block[4..16], j / 32);
                let quant = (block[16 + j / 64 * 32 + j % 32] >> (4 * (j / 32 % 2))) & 15;
                let expected = d * f32::from(scale) * f32::from(quant) - dmin * f32::from(minimum);
                assert!(
                    actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan(),
                    "seed={seed} lane={j}: {actual:?} versus {expected:?}"
                );
            }
        }
    }

    #[test]
    fn signed_codes_reproduce_every_q4_0_nibble_and_plane() {
        for scale in [-0.25f32, 0., 0.5] {
            for seed in 0..=u8::MAX {
                let mut block = [0; 18];
                block[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
                for (i, b) in block[2..].iter_mut().enumerate() {
                    *b = seed.wrapping_add(i as u8 * 13);
                }
                let (d, codes) = q4_0_signed_codes(&block);
                assert_eq!(d, scale);
                let mut expected = [0.; 32];
                dequantize_gguf_block(Format::Q4_0, &block, &mut expected).unwrap();
                for (i, v) in expected.iter().enumerate() {
                    let q = ((codes[i / 2] << (4 * (1 - i % 2))) as i8) >> 4;
                    assert_eq!((d * f32::from(q)).to_bits(), v.to_bits());
                }
            }
        }
    }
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

    #[test]
    fn independent_k_bitplanes_scales_minima_and_signed_superblocks_match_wire_goldens() {
        let mut q2 = vec![0_u8; 84];
        q2[..16].fill(0x11);
        q2[0] = 0x32;
        q2[16] = 0xe4;
        q2[80..82].copy_from_slice(&0x3800_u16.to_le_bytes());
        q2[82..84].copy_from_slice(&0x3400_u16.to_le_bytes());
        let mut q3 = vec![0_u8; 110];
        q3[0] = 0x15;
        q3[32] = 0xe4;
        q3[96..104].fill(0x11);
        q3[104..108].fill(0xaa);
        q3[96] = 0x12;
        q3[108..110].copy_from_slice(&0x3800_u16.to_le_bytes());
        let mut q4 = vec![0_u8; 144];
        q4[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
        q4[2..4].copy_from_slice(&0x3400_u16.to_le_bytes());
        q4[4..12].fill(1);
        q4[12..16].fill(0x11);
        q4[4] = 0x82;
        q4[8] = 0x43;
        q4[12] = 0x65;
        q4[16] = 0xf1;
        q4[80] = 0x32;
        let mut q5 = vec![0_u8; 176];
        q5[..16].copy_from_slice(&q4[..16]);
        q5[16] = 0x91;
        q5[48] = 0xf1;
        q5[112] = 0x32;
        let mut q6 = vec![0_u8; 210];
        q6[0] = 0xf1;
        q6[32] = 0x82;
        q6[128] = 0xe4;
        q6[192..208].fill(1);
        q6[192] = 0xfe;
        q6[208..210].copy_from_slice(&0x3800_u16.to_le_bytes());
        for (format, block, indices, expected) in [
            (
                Format::Q2K,
                q2,
                [0, 32, 64, 96, 128],
                [-0.75, 0.25, 0.75, 1.25, -0.25],
            ),
            (
                Format::Q3K,
                q3,
                [0, 32, 64, 96, 128],
                [0.0, -1.5, 1.0, -0.5, 0.0],
            ),
            (
                Format::Q4K,
                q4,
                [0, 32, 128, 160, 255],
                [0.25, 7.25, 31.5, 1.25, -0.25],
            ),
            (
                Format::Q5K,
                q5,
                [0, 32, 128, 160, 255],
                [16.25, 7.25, 327.5, 1.25, -0.25],
            ),
            (
                Format::Q6K,
                q6,
                [0, 32, 64, 96, 128],
                [31.0, -7.0, 7.5, 12.0, -16.0],
            ),
        ] {
            let mut output = [99_f32; 256];
            dequantize_gguf_block(format, &block, &mut output).unwrap();
            for (index, expected) in indices.into_iter().zip(expected) {
                assert_eq!(output[index], expected, "{format:?} lane{index}");
            }
            let mut negative = block.clone();
            let (scale, minimum) = match format {
                Format::Q2K => (80, Some(82)),
                Format::Q3K => (108, None),
                Format::Q4K | Format::Q5K => (0, Some(2)),
                Format::Q6K => (208, None),
                _ => unreachable!(),
            };
            negative[scale + 1] ^= 0x80;
            if let Some(minimum) = minimum {
                negative[minimum + 1] ^= 0x80;
            }
            let mut two = [99_f32; 512];
            dequantize_gguf_rows(
                format,
                &[block.as_slice(), negative.as_slice()].concat(),
                2,
                256,
                &mut two,
            )
            .unwrap();
            assert_eq!(&two[..256], &output);
            for (actual, baseline) in two[256..].iter().zip(output) {
                assert_eq!(*actual, -baseline);
            }
        }
    }
    #[test]
    fn k_geometry_and_spans_reject_before_any_destination_write() {
        for format in [
            Format::Q2K,
            Format::Q3K,
            Format::Q4K,
            Format::Q5K,
            Format::Q6K,
        ] {
            let source = vec![0_u8; format.block().1];
            let mut output = [17_f32; 256];
            for (rows, columns) in [(1, 255), (2, 256), (usize::MAX, 256)] {
                assert!(dequantize_gguf_rows(format, &source, rows, columns, &mut output).is_err());
                assert_eq!(output, [17.0; 256]);
            }
            assert!(
                dequantize_gguf_block(format, &source[..source.len() - 1], &mut output).is_err()
            );
            assert!(dequantize_gguf_block(format, &source, &mut output[..255]).is_err());
            assert_eq!(output, [17.0; 256]);
        }
        assert!(matches!(
            dequantize_gguf_rows(Format::Q8K, &[], 0, 256, &mut []),
            Err(GgufDecodeError::UnsupportedFormat { .. })
        ));
    }
    #[test]
    fn k_nonfinite_scale_and_affine_minimum_remain_consumer_policy() {
        for (format, offset, minimum) in [
            (Format::Q2K, 80, Some(82)),
            (Format::Q3K, 108, None),
            (Format::Q4K, 0, Some(2)),
            (Format::Q5K, 0, Some(2)),
            (Format::Q6K, 208, None),
        ] {
            let mut source = vec![0_u8; format.block().1];
            let mut output = [0_f32; 256];
            source[offset..offset + 2].copy_from_slice(&0x7c00_u16.to_le_bytes());
            dequantize_gguf_block(format, &source, &mut output).unwrap();
            assert!(output.iter().any(|v| !v.is_finite()));
            if let Some(minimum) = minimum {
                source[offset..offset + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
                source[minimum..minimum + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
                dequantize_gguf_block(format, &source, &mut output).unwrap();
                assert!(output.iter().any(|v| v.is_nan()));
            }
        }
    }
}
