//! Canonical ggml Q8_K activation blocks: a little-endian f32 scale, 256
//! signed byte codes, and sixteen little-endian i16 sums of 16 codes each.

use std::fmt;

pub const BLOCK_ELEMENTS: usize = 256;
pub const GROUP_ELEMENTS: usize = 16;
pub const GROUPS: usize = BLOCK_ELEMENTS / GROUP_ELEMENTS;
pub const CODES_OFFSET: usize = size_of::<f32>();
pub const SUMS_OFFSET: usize = CODES_OFFSET + BLOCK_ELEMENTS;
pub const SUMS_BYTES: usize = GROUPS * size_of::<i16>();
pub const BLOCK_BYTES: usize = SUMS_OFFSET + SUMS_BYTES;

/// An exact, zero-copy view of one wire block, with no alignment requirement.
#[derive(Clone, Copy, Debug)]
pub struct Q8KBlock<'a>(&'a [u8; BLOCK_BYTES]);

impl<'a> Q8KBlock<'a> {
    /// Validate the byte count; interpret scale, codes and sums as stored.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, Q8KError> {
        bytes
            .try_into()
            .map(Self::from_array)
            .map_err(|_| Q8KError::ByteCount {
                expected: BLOCK_BYTES,
                actual: bytes.len(),
            })
    }

    #[inline]
    pub const fn from_array(bytes: &'a [u8; BLOCK_BYTES]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub fn scale(self) -> f32 {
        f32::from_le_bytes(*self.0.first_chunk().unwrap())
    }

    #[inline]
    pub fn codes(self) -> &'a [i8; BLOCK_ELEMENTS] {
        let bytes = self.0[CODES_OFFSET..SUMS_OFFSET]
            .first_chunk::<BLOCK_ELEMENTS>()
            .unwrap();
        // SAFETY: u8 and i8 have identical size and alignment and accept all
        // bit patterns. The immutable borrow stays within the code field.
        unsafe { &*std::ptr::from_ref(bytes).cast() }
    }

    /// The stored sum for `group` in `0..GROUPS`.
    ///
    /// Panics if `group` is outside that range.
    #[inline]
    pub fn group_sum(self, group: usize) -> i16 {
        i16::from_le_bytes(self.0[SUMS_OFFSET..].as_chunks().0[group])
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Q8KError {
    ByteCount { expected: usize, actual: usize },
    NonFinite { column: usize },
}

impl fmt::Display for Q8KError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ByteCount { expected, actual } => write!(
                f,
                "Q8_K activation storage has {actual} bytes; supply exactly {expected} bytes"
            ),
            Self::NonFinite { column } => write!(
                f,
                "Q8_K activation column {column} is non-finite; supply finite values"
            ),
        }
    }
}

impl std::error::Error for Q8KError {}

/// Encode a row with the portable scalar codec. The target must have exactly
/// `ceil(values.len() / BLOCK_ELEMENTS) * BLOCK_BYTES` bytes.
pub fn encode_row(values: &[f32], target: &mut [u8]) -> Result<(), Q8KError> {
    encode_row_with(values, target, |values, iscale, codes, sums| {
        encode_scalar(values, iscale, codes, sums);
    })
}

/// Like [`encode_row`], but calls `encode_full` with the selected inverse
/// scale for each full block that is not encoded as zero. The callback must
/// write all codes and little-endian sums with the same bits as the scalar
/// codec. Invalid input leaves the target untouched.
pub fn encode_row_with(
    values: &[f32],
    target: &mut [u8],
    mut encode_full: impl FnMut(
        &[f32; BLOCK_ELEMENTS],
        f32,
        &mut [u8; BLOCK_ELEMENTS],
        &mut [u8; SUMS_BYTES],
    ),
) -> Result<(), Q8KError> {
    let expected = values.len().div_ceil(BLOCK_ELEMENTS) * BLOCK_BYTES;
    if target.len() != expected {
        return Err(Q8KError::ByteCount {
            expected,
            actual: target.len(),
        });
    }
    if let Some(column) = values.iter().position(|value| !value.is_finite()) {
        return Err(Q8KError::NonFinite { column });
    }

    let (full, tail) = values.as_chunks::<BLOCK_ELEMENTS>();
    let (blocks, tail_block) = target
        .as_chunks_mut::<BLOCK_BYTES>()
        .0
        .split_at_mut(full.len());
    for (values, block) in full.iter().zip(blocks) {
        encode_block(values, block, |iscale, codes, sums| {
            encode_full(values, iscale, codes, sums);
        });
    }
    if let Some(block) = tail_block.first_mut() {
        encode_block(tail, block, |iscale, codes, sums| {
            encode_scalar(tail, iscale, codes, sums);
        });
    }
    Ok(())
}

#[inline]
fn encode_block(
    values: &[f32],
    block: &mut [u8; BLOCK_BYTES],
    encode: impl FnOnce(f32, &mut [u8; BLOCK_ELEMENTS], &mut [u8; SUMS_BYTES]),
) {
    let mut amax = 0f32;
    let mut max = 0f32;
    for &value in values {
        let magnitude = value.abs();
        if magnitude > amax {
            amax = magnitude;
            max = value;
        }
    }
    if amax == 0. {
        block.fill(0);
        return;
    }
    let iscale = -127. / max;
    // A tiny finite maximum can overflow iscale, outside ggml's rounding
    // range. Preserve the canonical all-zero block for that case.
    if !iscale.is_finite() {
        block.fill(0);
        return;
    }

    let (scale, rest) = block.split_first_chunk_mut::<CODES_OFFSET>().unwrap();
    let (codes, sums) = rest.split_first_chunk_mut::<BLOCK_ELEMENTS>().unwrap();
    let sums = sums.first_chunk_mut::<SUMS_BYTES>().unwrap();
    encode(iscale, codes, sums);
    *scale = (1. / iscale).to_le_bytes();
}

#[inline]
fn encode_scalar(
    values: &[f32],
    iscale: f32,
    codes: &mut [u8; BLOCK_ELEMENTS],
    sums: &mut [u8; SUMS_BYTES],
) {
    for (code, &value) in codes.iter_mut().zip(values) {
        // ggml nearest_int: the add rounds ties to even before extracting bits.
        let bits = (iscale * value + 12_582_912.0f32).to_bits() as i32;
        let rounded = (bits & 0x007f_ffff) - 0x0040_0000;
        *code = rounded.min(127) as i8 as u8;
    }
    codes[values.len()..].fill(0);
    for (group, sum) in codes
        .as_chunks::<GROUP_ELEMENTS>()
        .0
        .iter()
        .zip(sums.as_chunks_mut::<2>().0)
    {
        *sum = group
            .iter()
            .map(|&code| i16::from(code as i8))
            .sum::<i16>()
            .to_le_bytes();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_k_scalar_wire_bits_pin_signed_max_ties_and_sums() {
        let mut values = [0.; 256];
        values[..8].copy_from_slice(&[127., -127., 0.5, -0.5, 1.5, -1.5, 2.5, -2.5]);
        values[15] = 3.5;
        values[16..32].fill(-127.);
        values[240..].fill(127.);
        let mut actual = [0xa5; 292];
        encode_row(&values, &mut actual).unwrap();

        let mut expected = [0; 292];
        expected[..4].copy_from_slice(&[0, 0, 0x80, 0xbf]);
        expected[4..12].copy_from_slice(&[129, 127, 0, 0, 254, 2, 254, 2]);
        expected[19] = 252;
        expected[20..36].fill(127);
        expected[244..260].fill(129);
        expected[260..264].copy_from_slice(&[0xfc, 0xff, 0xf0, 0x07]);
        expected[290..292].copy_from_slice(&[0x10, 0xf8]);
        assert_eq!(actual, expected);
    }

    #[test]
    fn q8_k_zero_and_partial_blocks_overwrite_every_byte() {
        let mut values = [0.; 259];
        values[256..].copy_from_slice(&[-127., 127., -1.5]);
        let mut actual = [0xa5; 584];
        encode_row(&values, &mut actual).unwrap();
        let mut expected = [0; 584];
        expected[292..299].copy_from_slice(&[0, 0, 0x80, 0x3f, 129, 127, 254]);
        expected[552..554].copy_from_slice(&[0xfe, 0xff]);
        assert_eq!(actual, expected);

        let mut actual = [0xa5; 292];
        encode_row(&[-0., f32::MIN_POSITIVE, -f32::MIN_POSITIVE], &mut actual).unwrap();
        assert_eq!(actual, [0; 292]);
    }

    #[test]
    fn q8_k_wire_view_reads_signed_unaligned_data_and_rejects_wrong_size() {
        #[repr(align(4))]
        struct Aligned([u8; 294]);
        let mut backing = Aligned([0; 294]);
        let storage = &mut backing.0;
        // Start after a sentinel; -128 and 127 occupy different groups.
        storage[1..5].copy_from_slice(&[0, 0, 0, 0xc0]);
        storage[5] = 128;
        storage[260] = 127;
        storage[261..263].copy_from_slice(&[0x80, 0xff]);
        storage[291..293].copy_from_slice(&[0x7f, 0]);
        let block = Q8KBlock::from_bytes(&storage[1..293]).unwrap();
        assert_eq!(block.scale().to_bits(), 0xc000_0000);
        assert_eq!((block.codes()[0], block.codes()[255]), (-128, 127));
        assert_eq!((block.group_sum(0), block.group_sum(15)), (-128, 127));
        for actual in [291, 293] {
            assert_eq!(
                Q8KBlock::from_bytes(&storage[..actual]).unwrap_err(),
                Q8KError::ByteCount {
                    expected: 292,
                    actual,
                }
            );
        }
    }

    #[test]
    fn q8_k_bad_storage_and_non_finite_rows_fail_before_writing() {
        let mut values = [1.; 258];
        let mut actual = [0xa5; 584];
        assert_eq!(
            encode_row(&values, &mut actual[..583]),
            Err(Q8KError::ByteCount {
                expected: 584,
                actual: 583,
            })
        );
        assert_eq!(actual, [0xa5; 584]);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            values[257] = bad;
            assert_eq!(
                encode_row(&values, &mut actual),
                Err(Q8KError::NonFinite { column: 257 })
            );
            assert_eq!(actual, [0xa5; 584]);
        }
    }
}
