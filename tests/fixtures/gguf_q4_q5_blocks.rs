//! Independent integer wire construction for Q4/Q5 test factors. No runtime
//! quantizer, dequantizer or floating conversion is used to obtain expected data.
#[derive(Clone, Copy, Debug)]
pub enum Encoding {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
}
impl Encoding {
    pub const ALL: [Self; 4] = [Self::Q4_0, Self::Q4_1, Self::Q5_0, Self::Q5_1];
    pub fn name(self) -> &'static str {
        match self {
            Self::Q4_0 => "gguf:q4_0",
            Self::Q4_1 => "gguf:q4_1",
            Self::Q5_0 => "gguf:q5_0",
            Self::Q5_1 => "gguf:q5_1",
        }
    }
    pub fn tag(self) -> u32 {
        match self {
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
        }
    }
    /// Signed integer lanes times scale1/scale0.5. Affine encodings use an
    /// independently authored negative minimum, so ignoring the minimum fails.
    pub fn block(self, half_scale: bool, lanes: [i8; 32]) -> Vec<u8> {
        let five = matches!(self, Self::Q5_0 | Self::Q5_1);
        let affine = matches!(self, Self::Q4_1 | Self::Q5_1);
        let zero = if five { 16 } else { 8 };
        let mut bytes = (if half_scale { 0x3800_u16 } else { 0x3c00 })
            .to_le_bytes()
            .to_vec();
        if affine {
            // -8/-4 for Q4; -16/-8 for Q5, exact IEEE half wire constants.
            let minimum: u16 = match (five, half_scale) {
                (false, false) => 0xc800,
                (false, true) => 0xc400,
                (true, false) => 0xcc00,
                (true, true) => 0xc800,
            };
            bytes.extend(minimum.to_le_bytes());
        }
        let mut high = [0_u8; 4];
        let mut low = [0_u8; 16];
        for (j, lane) in lanes.into_iter().enumerate() {
            let q = i16::from(lane) + zero;
            assert!((0..if five { 32 } else { 16 }).contains(&q));
            low[j % 16] |= ((q as u8) & 15) << (4 * (j / 16));
            if five {
                high[j / 8] |= ((q as u8) >> 4) << (j % 8);
            }
        }
        if five {
            bytes.extend(high);
        }
        bytes.extend(low);
        bytes
    }
    /// Explicit half scale/minimum for independently authored HTTP magnitudes.
    pub fn block_with_scale(self, scale_bits: u16, minimum_bits: u16, lanes: [i8; 32]) -> Vec<u8> {
        let mut bytes = self.block(false, lanes);
        bytes[..2].copy_from_slice(&scale_bits.to_le_bytes());
        if matches!(self, Self::Q4_1 | Self::Q5_1) {
            bytes[2..4].copy_from_slice(&minimum_bits.to_le_bytes());
        }
        bytes
    }
}
