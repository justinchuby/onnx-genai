//! Independently authored GGML K-block wire fixtures. Small integer lanes and
//! explicit IEEE half bit patterns are packed directly, without a runtime codec.
#[derive(Clone, Copy, Debug)]
pub enum Encoding {
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
}
impl Encoding {
    pub const ALL: [Self; 5] = [Self::Q2K, Self::Q3K, Self::Q4K, Self::Q5K, Self::Q6K];
    pub fn name(self) -> &'static str {
        match self {
            Self::Q2K => "gguf:q2_k",
            Self::Q3K => "gguf:q3_k",
            Self::Q4K => "gguf:q4_k",
            Self::Q5K => "gguf:q5_k",
            Self::Q6K => "gguf:q6_k",
        }
    }
    pub fn tag(self) -> u32 {
        match self {
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
        }
    }
    pub fn block(self, scale_bits: u16, lanes: [i8; 256]) -> Vec<u8> {
        match self {
            Self::Q2K => {
                let mut bytes = vec![0x11; 16];
                let mut quants = [0_u8; 64];
                for (j, lane) in lanes.into_iter().enumerate() {
                    assert!((-1..=2).contains(&lane));
                    let half = j / 128;
                    let quarter = j % 128 / 32;
                    let index = j % 32;
                    quants[32 * half + index] |= ((lane + 1) as u8) << (2 * quarter);
                }
                bytes.extend(quants);
                bytes.extend(scale_bits.to_le_bytes());
                bytes.extend(scale_bits.to_le_bytes());
                bytes
            }
            Self::Q3K => {
                let mut mask = [0_u8; 32];
                let mut quants = [0_u8; 64];
                for (j, lane) in lanes.into_iter().enumerate() {
                    assert!((-4..=3).contains(&lane));
                    let half = j / 128;
                    let quarter = j % 128 / 32;
                    let index = j % 32;
                    if lane >= 0 {
                        mask[index] |= 1 << (4 * half + quarter);
                    }
                    quants[32 * half + index] |= ((lane as u8) & 3) << (2 * quarter);
                }
                let mut bytes = mask.to_vec();
                bytes.extend(quants);
                bytes.extend([0x11; 8]);
                bytes.extend([0xaa; 4]);
                bytes.extend(scale_bits.to_le_bytes());
                bytes
            }
            Self::Q4K | Self::Q5K => {
                let five = matches!(self, Self::Q5K);
                let mut bytes = scale_bits.to_le_bytes().to_vec();
                bytes.extend(scale_bits.to_le_bytes());
                bytes.extend([1_u8; 8]);
                bytes.extend([0x11; 4]);
                let mut high = [0_u8; 32];
                let mut low = [0_u8; 128];
                for (j, lane) in lanes.into_iter().enumerate() {
                    let q = i16::from(lane) + 1;
                    assert!((0..if five { 32 } else { 16 }).contains(&q));
                    low[j / 64 * 32 + j % 32] |= ((q as u8) & 15) << (4 * (j / 32 % 2));
                    if five {
                        high[j % 32] |= ((q as u8) >> 4) << (j / 32);
                    }
                }
                if five {
                    bytes.extend(high);
                }
                bytes.extend(low);
                bytes
            }
            Self::Q6K => {
                let mut low = [0_u8; 128];
                let mut high = [0_u8; 64];
                for (j, lane) in lanes.into_iter().enumerate() {
                    assert!((-32..=31).contains(&lane));
                    let q = (i16::from(lane) + 32) as u8;
                    let half = j / 128;
                    let quarter = j % 128 / 32;
                    let index = j % 32;
                    low[64 * half + 32 * (quarter % 2) + index] |=
                        (q & 15) << (if quarter < 2 { 0 } else { 4 });
                    high[32 * half + index] |= (q >> 4) << (2 * quarter);
                }
                let mut bytes = low.to_vec();
                bytes.extend(high);
                bytes.extend([1_u8; 16]);
                bytes.extend(scale_bits.to_le_bytes());
                bytes
            }
        }
    }
}
