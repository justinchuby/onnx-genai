// Exact authored Q4_0 wire levels, independent of the runtime decoder.
impl Fixture {
    pub fn pack_q4_0_weights(&mut self) {
        for (seed, (name, kind, shape, payload)) in self.wire.iter_mut().enumerate() {
            if shape.len() != 2 {
                continue;
            }
            assert_eq!(
                shape[1] % 32,
                0,
                "fixture rows must contain whole Q4_0 blocks"
            );
            let values = self.weights.get_mut(name).unwrap();
            let mut packed = Vec::new();
            for (block_index, block) in values.chunks_exact_mut(32).enumerate() {
                // Author the exact quantized levels independently of the runtime
                // GGUF decoder. Q4_0 stores a binary16 scale, then pairs the
                // first sixteen biased signed nibbles with the last sixteen.
                let scale = half::f16::from_f32(0.0625);
                packed.extend(scale.to_bits().to_le_bytes());
                let mut nibbles = [0u8; 32];
                for (i, value) in block.iter_mut().enumerate() {
                    let nibble = ((i * 7 + seed * 3 + block_index * 5) % 16) as u8;
                    nibbles[i] = nibble;
                    *value = (f32::from(nibble) - 8.0) * scale.to_f32();
                }
                for i in 0..16 {
                    packed.push(nibbles[i] | (nibbles[i + 16] << 4));
                }
            }
            *kind = 2; // GGUF's canonical Q4_0 wire type.
            *payload = packed;
        }
    }
}
