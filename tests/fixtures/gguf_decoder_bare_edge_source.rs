// Source-wire mutations/raw vocabulary for independent import boundary regressions.
impl Fixture {
    pub fn bare_container_overriding_fact(&self, key: &str, kind: u32, value: Vec<u8>) -> Vec<u8> {
        let mut facts = self.bare_facts(128);
        if let Some(previous) = facts.iter_mut().find(|row| row.0 == key) {
            *previous = (key.into(), kind, value);
        } else {
            facts.push((key.into(), kind, value));
        }
        wire::container(&facts, &self.wire)
    }

    pub fn bare_raw_vocabulary_container(&self) -> Vec<u8> {
        assert_eq!(self.vocab, 259);
        let mut facts = self.bare_facts(128);
        facts.retain(|(key, _, _)| !key.starts_with("tokenizer."));
        let tokens = ["<unk>".to_owned(), "<s>".to_owned(), "</s>".to_owned()]
            .into_iter()
            .chain((0..256).map(|byte| format!("<0x{byte:02X}>")))
            .collect::<Vec<_>>();
        let mut strings = 8u32.to_le_bytes().to_vec();
        strings.extend(259u64.to_le_bytes());
        for token in tokens {
            strings.extend(wire::string(&token));
        }
        let mut scores = 6u32.to_le_bytes().to_vec();
        scores.extend(259u64.to_le_bytes());
        for _ in 0..259 {
            scores.extend(0f32.to_le_bytes());
        }
        let mut kinds = 4u32.to_le_bytes().to_vec();
        kinds.extend(259u64.to_le_bytes());
        for kind in [2u32, 3, 3].into_iter().chain(std::iter::repeat_n(6, 256)) {
            kinds.extend(kind.to_le_bytes());
        }
        facts.extend([
            ("tokenizer.ggml.model".into(), 8, wire::string("llama")),
            ("tokenizer.ggml.tokens".into(), 9, strings),
            ("tokenizer.ggml.scores".into(), 9, scores),
            ("tokenizer.ggml.token_type".into(), 9, kinds),
            (
                "tokenizer.ggml.unknown_token_id".into(),
                4,
                0u32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.ggml.bos_token_id".into(),
                4,
                1u32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.ggml.eos_token_id".into(),
                4,
                2u32.to_le_bytes().to_vec(),
            ),
            ("tokenizer.ggml.add_space_prefix".into(), 7, vec![0]),
            ("tokenizer.ggml.add_bos_token".into(), 7, vec![0]),
            ("tokenizer.ggml.add_eos_token".into(), 7, vec![0]),
        ]);
        wire::container(&facts, &self.wire)
    }
}
