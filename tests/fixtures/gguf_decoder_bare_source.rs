// Original container metadata used through the real Engine/HTTP front doors.
use serde_json::json;
impl Fixture {
    pub(super) fn bare_facts(&self, context: u32) -> Vec<wire::Fact> {
        let mut heads = 4u32.to_le_bytes().to_vec();
        heads.extend((self.head_dims.len() as u64).to_le_bytes());
        for &width in &self.head_dims {
            heads.extend(((self.hidden / width) as u32).to_le_bytes());
        }
        let tokenizer=json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":6,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4,"e":5,"[EOS]":6},"unk_token":"[UNK]"}}).to_string();
        let mut facts = vec![
            ("general.architecture".into(), 8, wire::string("llama")),
            (
                "llama.block_count".into(),
                4,
                (self.head_dims.len() as u32).to_le_bytes().to_vec(),
            ),
            (
                "llama.embedding_length".into(),
                4,
                (self.hidden as u32).to_le_bytes().to_vec(),
            ),
            (
                "llama.context_length".into(),
                4,
                context.to_le_bytes().to_vec(),
            ),
            ("llama.attention.head_count".into(), 9, heads),
            (
                "llama.attention.head_count_kv".into(),
                4,
                1u32.to_le_bytes().to_vec(),
            ),
            (
                "llama.attention.layer_norm_rms_epsilon".into(),
                6,
                0.00001f32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.huggingface.json".into(),
                8,
                wire::string(&tokenizer),
            ),
            (
                "tokenizer.ggml.eos_token_id".into(),
                4,
                6u32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.ggml.bos_token_id".into(),
                4,
                0u32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.ggml.seperator_token_id".into(),
                4,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.chat_template".into(),
                8,
                wire::string("{% for message in messages %}{{ message.content }}{% endfor %}"),
            ),
        ];
        if self.wire.iter().any(|row| row.1 == 2) {
            facts.push((
                "general.quantization_version".into(),
                4,
                2u32.to_le_bytes().to_vec(),
            ));
        }
        facts
    }
    pub fn bare_container(&self) -> Vec<u8> {
        self.bare_container_with_context(128)
    }
    pub fn bare_container_with_context(&self, context: u32) -> Vec<u8> {
        wire::container(&self.bare_facts(context), &self.wire)
    }
}
