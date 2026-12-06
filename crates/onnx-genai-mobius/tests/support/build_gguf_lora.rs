// Independent little-endian GGUF v3 fixture writer. No runtime-loader calls.
pub type Fact = (String, u32, Vec<u8>);
pub type Tensor = (String, u32, Vec<u64>, Vec<u8>);
pub fn string(value: &str) -> Vec<u8> {
    let mut bytes = (value.len() as u64).to_le_bytes().to_vec();
    bytes.extend(value.as_bytes());
    bytes
}
pub fn container(facts: &[Fact], tensors: &[Tensor]) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((tensors.len() as u64).to_le_bytes());
    bytes.extend((facts.len() as u64).to_le_bytes());
    for (key, kind, value) in facts {
        bytes.extend(string(key));
        bytes.extend(kind.to_le_bytes());
        bytes.extend(value);
    }
    let mut payload = Vec::new();
    for (name, kind, shape, data) in tensors {
        payload.resize(payload.len().next_multiple_of(32), 0);
        bytes.extend(string(name));
        bytes.extend((shape.len() as u32).to_le_bytes());
        // GGML stores the contiguous dimension first; payload is row-major.
        for dim in shape.iter().rev() {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(kind.to_le_bytes());
        bytes.extend((payload.len() as u64).to_le_bytes());
        payload.extend(data);
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend(payload);
    bytes
}

/// Explicit seven-token loader fixture, never a pretrained tokenizer claim.
#[allow(dead_code)] // Shared writer also serves numerical-only fixture tests.
pub fn engine_tokenizer_facts(vocab: usize) -> Vec<Fact> {
    assert_eq!(
        vocab, 7,
        "this authored tokenizer requires exactly seven source rows"
    );
    let tokenizer = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":6,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4,"e":5,"[EOS]":6},"unk_token":"[UNK]"}}"#;

    vec![
        ("tokenizer.huggingface.json".into(), 8, string(tokenizer)),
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
            string("{% for message in messages %}{{ message.content }}{% endfor %}"),
        ),
    ]
}
