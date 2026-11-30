use serde_json::{Value, json};
use std::path::Path;

/// The copied tiny tokenizer preserves short prompts, but the VLM decoder has
/// a larger output vocabulary. Every decoder output ID needs a real spelling.
pub fn complete_tokenizer(root: &Path, metadata: &Value) {
    let width = metadata["package"]["tokenizer"]["vocab_size"]
        .as_u64()
        .expect("tool fixture declares its decoder vocabulary");
    let path = root.join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    let existing: std::collections::BTreeSet<_> =
        vocab.values().map(|v| v.as_u64().unwrap()).collect();
    assert_eq!(
        existing.len(),
        vocab.len(),
        "fixture token IDs must be unique"
    );
    assert!(existing.iter().all(|&id| id < width));
    for id in 0..width {
        if !existing.contains(&id) {
            assert!(vocab.insert(format!("tok{id}"), json!(id)).is_none());
        }
    }
    assert_eq!(vocab.len() as u64, width);
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
}
