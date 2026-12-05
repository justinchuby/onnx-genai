use onnx_genai_model_io::TokenizerAsset;

#[test]
fn byte_bpe_unused_empty_token_decodes_empty_in_both_visibility_modes() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("unused-empty.data");
    std::fs::write(&path, include_bytes!("fixtures/byte-bpe-unused-empty.gguf")).unwrap();
    let tokenizer = TokenizerAsset {
        path,
        format: onnx_genai_metadata::TokenizerArtifactFormat::GgufVocabulary,
    }
    .load()
    .unwrap();
    drop(root);
    // Official b12887 returns zero raw bytes for UNUSED ID262 in both modes.
    // Keep this behavioral assertion valid if a future typed codec canonicalizes
    // the stored spelling while preserving its UNUSED execution semantics.
    assert_eq!(tokenizer.decode(&[262]).unwrap(), "");
    assert_eq!(tokenizer.decode_with_special_tokens(&[262]).unwrap(), "");
    assert_eq!(tokenizer.inner().decode(&[262], true).unwrap(), "");
    assert_eq!(tokenizer.inner().decode(&[262], false).unwrap(), "");
}
