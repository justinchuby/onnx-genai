use std::path::Path;

fn copy(source: &Path, target: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(target)?;
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            copy(&entry.path(), &target.join(entry.file_name()))?;
        } else {
            std::fs::copy(entry.path(), target.join(entry.file_name()))?;
        }
    }
    Ok(())
}
fn string(bytes: &[u8]) -> Vec<u8> {
    let mut value = (bytes.len() as u64).to_le_bytes().to_vec();
    value.extend(bytes);
    value
}
pub fn package(source: &Path, embedded: bool) -> anyhow::Result<tempfile::TempDir> {
    let root = tempfile::tempdir()?;
    copy(source, root.path())?;
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_json::Value = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    metadata["schema_version"] = serde_json::json!("v1.23");
    metadata["pipeline"]["workflow"]["publication_mode"] = serde_json::json!("commit_only");
    for output in metadata["pipeline"]["workflow"]["outputs"]
        .as_object_mut()
        .unwrap()
        .values_mut()
    {
        output["family"] = serde_json::json!({"kind":"materialized"});
    }
    metadata["package"]["tokenizer"] = serde_json::json!({
        "byte_level":false,
        "special_tokens":{"pad_token_id":0,"bos_token_id":2,"eos_token_id":[3]},
        "artifacts":[{"location":"tokenizer.json","format":"hugging_face_json"}]
    });
    if embedded {
        let json_path = root.path().join("tokenizer.json");
        let json = std::fs::read(&json_path)?;
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(string(b"tokenizer.huggingface.json"));
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(string(&json));
        std::fs::create_dir(root.path().join("assets"))?;
        std::fs::write(root.path().join("assets/vocabulary.container"), bytes)?;
        std::fs::remove_file(json_path)?;
        metadata["package"]["tokenizer"]["artifacts"] = serde_json::json!([
            {"location":"assets/vocabulary.container","format":"gguf_hugging_face_json"}
        ]);
    }
    std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
    Ok(root)
}
