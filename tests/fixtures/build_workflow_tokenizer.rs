// Complete text vocabulary for workflow fixtures whose real graph can emit
// beyond the tiny prompt tokenizer. Original prompt IDs and spellings stay
// intact; every actual output-head ID receives a real decodable spelling.
pub fn install(
    fixtures: &std::path::Path,
    package: &std::path::Path,
    output_width: usize,
) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use serde_json::json;
    ensure!(
        output_width > 0,
        "fixture output vocabulary must be nonempty"
    );
    u32::try_from(output_width).context("fixture output vocabulary exceeds token-ID capacity")?;
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("tiny-llm/tokenizer.json"))?)?;
    ensure!(
        tokenizer["model"]["type"] == "WordLevel",
        "fixture prompt tokenizer must declare its actual WordLevel model"
    );
    let vocab = tokenizer["model"]["vocab"]
        .as_object_mut()
        .context("fixture tokenizer must declare vocabulary IDs")?;
    let mut ids = vocab
        .values()
        .map(|value| {
            value
                .as_u64()
                .context("fixture vocabulary ID must be unsigned")
        })
        .collect::<anyhow::Result<std::collections::BTreeSet<_>>>()?;
    ensure!(
        ids.len() == vocab.len(),
        "fixture vocabulary must not alias output IDs"
    );
    for id in 0..output_width {
        if ids.insert(u64::try_from(id)?) {
            let spelling = format!("tok{id}");
            ensure!(
                !vocab.contains_key(&spelling),
                "fixture spelling {spelling:?} already names another ID; provide unique output spellings"
            );
            vocab.insert(spelling, json!(id));
        }
    }
    let vocabulary_size = ids
        .last()
        .copied()
        .context("fixture vocabulary is empty")?
        .checked_add(1)
        .context("fixture vocabulary size overflow")?;
    std::fs::write(
        package.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tokenizer)?,
    )?;
    let path = package.join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    metadata["package"]["tokenizer"]["algorithm"] = serde_yaml::to_value("wordlevel")?;
    metadata["package"]["tokenizer"]["vocab_size"] = serde_yaml::to_value(vocabulary_size)?;
    metadata["package"]["tokenizer"]["byte_level"] = serde_yaml::to_value(false)?;
    std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
    Ok(())
}
