// Test-only analytical head over the real fixture's transformer/cache graph.
use std::path::Path;
pub(super) fn copy_tree(source: &Path, target: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(target)?;
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        let destination = target.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &destination)?;
        } else {
            std::fs::copy(entry.path(), destination)?;
        }
    }
    Ok(())
}
pub fn build(root: &Path, fixtures: &Path) -> anyhow::Result<u32> {
    copy_tree(&fixtures.join("tiny-llm"), root)?;
    let tokenizer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("tokenizer.json"))?)?;
    let vocab = tokenizer["model"]["vocab"]
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("ngram fixture requires its authored vocabulary"))?;
    let selected = vocab["tok22"]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("ngram fixture's declared tok22 token is absent"))?
        as u32;
    let width = vocab.len();
    let path = root.join("model.onnx.textproto");
    let source = std::fs::read_to_string(&path)?;
    anyhow::ensure!(
        source.matches("output: \"logits\"").count() == 1,
        "ngram fixture expects one declared logits producer"
    );
    let source = source.replace("output: \"logits\"", "output: \"original_unused_logits\"");
    let mut values = String::new();
    for _ in 0..width {
        for column in 0..width {
            values.push_str(if column == selected as usize {
                " float_data: 14"
            } else {
                " float_data: -14"
            });
        }
    }
    let head = format!(
        "  initializer {{name:\"ngram_transition\" dims:{width} dims:{width} data_type:1 {values}}}\n  node {{input:\"ngram_transition\" input:\"input_ids\" output:\"logits\" name:\"ngram_head\" op_type:\"Gather\"}}\n"
    );
    let anchor = "  name: \"main_graph\"";
    anyhow::ensure!(
        source.matches(anchor).count() == 1,
        "ngram fixture requires one authored main graph"
    );
    std::fs::write(path, source.replacen(anchor, &format!("{head}{anchor}"), 1))?;
    std::fs::write(
        root.join("tokenizer_config.json"),
        br#"{"chat_template":"{% for message in messages %}{{ message['content'] }}{% endfor %}"}"#,
    )?;
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("manifest.json"))?)?;
    let capacity = manifest["max_position_embeddings"]
        .as_u64()
        .ok_or_else(|| {
            anyhow::anyhow!("ngram fixture requires its authored positional capacity")
        })?;
    extend_context(root, usize::try_from(capacity)?)?;
    Ok(selected)
}

/// Enlarge the test's declared positional table and both canonical capacity
/// sources together, deriving the hidden width from the authored initializer.
pub fn extend_context(root: &Path, capacity: usize) -> anyhow::Result<()> {
    let path = root.join("model.onnx.textproto");
    // Authored textproto may use CRLF after a Windows checkout. The test's
    // structural edits use LF anchors and always publish canonical LF output.
    let mut source = std::fs::read_to_string(&path)?.replace("\r\n", "\n");
    let name = "    name: \"transformer.wpe.weight\"";
    let at = source
        .find(name)
        .ok_or_else(|| anyhow::anyhow!("ngram fixture has no declared position table"))?;
    let start = source[..at]
        .rfind("  initializer {\n")
        .ok_or_else(|| anyhow::anyhow!("position declaration is not an initializer"))?;
    let end = at
        + source[at..]
            .find("\n  }")
            .ok_or_else(|| anyhow::anyhow!("position initializer is not terminated"))?
        + "\n  }".len();
    let dimensions = source[start..end]
        .lines()
        .filter_map(|line| line.trim().strip_prefix("dims: "))
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()?;
    anyhow::ensure!(
        dimensions.len() == 2 && capacity >= dimensions[0],
        "position extension requires a declared rank-two table and nondecreasing capacity"
    );
    let old_capacity = dimensions[0];
    let width = dimensions[1];
    // Zero positions are an explicit test fixture choice, not a loader guess.
    let values = " float_data: 0".repeat(
        capacity
            .checked_mul(width)
            .ok_or_else(|| anyhow::anyhow!("test position table size overflow"))?,
    );
    source.replace_range(start..end, &format!("  initializer {{\n    dims: {capacity}\n    dims: {width}\n    data_type: 1\n{name}\n   {values}\n  }}"));
    let at = source
        .find(&format!("  value_info {{\n{name}"))
        .ok_or_else(|| anyhow::anyhow!("position table has no shape declaration"))?;
    let dim = at
        + source[at..]
            .find("dim_value: ")
            .ok_or_else(|| anyhow::anyhow!("position value_info lacks a static row dimension"))?;
    let old = format!("dim_value: {old_capacity}");
    anyhow::ensure!(
        source[dim..].starts_with(&old),
        "position value_info capacity differs from its initializer"
    );
    source.replace_range(dim..dim + old.len(), &format!("dim_value: {capacity}"));
    std::fs::write(path, source)?;
    let path = root.join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&path)?)?;
    anyhow::ensure!(
        metadata["model"]["max_sequence_length"].as_u64() == Some(old_capacity as u64),
        "test model capacity differs from its positional table"
    );
    let sequence =
        &mut metadata["pipeline"]["workflow"]["inputs"]["package.sequence_capacity"]["default"];
    anyhow::ensure!(
        sequence.as_u64() == Some(old_capacity as u64),
        "test workflow capacity differs from its positional table"
    );
    *sequence = serde_yaml::to_value(capacity)?;
    metadata["model"]["max_sequence_length"] = serde_yaml::to_value(capacity)?;
    std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
    let path = root.join("manifest.json");
    let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    anyhow::ensure!(
        manifest["max_position_embeddings"].as_u64() == Some(old_capacity as u64),
        "fixture manifest and canonical capacity must agree before extension"
    );
    manifest["max_position_embeddings"] = serde_json::json!(capacity);
    std::fs::write(path, serde_json::to_vec(&manifest)?)?;
    Ok(())
}

/// Explicit analytical period over authored vocabulary tokens. A latest match
/// in a repeated period leaves at most period-minus-one continuation tokens.
pub fn build_cycle<const N: usize>(root: &Path, fixtures: &Path, tokens: [&str; N]) -> anyhow::Result<[u32; N]> {
    anyhow::ensure!(N > 0, "cycle fixture requires a nonempty declared token period");
    build(root, fixtures)?;
    let tokenizer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("tokenizer.json"))?)?;
    let vocab = tokenizer["model"]["vocab"]
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("cycle fixture requires its declared vocabulary"))?;
    let mut ids = [0; N];
    for (index, token) in tokens.into_iter().enumerate() {
        let raw = vocab.get(token).and_then(serde_json::Value::as_u64)
            .ok_or_else(|| anyhow::anyhow!("cycle fixture token '{token}' is absent from its declared vocabulary"))?;
        let id = u32::try_from(raw).map_err(|_| anyhow::anyhow!("cycle fixture token '{token}' ID {raw} exceeds TokenId"))?;
        anyhow::ensure!(!ids[..index].contains(&id), "cycle fixture token '{token}' repeats ID {id}; declare distinct period tokens");
        ids[index] = id;
    }
    let mut values = String::new();
    for row in 0..vocab.len() {
        let next = ids
            .iter()
            .position(|id| *id as usize == row)
            .map_or(ids[0], |position| ids[(position + 1) % ids.len()]);
        for column in 0..vocab.len() {
            values.push_str(if column == next as usize {
                " float_data: 14"
            } else {
                " float_data: -14"
            });
        }
    }
    let path = root.join("model.onnx.textproto");
    let source = std::fs::read_to_string(&path)?;
    let marker = "initializer {name:\"ngram_transition\"";
    anyhow::ensure!(
        source.lines().filter(|line| line.contains(marker)).count() == 1,
        "cycle fixture must replace exactly its own declared analytical head"
    );
    let width = vocab.len();
    let source = source.lines().map(|line| if line.contains(marker) { format!("  initializer {{name:\"ngram_transition\" dims:{width} dims:{width} data_type:1 {values}}}") } else { line.to_owned() }).collect::<Vec<_>>().join("\n");
    std::fs::write(path, source)?;
    Ok(ids)
}


#[cfg(test)]
mod line_ending_tests {
    #[test]
    fn context_extension_matches_for_lf_and_windows_crlf_fixtures() -> anyhow::Result<()> {
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        let lf = tempfile::tempdir()?;
        let crlf = tempfile::tempdir()?;
        super::copy_tree(&fixtures.join("tiny-llm"), lf.path())?;
        super::copy_tree(&fixtures.join("tiny-llm"), crlf.path())?;
        let model = "model.onnx.textproto";
        let source = std::fs::read_to_string(lf.path().join(model))?.replace("\r\n", "\n");
        std::fs::write(lf.path().join(model), &source)?;
        std::fs::write(crlf.path().join(model), source.replace('\n', "\r\n"))?;
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(lf.path().join("manifest.json"))?)?;
        let capacity = usize::try_from(manifest["max_position_embeddings"].as_u64().unwrap())? + 1;
        super::extend_context(lf.path(), capacity)?;
        super::extend_context(crlf.path(), capacity)?;
        for name in [model, "inference_metadata.yaml", "manifest.json"] {
            assert_eq!(std::fs::read(lf.path().join(name))?, std::fs::read(crlf.path().join(name))?, "{name}");
        }
        Ok(())
    }
}
