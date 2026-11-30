//! Authored preset-policy fixture: preserve the tiny decoder's actual KV graph,
//! and give its provider the full tokenizer vocabulary for constrained choices.
pub(crate) fn build() -> tempfile::TempDir {
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-engine");
    let root = tempfile::tempdir().unwrap();
    for name in ["inference_metadata.yaml", "tokenizer.json"] {
        std::fs::copy(source.join(name), root.path().join(name)).unwrap();
    }
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(source.join("tokenizer.json")).unwrap()).unwrap();
    // Authored one-token scalar and object choices make empty-schema
    // startup versus chat-wire policy observable in actual provider output.
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    assert_eq!(vocab.remove("tok16"), Some(serde_json::json!(16)));
    assert_eq!(vocab.remove("tok17"), Some(serde_json::json!(17)));
    assert!(vocab.insert("7".into(), serde_json::json!(16)).is_none());
    assert!(vocab.insert("{}".into(), serde_json::json!(17)).is_none());
    tokenizer["decoder"] = serde_json::json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false});
    std::fs::write(root.path().join("tokenizer_config.json"), serde_json::to_vec_pretty(&serde_json::json!({"chat_template":"{{ messages[-1].content }}","eos_token":"<eos>","bos_token":"<bos>"})).unwrap()).unwrap();
    std::fs::write(
        root.path().join("tokenizer.json"),
        serde_json::to_vec_pretty(&tokenizer).unwrap(),
    )
    .unwrap();
    let width = tokenizer["model"]["vocab"]
        .as_object()
        .unwrap()
        .values()
        .map(|id| usize::try_from(id.as_u64().unwrap()).unwrap())
        .max()
        .unwrap()
        .checked_add(1)
        .unwrap();
    let mut graph = std::fs::read_to_string(source.join("model.onnx.textproto"))
        .unwrap()
        .replace("\r\n", "\n");
    let original = "      t {\n        dims: 1\n        dims: 1\n        dims: 2\n        data_type: 1\n        raw_data: \"\\000\\000\\000\\000\\000\\000\\200?\"\n      }";
    assert_eq!(
        graph.matches(original).count(),
        1,
        "authored tiny-native logits payload changed; update this builder explicitly"
    );
    let values = (0..width)
        .map(|id| format!("        float_data: {}\n", if id == 1 { 1 } else { 0 }))
        .collect::<String>();
    graph=graph.replacen(original,&format!("      t {{\n        dims: 1\n        dims: 1\n        dims: {width}\n        data_type: 1\n{values}      }}"),1);
    let start = graph.find("  output {\n    name: \"logits\"").unwrap();
    let end = start
        + graph[start..]
            .find("  output {\n    name: \"present.0.key\"")
            .unwrap();
    let output = &graph[start..end];
    assert_eq!(output.matches("dim_value: 2").count(), 1);
    let output = output.replace("dim_value: 2", &format!("dim_value: {width}"));
    graph.replace_range(start..end, &output);
    std::fs::write(root.path().join("model.onnx.textproto"), graph).unwrap();
    root
}
