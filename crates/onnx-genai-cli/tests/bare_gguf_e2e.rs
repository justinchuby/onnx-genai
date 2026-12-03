//! Production CLI regression: admitted source files and their embedded prompt template.
#![cfg(feature = "native-backend")]
use std::path::Path;
use std::process::{Command, Output};

mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));

    pub fn custom_source(fixture: &Fixture) -> Vec<u8> {
        let tokenizer = serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":6,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4,"e":5,"[EOS]":6,"only":12},"unk_token":"[UNK]"}}).to_string();
        let mut facts = fixture.bare_facts();
        for (key, text) in [
            ("tokenizer.huggingface.json", tokenizer.as_str()),
            ("tokenizer.chat_template", "a c only"),
        ] {
            let row = facts.iter_mut().find(|row| row.0 == key).unwrap();
            row.2 = wire::string(text);
        }
        wire::container(&facts, &fixture.wire)
    }
}

fn generate(model: &Path, cache: &Path, disk: bool, raw: bool, stream: bool) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_onnx-genai"));
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("ONNX_GENAI_") {
            command.env_remove(name);
        }
    }
    command
        .args(["generate"])
        .arg(model)
        .args([
            "a c b",
            "--device",
            "cpu",
            "--host-ram-limit",
            "1GiB",
            "--max-new-tokens",
            "1",
            "--temperature",
            "0",
            "--no-stats",
            "--cpu-cores",
            "1",
            "--gguf-import-cache-dir",
        ])
        .arg(cache);
    if disk {
        command.args(["--disk-spill-limit", "32MiB"]);
    }
    if raw {
        command.arg("--raw");
    }
    if stream {
        command.arg("--stream");
    }
    command
        .output()
        .expect("actual default-feature CLI process must start")
}
fn selected(fixture: &oracle::Fixture, ids: &[usize]) -> usize {
    let expected = fixture.reference(ids, 1.0, 1);
    let width = fixture.weights["output.weight"].len() / fixture.hidden;
    expected["logits"][(ids.len() - 1) * width..]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}
fn visible(output: Output) -> String {
    assert!(
        output.status.success(),
        "actual CLI failed: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

#[test]
fn bare_gguf_generate_preserves_source_disk_authority_and_embedded_template() {
    let mut fixture = oracle::Fixture::with_vocab(12, vec![2, 4, 6], 13);
    fixture
        .weights
        .get_mut("output.weight")
        .unwrap()
        .truncate(7 * fixture.hidden);
    let output = fixture
        .wire
        .iter_mut()
        .find(|row| row.0 == "output.weight")
        .unwrap();
    output.2[0] = 7;
    output.3 = fixture.weights["output.weight"]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let root = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let ordinary_source = root.path().join("no-extension-source");
    let ordinary = oracle::Fixture::new(12, vec![2, 4, 6]);
    let ordinary_bytes = ordinary.bare_container();
    std::fs::write(&ordinary_source, &ordinary_bytes).unwrap();
    let denied = generate(&ordinary_source, cache.path(), false, true, false);
    assert!(!denied.status.success());
    let error = String::from_utf8_lossy(&denied.stderr);
    assert!(error.contains("disk-spill-limit"), "{error}");
    let spellings = ["[UNK]", "a", "b", "c", "d", "e", "[EOS]"];
    let raw = selected(&fixture, &[1, 3, 2]);
    let templated = selected(&fixture, &[1, 3, 12]);
    assert_ne!(
        raw, templated,
        "the scalar oracle must distinguish template consumption"
    );
    assert_eq!(
        visible(generate(&ordinary_source, cache.path(), true, true, false)),
        spellings[selected(&ordinary, &[1, 3, 2])]
    );
    let source = root.path().join("another-arbitrary-file.data");
    let custom_bytes = oracle::custom_source(&fixture);
    std::fs::write(&source, &custom_bytes).unwrap();
    assert_eq!(
        visible(generate(&source, cache.path(), true, true, false)),
        spellings[raw]
    );
    assert_eq!(
        visible(generate(&source, cache.path(), true, false, false)),
        spellings[templated]
    );
    assert_eq!(
        visible(generate(&source, cache.path(), true, false, true)),
        spellings[templated]
    );
    assert_eq!(std::fs::read(&source).unwrap(), custom_bytes);
    assert_eq!(std::fs::read(&ordinary_source).unwrap(), ordinary_bytes);
    assert_eq!(
        std::fs::read_dir(root.path()).unwrap().count(),
        2,
        "no model/metadata copies installed beside original inputs"
    );
}
