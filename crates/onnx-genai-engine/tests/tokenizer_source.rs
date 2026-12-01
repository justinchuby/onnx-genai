#![cfg(feature = "native-backend")]
//! Native generation must consume the declared tokenizer container directly.
use onnx_genai_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GenerateOptions, GeneratePrompt, GenerateRequest,
    NativeDecodeDevice,
};
use std::path::Path;

mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_tokenizer_source_package.rs"
    ));
}
fn package(embedded: bool) -> anyhow::Result<tempfile::TempDir> {
    fixture::package(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"),
        embedded,
    )
}
fn native() -> EngineConfig {
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        ..Default::default()
    }
}
#[test]
fn native_generation_with_embedded_json_matches_standalone_source() -> anyhow::Result<()> {
    let standalone = package(false)?;
    let embedded = package(true)?;
    assert!(!embedded.path().join("tokenizer.json").exists());
    let request = GenerateRequest {
        prompt: GeneratePrompt::Text("hello world".into()),
        options: GenerateOptions {
            max_new_tokens: 3,
            greedy: true,
            stop_on_eos: false,
            ..Default::default()
        },
    };
    let mut expected = Engine::from_dir(standalone.path(), native())?;
    let mut actual = Engine::from_dir(embedded.path(), native())?;
    let expected = expected.generate(request.clone())?;
    let actual = actual.generate(request)?;
    assert!(!actual.token_ids.is_empty());
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.text, expected.text);
    Ok(())
}
#[test]
fn native_load_refuses_missing_declared_container_before_generation() -> anyhow::Result<()> {
    let root = package(true)?;
    std::fs::remove_file(root.path().join("assets/vocabulary.container"))?;
    let error = match Engine::from_dir(root.path(), native()) {
        Ok(_) => anyhow::bail!("missing tokenizer source must not load"),
        Err(error) => format!("{error:#}"),
    };
    assert!(error.contains("vocabulary.container"), "{error}");
    Ok(())
}
