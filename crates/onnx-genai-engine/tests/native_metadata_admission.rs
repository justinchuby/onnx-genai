#![cfg(feature = "native-backend")]

use anyhow::Context;
use onnx_genai_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GenerateOptions, GenerateRequest, NativeDecodeDevice,
};
use std::path::Path;

#[test]
fn native_package_requires_metadata_and_can_reload_after_declaration_is_repaired()
-> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let directory = tempfile::tempdir()?;
    for name in ["model.onnx.textproto", "tokenizer.json"] {
        std::fs::copy(fixture.join(name), directory.path().join(name))?;
    }
    // A foreign configuration is never an executable metadata authority.
    std::fs::write(
        directory.path().join("genai_config.json"),
        r#"{"model":{"type":"gpt2"}}"#,
    )?;
    let config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    let Err(error) = Engine::from_dir(directory.path(), config.clone()) else {
        panic!("a directory without native inference metadata must be refused");
    };
    let message = format!("{error:#}");
    assert!(
        message.contains("inference_metadata"),
        "missing declaration must name the repair: {message}"
    );
    assert!(
        message.contains(&directory.path().display().to_string()),
        "refusal must identify the package: {message}"
    );
    std::fs::copy(
        fixture.join("inference_metadata.yaml"),
        directory.path().join("inference_metadata.yaml"),
    )?;
    let mut engine = Engine::from_dir(directory.path(), config)
        .context("same package becomes loadable after its native declaration is supplied")?;
    assert!(!engine.tokenize("hello")?.is_empty());
    let result = engine.generate(GenerateRequest {
        prompt: "hi".into(),
        options: GenerateOptions {
            max_new_tokens: 2,
            stop_on_eos: false,
            ..Default::default()
        },
    })?;
    assert_eq!(
        result.token_ids.len(),
        2,
        "the repaired package executes real native generation"
    );
    Ok(())
}
