//! Authored ASR serialization through the real Native workflow, no family detection.
#![cfg(feature = "native-backend")]
use onnx_genai_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GenerateOptions, GeneratePrompt, GenerateRequest,
    NativeDecodeDevice, PipelineGenerateRequest,
    transcription::generative::{GenerativeTranscription, PromptLimits},
};
use onnx_genai_model_io::DataType;
use onnx_genai_model_io::Tokenizer;
use onnx_genai_model_io::Value;
use onnx_genai_ort::OrtValueExt as _;
use std::{num::NonZeroUsize, path::PathBuf};
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/transcription_role_layout")
}
fn contract() -> std::sync::Arc<GenerativeTranscription> {
    GenerativeTranscription::load(&root()).unwrap().unwrap()
}
fn tokenizer() -> Tokenizer {
    Tokenizer::from_file(root().join("tokenizer.json")).unwrap()
}
fn engine() -> Engine {
    Engine::from_dir(
        &root(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
    .unwrap()
}
fn request(ids: Vec<u32>, amplitude: f32) -> PipelineGenerateRequest {
    let samples = (0..256)
        .map(|i| amplitude * (i as f32 * 0.23).sin())
        .collect::<Vec<_>>();
    let bytes = onnx_genai_preprocess::audio::encode_wav_f32(&samples, 8000, 1).unwrap();
    let count = bytes.len() as i64;
    PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(ids),
        options: GenerateOptions {
            max_new_tokens: 3,
            temperature: 0.0,
            ..Default::default()
        },
    })
    .with_input(
        "request.audio",
        Value::from_raw_bytes(bytes, &[count], DataType::Uint8).unwrap(),
    )
}
#[test]
fn authored_asr_serialization_keeps_context_in_system_and_user_audio_only() {
    let tokenizer = tokenizer();
    let contract = contract();
    for (context, expected, text) in [
        (None, vec![20, 21, 22], "tok20 tok21 tok22"),
        (Some(""), vec![20, 21, 22], "tok20 tok21 tok22"),
        (
            Some("tok31"),
            vec![18, 31, 19, 20, 21, 22],
            "tok18 tok31 tok19 tok20 tok21 tok22",
        ),
        (
            Some("tok30"),
            vec![18, 30, 19, 20, 21, 22],
            "tok18 tok30 tok19 tok20 tok21 tok22",
        ),
        (
            Some("tok31 tok30"),
            vec![18, 31, 30, 19, 20, 21, 22],
            "tok18 tok31 tok30 tok19 tok20 tok21 tok22",
        ),
    ] {
        for language in [None, Some(""), Some("ja"), Some("en"), Some("not-a-token")] {
            let rendered = contract
                .render(&tokenizer, language, context, PromptLimits::default())
                .unwrap();
            assert_eq!(rendered.token_ids, expected);
            assert_eq!(rendered.text, text);
        }
    }
}
#[test]
fn native_asr_system_layout_changes_real_inference_when_same_tokens_move_into_user() {
    let mut engine = engine();
    let tokenizer = tokenizer();
    let contract = contract();
    // Hand-derived truth table: context31 toggles the speech bit; context30
    // does not. Dropping a correctly placed system prefix must therefore fail.
    for (amplitude, context, text, middle) in [
        (0.0, None, "world", 5),
        (0.0, Some(""), "world", 5),
        (0.0, Some("tok31"), "hello", 4),
        (0.0, Some("tok30"), "world", 5),
        (0.0, Some("tok31 tok30"), "hello", 4),
        (0.5, None, "hello", 4),
        (0.5, Some(""), "hello", 4),
        (0.5, Some("tok31"), "world", 5),
        (0.5, Some("tok30"), "hello", 4),
        (0.5, Some("tok31 tok30"), "world", 5),
    ] {
        for language in [None, Some("ja")] {
            let prepared = contract
                .prepare(&tokenizer, language, context, PromptLimits::default())
                .unwrap();
            let mut request = request(prepared.token_ids, amplitude);
            request.request.options.response_projection = prepared.projection;
            let output = engine.generate_with_pipeline_request(request).unwrap();
            assert_eq!(&*output.token_ids, &[16, middle, 17]);
            let transcript = prepared.output.finish(&output.text).unwrap();
            assert_eq!(transcript.text, text);
        }
    }
    let correct = vec![18, 31, 19, 20, 21, 22];
    for misplaced in [vec![18, 19, 20, 31, 21, 22], vec![18, 19, 20, 21, 31, 22]] {
        let mut sorted_correct = correct.clone();
        let mut sorted_misplaced = misplaced.clone();
        sorted_correct.sort_unstable();
        sorted_misplaced.sort_unstable();
        assert_eq!(
            sorted_correct, sorted_misplaced,
            "only token positions change"
        );
        for amplitude in [0.0, 0.5] {
            let output = engine
                .run_pipeline_outputs(request(misplaced.clone(), amplitude))
                .unwrap();
            assert_eq!(
                output.aggregate("tokens").unwrap().to_vec_i64().unwrap(),
                [16, 10, 17]
            );
        }
    }
    let output = engine.run_pipeline_outputs(request(correct, 0.0)).unwrap();
    assert_eq!(
        output.aggregate("tokens").unwrap().to_vec_i64().unwrap(),
        [16, 4, 17]
    );
}
#[test]
fn authored_asr_role_layout_keeps_conditioning_and_prompt_limits_explicit() {
    let tokenizer = tokenizer();
    let contract = contract();
    let limits = PromptLimits {
        max_input_tokens: NonZeroUsize::new(5).unwrap(),
        ..Default::default()
    };
    let error = contract
        .render(&tokenizer, Some("ja"), Some("tok31"), limits)
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("input tokens"), "{error:#}");
    assert_eq!(
        contract
            .render(&tokenizer, Some("ja"), None, limits)
            .unwrap()
            .token_ids,
        [20, 21, 22]
    );
    for (field, value, expected) in [
        (
            "prompt_conditioning",
            serde_json::json!(false),
            "prompt conditioning",
        ),
        (
            "languages",
            serde_json::json!({"kind":"unsupported"}),
            "language conditioning",
        ),
    ] {
        let mut declaration: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root().join("transcription_config.json")).unwrap(),
        )
        .unwrap();
        declaration[field] = value;
        let contract =
            GenerativeTranscription::compile(&serde_json::to_vec(&declaration).unwrap()).unwrap();
        let error = contract
            .render(
                &tokenizer,
                Some("ja"),
                Some("tok31"),
                PromptLimits::default(),
            )
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains(expected), "{error:#}");
    }
}
