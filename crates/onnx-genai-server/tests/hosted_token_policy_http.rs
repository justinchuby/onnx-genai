//! Actual computed-media graphs keep interpretation while a declared runtime
//! selection edge applies canonical grammar/reasoning before publication.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ReasoningBudgetTokens, ReasoningDefaults, ServerConfig, app};
use serde_json::{Value, json};
use tower::ServiceExt;

fn computed_audio_package(normal_template: bool) -> tempfile::TempDir {
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
    let root = tempfile::tempdir().unwrap();
    for name in [
        "inference_metadata.yaml",
        "model.onnx.textproto",
        "tokenizer.json",
        "tokenizer_config.json",
        "transcription_config.json",
    ] {
        std::fs::copy(source.join(name), root.path().join(name)).unwrap();
    }
    // The Native baseline intentionally exercises a boolean Where extension
    // unavailable in the explicit ORT reference. This authored fixture uses
    // its exact boolean identity and keeps the same waveform/KV mismatch signal.
    let model_path = root.path().join("model.onnx.textproto");
    // Git checkouts may use CRLF on Windows; match the authored graph
    // expression independently of the checkout line-ending convention.
    let model = std::fs::read_to_string(&model_path)
        .unwrap()
        .replace("\r\n", "\n");
    let boolean_where = r#"  node {
    input: "audio.silent"
    input: "audio.past_positive"
    input: "audio.past_negative"
    output: "audio.kv_mismatch"
    op_type: "Where"
  }"#;
    assert!(
        model.contains(boolean_where),
        "fixture must preserve the actual causal KV mismatch expression"
    );
    let logical = r#"  node {input: "audio.silent" output: "audio.not_silent" op_type: "Not"}
  node {input: "audio.silent" input: "audio.past_positive" output: "audio.select_positive" op_type: "And"}
  node {input: "audio.not_silent" input: "audio.past_negative" output: "audio.select_negative" op_type: "And"}
  node {input: "audio.select_positive" input: "audio.select_negative" output: "audio.kv_mismatch" op_type: "Or"}"#;
    std::fs::write(&model_path, model.replace(boolean_where, logical)).unwrap();
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let workflow = &mut metadata["pipeline"]["workflow"];
    let contract = workflow["inputs"]["request.audio_features"]["contract"].clone();
    let shape = contract["shape"].as_array().unwrap();
    let dimensions = shape
        .iter()
        .map(|extent| {
            format!(
                "dim {{ dim_value: {} }}",
                extent
                    .as_i64()
                    .expect("fixture author declares fixed audio geometry")
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    for name in ["feature_negate", "feature_restore"] {
        workflow["components"][name] = json!({"implementation":{"kind":"onnx","artifact":"negate_audio.onnx.textproto"},
            "ports":{"inputs":{"x":contract.clone()},"outputs":{"y":contract.clone()}}});
    }
    // This is an interpreted profile, not a fused-decoder skeleton. Author
    // every mask/position/state input explicitly and carry the actual selected
    // token into the next graph call. KV geometry comes from the real ONNX
    // declarations and the metadata's sequence axis, never an architecture guess.
    use onnx_runtime_loader::proto::onnx;
    use prost::Message as _;
    let binary = onnx_runtime_loader::read_model_binary(
        root.path().join("model.onnx.textproto"),
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let model = onnx::ModelProto::decode(binary.as_slice()).unwrap();
    let graph = model.graph.as_ref().unwrap();
    let group = workflow["serving"]["state_service"]["groups"]["decoder_kv"].clone();
    let sequence_axis = group["sequence_axis"].as_u64().unwrap() as usize;
    let aliases = group["ports"]["decoder"].as_object().unwrap();
    let mut seed_shape = None;
    for (cell, alias) in aliases {
        let input = graph
            .input
            .iter()
            .find(|input| input.name == alias["input"].as_str().unwrap())
            .unwrap();
        let onnx::type_proto::Value::TensorType(tensor) =
            input.r#type.as_ref().unwrap().value.as_ref().unwrap()
        else {
            panic!("fixture KV must declare tensor inputs")
        };
        let shape = tensor
            .shape
            .as_ref()
            .unwrap()
            .dim
            .iter()
            .enumerate()
            .map(|(axis, dimension)| {
                if axis == sequence_axis {
                    0
                } else {
                    match dimension.value.as_ref().unwrap() {
                        onnx::tensor_shape_proto::dimension::Value::DimValue(extent) => *extent,
                        onnx::tensor_shape_proto::dimension::Value::DimParam(symbol)
                            if symbol == "batch" =>
                        {
                            1
                        }
                        other => panic!(
                            "fixture must explicitly declare non-sequence KV geometry: {other:?}"
                        ),
                    }
                }
            })
            .collect::<Vec<_>>();
        if let Some(previous) = &seed_shape {
            assert_eq!(
                previous, &shape,
                "only identically declared KV cells share this fixture's zero seed"
            );
        } else {
            seed_shape = Some(shape.clone());
        }
        let mut dynamic = shape.iter().map(|extent| json!(extent)).collect::<Vec<_>>();
        dynamic[sequence_axis] = json!("Any");
        let state = &mut workflow["state"][cell];
        state["contract"]["shape"] = json!(dynamic);
        state["management"] = json!("workflow");
        state.as_object_mut().unwrap().remove("service_group");
        state.as_object_mut().unwrap().remove("release_boundary");
        state["recurrence"] =
            json!({"kind":"bounded","axis":sequence_axis,"max":"package.sequence_capacity"});
    }
    let seed_shape = seed_shape.unwrap();
    workflow["inputs"]["package.state_seed"]["contract"]["shape"] = json!(seed_shape);
    workflow["serving"]["state_service"]["groups"]
        .as_object_mut()
        .unwrap()
        .remove("decoder_kv");
    workflow.as_object_mut().unwrap().remove("serving");
    workflow["inputs"]
        .as_object_mut()
        .unwrap()
        .remove("application.attention_mask");
    workflow["inputs"]
        .as_object_mut()
        .unwrap()
        .remove("application.position_ids");
    let mut past_contract = seed_shape
        .iter()
        .map(|extent| json!(extent))
        .collect::<Vec<_>>();
    past_contract[sequence_axis] = json!("Any");
    workflow["components"]["context_inputs"] = json!({"implementation":{"kind":"onnx","artifact":"context_inputs.onnx.textproto"},
        "ports":{"inputs":{"ids":{"dtype":"int64","shape":[1,"Any"]},"past":{"dtype":"float32","shape":past_contract}},
        "outputs":{"mask":{"dtype":"int64","shape":[1,"Any"]},"positions":{"dtype":"int64","shape":[1,"Any"]},"length":{"dtype":"int64","shape":[1]}}}});
    let past_dimensions = seed_shape
        .iter()
        .enumerate()
        .map(|(axis, extent)| {
            if axis == sequence_axis {
                "dim {dim_param: \"past\"}".to_owned()
            } else {
                format!("dim {{dim_value: {extent}}}")
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    std::fs::write(root.path().join("context_inputs.onnx.textproto"),format!(r#"ir_version: 10
opset_import {{domain: "" version: 21}}
graph {{name: "authored_mask_and_positions"
 node {{input: "ids" output: "ids_shape" op_type: "Shape"}}
 node {{input: "past" output: "past_shape" op_type: "Shape"}}
 node {{input: "ids_shape" input: "one" output: "step_scalar" op_type: "Gather" attribute {{name: "axis" i: 0 type: INT}}}}
 node {{input: "past_shape" input: "sequence_axis" output: "past_scalar" op_type: "Gather" attribute {{name: "axis" i: 0 type: INT}}}}
 node {{input: "past_scalar" input: "step_scalar" output: "total_scalar" op_type: "Add"}}
 node {{input: "past_scalar" input: "total_scalar" input: "one" output: "positions_flat" op_type: "Range"}}
 node {{input: "positions_flat" input: "axis_zero" output: "positions" op_type: "Unsqueeze"}}
 node {{input: "step_scalar" input: "axis_zero" output: "length" op_type: "Unsqueeze"}}
 node {{input: "total_scalar" input: "axis_zero" output: "total_vector" op_type: "Unsqueeze"}}
 node {{input: "batch_vector" input: "total_vector" output: "mask_shape" op_type: "Concat" attribute {{name: "axis" i: 0 type: INT}}}}
 node {{input: "mask_shape" output: "mask" op_type: "ConstantOfShape" attribute {{name: "value" type: TENSOR t {{data_type: 7 dims: 1 int64_data: 1}}}}}}
 initializer {{name: "one" data_type: 7 int64_data: 1}}
 initializer {{name: "sequence_axis" data_type: 7 int64_data: {sequence_axis}}}
 initializer {{name: "axis_zero" data_type: 7 dims: 1 int64_data: 0}}
 initializer {{name: "batch_vector" data_type: 7 dims: 1 int64_data: 1}}
 input {{name: "ids" type {{tensor_type {{elem_type: 7 shape {{dim {{dim_value: 1}} dim {{dim_param: "step"}}}}}}}}}}
 input {{name: "past" type {{tensor_type {{elem_type: 1 shape {{{past_dimensions}}}}}}}}}
 output {{name: "mask" type {{tensor_type {{elem_type: 7 shape {{dim {{dim_value: 1}} dim {{dim_param: "total"}}}}}}}}}}
 output {{name: "positions" type {{tensor_type {{elem_type: 7 shape {{dim {{dim_value: 1}} dim {{dim_param: "step"}}}}}}}}}}
 output {{name: "length" type {{tensor_type {{elem_type: 7 shape {{dim {{dim_value: 1}}}}}}}}}}
}}
"#)).unwrap();
    let mut steps = workflow["steps"].take().as_array().unwrap().clone();
    let body = steps[0]["steps"].as_array_mut().unwrap();
    let decoder = body
        .iter_mut()
        .find(|step| step["component"] == "decoder")
        .unwrap();
    decoder["inputs"]["audio_features"] = json!("computed.audio_features");
    decoder["inputs"]["input_ids"] = json!("sequence");
    decoder["inputs"]["attention_mask"] = json!("step.mask");
    decoder["inputs"]["position_ids"] = json!("step.positions");
    body.insert(0,json!({"kind":"invoke","component":"context_inputs","inputs":{"ids":"sequence","past":aliases.keys().next().unwrap()},
        "outputs":{"mask":"step.mask","positions":"step.positions","length":"step.length"}}));
    steps.insert(0,json!({"kind":"invoke","component":"feature_restore","inputs":{"x":"negated.audio_features"},"outputs":{"y":"computed.audio_features"}}));
    steps.insert(0,json!({"kind":"invoke","component":"feature_negate","inputs":{"x":"request.audio_features"},"outputs":{"y":"negated.audio_features"}}));
    workflow["steps"] = json!(steps);
    let spec: onnx_genai_metadata::WorkflowSpec = serde_json::from_value(workflow.clone()).unwrap();
    assert_eq!(
        onnx_genai_metadata::classify_workflow(&spec).graph_component_count(),
        4,
        "fixture must defeat the direct single-decoder media mapping"
    );
    std::fs::write(path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
    std::fs::write(
        root.path().join("negate_audio.onnx.textproto"),
        format!(
            r#"ir_version: 10
opset_import {{ domain: "" version: 21 }}
graph {{ name: "authored_computed_audio_negation"
 node {{ input: "x" output: "y" op_type: "Neg" }}
 input {{ name: "x" type {{ tensor_type {{ elem_type: 1 shape {{ {dimensions} }} }} }} }}
 output {{ name: "y" type {{ tensor_type {{ elem_type: 1 shape {{ {dimensions} }} }} }} }}
}}
"#
        ),
    )
    .unwrap();
    // Preserve the fixture's exact word-level token IDs/encoding, while making
    // its contextual spacing explicit. Raw grammar positives separately author
    // a lossless byte-local codec; this contextual profile must refuse raw ABI.
    let path = root.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tokenizer["decoder"] = json!({"type":"WordPiece","prefix":"##","cleanup":false});
    std::fs::write(path, serde_json::to_vec_pretty(&tokenizer).unwrap()).unwrap();
    if normal_template {
        let path = root.path().join("tokenizer_config.json");
        let mut config: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        config["chat_template"] = json!("hello tok22");
        std::fs::write(path, config.to_string()).unwrap();
    }
    root
}
fn set_fixture_decoder(root: &std::path::Path, byte_local: bool, quoted: bool) {
    let path = root.join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    if byte_local {
        tokenizer["decoder"] =
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"}]});
    }
    if quoted {
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        for (id, piece) in [
            (6, "\"world"),
            (7, if byte_local { " world\"" } else { "world\"" }),
        ] {
            vocab.retain(|_, value| value.as_u64() != Some(id));
            vocab.insert(piece.into(), json!(id));
        }
    }
    std::fs::write(path, serde_json::to_vec_pretty(&tokenizer).unwrap()).unwrap();
}
fn audio(signal: bool) -> String {
    let samples = (0..512)
        .map(|index| {
            if signal {
                0.5 * (index as f32 * 0.23).sin()
            } else {
                0.
            }
        })
        .collect::<Vec<_>>();
    STANDARD.encode(onnx_genai_preprocess::audio::encode_wav_f32(&samples, 16000, 1).unwrap())
}
fn body(signal: bool, stream: bool) -> Value {
    json!({"model":"computed-audio","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav","data":audio(signal)}}]}],"temperature":0.,"max_tokens":1,"stream":stream,"stream_options":{"include_usage":true}})
}
async fn request(router: axum::Router, body: Value) -> (StatusCode, String, String) {
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let content_type = response
        .headers()
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (
        status,
        content_type,
        String::from_utf8(bytes.to_vec()).unwrap(),
    )
}
fn result(wire: &str, stream: bool) -> (String, String, u64) {
    if !stream {
        let value: Value = serde_json::from_str(wire).unwrap();
        assert!(value.get("error").is_none(), "{wire}");
        return (
            value["choices"][0]["message"]["reasoning_content"]
                .as_str()
                .unwrap_or("")
                .to_owned(),
            value["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_owned(),
            value["usage"]["completion_tokens"].as_u64().unwrap(),
        );
    }
    let data = wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect::<Vec<_>>();
    assert_eq!(
        data.iter().filter(|&&line| line == "[DONE]").count(),
        1,
        "{wire}"
    );
    let values = data
        .into_iter()
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert!(
        values.iter().all(|value| value.get("error").is_none()),
        "{wire}"
    );
    assert_eq!(
        values
            .iter()
            .filter(|value| value["choices"][0]["finish_reason"].is_string())
            .count(),
        1,
        "{wire}"
    );
    let reasoning = values
        .iter()
        .filter_map(|v| v["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect::<String>();
    let content = values
        .iter()
        .filter_map(|v| v["choices"][0]["delta"]["content"].as_str())
        .collect::<String>();
    let usage = values
        .iter()
        .filter(|value| value["usage"].is_object())
        .collect::<Vec<_>>();
    assert_eq!(usage.len(), 1, "{wire}");
    (
        reasoning,
        content,
        usage[0]["usage"]["completion_tokens"].as_u64().unwrap(),
    )
}
fn router(
    root: &std::path::Path,
    backend: EngineDecodeBackend,
    defaults: ReasoningDefaults,
) -> axum::Router {
    app(AppState::load_with_config(
        root,
        Some("computed-audio".into()),
        ServerConfig {
            engine_config: EngineConfig {
                decode_backend: backend,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            reasoning_defaults: defaults,
            ..Default::default()
        },
    )
    .unwrap())
}

#[tokio::test]
async fn computed_audio_native_and_ort_real_graphs_apply_grammar_before_buffered_or_sse_selection()
{
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        for normal_template in [false, true] {
            let package = computed_audio_package(normal_template);
            set_fixture_decoder(package.path(), true, false);
            let router = router(package.path(), backend, ReasoningDefaults::default());
            let props = router
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/props?model=computed-audio")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(props.status(), StatusCode::OK);
            let props: Value =
                serde_json::from_slice(&to_bytes(props.into_body(), 1024 * 1024).await.unwrap())
                    .unwrap();
            assert_eq!(
                props["nxrt_capabilities"]["custom_sampler_order"],
                json!(true),
                "{props}"
            );
            assert!(
                props["default_generation_settings"]["params"]["samplers"]
                    .as_array()
                    .is_some_and(|samplers| !samplers.is_empty()),
                "{props}"
            );
            for stream in [false, true] {
                let unmasked = body(true, stream);
                let (status, _, wire) = request(router.clone(), unmasked).await;
                assert_eq!(status, StatusCode::OK, "{wire}");
                let (reasoning, content, tokens) = result(&wire, stream);
                assert_eq!(format!("{reasoning}{content}").trim(), "hello", "{wire}");
                assert_eq!(tokens, 1);
                let mut masked = body(true, stream);
                masked["samplers"] = json!(["temperature"]);
                masked["temperature"] = json!(1.);
                masked["seed"] = json!(13);
                masked["grammar"] = json!("root ::= \"world\"");
                let (status, _, wire) = request(router.clone(), masked).await;
                assert_eq!(status, StatusCode::OK, "{wire}");
                let (reasoning, content, tokens) = result(&wire, stream);
                assert_eq!(format!("{reasoning}{content}").trim(), "world", "{wire}");
                assert_eq!(tokens, 1);
            }
        }
    }
}
#[tokio::test]
async fn computed_audio_reasoning_defaults_zero_one_and_message_override_use_actual_interpreted_masks()
 {
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        for normal_template in [false, true] {
            let package = computed_audio_package(normal_template);
            let router = router(
                package.path(),
                backend,
                ReasoningDefaults {
                    budget: ReasoningBudgetTokens::new(1).unwrap(),
                    message: "tok24".into(),
                },
            );
            for stream in [false, true] {
                for (fields, max, reasoning_expected, content_expected) in [
                    (json!({}), 4, "hello tok24", "hello"),
                    (
                        json!({"reasoning_budget_tokens":-1}),
                        4,
                        "hello tok24",
                        "hello",
                    ),
                    (json!({"reasoning_budget_tokens":0}), 3, "tok24", "hello"),
                    (
                        json!({"reasoning_budget_tokens":0,"reasoning_budget_message":""}),
                        2,
                        "",
                        "hello",
                    ),
                ] {
                    let mut body = body(false, stream);
                    body.as_object_mut()
                        .unwrap()
                        .extend(fields.as_object().unwrap().clone());
                    body["max_tokens"] = json!(max);
                    body["logit_bias"] = json!({"4":1000.});
                    let (status, _, wire) = request(router.clone(), body).await;
                    assert_eq!(status, StatusCode::OK, "{wire}");
                    let (reasoning, content, tokens) = result(&wire, stream);
                    assert_eq!(reasoning.trim(), reasoning_expected, "{wire}");
                    assert_eq!(content.trim(), content_expected, "{wire}");
                    assert_eq!(tokens, max);
                }
            }
        }
    }
}
#[tokio::test]
async fn computed_audio_invalid_owned_grammar_is_json_400_before_sse_and_same_router_retries() {
    let package = computed_audio_package(true);
    set_fixture_decoder(package.path(), true, false);
    let router = router(
        package.path(),
        EngineDecodeBackend::Native,
        ReasoningDefaults::default(),
    );
    let mut invalid = body(true, true);
    invalid["grammar"] = json!("root ::= (");
    let (status, content_type, wire) = request(router.clone(), invalid).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
    assert!(
        content_type.starts_with("application/json"),
        "{content_type}: {wire}"
    );
    assert!(
        !wire.contains("data: "),
        "no SSE frame may precede owned grammar admission: {wire}"
    );
    let error: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error", "{wire}");
    let mut valid = body(true, true);
    valid["grammar"] = json!("root ::= \"world\"");
    let (status, _, wire) = request(router, valid).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    let (reasoning, content, tokens) = result(&wire, true);
    assert_eq!(format!("{reasoning}{content}").trim(), "world", "{wire}");
    assert_eq!(tokens, 1);
}

#[cfg(feature = "workflow-test-support")]
mod live_control {
    use super::*;
    use futures_util::StreamExt as _;
    use std::sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    };
    #[derive(Default)]
    struct GateState {
        entered: bool,
        release: bool,
        cancelled: bool,
        timed_out: bool,
        probe: Option<onnx_genai_engine::test_support::WorkflowSelectionTestCancellation>,
    }
    type Gate = Arc<(Mutex<GateState>, Condvar)>;
    struct Release(Gate);
    impl Drop for Release {
        fn drop(&mut self) {
            let (mutex, cv) = &*self.0;
            mutex.lock().unwrap().release = true;
            cv.notify_all();
        }
    }
    fn gate(
        step_to_pause: usize,
    ) -> (
        Gate,
        onnx_genai_engine::test_support::WorkflowSelectionTestGate,
    ) {
        let shared = Arc::new((Mutex::new(GateState::default()), Condvar::new()));
        let callback = Arc::clone(&shared);
        let fired = AtomicBool::new(false);
        let gate =
            onnx_genai_engine::test_support::WorkflowSelectionTestGate::new(move |step, probe| {
                if step != step_to_pause || fired.swap(true, Ordering::AcqRel) {
                    return;
                }
                let probe = probe.expect(
                    "gate must observe the actual driver's GenerationControl cancellation probe",
                );
                let (mutex, cv) = &*callback;
                let mut state = mutex.lock().unwrap();
                state.entered = true;
                state.probe = Some(probe.clone());
                cv.notify_all();
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
                while !state.release {
                    if probe.observe().unwrap() {
                        state.cancelled = true;
                        cv.notify_all();
                        break;
                    }
                    if std::time::Instant::now() >= deadline {
                        state.timed_out = true;
                        break;
                    }
                    let (next, _) = cv
                        .wait_timeout(state, std::time::Duration::from_millis(10))
                        .unwrap();
                    state = next;
                }
            });
        (shared, gate)
    }
    async fn wait(shared: Gate, cancelled: bool) {
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            tokio::task::spawn_blocking(move || {
                let (mutex, cv) = &*shared;
                let state = mutex.lock().unwrap();
                let (state, result) = cv
                    .wait_timeout_while(state, std::time::Duration::from_secs(4), |state| {
                        if cancelled {
                            !state.cancelled
                        } else {
                            !state.entered
                        }
                    })
                    .unwrap();
                assert!(
                    !result.timed_out(),
                    "a timeout cannot substitute for actual provider entry/cancellation"
                );
                assert!(!state.timed_out);
            }),
        )
        .await
        .expect("gate observation timed out")
        .unwrap();
    }
    fn gated_router(
        root: &std::path::Path,
        gate: onnx_genai_engine::test_support::WorkflowSelectionTestGate,
    ) -> axum::Router {
        app(AppState::load_with_config(
            root,
            Some("computed-audio".into()),
            ServerConfig {
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..Default::default()
                }
                .with_workflow_selection_test_gate(Some(gate)),
                ..Default::default()
            },
        )
        .unwrap())
    }
    async fn begin(
        router: axum::Router,
    ) -> (
        impl futures_util::Stream<Item = Result<axum::body::Bytes, axum::Error>> + Unpin,
        String,
        String,
    ) {
        let mut body = super::body(false, true);
        body["reasoning_control"] = json!(true);
        body["max_tokens"] = json!(2);
        body["logit_bias"] = json!({"4":1000.});
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut stream = response.into_body().into_data_stream();
        let mut prefix = String::new();
        let id = loop {
            let chunk = tokio::time::timeout(std::time::Duration::from_secs(5), stream.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            prefix.push_str(std::str::from_utf8(&chunk).unwrap());
            if let Some(id) = prefix
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .find_map(|value| value["id"].as_str().map(str::to_owned))
            {
                break id;
            }
        };
        (stream, id, prefix)
    }
    async fn control(router: axum::Router, id: &str) -> Value {
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            router.oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions/control")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"id":id,"action":"reasoning_end"}).to_string(),
                    ))
                    .unwrap(),
            ),
        )
        .await
        .expect("control queued behind blocked inference owner")
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn computed_audio_http_control_reaches_active_selection_before_gate_release_and_cleans_turn()
     {
        let package = computed_audio_package(true);
        let (shared, gate) = gate(0);
        let router = gated_router(package.path(), gate);
        let release = Release(Arc::clone(&shared));
        let (mut stream, id, mut wire) = begin(router.clone()).await;
        wait(Arc::clone(&shared), false).await;
        let action = control(router.clone(), &id).await;
        assert_eq!(action["success"], true, "{action}");
        {
            let state = shared.0.lock().unwrap();
            assert!(!state.release && !state.timed_out);
            assert!(
                !state.probe.as_ref().unwrap().observe().unwrap(),
                "reasoning_end must not cancel the whole generation"
            );
        }
        drop(release);
        while let Some(chunk) = stream.next().await {
            wire.push_str(std::str::from_utf8(&chunk.unwrap()).unwrap());
        }
        drop(stream);
        let (reasoning, content, tokens) = result(&wire, true);
        assert_eq!(
            reasoning.trim(),
            "",
            "live end must mask the first actual selection: {wire}"
        );
        assert_eq!(content.trim(), "hello", "{wire}");
        assert_eq!(tokens, 2);
        assert_eq!(
            control(router.clone(), &id).await["success"],
            false,
            "completed id must release its live authority"
        );
        let mut fresh = super::body(false, false);
        fresh["reasoning_control"] = json!(true);
        fresh["logit_bias"] = json!({"4":1000.});
        let (status, _, wire) = request(router, fresh).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        let (reasoning, content, tokens) = result(&wire, false);
        assert_eq!(
            reasoning.trim(),
            "hello",
            "prior turn's reasoning_end must not affect new turn: {wire}"
        );
        assert!(content.trim().is_empty());
        assert_eq!(tokens, 1);
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn computed_audio_sse_disconnect_cancels_actual_provisional_turn_before_retry() {
        let package = computed_audio_package(false);
        let (shared, gate) = gate(0);
        let router = gated_router(package.path(), gate);
        let _release = Release(Arc::clone(&shared));
        let (stream, id, prefix) = begin(router.clone()).await;
        wait(Arc::clone(&shared), false).await;
        assert!(
            !prefix.contains("hello"),
            "no provisional selected output may be published: {prefix}"
        );
        drop(stream);
        wait(Arc::clone(&shared), true).await;
        {
            let state = shared.0.lock().unwrap();
            assert!(
                !state.release && !state.timed_out,
                "real cancellation, not gate release/timeout, must unblock execution"
            );
        }
        assert_eq!(control(router.clone(), &id).await["success"], false);
        let (status, _, wire) = request(router, super::body(true, false)).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        let (reasoning, content, tokens) = result(&wire, false);
        assert_eq!(
            format!("{reasoning}{content}").trim(),
            "hello",
            "changed WAV retry must not inherit cancelled conditioning: {wire}"
        );
        assert_eq!(tokens, 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn computed_audio_contextual_regex_second_forward_cancel_discards_pending_history_and_retries()
     {
        let package = computed_audio_package(true);
        set_fixture_decoder(package.path(), true, false);
        let path = package.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        tokenizer["decoder"]["decoders"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"Replace","pattern":{"Regex":r"(hello)\1"},"content":"X"}));
        std::fs::write(&path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let oracle = upstream_tokenizers::Tokenizer::from_file(&path).unwrap();
        assert_eq!(oracle.decode(&[4], true).unwrap(), "hello");
        assert_eq!(oracle.decode(&[4, 4], true).unwrap(), "X");
        // The first selection has retained an unresolved canonical match. Pause
        // after the second real forward, before its provisional selection.
        let (shared, gate) = gate(1);
        let router = gated_router(package.path(), gate);
        let _release = Release(Arc::clone(&shared));
        let (stream, id, prefix) = begin(router.clone()).await;
        wait(Arc::clone(&shared), false).await;
        assert!(
            !prefix.contains("hello") && !prefix.contains("X"),
            "pending regex text must not escape: {prefix}"
        );
        drop(stream);
        wait(Arc::clone(&shared), true).await;
        {
            let state = shared.0.lock().unwrap();
            assert!(
                !state.release && !state.timed_out,
                "actual cancellation, not timeout/release, must abort the provisional second forward"
            );
        }
        assert_eq!(control(router.clone(), &id).await["success"], false);
        let (status, _, wire) = request(router, super::body(true, false)).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        let (reasoning, content, tokens) = result(&wire, false);
        assert_eq!(
            format!("{reasoning}{content}").trim(),
            "hello",
            "same-owner changed-WAV retry must contain one canonical hello, never the cancelled pending pair: {wire}"
        );
        assert_eq!(tokens, 1);
    }
}

#[tokio::test]
async fn computed_audio_multitoken_constraints_match_final_http_content_and_raw_abi_refuses_early()
{
    for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
        for byte_local in [false, true] {
            let package = computed_audio_package(true);
            set_fixture_decoder(package.path(), byte_local, true);
            // This profile publishes ordinary content. Reasoning projection is
            // tested separately; no hidden field can absorb grammar bytes.
            let template_path = package.path().join("tokenizer_config.json");
            std::fs::write(
                template_path,
                serde_json::to_vec_pretty(&json!({"chat_template":"hello"})).unwrap(),
            )
            .unwrap();
            let router = router(package.path(), backend, ReasoningDefaults::default());
            let mut raw = body(true, false);
            raw["max_tokens"] = json!(2);
            raw["logit_bias"] = json!({"7":1.});
            let (status, _, wire) = request(router.clone(), raw).await;
            assert_eq!(status, StatusCode::OK, "{wire}");
            let (reasoning, content, tokens) = result(&wire, false);
            assert!(reasoning.is_empty(), "{wire}");
            assert_eq!(
                content,
                if byte_local {
                    "hellohello"
                } else {
                    "hello hello"
                },
                "identical raw bias must not counterfeit constraint selection: {wire}"
            );
            assert_eq!(tokens, 2);
            for stream in [false, true] {
                let mut body = body(true, stream);
                body["max_tokens"] = json!(2);
                body["logit_bias"] = json!({"7":1.});
                if byte_local {
                    body["grammar"] = json!("root ::= \"\\\"world world\\\"\"");
                } else {
                    body["response_format"] = json!({"type":"json_schema","json_schema":{"name":"exact_words","strict":true,"schema":{"type":"string","const":"world world"}}});
                }
                let (status, _, wire) = request(router.clone(), body).await;
                assert_eq!(status, StatusCode::OK, "{wire}");
                let (reasoning, content, tokens) = result(&wire, stream);
                assert!(reasoning.is_empty(), "{wire}");
                assert_eq!(
                    content, "\"world world\"",
                    "final detokenized wire content must satisfy grammar/schema: {wire}"
                );
                assert_eq!(
                    serde_json::from_str::<String>(&content).unwrap(),
                    "world world"
                );
                assert_eq!(tokens, 2);
            }
            if !byte_local {
                let mut invalid = body(true, true);
                invalid["grammar"] = json!("root ::= \"world\"");
                let (status, content_type, wire) = request(router.clone(), invalid).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
                assert!(content_type.starts_with("application/json"), "{wire}");
                assert!(
                    wire.contains("lossless") && wire.contains("decoder"),
                    "{wire}"
                );
                assert!(
                    !wire.contains("data:"),
                    "unsupported raw decoder must reject before any SSE frame: {wire}"
                );
            }
        }
    }
}

#[tokio::test]
async fn computed_audio_contextual_regex_tool_lark_masks_actual_hosted_selection_and_retries() {
    let package = computed_audio_package(true);
    set_fixture_decoder(package.path(), true, false);
    let envelope =
        "<tool_call>\n{\"name\":\"weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>";
    let path = package.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tokenizer["decoder"]["decoders"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type":"Replace","pattern":{"Regex":r"\A(?:hello)+\z"},"content":envelope}));
    std::fs::write(&path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let oracle = upstream_tokenizers::Tokenizer::from_file(&path).unwrap();
    assert_eq!(oracle.decode(&[4], true).unwrap(), envelope);
    assert_eq!(oracle.decode(&[5], true).unwrap(), "world");
    std::fs::write(
        package.path().join("tokenizer_config.json"),
        json!({"chat_template":"hello"}).to_string(),
    )
    .unwrap();
    let path = package.path().join("inference_metadata.yaml");
    let mut metadata: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    metadata["package"]["tool_protocol"] = json!({"identity":"tagged-json","version":"v1"});
    std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
    let router = router(
        package.path(),
        EngineDecodeBackend::Native,
        ReasoningDefaults::default(),
    );
    let mut unmasked = body(true, false);
    unmasked["logit_bias"] = json!({"4":1000.,"5":2000.});
    let (status, _, wire) = request(router.clone(), unmasked).await;
    assert_eq!(status, StatusCode::OK, "{wire}");
    assert_eq!(
        result(&wire, false).1,
        "world",
        "actual higher-biased unmasked control: {wire}"
    );
    for stream in [false, true, false] {
        let mut selected = body(true, stream);
        selected["logit_bias"] = json!({"4":1000.,"5":2000.});
        selected["tool_choice"] = json!("required");
        selected["tools"] = json!([{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"const":"Paris"}},"required":["city"],"additionalProperties":false}}}]);
        let mut invalid = selected.clone();
        invalid["tools"][0]["function"]["parameters"] = json!({"type":"not-a-schema-type"});
        let (status, content_type, wire) = request(router.clone(), invalid).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{wire}");
        assert!(
            content_type.starts_with("application/json") && !wire.contains("data:"),
            "{wire}"
        );
        let (status, _, wire) = request(router.clone(), selected).await;
        assert_eq!(status, StatusCode::OK, "{wire}");
        let mut name = String::new();
        let mut arguments = String::new();
        let mut usage = None;
        if stream {
            assert_eq!(
                wire.lines().filter(|line| *line == "data: [DONE]").count(),
                1,
                "{wire}"
            );
            for data in wire
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|line| *line != "[DONE]")
            {
                let event: Value = serde_json::from_str(data).unwrap();
                assert!(event.get("error").is_none(), "{event}");
                assert!(
                    event["choices"][0]["delta"]["content"]
                        .as_str()
                        .is_none_or(str::is_empty),
                    "raw tool envelope leaked: {event}"
                );
                if let Some(calls) = event["choices"][0]["delta"]["tool_calls"].as_array() {
                    for call in calls {
                        assert_eq!(call["index"], 0);
                        if let Some(value) = call["function"]["name"].as_str() {
                            name.push_str(value);
                        }
                        if let Some(value) = call["function"]["arguments"].as_str() {
                            arguments.push_str(value);
                        }
                    }
                }
                if let Some(value) = event["usage"]["completion_tokens"].as_u64() {
                    usage = Some(value);
                }
            }
        } else {
            let event: Value = serde_json::from_str(&wire).unwrap();
            assert_eq!(event["choices"][0]["finish_reason"], "length", "{wire}");
            assert!(
                event["choices"][0]["message"]["content"].is_null(),
                "{wire}"
            );
            let calls = event["choices"][0]["message"]["tool_calls"]
                .as_array()
                .unwrap();
            assert_eq!(calls.len(), 1);
            name = calls[0]["function"]["name"].as_str().unwrap().into();
            arguments = calls[0]["function"]["arguments"].as_str().unwrap().into();
            usage = event["usage"]["completion_tokens"].as_u64();
        }
        assert_eq!(name, "weather");
        assert_eq!(
            serde_json::from_str::<Value>(&arguments).unwrap(),
            json!({"city":"Paris"})
        );
        assert_eq!(usage, Some(1));
    }
}
