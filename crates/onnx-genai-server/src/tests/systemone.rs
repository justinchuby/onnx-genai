use super::*;

mod systemone_decisions {
    use super::*;
    async fn call(
        router: axum::Router,
        method: &str,
        path: &str,
        body: Value,
    ) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        (response.status(), json_body(response).await)
    }
    fn fixture() -> AppState {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decision");
        AppState::load_with_config(
            &root,
            Some("decision-fixture".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap()
    }
    fn policy_fixture() -> (tempfile::TempDir, AppState) {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decision");
        let dir = tempfile::tempdir().unwrap();
        for file in ["tokenizer.json", "model.onnx.textproto"] {
            std::fs::copy(root.join(file), dir.path().join(file)).unwrap();
        }
        let mut metadata: serde_yaml::Value = serde_yaml::from_str(
            &std::fs::read_to_string(root.join("inference_metadata.yaml")).unwrap(),
        )
        .unwrap();
        metadata["schema_version"] = serde_yaml::Value::String("v1.11".into());
        metadata["profiles"]["decision_head"]["decision"]["input_policy"] = serde_yaml::to_value(json!({
            "state":"payload",
            "instructions":{"kind":"optional","default":"the","payload":"text"},
            "default_type":"choice", "max_questions":1,
            "choice":{"kind":"dynamic","minimum":2,"order":"request","descriptions":"payload","nonempty_keys":true},
            "score":{"minimum":2,"maximum":2,"descriptions":"payload","legend":"canonical_json_text"},
            "noul":{"order":"true_first","criteria":{"kind":"permissive","no_yes_aliases":true}}
        })).unwrap();
        std::fs::write(
            dir.path().join("inference_metadata.yaml"),
            serde_yaml::to_string(&metadata).unwrap(),
        )
        .unwrap();
        let state = AppState::load_with_config(
            dir.path(),
            Some("policy-fixture".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap();
        (dir, state)
    }
    #[tokio::test]
    async fn systemone_authored_policy_controls_defaults_order_and_boolean_mapping() {
        let (_dir, state) = policy_fixture();
        let router = app(state);
        let (status, result) = call(
            router.clone(),
            "POST",
            "/v1/systemone",
            json!({
                "state":"hello", "ignored":true,
                "questions":{"x":{"criteria":{"z":"hello","a":"world"},"ignored":true}}
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["answers"]["x"]["choice"], "z");
        assert_eq!(result["usage"], json!({"input_tokens":6,"output_tokens":0}));
        let (status, result) = call(router.clone(), "POST", "/v1/systemone", json!({
            "state":"hello", "questions":{"x":{"type":"noul","criteria":{"yes":"hello","no":"world"}}}
        })).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert!(
            result["answers"]["x"]["noul"].as_f64().unwrap() > 0.7,
            "{result}"
        );
        for body in [
            json!({"state":null,"questions":{"x":{"criteria":{"a":"hello","b":"world"}}}}),
            json!({"state":"hello","questions":{"x":{"instructions":null,"criteria":{"a":"hello","b":"world"}}}}),
            json!({"state":"hello","questions":{"x":{"type":"score","criteria":["a","b","c"]}}}),
            json!({"state":"hello","questions":{"a":{"criteria":{"a":"hello","b":"world"}},"b":{"criteria":{"a":"hello","b":"world"}}}}),
        ] {
            let (status, error) = call(router.clone(), "POST", "/v1/systemone", body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(error["error"]["message"].as_str().unwrap().len() > 20);
        }
        let (status, result) = call(router, "POST", "/v1/systemone", json!({
            "state":"hello", "questions":{"x":{"type":"score","criteria":["hello",{"z":2,"a":1}]}}
        })).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(
            result["answers"]["x"]["legend"],
            json!({"0":"hello","1":"{\"a\":1,\"z\":2}"})
        );
    }
    fn request(state: &str) -> Value {
        json!({"state":state,"questions":{
            "select":{"type":"choice","instructions":"the","criteria":{"a":"hello","b":"world"}},
            "level":{"type":"score","instructions":"the","criteria":["hello","world"]},
            "yes":{"type":"noul","instructions":"the","criteria":{"false":"hello","true":"world"}}
        }})
    }
    #[tokio::test]
    async fn systemone_evaluates_choice_score_and_noul_without_generated_tokens() {
        let router = app(fixture());
        for (state, best) in [("hello", "a"), ("world", "b")] {
            let (status, result) =
                call(router.clone(), "POST", "/v1/systemone", request(state)).await;
            assert_eq!(status, StatusCode::OK, "{result}");
            assert_eq!(result["model"], "decision-fixture");
            assert_eq!(result["answers"]["select"]["choice"], best);
            let p = result["answers"]["select"]["probabilities"]["b"]
                .as_f64()
                .unwrap();
            assert!((result["answers"]["level"]["score"].as_f64().unwrap() - p).abs() < 1e-6);
            assert!((result["answers"]["yes"]["noul"].as_f64().unwrap() - p).abs() < 1e-6);
            assert_eq!(
                result["answers"]["level"]["legend"],
                json!({"0":"hello","1":"world"})
            );
            assert_eq!(
                result["usage"],
                json!({"input_tokens":18,"output_tokens":0})
            );
        }
        let (_, props) = call(router, "GET", "/props", Value::Null).await;
        assert_eq!(props["nxrt_capabilities"]["decision"], true);
        assert_eq!(props["nxrt_capabilities"]["server_tools"], false);
    }
    #[tokio::test]
    async fn systemone_refuses_unsupported_models_media_and_malformed_questions() {
        let (status, result) =
            call(app(tiny_state()), "POST", "/v1/systemone", request("hello")).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{result}");
        assert_eq!(result["error"]["type"], "not_supported_error");
        let router = app(fixture());
        for value in [
            json!({"state":"hello","questions":{}}),
            json!({"questions":{"x":{"type":"noul","instructions":"the"}}}),
            json!({"state":"hello","questions":{"x":{"type":"noul"}}}),
            json!({"state":"hello","questions":{"x":{"type":"choice","instructions":"the","criteria":[]}}}),
            json!({"state":"hello","questions":{"x":{"type":"score","instructions":"the","criteria":["one"]}}}),
            json!({"state":"hello","questions":{"x":{"type":"noul","instructions":"the","criteria":{"unread":true}}}}),
            json!({"state":"hello","questions":{"x":{"type":"noul","instructions":{"type":"input_audio","data":"abc"}}}}),
            json!({"state":"hello","questions":{"x":{"type":"invalid","instructions":"the"}}}),
            json!({"state":"hello","questions":{"x":{"type":"choice","instructions":"the","criteria":{"a":"hello"}}}}),
            json!({"state":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}],"questions":{"x":{"type":"noul","instructions":"the"}}}),
        ] {
            let (status, result) = call(router.clone(), "POST", "/v1/systemone", value).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
            assert!(
                result["error"]["message"].as_str().unwrap().len() > 30,
                "{result}"
            );
        }
        let mut media = request("hello");
        media["images"] = json!(["data:image/png;base64,AA=="]);
        let (status, result) = call(router, "POST", "/v1/systemone", media).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
    }
    #[tokio::test]
    async fn systemone_checks_all_preparation_and_capacity_before_execution() {
        let mut state = fixture();
        state.config.max_decision_questions = std::num::NonZeroUsize::new(1).unwrap();
        let (status, _) = call(app(state), "POST", "/v1/systemone", request("hello")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let mut state = fixture();
        state.config.max_decision_options = std::num::NonZeroUsize::new(1).unwrap();
        let (status, _) = call(app(state), "POST", "/v1/systemone", request("hello")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let mut state = fixture();
        state.config.max_decision_input_tokens = std::num::NonZeroUsize::new(2).unwrap();
        let (status, result) = call(app(state), "POST", "/v1/systemone", request("hello")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
        assert!(
            result["error"]["message"]
                .as_str()
                .unwrap()
                .contains("budget")
        );
        for (bytes, operations) in [(3, 1_000_000), (4 * 1024 * 1024, 1)] {
            let mut state = fixture();
            state.config.max_decision_prompt_bytes = std::num::NonZeroUsize::new(bytes).unwrap();
            state.config.max_decision_template_operations =
                std::num::NonZeroU64::new(operations).unwrap();
            let (status, result) =
                call(app(state), "POST", "/v1/systemone", request("hello")).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
            assert!(
                result["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("max_output_bytes"),
                "{result}"
            );
        }
        let router = app(fixture());
        let mut invalid = request("hello");
        invalid["questions"]["select"]["criteria"] = json!({"a":"hello"});
        let (status, _) = call(router.clone(), "POST", "/v1/systemone", invalid).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = call(router, "POST", "/v1/systemone", request("world")).await;
        assert_eq!(status, StatusCode::OK);
    }
}

mod systemone_images {
    use super::*;
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decision_images")
    }
    fn uri(name: &str) -> String {
        format!(
            "data:image/png;base64,{}",
            STANDARD.encode(std::fs::read(root().join(name)).unwrap())
        )
    }
    fn router(limit: usize) -> axum::Router {
        let config = ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            max_decision_media_bytes: std::num::NonZeroUsize::new(limit).unwrap(),
            ..Default::default()
        };
        app(AppState::load_with_config(&root(), Some("vision-decisions".into()), config).unwrap())
    }
    async fn post(router: axum::Router, body: Value) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        (response.status(), json_body(response).await)
    }
    fn body() -> Value {
        json!({"state":"hello", "questions":{"route":{"criteria":{"a":"first","b":"second"}}}})
    }
    #[tokio::test]
    async fn systemone_images_files_and_chat_forms_keep_native_input_order() {
        let router = router(1024 * 1024);
        let white = uri("white.png");
        let black = uri("black.png");
        for wrapped in [false, true] {
            for image_url in [json!(white), json!({"url":white})] {
                let messages = json!([{"role":"user","content":[{"type":"text","text":"hello"}]}]);
                let state = if wrapped {
                    json!({"messages":messages,"extra":"preserved"})
                } else {
                    messages
                };
                let mut direct = body();
                direct["state"] = state.clone();
                direct["files"] = json!([white, black, white]);
                let (status, expected) = post(router.clone(), direct).await;
                assert_eq!(status, StatusCode::OK, "{expected}");
                let mut mixed = body();
                mixed["state"] = state;
                mixed["files"] = json!([white]);
                mixed["images"] = json!([black]);
                let messages = if wrapped {
                    &mut mixed["state"]["messages"]
                } else {
                    &mut mixed["state"]
                };
                messages[0]["content"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"type":"image_url","image_url":image_url}));
                let (status, actual) = post(router.clone(), mixed.clone()).await;
                assert_eq!(status, StatusCode::OK, "{actual}");
                assert_eq!(
                    actual, expected,
                    "media extraction must preserve textual state and file order"
                );
                mixed["images"] = json!([white]);
                let messages = if wrapped {
                    &mut mixed["state"]["messages"]
                } else {
                    &mut mixed["state"]
                };
                messages[0]["content"][1]["image_url"] = json!(black);
                let (status, swapped) = post(router.clone(), mixed).await;
                assert_eq!(status, StatusCode::OK, "{swapped}");
                assert_ne!(
                    actual["answers"]["route"]["probabilities"],
                    swapped["answers"]["route"]["probabilities"]
                );
                assert_eq!(actual["usage"]["output_tokens"], 0);
            }
        }
    }
    #[tokio::test]
    async fn systemone_images_share_budget_and_reject_media_before_inference() {
        let bytes = std::fs::read(root().join("white.png")).unwrap().len();
        let router = router(bytes);
        let white = uri("white.png");
        let black = uri("black.png");
        let mut request = body();
        request["images"] = json!([white, white, white]);
        let (status, result) = post(router.clone(), request.clone()).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "duplicate image references share one encoded allocation: {result}"
        );
        let baseline_usage = result["usage"]["input_tokens"].as_u64().unwrap();
        let mut multiple = request.clone();
        multiple["questions"]["again"] = multiple["questions"]["route"].clone();
        let (status, shared) = post(router.clone(), multiple).await;
        assert_eq!(status, StatusCode::OK, "{shared}");
        assert_eq!(shared["answers"].as_object().unwrap().len(), 2);
        assert_eq!(shared["usage"]["input_tokens"], 2 * baseline_usage);
        request["images"] = json!([white, black, white]);
        let (status, result) = post(router.clone(), request).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{result}");
        assert!(
            result["error"]["message"]
                .as_str()
                .unwrap()
                .contains("--max-decision-media-bytes")
        );
        for images in [
            json!([white, white]),
            json!([white, white, white, white]),
            json!(["http://127.0.0.1:1/no-fetch", white, white]),
            json!(["data:image/png;base64,AA==", white, white]),
        ] {
            let mut request = body();
            request["images"] = images;
            let (status, result) = post(router.clone(), request).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
            assert!(
                result["error"]["message"].as_str().unwrap().len() > 30,
                "{result}"
            );
        }
        // A rejected request must not consume request-local media quota or poison the model.
        let mut request = body();
        request["files"] = json!([white, white, white]);
        let (status, result) = post(router, request).await;
        assert_eq!(status, StatusCode::OK, "{result}");
    }
    #[tokio::test]
    async fn systemone_image_expansion_limit_is_an_actionable_client_error() {
        let tokenizer =
            onnx_genai_model_io::Tokenizer::from_file(root().join("tokenizer.json")).unwrap();
        let count = tokenizer
            .inner()
            .encode("\"hello\" the", true)
            .unwrap()
            .get_attention_mask()
            .iter()
            .filter(|x| **x != 0)
            .count();
        let config = ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            max_decision_input_tokens: std::num::NonZeroUsize::new(count).unwrap(),
            ..Default::default()
        };
        let router =
            app(
                AppState::load_with_config(&root(), Some("vision-decisions".into()), config)
                    .unwrap(),
            );
        let mut request = body();
        let white = uri("white.png");
        request["files"] = json!([white, white, white]);
        let (status, result) = post(router, request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
        assert!(
            result["error"]["message"]
                .as_str()
                .unwrap()
                .contains("including media, exceeding"),
            "{result}"
        );
    }
}

mod systemone_audio {
    use super::*;
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decision_audio")
    }
    fn audio(samples: usize, tone: bool) -> String {
        let values = (0..samples)
            .map(|i| {
                if tone {
                    (i as f32 * 0.19).sin() * 0.5
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        STANDARD.encode(onnx_genai_preprocess::audio::encode_wav_pcm16(&values, 16000, 1).unwrap())
    }
    fn image() -> String {
        format!(
            "data:image/png;base64,{}",
            STANDARD.encode(std::fs::read(root().join("white.png")).unwrap())
        )
    }
    fn router(limit: usize) -> axum::Router {
        app(AppState::load_with_config(
            &root(),
            Some("audio-decisions".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_decision_media_bytes: std::num::NonZeroUsize::new(limit).unwrap(),
                ..Default::default()
            },
        )
        .unwrap())
    }
    fn body() -> Value {
        json!({"state":"hello","files":[image(),format!("data:audio/wav;base64,{}",audio(1600,false))],"questions":{"route":{"instructions":{"type":"input_audio","input_audio":{"data":audio(3200,false)}},"criteria":{"a":"first","b":"second"}}}})
    }
    async fn post(router: axum::Router, body: Value) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        (response.status(), json_body(response).await)
    }
    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn systemone_audio_files_alias_executes_native_media_and_preserves_budget() {
        let native_server = |limit| {
            app(AppState::load_with_config(
                &root(),
                Some("audio-decisions".into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    max_decision_media_bytes: std::num::NonZeroUsize::new(limit).unwrap(),
                    engine_config: onnx_genai_engine::EngineConfig {
                        decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                        native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap())
        };
        let canonical = body();
        let media = canonical["files"].as_array().unwrap().clone();
        let server = native_server(1024 * 1024);
        let (status, expected) = post(server.clone(), canonical.clone()).await;
        assert_eq!(status, StatusCode::OK, "{expected}");
        for (files, images, audio) in [
            (vec![], vec![], media.clone()),
            (vec![media[0].clone()], vec![], vec![media[1].clone()]),
            (vec![], vec![media[0].clone()], vec![media[1].clone()]),
        ] {
            let mut request = canonical.clone();
            request["files"] = json!(files);
            request["images"] = json!(images);
            request["audio"] = json!(audio);
            let (status, actual) = post(server.clone(), request).await;
            assert_eq!(status, StatusCode::OK, "{actual}");
            assert_eq!(actual, expected);
        }
        let mut request = canonical;
        request.as_object_mut().unwrap().remove("files");
        request["audio"] = json!(media);
        let (status, error) = post(native_server(1), request.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        request["audio"] = json!(["https://example.invalid/audio.wav"]);
        let (status, error) = post(server, request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("audio[0]"),
            "{error}"
        );
    }
    #[tokio::test]
    async fn systemone_mp3_state_and_spoken_questions_execute_native_audio_preprocessing() {
        let mp3 = include_bytes!("../../../../tests/fixtures/audio/stereo-tone.mp3");
        let decoded = onnx_genai_preprocess::audio::decode_audio(
            mp3,
            onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
        )
        .unwrap();
        let wav = onnx_genai_preprocess::audio::encode_wav_pcm16(
            &decoded.samples,
            decoded.sample_rate,
            1,
        )
        .unwrap();
        let router = router(1024 * 1024);
        let mut results = Vec::new();
        for (mime, bytes) in [
            ("audio/mpeg", mp3.as_slice()),
            ("audio/wav", wav.as_slice()),
        ] {
            let mut request = body();
            request["files"][1] = json!(format!("data:{mime};base64,{}", STANDARD.encode(bytes)));
            request["questions"]["route"]["instructions"]["input_audio"]["data"] =
                json!(STANDARD.encode(bytes));
            let (status, result) = post(router.clone(), request).await;
            assert_eq!(status, StatusCode::OK, "{result}");
            results.push(result);
        }
        assert_eq!(results[0]["usage"], results[1]["usage"]);
        for key in ["a", "b"] {
            let a = results[0]["answers"]["route"]["probabilities"][key]
                .as_f64()
                .unwrap();
            let b = results[1]["answers"]["route"]["probabilities"][key]
                .as_f64()
                .unwrap();
            assert!((a - b).abs() < 0.001, "{key}: {a} vs {b}");
        }
    }
    #[tokio::test]
    async fn systemone_codec_matrix_preserves_state_and_spoken_question_results() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/audio/codec-matrix");
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(fixtures.join("manifest.json")).unwrap())
                .unwrap();
        let router = router(1024 * 1024);
        for case in manifest["cases"].as_array().unwrap() {
            let file = case["file"].as_str().unwrap();
            let bytes = std::fs::read(fixtures.join(file)).unwrap();
            let decoded = onnx_genai_preprocess::audio::decode_audio(
                &bytes,
                onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
            )
            .unwrap();
            let reference = onnx_genai_preprocess::audio::encode_wav_f32(
                &decoded.samples,
                decoded.sample_rate,
                1,
            )
            .unwrap();
            let mut results = Vec::new();
            for bytes in [&bytes, &reference] {
                let mut request = body();
                request["files"][1] = json!(format!(
                    "data:audio/{};base64,{}",
                    case["codec"].as_str().unwrap(),
                    STANDARD.encode(bytes)
                ));
                request["questions"]["route"]["instructions"]["input_audio"]["data"] =
                    json!(STANDARD.encode(bytes));
                let (status, result) = post(router.clone(), request).await;
                assert_eq!(status, StatusCode::OK, "{file}: {result}");
                results.push(result);
            }
            assert_eq!(results[0], results[1], "{file}");
        }
    }
    #[tokio::test]
    async fn systemone_audio_spoken_questions_are_independent_and_usage_is_actual() {
        let router = router(1024 * 1024);
        let request = body();
        let (status, one) = post(router.clone(), request.clone()).await;
        assert_eq!(status, StatusCode::OK, "{one}");
        let mut multiple = request;
        multiple["questions"]["other"] = multiple["questions"]["route"].clone();
        multiple["questions"]["other"]["instructions"]["input_audio"] =
            json!({"url":format!("data:audio/wav;base64,{}",audio(3200,true))});
        let (status, two) = post(router.clone(), multiple).await;
        assert_eq!(status, StatusCode::OK, "{two}");
        assert_eq!(two["answers"]["route"], one["answers"]["route"]);
        assert_ne!(
            two["answers"]["other"]["probabilities"],
            one["answers"]["route"]["probabilities"]
        );
        assert_eq!(
            two["usage"]["input_tokens"].as_u64().unwrap(),
            2 * one["usage"]["input_tokens"].as_u64().unwrap()
        );
        assert_eq!(two["usage"]["output_tokens"], 0);
        let mut longer = body();
        longer["questions"]["route"]["instructions"]["input_audio"]["data"] =
            json!(audio(4800, false));
        let (status, result) = post(router.clone(), longer).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(
            result["usage"]["input_tokens"].as_u64().unwrap(),
            one["usage"]["input_tokens"].as_u64().unwrap() + 10
        );
        let response = router
            .oneshot(
                Request::builder()
                    .uri("/props")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let props = json_body(response).await;
        assert_eq!(
            props["nxrt_capabilities"]["decision_media_order"],
            json!(["image", "audio"])
        );
        assert_eq!(
            props["nxrt_capabilities"]["decision_spoken_instructions"],
            true
        );
    }
    #[tokio::test]
    async fn systemone_audio_chat_parts_preserve_state_and_media_order() {
        let router = router(1024 * 1024);
        for wrapped in [false, true] {
            let messages = json!([{"role":"user","content":[{"type":"text","text":"hello"}]}]);
            let state = if wrapped {
                json!({"messages":messages,"extra":17})
            } else {
                messages
            };
            let mut direct = body();
            direct["state"] = state.clone();
            let (status, expected) = post(router.clone(), direct).await;
            assert_eq!(status, StatusCode::OK, "{expected}");
            let mut embedded = body();
            embedded["state"] = state;
            embedded["files"] = json!([]);
            let content = if wrapped {
                &mut embedded["state"]["messages"][0]["content"]
            } else {
                &mut embedded["state"][0]["content"]
            };
            content.as_array_mut().unwrap().extend([
                json!({"type":"image_url","image_url":{"url":image()}}),
                json!({"type":"input_audio","input_audio":{"data":audio(1600,false)}}),
            ]);
            let (status, result) = post(router.clone(), embedded).await;
            assert_eq!(status, StatusCode::OK, "{result}");
            assert_eq!(result, expected);
        }
    }
    #[tokio::test]
    async fn systemone_audio_rejects_invalid_media_and_shares_request_budget() {
        let router = router(1024 * 1024);
        for (mutation, diagnostic) in [
            (0, "order"),
            (1, "questions.route"),
            (2, "questions.route"),
            (3, "questions.route"),
            (4, "supported encoded audio"),
            (5, "omits required"),
        ] {
            let mut request = body();
            match mutation {
                0 => request["files"].as_array_mut().unwrap().swap(0, 1),
                1 => request["questions"]["route"]["instructions"] = json!("text"),
                2 => {
                    request["questions"]["route"]["instructions"]["input_audio"] =
                        json!({"url":"http://127.0.0.1:1/no-fetch"})
                }
                3 => {
                    request["questions"]["route"]["instructions"]["input_audio"] =
                        json!({"data":null,"url":audio(3200,false)})
                }
                4 => {
                    request["questions"]["route"]["instructions"]["input_audio"] =
                        json!({"data":"AA=="})
                }
                5 => request["files"] = json!([image()]),
                _ => unreachable!(),
            }
            let (status, result) = post(router.clone(), request).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "case {mutation}: {result}");
            assert!(
                result["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(diagnostic),
                "case {mutation}: {result}"
            );
        }
        // Identical references share encoded allocations across state and questions.
        let image_bytes = std::fs::read(root().join("white.png")).unwrap().len();
        let wav_bytes = STANDARD.decode(audio(1600, false)).unwrap().len();
        let limited = self::router(image_bytes + wav_bytes);
        let mut request = body();
        request["questions"]["route"]["instructions"]["input_audio"]["data"] =
            json!(audio(1600, false));
        // Use the same representation as state so cache identity is exact.
        request["questions"]["route"]["instructions"]["input_audio"]["data"] =
            request["files"][1].clone();
        let (status, result) = post(limited.clone(), request.clone()).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        request["questions"]["route"]["instructions"]["input_audio"]["data"] =
            json!(audio(1600, true));
        let (status, result) = post(limited, request).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{result}");
        assert!(
            result["error"]["message"]
                .as_str()
                .unwrap()
                .contains("--max-decision-media-bytes"),
            "{result}"
        );
    }
}
