use super::*;

mod llama_compat {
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
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    fn startup_constraint_fixture() -> tempfile::TempDir {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        copy_tree(&source, scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        for (id, text) in [(5, "\"world\""), (6, "\"hello\""), (7, "{}")] {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(id))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            vocab.insert(text.into(), json!(id));
        }
        // GBNF consumes actual bytes; declare the lossless decoder contract
        // used by the dedicated gbnf_wire fixture rather than guessing pieces.
        tokenizer["decoder"] = json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false});
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        scratch
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn preset_output_defaults_isolate_real_native_models_and_protocol_presence() {
        let scratch = startup_constraint_fixture();
        let parsed = crate::model_preset::ModelPresets::parse(
            std::path::Path::new("two-model-policy.ini"),
            br#"[*]
grammar=root ::= "\"world\""
[WORLD]
json-schema={"const":"world"}
[HELLO]
grammar=root ::= "\"hello\""
"#,
        )
        .unwrap();
        let specs = ["WORLD", "HELLO"]
            .into_iter()
            .map(|id| crate::ModelSpec {
                id: id.into(),
                path: std::sync::Arc::from(scratch.path()),
                package_variant: None,
                eager: true,
                warmup: false,
                preset: Some(
                    crate::ModelPresetRuntime::resolve(
                        &parsed.layered(id, &Default::default()).unwrap(),
                    )
                    .unwrap(),
                ),
            })
            .collect();
        let router = app(AppState::load_from_specs(
            specs,
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                // The actual resolved per-model policy must beat this fallback.
                output_constraint: Some(
                    crate::OutputConstraintDefault::json_schema(r#"{"const":"fallback"}"#).unwrap(),
                ),
                engine_config: onnx_genai_engine::EngineConfig {
                    decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap());
        for (model, word) in [("WORLD", "world"), ("HELLO", "hello")] {
            let (status, props) = call(
                router.clone(),
                "GET",
                &format!("/props?model={model}"),
                Value::Null,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{props}");
            if model == "WORLD" {
                assert_eq!(
                    props["default_generation_settings"]["params"]["json_schema"],
                    json!({"const":word})
                );
            } else {
                assert_eq!(
                    props["default_generation_settings"]["params"]["grammar"],
                    json!(r#"root ::= "\"hello\"""#)
                );
            }
            for (endpoint, payload, pointer) in [
                ("/completion", json!({"prompt":"hello"}), "/content"),
                (
                    "/v1/completions",
                    json!({"prompt":"hello"}),
                    "/choices/0/text",
                ),
                (
                    "/v1/chat/completions",
                    json!({"messages":[{"role":"user","content":"hello"}]}),
                    "/choices/0/message/content",
                ),
                (
                    "/v1/responses",
                    json!({"input":"hello"}),
                    "/output/0/content/0/text",
                ),
                (
                    "/v1/messages",
                    json!({"messages":[{"role":"user","content":"hello"}]}),
                    "/content/0/text",
                ),
            ] {
                let mut body = payload;
                body["model"] = json!(model);
                body["max_tokens"] = json!(1);
                body["temperature"] = json!(0);
                body["logit_bias"] = json!({"5":1000,"6":2000,"3":3000,"7":4000});
                let (status, result) = call(router.clone(), "POST", endpoint, body.clone()).await;
                assert_eq!(status, StatusCode::OK, "{model}/{endpoint}: {result}");
                assert_eq!(
                    result.pointer(pointer),
                    Some(&json!(format!("\"{word}\""))),
                    "{model}/{endpoint}: {result}"
                );
                let mut override_body = body.clone();
                override_body["json_schema"] =
                    json!({"const":if word=="world"{"hello"}else{"world"}});
                let (status, result) = call(router.clone(), "POST", endpoint, override_body).await;
                assert_eq!(status, StatusCode::OK, "{result}");
                assert_eq!(
                    result.pointer(pointer),
                    Some(&json!(format!(
                        "\"{}\"",
                        if word == "world" { "hello" } else { "world" }
                    ))),
                    "{result}"
                );
                let mut empty = body.clone();
                empty["grammar"] = json!("");
                let (status, result) = call(router.clone(), "POST", endpoint, empty).await;
                assert_eq!(status, StatusCode::OK, "{result}");
                assert_eq!(
                    result.pointer(pointer),
                    Some(&json!(format!("\"{word}\""))),
                    "{result}"
                );
                for (field, value) in [
                    ("grammar", Value::Null),
                    ("json_schema", Value::Null),
                    ("response_format", json!({"type":"text"})),
                ] {
                    let mut controlled = body.clone();
                    controlled[field] = value;
                    let (status, result) = call(router.clone(), "POST", endpoint, controlled).await;
                    assert_eq!(
                        status,
                        StatusCode::OK,
                        "{model}/{endpoint}/{field}: {result}"
                    );
                    let native = matches!(endpoint, "/completion" | "/v1/completions");
                    let expected = if field == "json_schema" && native
                        || field == "response_format" && !native && model == "WORLD"
                    {
                        "{}".to_owned()
                    } else {
                        format!("\"{word}\"")
                    };
                    assert_eq!(
                        result.pointer(pointer),
                        Some(&json!(expected)),
                        "{model}/{endpoint}/{field}: {result}"
                    );
                }
                let mut invalid = body.clone();
                invalid["grammar"] = json!("root ::= ?");
                invalid["stream"] = json!(true);
                let (status, result) = call(router.clone(), "POST", endpoint, invalid).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{endpoint}: {result}");
                // A failed explicit override must not change either model's
                // owner or poison the next real admitted streaming request.
                body["stream"] = json!(true);
                body["timings_per_token"] = json!(true);
                let response = router
                    .clone()
                    .oneshot(
                        Request::post(endpoint)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK, "{endpoint}");
                let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                let events = sse_json_events(&bytes);
                assert!(
                    events.iter().all(|e| e.get("error").is_none()),
                    "{events:?}"
                );
                let content = events
                    .iter()
                    .filter_map(|e| match endpoint {
                        "/completion" => e["content"].as_str(),
                        "/v1/completions" => e["choices"][0]["text"].as_str(),
                        "/v1/chat/completions" => e["choices"][0]["delta"]["content"].as_str(),
                        "/v1/responses" if e["type"] == "response.output_text.delta" => {
                            e["delta"].as_str()
                        }
                        "/v1/messages" if e["type"] == "content_block_delta" => {
                            e["delta"]["text"].as_str()
                        }
                        _ => None,
                    })
                    .collect::<String>();
                assert_eq!(
                    content,
                    format!("\"{word}\""),
                    "{model}/{endpoint}: {events:?}"
                );
            }
        }
        for value in [json!(1), Value::Null, json!({})] {
            let (status, result) = call(
                router.clone(),
                "POST",
                "/v1/chat/completions",
                json!({"model":value,"messages":[{"role":"user","content":"hello"}]}),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
            assert!(result.to_string().contains("model"));
        }
    }

    #[tokio::test]
    async fn startup_schema_constrains_real_generation_and_explicit_requests_override_it() {
        let scratch = startup_constraint_fixture();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("startup-schema".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                output_constraint: Some(
                    crate::OutputConstraintDefault::json_schema(r#"{"const":"world"}"#).unwrap(),
                ),
                ..Default::default()
            },
        )
        .unwrap());
        let (status, props) = call(router.clone(), "GET", "/props", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{props}");
        assert_eq!(
            props["default_generation_settings"]["params"]["json_schema"],
            json!({"const":"world"})
        );
        for (endpoint, payload, content_path) in [
            (
                "/v1/chat/completions",
                json!({"messages":[{"role":"user","content":"hello"}]}),
                "/choices/0/message/content",
            ),
            (
                "/v1/completions",
                json!({"prompt":"hello"}),
                "/choices/0/text",
            ),
            ("/completion", json!({"prompt":"hello"}), "/content"),
            (
                "/v1/responses",
                json!({"input":"hello"}),
                "/output/0/content/0/text",
            ),
            (
                "/v1/messages",
                json!({"messages":[{"role":"user","content":"hello"}]}),
                "/content/0/text",
            ),
        ] {
            let mut body = payload;
            body["max_tokens"] = json!(1);
            body["temperature"] = json!(0);
            body["logit_bias"] = json!({"5":1000,"6":2000,"3":3000,"7":4000});
            let (status, result) = call(router.clone(), "POST", endpoint, body.clone()).await;
            assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
            assert_eq!(
                result.pointer(content_path),
                Some(&json!("\"world\"")),
                "{endpoint}: {result}"
            );
            if endpoint == "/v1/messages" {
                assert_eq!(result["timings"]["predicted_n"], 1, "{result}");
                assert!(result["timings"]["predicted_ms"].as_f64().unwrap() > 0.0);
            } else if endpoint == "/v1/responses" {
                assert!(result.get("timings").is_none(), "{result}");
            }
            body["json_schema"] = json!({"const":"hello"});
            let (status, result) = call(router.clone(), "POST", endpoint, body.clone()).await;
            assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
            assert_eq!(
                result.pointer(content_path),
                Some(&json!("\"hello\"")),
                "{endpoint}: {result}"
            );
            body["json_schema"] = Value::Null;
            let (status, result) = call(router.clone(), "POST", endpoint, body.clone()).await;
            assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
            let expected = if matches!(endpoint, "/completion" | "/v1/completions") {
                "{}"
            } else {
                "\"world\""
            };
            assert_eq!(
                result.pointer(content_path),
                Some(&json!(expected)),
                "{endpoint}: {result}"
            );
            if matches!(endpoint, "/completion" | "/v1/completions") {
                body.as_object_mut().unwrap().remove("json_schema");
                for format in [
                    json!({"type":"json_object"}),
                    json!({"type":"json_schema","json_schema":{"name":"hello","schema":{"const":"hello"}}}),
                ] {
                    for grammar in [None, Some(json!(""))] {
                        let mut formatted = body.clone();
                        formatted["response_format"] = format.clone();
                        if let Some(grammar) = grammar {
                            formatted["grammar"] = grammar;
                        }
                        let (status, result) =
                            call(router.clone(), "POST", endpoint, formatted).await;
                        assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
                        assert_eq!(
                            result.pointer(content_path),
                            Some(&json!("\"world\"")),
                            "{endpoint}: {result}"
                        );
                    }
                }
                for grammar in ["", r#"root ::= "{}""#] {
                    body["grammar"] = json!(grammar);
                    body["json_schema"] = json!(false);
                    let (status, result) =
                        call(router.clone(), "POST", endpoint, body.clone()).await;
                    assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
                    let expected = if grammar.is_empty() {
                        "\"world\""
                    } else {
                        "{}"
                    };
                    assert_eq!(
                        result.pointer(content_path),
                        Some(&json!(expected)),
                        "{endpoint}: {result}"
                    );
                }
                body.as_object_mut().unwrap().remove("grammar");
            }
            body.as_object_mut().unwrap().remove("json_schema");
            body["stream"] = json!(true);
            body["timings_per_token"] = json!(true);
            let response = router
                .clone()
                .oneshot(
                    Request::post(endpoint)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{endpoint}");
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let events = sse_json_events(&bytes);
            assert!(
                events.iter().all(|event| event.get("error").is_none()),
                "{endpoint}: {events:?}"
            );
            let content = events
                .iter()
                .filter_map(|event| match endpoint {
                    "/completion" => event["content"].as_str(),
                    "/v1/completions" => event["choices"][0]["text"].as_str(),
                    "/v1/chat/completions" => event["choices"][0]["delta"]["content"].as_str(),
                    "/v1/responses" if event["type"] == "response.output_text.delta" => {
                        event["delta"].as_str()
                    }
                    "/v1/messages" if event["type"] == "content_block_delta" => {
                        event["delta"]["text"].as_str()
                    }
                    _ => None,
                })
                .collect::<String>();
            assert_eq!(content, "\"world\"", "{endpoint}: {events:?}");
            if matches!(endpoint, "/v1/messages" | "/v1/responses") {
                let terminal_type = if endpoint == "/v1/messages" {
                    "message_delta"
                } else {
                    "response.incomplete"
                };
                let terminal = events
                    .iter()
                    .find(|event| event["type"] == terminal_type)
                    .unwrap_or_else(|| panic!("{endpoint}: {events:?}"));
                assert_eq!(terminal["timings"]["predicted_n"], 1, "{terminal}");
                assert!(terminal["timings"]["predicted_ms"].as_f64().unwrap() > 0.0);
                if endpoint == "/v1/messages" {
                    let stop = events
                        .iter()
                        .find(|event| event["type"] == "message_stop")
                        .unwrap();
                    assert_eq!(stop, &json!({"type":"message_stop"}));
                } else {
                    assert!(terminal["response"].get("timings").is_none());
                    let partial = events
                        .iter()
                        .find(|event| event["type"] == "response.output_text.delta")
                        .unwrap();
                    assert_eq!(partial["timings"]["predicted_n"], 1, "{partial}");
                }
            }
        }
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("without-startup-constraint".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for (endpoint, content_path) in [
            ("/completion", "/content"),
            ("/v1/completions", "/choices/0/text"),
        ] {
            for (grammar, schema, expected) in [
                (None, Value::Null, "{}"),
                (Some(Value::Null), json!(false), "\"world\""),
                (Some(json!("")), json!(false), "\"world\""),
                (Some(json!(r#"root ::= "{}""#)), json!(false), "{}"),
            ] {
                let mut body = json!({"prompt":"hello","max_tokens":1,"temperature":0,"logit_bias":{"5":5000,"7":4000,"3":3000,"6":2000},"json_schema":schema});
                if let Some(grammar) = grammar {
                    body["grammar"] = grammar;
                }
                let (status, result) = call(router.clone(), "POST", endpoint, body).await;
                assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
                assert_eq!(
                    result.pointer(content_path),
                    Some(&json!(expected)),
                    "{endpoint}: {result}"
                );
            }
        }
    }

    #[tokio::test]
    async fn startup_deferred_lark_error_retains_file_origin_before_sse_and_allows_override_retry()
    {
        use clap::Parser;
        #[derive(Parser)]
        struct StartupCli {
            #[command(flatten)]
            serve: crate::cli_support::ServeArgs,
        }
        let scratch = startup_constraint_fixture();
        let grammar = scratch.path().join("bad-default.lark");
        std::fs::write(&grammar, "%llguidance\nstart: ?").unwrap();
        let cli = StartupCli::try_parse_from([
            std::ffi::OsString::from("test"),
            scratch.path().as_os_str().to_owned(),
            "--grammar-file".into(),
            grammar.as_os_str().to_owned(),
        ])
        .unwrap();
        let constraint = crate::startup_constraint_arg::resolve(&cli.serve).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("deferred-origin".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                output_constraint: constraint,
                ..Default::default()
            },
        )
        .unwrap());
        std::fs::remove_file(&grammar).unwrap();
        for (endpoint, payload, content_path) in [
            (
                "/v1/chat/completions",
                json!({"messages":[{"role":"user","content":"hello"}]}),
                "/choices/0/message/content",
            ),
            (
                "/v1/completions",
                json!({"prompt":"hello"}),
                "/choices/0/text",
            ),
            ("/completion", json!({"prompt":"hello"}), "/content"),
            (
                "/v1/responses",
                json!({"input":"hello"}),
                "/output/0/content/0/text",
            ),
            (
                "/v1/messages",
                json!({"messages":[{"role":"user","content":"hello"}]}),
                "/content/0/text",
            ),
        ] {
            let mut body = payload;
            body["max_tokens"] = json!(1);
            body["temperature"] = json!(0);
            body["logit_bias"] = json!({"5":5000,"7":4000,"3":3000});
            for stream in [false, true] {
                body["stream"] = json!(stream);
                let response = router
                    .clone()
                    .oneshot(
                        Request::post(endpoint)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{endpoint}");
                assert!(
                    response.headers()[header::CONTENT_TYPE]
                        .to_str()
                        .unwrap()
                        .starts_with("application/json"),
                    "{endpoint}"
                );
                let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                let error: Value = serde_json::from_slice(&bytes).unwrap();
                let message = error["error"]["message"].as_str().unwrap();
                assert!(
                    message.contains("--grammar-file") && message.contains("bad-default.lark"),
                    "{endpoint}: {error}"
                );
                assert_eq!(
                    message.matches("selected startup constraint").count(),
                    1,
                    "{endpoint}: {error}"
                );
            }
            body["stream"] = json!(false);
            body["grammar"] = json!(r#"root ::= "{}""#);
            let (status, result) = call(router.clone(), "POST", endpoint, body).await;
            assert_eq!(status, StatusCode::OK, "{endpoint}: {result}");
            assert_eq!(
                result.pointer(content_path),
                Some(&json!("{}")),
                "{endpoint}: {result}"
            );
        }
    }

    #[tokio::test]
    async fn model_props_source_path_is_independent_of_alias_and_router_selection() {
        let router = app(two_model_state());
        let (status, router_props) = call(router.clone(), "GET", "/props", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(router_props["role"], "router");
        assert!(router_props.get("model_path").is_none());
        let expected =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for alias in ["model-a", "model-b"] {
            let (status, props) = call(
                router.clone(),
                "GET",
                &format!("/props?model={alias}&autoload=false"),
                Value::Null,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{props}");
            assert_eq!(props["model_alias"], alias);
            assert_eq!(props["model_path"], expected.to_string_lossy().as_ref());
        }
    }

    #[tokio::test]
    async fn discovery_and_properties_describe_the_admitted_model() {
        let state = tiny_state();
        let handle = state.registry.lookup_loaded("").unwrap().unwrap();
        handle
            .last_request_at
            .store(42, std::sync::atomic::Ordering::Relaxed);
        let router = app(state);
        for path in ["/health", "/v1/health"] {
            let (status, body) = call(router.clone(), "GET", path, Value::Null).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(body["status"], "ok");
        }
        let (_, models) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(models["data"][0]["id"], "tiny-llm");
        let (status, props) =
            call(router.clone(), "GET", "/props?autoload=false", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(props["role"], "model");
        assert_eq!(props["model_alias"], "tiny-llm");
        assert_eq!(
            props["model_path"],
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-llm")
                .to_string_lossy()
                .as_ref()
        );
        assert_eq!(props["modalities"]["vision"], false);
        assert!(props["chat_template"].is_string());
        assert_eq!(
            props["endpoint_slots"],
            handle.engine.native_slots.iter().any(Option::is_some)
        );
        assert_eq!(
            handle
                .last_request_at
                .load(std::sync::atomic::Ordering::Relaxed),
            42,
            "metadata polling must not refresh the model's LRU inference timestamp"
        );
        let (status, error) = call(
            router,
            "GET",
            "/props?model=missing&autoload=false",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("missing")
        );
    }

    #[tokio::test]
    async fn tokenizer_round_trip_and_invalid_ids_are_explicit() {
        let router = app(tiny_state());
        let (status, encoded) = call(
            router.clone(),
            "POST",
            "/tokenize",
            json!({"content": "hello", "add_special": false}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (_, decoded) = call(
            router.clone(),
            "POST",
            "/detokenize",
            json!({"tokens": encoded["tokens"]}),
        )
        .await;
        assert_eq!(decoded["content"], "hello");
        let (_, pieces) = call(
            router.clone(),
            "POST",
            "/tokenize",
            json!({"content": "hello", "with_pieces": true}),
        )
        .await;
        assert!(pieces["tokens"][0]["id"].is_number());
        assert!(pieces["tokens"][0]["piece"].is_string());
        let (status, error) = call(
            router,
            "POST",
            "/detokenize",
            json!({"tokens": [4294967295_u32]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("4294967295")
        );
    }

    #[tokio::test]
    async fn named_templates_drive_props_prompt_counts_and_real_tool_generation() {
        let base = "ordinary";
        let tool = "assistant {{ tools[0].function.name }}";
        for format in ["list", "map", "files"] {
            let scratch = tempfile::tempdir().unwrap();
            let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-tool-call");
            for entry in std::fs::read_dir(source).unwrap() {
                let entry = entry.unwrap();
                if entry.file_type().unwrap().is_file() {
                    std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
                }
            }
            let config = match format {
                "list" => {
                    json!({"chat_template":[{"name":"default","template":base},{"name":"tool_use","template":tool}]})
                }
                "map" => json!({"chat_template":{"default":base,"tool_use":tool}}),
                _ => {
                    std::fs::write(scratch.path().join("chat_template.jinja"), base).unwrap();
                    std::fs::create_dir(scratch.path().join("chat_templates")).unwrap();
                    std::fs::write(scratch.path().join("chat_templates/tool_use.jinja"), tool)
                        .unwrap();
                    json!({"chat_template":"ignored config source"})
                }
            };
            std::fs::write(
                scratch.path().join("tokenizer_config.json"),
                config.to_string(),
            )
            .unwrap();
            let router = app(AppState::load_with_config(
                scratch.path(),
                Some("named-tools".into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    ..Default::default()
                },
            )
            .unwrap());
            let (status, props) = call(router.clone(), "GET", "/props", Value::Null).await;
            assert_eq!(status, StatusCode::OK, "{props}");
            assert_eq!(props["chat_template"], base);
            assert_eq!(props["chat_template_tool_use"], tool);
            for has_tools in [false, true] {
                let mut body = json!({"messages":[{"role":"user","content":"ordinary"}],"max_tokens":1,"temperature":0});
                if has_tools {
                    body["tools"] = json!([{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]);
                    body["logit_bias"] = json!({"5":1000});
                } else {
                    body["tools"] = json!([]);
                    body["logit_bias"] = json!({"7":1000});
                }
                let (status, prompt) =
                    call(router.clone(), "POST", "/apply-template", body.clone()).await;
                assert_eq!(status, StatusCode::OK, "{prompt}");
                assert_eq!(
                    prompt["prompt"],
                    if has_tools { "assistant weather" } else { base }
                );
                let (status, count) = call(
                    router.clone(),
                    "POST",
                    "/v1/chat/completions/input_tokens",
                    body.clone(),
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{count}");
                assert_eq!(count["input_tokens"], if has_tools { 2 } else { 1 });
                let (status, result) =
                    call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
                assert_eq!(status, StatusCode::OK, "{format}: {result}");
                assert_eq!(result["usage"]["prompt_tokens"], count["input_tokens"]);
                assert_eq!(result["usage"]["completion_tokens"], 1);
                if has_tools {
                    assert_eq!(
                        result["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
                        "weather",
                        "{result}"
                    );
                    body["stream"] = json!(true);
                    body["stream_options"] = json!({"include_usage":true});
                    let response = router
                        .clone()
                        .oneshot(
                            Request::builder()
                                .method("POST")
                                .uri("/v1/chat/completions")
                                .header(header::CONTENT_TYPE, "application/json")
                                .body(Body::from(body.to_string()))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(response.status(), StatusCode::OK);
                    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                    let events = sse_json_events(&bytes);
                    assert!(
                        !events.iter().any(|event| event.get("error").is_some()),
                        "{events:?}"
                    );
                    assert!(events.iter().any(|event|event["choices"][0]["delta"]["tool_calls"][0]["function"]["name"]=="weather"),"{events:?}");
                    assert!(
                        events
                            .iter()
                            .all(|event| event["choices"][0]["delta"]["content"]
                                .as_str()
                                .is_none_or(str::is_empty)),
                        "{events:?}"
                    );
                    assert!(
                        events
                            .iter()
                            .any(|event| event["usage"]["prompt_tokens"] == 2
                                && event["usage"]["completion_tokens"] == 1),
                        "{events:?}"
                    );
                } else {
                    assert_eq!(
                        result["choices"][0]["message"]["content"], "Results accepted.",
                        "{result}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn template_endpoint_renders_model_template_and_protects_structural_variables() {
        let router = app(tiny_state());
        let (status, result) = call(
            router.clone(),
            "POST",
            "/apply-template",
            json!({
                "messages": [{"role": "user", "content": "hello"}], "add_generation_prompt": true
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let request: ChatCompletionRequest =
            serde_json::from_value(json!({"messages": [{"role": "user", "content": "hello"}]}))
                .unwrap();
        let expected = crate::request_builder::build_prompt(&request).unwrap();
        assert_eq!(result["prompt"], expected);
        let (status, error) = call(router, "POST", "/apply-template", json!({
            "messages": [{"role": "user", "content": "hello"}], "chat_template_kwargs": {"messages": []}
        })).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("reserved")
        );
    }

    #[tokio::test]
    async fn assistant_continuation_uses_the_same_prompt_for_template_count_and_generation() {
        let router = app(tiny_state());
        let mut body = json!({"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"world"}],"continue_final_message":true,"add_generation_prompt":false,"max_tokens":2,"temperature":0});
        let (status, rendered) =
            call(router.clone(), "POST", "/apply-template", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{rendered}");
        assert_eq!(rendered["prompt"], "<|user|>\nhello\n<|assistant|>\nworld");
        body["continue_final_message"] = json!("content");
        let (status, count) = call(
            router.clone(),
            "POST",
            "/v1/chat/completions/input_tokens",
            body.clone(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{count}");
        let (status, generated) =
            call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{generated}");
        assert_eq!(generated["usage"]["prompt_tokens"], count["input_tokens"]);
        body["stream"] = json!(true);
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(
            std::str::from_utf8(&bytes)
                .unwrap()
                .ends_with("data: [DONE]\n\n")
        );
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("x-session-id", "continuation-prefix")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let error: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("session"),
            "{error}"
        );
        for (field, value, expected) in [
            (
                "continue_final_message",
                json!("reasoning_content"),
                "requires nonempty final assistant reasoning_content",
            ),
            ("continue_final_message", json!("auto"), "must be null"),
            ("continue_final_message", json!(1), "must be null"),
            (
                "messages",
                json!([{"role":"user","content":"hello"}]),
                "final assistant",
            ),
            (
                "messages",
                json!([{"role":"assistant","content":"world","tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]}]),
                "tool_calls",
            ),
            (
                "messages",
                json!([{"role":"assistant","content":"","reasoning_content":"unfinished"}]),
                "content requires nonempty final assistant content",
            ),
        ] {
            let mut invalid = body.clone();
            invalid[field] = value;
            let (status, error) =
                call(router.clone(), "POST", "/v1/chat/completions", invalid).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(expected),
                "{error}"
            );
        }
        let mut unsupported = body.clone();
        unsupported["continue_final_message"] = json!(true);
        unsupported["messages"] = json!([{"role":"assistant","reasoning_content":"unfinished"}]);
        let (status, error) = call(router, "POST", "/v1/chat/completions", unsupported).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("requires a declared response_template"),
            "{error}"
        );
    }

    #[test]
    fn continuation_public_request_builders_enforce_the_same_mode_validation() {
        let mut request: ChatCompletionRequest = serde_json::from_value(json!({
            "messages":[{"role":"assistant","content":"world"}],
            "continue_final_message":"content","add_generation_prompt":false
        }))
        .unwrap();
        let generated = build_generate_request(&request, &fixture_tokenizer()).unwrap();
        assert!(
            matches!(generated.prompt,onnx_genai_engine::GeneratePrompt::Text(ref text) if text=="<|assistant|>\nworld")
        );
        request.add_generation_prompt = true;
        let generated = build_generate_request(&request, &fixture_tokenizer()).unwrap();
        assert!(
            matches!(generated.prompt,onnx_genai_engine::GeneratePrompt::Text(ref text) if text=="<|assistant|>\nworld")
        );
        request.continue_final_message = crate::api::ChatContinuation::Reasoning;
        request.messages.last_mut().unwrap().reasoning_content = Some("unfinished".into());
        assert!(
            build_generate_request(&request, &fixture_tokenizer())
                .unwrap_err()
                .to_string()
                .contains("requires a declared response_template")
        );
    }

    #[tokio::test]
    async fn reasoning_continuation_resumes_declared_channel_without_echoing_prefill() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
        }
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        let old = vocab
            .iter()
            .find(|(_, id)| id.as_u64() == Some(22))
            .unwrap()
            .0
            .clone();
        vocab.remove(&old);
        vocab.insert("new[/r]{\"n\":1}".into(), json!(22));
        let old = vocab
            .iter()
            .find(|(_, id)| id.as_u64() == Some(23))
            .unwrap()
            .0
            .clone();
        vocab.remove(&old);
        vocab.insert("new[/r]{\"n\":2}".into(), json!(23));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        std::fs::write(scratch.path().join("tokenizer_config.json"),json!({
            "chat_template":"{% for m in messages %}[assistant][r]{{ m.reasoning_content }}[/r]{{ m.content }}[end]{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}",
            "response_template":{"start_anchor":"[assistant]","fields":{
                "reasoning_content":{"open":"[r]","close":"[/r]","content":"text"},"content":{"content":"text"}
            }}
        }).to_string()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("reasoning-prefill".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for format in [
            serde_json::Value::Null,
            json!({"type":"json_object"}),
            json!({"type":"json_schema","json_schema":{"name":"n","schema":{"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false}}}),
        ] {
            for (mode, content) in [
                (json!("reasoning_content"), Some("discarded")),
                (json!(true), None),
            ] {
                let mut message = json!({"role":"assistant","reasoning_content":"old "});
                if let Some(content) = content {
                    message["content"] = json!(content);
                }
                // An explicit continuation overrides even the default true generation-prompt flag.
                let mut body = json!({"messages":[message],"continue_final_message":mode,"max_tokens":1,"temperature":0,"logit_bias":{"22":1000}});
                if !format.is_null() {
                    body["response_format"] = format.clone();
                    if format["type"] == "json_schema" {
                        // The invalid value has the highest score and must be masked.
                        body["logit_bias"]["23"] = json!(2000);
                    }
                }
                let (status, prompt) =
                    call(router.clone(), "POST", "/apply-template", body.clone()).await;
                assert_eq!(status, StatusCode::OK, "{prompt}");
                assert_eq!(prompt["prompt"], "[assistant][r]old ");
                let (status, count) = call(
                    router.clone(),
                    "POST",
                    "/v1/chat/completions/input_tokens",
                    body.clone(),
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{count}");
                for logprobs in [false, true] {
                    let mut request = body.clone();
                    request["logprobs"] = json!(logprobs);
                    let (status, result) = call(
                        router.clone(),
                        "POST",
                        "/v1/chat/completions",
                        request.clone(),
                    )
                    .await;
                    assert_eq!(status, StatusCode::OK, "{result}");
                    assert_eq!(
                        result["choices"][0]["message"]["reasoning_content"], "new",
                        "{result}"
                    );
                    assert_eq!(
                        result["choices"][0]["message"]["content"], "{\"n\":1}",
                        "{result}"
                    );
                    assert_eq!(result["usage"]["completion_tokens"], 1);
                    assert_eq!(result["usage"]["prompt_tokens"], count["input_tokens"]);
                    request["stream"] = json!(true);
                    let response = router
                        .clone()
                        .oneshot(
                            Request::builder()
                                .method("POST")
                                .uri("/v1/chat/completions")
                                .header(header::CONTENT_TYPE, "application/json")
                                .body(Body::from(request.to_string()))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(response.status(), StatusCode::OK);
                    let events =
                        sse_json_events(&to_bytes(response.into_body(), usize::MAX).await.unwrap());
                    assert!(
                        !events.iter().any(|event| event.get("error").is_some()),
                        "{events:?}"
                    );
                    let reasoning = events
                        .iter()
                        .filter_map(|event| {
                            event["choices"][0]["delta"]["reasoning_content"].as_str()
                        })
                        .collect::<String>();
                    let content = events
                        .iter()
                        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                        .collect::<String>();
                    assert_eq!(reasoning, "new", "{events:?}");
                    assert_eq!(content, "{\"n\":1}", "{events:?}");
                }
                let mut invalid = body.clone();
                invalid["messages"][0]["reasoning_content"] = json!("old[/r]");
                let (status, error) =
                    call(router.clone(), "POST", "/v1/chat/completions", invalid).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
                assert!(
                    error["error"]["message"]
                        .as_str()
                        .unwrap()
                        .contains("leave response_template field"),
                    "{error}"
                );
            }
        }
        // Capability rejection must precede SSE headers and model execution.
        let config_path = scratch.path().join("tokenizer_config.json");
        let mut config: Value =
            serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
        config["response_template"]["fields"]["reasoning_content"]
            .as_object_mut()
            .unwrap()
            .remove("close");
        config["response_template"]["fields"]["reasoning_content"]["close_pattern"] =
            json!(r"\[/r\]");
        // The same real model must admit regex-framed reasoning+schema output.
        config["response_template"]["fields"]["reasoning_content"]["close_pattern"] =
            json!(r"\[/r\]\s*");
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let regex_router = app(AppState::load_with_config(
            scratch.path(),
            Some("regex-reasoning".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for stream in [false, true] {
            let body = json!({"messages":[{"role":"assistant","reasoning_content":"old ","content":"discarded"}],
                "continue_final_message":"reasoning_content","response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false}}},
                "stream":stream,"logprobs":true,"max_tokens":1,"temperature":0,"logit_bias":{"22":1000,"23":2000}});
            if stream {
                let response = regex_router
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/chat/completions")
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                let events =
                    sse_json_events(&to_bytes(response.into_body(), usize::MAX).await.unwrap());
                assert!(
                    !events.iter().any(|event| event.get("error").is_some()),
                    "{events:?}"
                );
                assert_eq!(
                    events
                        .iter()
                        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                        .collect::<String>(),
                    r#"{"n":1}"#
                );
                assert_eq!(
                    events
                        .iter()
                        .filter_map(
                            |event| event["choices"][0]["delta"]["reasoning_content"].as_str()
                        )
                        .collect::<String>(),
                    "new"
                );
            } else {
                let (status, result) =
                    call(regex_router.clone(), "POST", "/v1/chat/completions", body).await;
                assert_eq!(status, StatusCode::OK, "{result}");
                assert_eq!(result["choices"][0]["message"]["content"], r#"{"n":1}"#);
                assert_eq!(result["choices"][0]["message"]["reasoning_content"], "new");
            }
        }
        // The prepared prefix matcher supports Unicode word assertions. Place
        // the boundary before '[': generated "new[/r]" has a word/nonword edge.
        config["response_template"]["fields"]["reasoning_content"]["close_pattern"] =
            json!(r"\b\[/r\]");
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let unicode_router = app(AppState::load_with_config(
            scratch.path(),
            Some("unicode-reasoning".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let valid = json!({"messages":[{"role":"assistant","reasoning_content":"old "}],"continue_final_message":"reasoning_content","response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false}}},"max_tokens":1,"temperature":0,"logit_bias":{"22":1000,"23":2000}});
        let (status, result) = call(unicode_router, "POST", "/v1/chat/completions", valid).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["choices"][0]["message"]["content"], r#"{"n":1}"#);
        assert_eq!(result["choices"][0]["message"]["reasoning_content"], "new");

        // Moving the assertion after ']' cannot close before '{': both sides
        // are nonword. Preserve the real grammar refusal, never fabricate JSON.
        config["response_template"]["fields"]["reasoning_content"]["close_pattern"] =
            json!(r"\[/r\]\b");
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("reasoning-prefill".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let mut body = json!({"messages":[{"role":"assistant","reasoning_content":"old "}],"continue_final_message":"reasoning_content","response_format":{"type":"json_object"},"max_tokens":1,"temperature":0,"logit_bias":{"22":1000}});
        let (status, error) =
            call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("json_constraint leaves no finite selectable token"),
            "{error}"
        );
        assert!(error.get("choices").is_none(), "{error}");
        body["stream"] = json!(true);
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let events = sse_json_events(&bytes);
        assert!(
            events.iter().any(|event| event["error"]["code"] == 500
                && event["error"]["message"].as_str().is_some_and(
                    |text| text.contains("json_constraint leaves no finite selectable token")
                )),
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert!(
            events.iter().all(
                |event| event["choices"]
                    .as_array()
                    .is_none_or(
                        |choices| choices
                            .iter()
                            .all(|choice| choice["finish_reason"].is_null()
                                && choice["delta"]["content"]
                                    .as_str()
                                    .is_none_or(str::is_empty))
                    )
            ),
            "grammar refusal must not fabricate a successful completion: {}",
            String::from_utf8_lossy(&bytes)
        );
        // The existing single-choice transport uses DONE as its terminal
        // sentinel after either success or error; the error remains authoritative.
        let wire = String::from_utf8_lossy(&bytes);
        assert_eq!(wire.matches("data: [DONE]").count(), 1, "{wire}");
        assert!(
            wire.find("event: error").unwrap() < wire.find("data: [DONE]").unwrap(),
            "single-choice terminal sentinel must follow its real grammar error: {wire}"
        );
        body["stream"] = json!(false);
        // The same model/owner remains usable when no JSON constraint is asked
        // to force an impossible transition out of the reasoning channel.
        body.as_object_mut().unwrap().remove("response_format");
        let (status, retry) = call(router, "POST", "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::OK, "{retry}");
        assert_eq!(retry["usage"]["completion_tokens"], 1);
        assert!(retry.get("error").is_none(), "{retry}");
    }

    #[tokio::test]
    async fn json_unicode_prefill_selects_schema_valid_suffix_in_buffered_and_sse() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
        }
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        for (id, text) in [
            (22, "1\""),
            (23, "2\""),
            (24, "1\":0}"),
            (25, "2\":0}"),
            (26, "e00\""),
            (27, "f00\""),
            (28, "f\":0}"),
            (29, "e\":0}"),
            (30, "0}"),
            (31, "1}"),
        ] {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(id))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            vocab.insert(text.into(), json!(id));
        }
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        for declared in [false, true] {
            let mut config = json!({"chat_template":"{% for m in messages %}[assistant]{{ m.content }}[end]{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}"});
            if declared {
                config["response_template"] =
                    json!({"start_anchor":"[assistant]","fields":{"content":{}}});
            }
            std::fs::write(
                scratch.path().join("tokenizer_config.json"),
                config.to_string(),
            )
            .unwrap();
            let router = app(AppState::load_with_config(
                scratch.path(),
                Some("unicode-prefill".into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    ..Default::default()
                },
            )
            .unwrap());
            for (prefix, schema, valid, invalid, suffix) in [
                (r#""\u004"#, json!({"const":"A"}), 22, 23, "1\""),
                (
                    r#"{"\u004"#,
                    json!({"type":"object","properties":{"A":{"const":0}},"required":["A"],"additionalProperties":false}),
                    24,
                    25,
                    "1\":0}",
                ),
                (
                    r#"{"\u007"#,
                    json!({"type":"object","properties":{"\u{7f}":{"const":0}},"required":["\u{7f}"],"additionalProperties":false}),
                    28,
                    29,
                    "f\":0}",
                ),
                (
                    r#"{"\u007F":"#,
                    json!({"type":"object","properties":{"\u{7f}":{"const":0}},"additionalProperties":{"const":1}}),
                    30,
                    31,
                    "0}",
                ),
                (r#""\ud83d\ud"#, json!({"const":"😀"}), 26, 27, "e00\""),
            ] {
                let mut bias = serde_json::Map::new();
                bias.insert(valid.to_string(), json!(1000));
                bias.insert(invalid.to_string(), json!(2000));
                bias.insert("3".into(), json!(3000));
                let mut body = json!({"messages":[{"role":"assistant","content":prefix}],"continue_final_message":true,
                "response_format":{"type":"json_schema","json_schema":{"name":"escaped","schema":schema}},
                "max_tokens":1,"temperature":0,"logprobs":true,"logit_bias":bias});
                let (status, result) =
                    call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
                assert_eq!(status, StatusCode::OK, "{result}");
                assert_eq!(result["choices"][0]["message"]["content"], suffix);
                assert_eq!(result["usage"]["completion_tokens"], 1);
                body["stream"] = json!(true);
                let response = router
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/chat/completions")
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                let events = sse_json_events(&bytes);
                assert!(
                    events.iter().all(|event| event.get("error").is_none()),
                    "{events:?}"
                );
                let content = events
                    .iter()
                    .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                    .collect::<String>();
                assert_eq!(content, suffix);
                assert!(serde_json::from_str::<Value>(&format!("{prefix}{content}")).is_ok());
            }
        }
    }

    #[tokio::test]
    async fn json_continuation_generates_only_the_valid_missing_suffix() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
        }
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("world");
        vocab.insert("}".into(), json!(5));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("json-prefix".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let mut body = json!({"messages":[{"role":"assistant","content":"{"}],"continue_final_message":true,
            "add_generation_prompt":false,"response_format":{"type":"json_object"},"max_tokens":1,"temperature":0,"logit_bias":{"5":1000,"3":10000}});
        let (status, result) =
            call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["choices"][0]["message"]["content"], "}");
        assert_eq!(result["usage"]["completion_tokens"], 1);
        let schema = json!({"type":"json_schema","json_schema":{"name":"empty_object","schema":{"type":"object","additionalProperties":false}}});
        body["response_format"] = schema;
        let (status, schema_result) =
            call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{schema_result}");
        assert_eq!(schema_result["choices"][0]["message"]["content"], "}");
        assert_eq!(schema_result["usage"]["completion_tokens"], 1);
        for (prefix, value_schema) in [
            (
                r#"{"\u006e":1"#,
                json!({"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false}),
            ),
            (
                r#"{"x":"\u005br]\ud83d\udca1\/""#,
                json!({"type":"object","properties":{"x":{"const":"[r]💡/"}},"required":["x"],"additionalProperties":false}),
            ),
        ] {
            let mut escaped = body.clone();
            escaped["messages"][0]["content"] = json!(prefix);
            escaped["response_format"] = json!({"type":"json_schema","json_schema":{"name":"escaped","schema":value_schema}});
            escaped["logprobs"] = json!(true);
            let (status, prompt) =
                call(router.clone(), "POST", "/apply-template", escaped.clone()).await;
            assert_eq!(status, StatusCode::OK, "{prompt}");
            assert!(
                prompt["prompt"].as_str().unwrap().ends_with(prefix),
                "{prompt}"
            );
            let (status, count) = call(
                router.clone(),
                "POST",
                "/v1/chat/completions/input_tokens",
                escaped.clone(),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{count}");
            let (status, result) = call(
                router.clone(),
                "POST",
                "/v1/chat/completions",
                escaped.clone(),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{result}");
            assert_eq!(result["choices"][0]["message"]["content"], "}");
            assert_eq!(result["usage"]["prompt_tokens"], count["input_tokens"]);
            assert_eq!(result["usage"]["completion_tokens"], 1);
            escaped["stream"] = json!(true);
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(escaped.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let events = sse_json_events(&bytes);
            assert!(
                events.iter().all(|event| event.get("error").is_none()),
                "{events:?}"
            );
            let content = events
                .iter()
                .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                .collect::<String>();
            assert_eq!(content, "}");
        }
        let mut invalid_schema_prefix = body.clone();
        invalid_schema_prefix["messages"][0]["content"] = json!("{\"b\":");
        let (status, error) = call(
            router.clone(),
            "POST",
            "/v1/chat/completions",
            invalid_schema_prefix,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("prefix accepted by this grammar"),
            "{error}"
        );
        body["stream"] = json!(true);
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let text = sse_json_events(&bytes)
            .iter()
            .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
            .collect::<String>();
        assert_eq!(text, "}");
        body["messages"][0]["content"] = json!("not JSON");
        let (status, error) = call(router, "POST", "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("valid partial JSON"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn json_constraints_return_actual_partial_text_at_budget_and_user_stop() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
        }
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        for (id, text) in [(22, "\"key\":"), (23, "{")] {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(id))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            vocab.insert(text.into(), json!(id));
        }
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("partial-json".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for format in [
            json!({"type":"json_object"}),
            json!({"type":"json_schema","json_schema":{"name":"key","schema":{
                "type":"object","properties":{"key":{"type":"integer"}},"required":["key"],"additionalProperties":false
            }}}),
        ] {
            for (continuation, stop, budget, expected, reason) in [
                (false, false, 1, "{", "length"),
                (true, false, 1, "\"key\":", "length"),
                (true, true, 4, "\"key\"", "stop"),
            ] {
                let mut body = json!({"messages":[{"role":"user","content":"hello"}],"response_format":format,
                    "max_tokens":budget,"temperature":0,"logit_bias":{"23":1000,"22":900,"3":10000}});
                if continuation {
                    body["messages"] = json!([{"role":"assistant","content":"{"}]);
                    body["continue_final_message"] = json!(true);
                    body["add_generation_prompt"] = json!(false);
                }
                if stop {
                    body["stop"] = json!(":");
                }
                let (status, value) =
                    call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
                assert_eq!(status, StatusCode::OK, "{body}: {value}");
                assert_eq!(
                    value["choices"][0]["message"]["content"], expected,
                    "{value}"
                );
                assert_eq!(value["choices"][0]["finish_reason"], reason, "{value}");
                assert_eq!(value["usage"]["completion_tokens"], 1, "{value}");
                body["stream"] = json!(true);
                body["stream_options"] = json!({"include_usage":true});
                let response = router
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/chat/completions")
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                let events = sse_json_events(&bytes);
                assert!(
                    !events.iter().any(|event| event.get("error").is_some()),
                    "{}",
                    String::from_utf8_lossy(&bytes)
                );
                let text = events
                    .iter()
                    .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                    .collect::<String>();
                assert_eq!(text, expected, "{body}: {events:?}");
                assert!(
                    events
                        .iter()
                        .any(|event| event["choices"][0]["finish_reason"] == reason),
                    "{events:?}"
                );
                assert!(
                    events
                        .iter()
                        .any(|event| event["usage"]["completion_tokens"] == 1),
                    "{events:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn json_grammar_failure_is_not_replaced_with_fabricated_success() {
        let router = app(tiny_state());
        let mut body = json!({"messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_object"},"max_tokens":1,"temperature":0});
        let (status, error) =
            call(router.clone(), "POST", "/v1/chat/completions", body.clone()).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("no finite selectable token"),
            "{error}"
        );
        assert!(error.get("choices").is_none(), "{error}");
        body["stream"] = json!(true);
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let events = sse_json_events(&bytes);
        assert!(
            events.iter().any(|event| event["error"]["code"] == 500
                && event["error"]["message"]
                    .as_str()
                    .is_some_and(|text| text.contains("no finite selectable token"))),
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert!(
            !events
                .iter()
                .any(|event| event["choices"][0]["delta"]["content"] == "{}"),
            "{}",
            String::from_utf8_lossy(&bytes)
        );
    }

    #[tokio::test]
    async fn sse_ping_policy_is_advertised_and_validated_across_generation_protocols() {
        let router = app(tiny_state());
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/props")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            json_body(response).await["default_generation_settings"]["params"]["sse_ping_interval"],
            30
        );
        for (path, body) in [
            ("/completion", json!({"prompt":"hello","n_predict":1})),
            ("/v1/completions", json!({"prompt":"hello","max_tokens":1})),
            (
                "/v1/chat/completions",
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1}),
            ),
            (
                "/v1/responses",
                json!({"input":"hello","max_output_tokens":1}),
            ),
            (
                "/v1/messages",
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1}),
            ),
        ] {
            for (value, valid) in [
                (json!(-1), true),
                (json!(0), true),
                (json!(1), true),
                (json!(null), true),
                (json!(0.5), true),
                (json!(1.5), true),
                (json!(-1.9), true),
                (json!(2147483647.9), true),
                (json!(-2), false),
                (json!(-2.1), false),
                (json!(2147483648u64), false),
                (json!(true), false),
                (json!("1"), false),
                (json!(u64::MAX), false),
            ] {
                let mut body = body.clone();
                body["sse_ping_interval"] = value;
                body["stream"] = json!(true);
                let response = router
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri(path)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    response.status(),
                    if valid {
                        StatusCode::OK
                    } else {
                        StatusCode::BAD_REQUEST
                    },
                    "{path}"
                );
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                if valid {
                    assert!(
                        std::str::from_utf8(&bytes).unwrap().contains("data:"),
                        "{path}"
                    );
                } else {
                    assert!(
                        std::str::from_utf8(&bytes)
                            .unwrap()
                            .contains("sse_ping_interval"),
                        "{path}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn upstream_chat_payload_streams_usage_and_rejects_unsupported_controls() {
        let router = app(tiny_state());
        let body = json!({
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2, "seed": -1, "repeat_penalty": 1.0,
            "repeat_last_n": -1, "typ_p": 1.0,
            "reasoning_format": "auto", "reasoning_control": true, "thinking_budget_tokens": 32,
            "return_progress": true, "sse_ping_interval": 1,
            "dynatemp_range": 0.0, "dynatemp_exponent": 1.0,
            "stream": true, "stream_options": {"include_usage": true},
            "chat_template_kwargs": {"enable_thinking": false}
        });
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let events = sse_json_events(&bytes);
        let usage = events.last().unwrap();
        assert_eq!(usage["choices"], json!([]));
        assert!(usage["usage"]["completion_tokens"].as_u64().unwrap() <= 2);
        assert!(
            std::str::from_utf8(&bytes)
                .unwrap()
                .ends_with("data: [DONE]\n\n")
        );
        for (key, value) in [
            ("dynatemp_range", json!(-0.2)),
            ("samplers", json!(["unknown"])),
            ("thinking_budget_tokens", json!(-2)),
        ] {
            let mut body = json!({"messages": [{"role": "user", "content": "hello"}]});
            body[key] = value;
            let (status, error) = call(router.clone(), "POST", "/v1/chat/completions", body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(error["error"]["type"], "invalid_request_error");
            assert!(error["error"]["message"].as_str().unwrap().contains(key));
        }
    }

    #[test]
    fn llama_sentinels_and_parameter_spellings_are_preserved() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [], "max_tokens": -1, "seed": -1,
            "repeat_penalty": 1.2, "typ_p": 0.8
        }))
        .unwrap();
        assert_eq!(request.output_budget(123), 123);
        assert_eq!(request.seed, None);
        assert_eq!(request.repetition_penalty().unwrap(), 1.2);
        assert_eq!(request.typical_p, 0.8);
        for body in [
            json!({"messages": [], "max_tokens": -2}),
            json!({"messages": [], "seed": -2}),
        ] {
            assert!(serde_json::from_value::<ChatCompletionRequest>(body).is_err());
        }
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn repetition_penalty_alias_survives_http_validation_and_reports_effective_value() {
        let model_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let router = app(AppState::load_with_config(
            &model_dir,
            Some("tiny-llm".to_string()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                engine_config: onnx_genai_engine::EngineConfig {
                    decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .expect("load Native CPU fixture"));
        for fields in [
            json!({"repetition_penalty":1.25}),
            json!({"repeat_penalty":null,"repetition_penalty":1.25}),
            json!({"repeat_penalty":1.25,"repetition_penalty":"ignored"}),
        ] {
            let mut request = json!({"prompt":"hello","n_predict":1,"temperature":0});
            request
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let (status, response) = call(router.clone(), "POST", "/completion", request).await;
            assert_eq!(status, StatusCode::OK, "{response}");
            assert_eq!(
                response["generation_settings"]["repeat_penalty"],
                json!(1.25),
                "{response}"
            );
        }
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            let mut request = if path.ends_with("chat/completions") {
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1})
            } else {
                json!({"prompt":"hello","max_tokens":1})
            };
            request["repetition_penalty"] = json!(-1);
            let (status, response) = call(router.clone(), "POST", path, request).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {response}");
            assert!(
                response["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("repetition_penalty"),
                "{path}: {response}"
            );
        }
        // Rejected requests leave the same worker available for a valid retry.
        let (status, response) = call(
            router,
            "POST",
            "/completion",
            json!({"prompt":"hello","n_predict":1,"repetition_penalty":1.0}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{response}");
    }

    #[test]
    fn repetition_penalty_alias_preserves_canonical_non_null_precedence() {
        // A direct integer-to-f32 conversion must not double-round via f64.
        let integer_halfway = (1_u64 << 63) + (1_u64 << 39) + 1;
        for (mut body, expected) in [
            (json!({}), 1.0),
            (json!({"repetition_penalty":1.2}), 1.2),
            (json!({"repeat_penalty":1.3,"repetition_penalty":1.2}), 1.3),
            (json!({"repeat_penalty":null,"repetition_penalty":1.2}), 1.2),
            (
                json!({"repeat_penalty":null,"repetition_penalty":null}),
                1.0,
            ),
            (
                json!({"repeat_penalty":1.0,"repetition_penalty":"ignored"}),
                1.0,
            ),
            (
                json!({"repeat_penalty":1.25,"repetition_penalty":-10}),
                1.25,
            ),
            (
                json!({"repetition_penalty":integer_halfway}),
                integer_halfway as f32,
            ),
        ] {
            body["messages"] = json!([{"role":"user","content":"hello"}]);
            let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            assert_eq!(request.repetition_penalty().unwrap(), expected);
            let options = build_generate_request(&request, &fixture_tokenizer())
                .unwrap()
                .options;
            assert_eq!(options.repetition_penalty, expected);
        }
        for value in [
            json!(0),
            json!(-1),
            json!("1.2"),
            json!(true),
            json!({}),
            json!([]),
            json!(1e100),
        ] {
            let request: ChatCompletionRequest = serde_json::from_value(json!({
                "messages":[{"role":"user","content":"hello"}],"repetition_penalty":value
            }))
            .unwrap();
            assert!(
                request
                    .repetition_penalty()
                    .unwrap_err()
                    .to_string()
                    .contains("repetition_penalty")
            );
            assert!(build_generate_request(&request, &fixture_tokenizer()).is_err());
        }
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "messages":[],"repeat_penalty":0,"repetition_penalty":1.2
        }))
        .unwrap();
        assert!(
            request
                .repetition_penalty()
                .unwrap_err()
                .to_string()
                .contains("repeat_penalty")
        );
        assert!(
            serde_json::from_value::<ChatCompletionRequest>(json!({
                "messages":[],"repeat_penalty":"invalid","repetition_penalty":1.2
            }))
            .is_err()
        );
    }

    #[tokio::test]
    async fn bundled_ui_and_disabled_features_have_correct_http_contracts() {
        let router = app(tiny_state());
        let response = router
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/html; charset=utf-8"
        );
        assert_eq!(
            response.headers()["cross-origin-opener-policy"],
            "same-origin"
        );
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(
            std::str::from_utf8(&bytes)
                .unwrap()
                .contains("_app/immutable/")
        );
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/_app/does-not-exist.js")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }
}

mod llama_router_compat {
    use super::*;
    use tokio_stream::StreamExt;

    #[tokio::test]
    async fn tools_are_owned_by_external_harnesses_not_server_routes() {
        let state = lazy_state(ServerConfig::default());
        let router = app(state.clone());
        let discovery = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/tools")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(discovery.status(), StatusCode::FORBIDDEN);
        let disabled = json_body(discovery).await;
        assert_eq!(disabled["error"]["type"], "permission_error");
        assert!(
            disabled["error"]["message"]
                .as_str()
                .unwrap()
                .contains("external harness")
        );
        for (path, methods) in [
            ("/tools", &["POST"][..]),
            ("/cors-proxy", &["GET", "POST"][..]),
        ] {
            for method in methods.iter().copied() {
                let response = router.clone().oneshot(Request::builder()
                    .method(method).uri(path)
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"tool":"exec_shell_command","params":{"command":"echo should-not-run"}}"#))
                    .unwrap()).await.unwrap();
                assert_eq!(response.status(), StatusCode::NOT_FOUND, "{method} {path}");
                assert!(
                    response
                        .headers()
                        .get("access-control-allow-origin")
                        .is_none()
                );
                assert_eq!(
                    json_body(response).await["error"]["type"],
                    "not_found_error"
                );
            }
        }
        let response = router
            .oneshot(
                Request::builder()
                    .uri("/props?autoload=false")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let props = json_body(response).await;
        assert_eq!(props["nxrt_capabilities"]["server_tools"], false);
        assert_eq!(props["cors_proxy_enabled"], false);
    }

    #[tokio::test]
    async fn disabled_tool_discovery_requires_authentication_and_never_enables_execution() {
        let state = lazy_state(ServerConfig {
            api_keys: crate::ApiKeys::from_keys(["discovery-test-key"]).unwrap(),
            ..Default::default()
        });
        let router = app(state);
        for (key, expected) in [
            (None, StatusCode::UNAUTHORIZED),
            (Some("Bearer discovery-test-key"), StatusCode::FORBIDDEN),
        ] {
            let mut request = Request::builder().uri("/tools");
            if let Some(key) = key {
                request = request.header("authorization", key);
            }
            let response = router
                .clone()
                .oneshot(request.body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), expected);
            let value = json_body(response).await;
            assert!(
                value["error"]["message"]
                    .as_str()
                    .is_some_and(|message| !message.is_empty())
            );
        }
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/tools")
                    .header("authorization", "Bearer discovery-test-key")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"tool":"exec_shell_command","params":{"command":"must-not-run"}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            json_body(response).await["error"]["type"],
            "not_found_error"
        );
    }

    #[tokio::test]
    async fn props_acknowledgement_matches_upstream_without_loading_or_mutation() {
        for enabled in [false, true] {
            let state = lazy_state(ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                endpoint_props: enabled,
                ..Default::default()
            });
            let router = app(state.clone());
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/props?autoload=false")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let before = json_body(response).await;
            assert_eq!(before["endpoint_props"], enabled);
            assert_eq!(before["nxrt_capabilities"]["server_tools"], false);
            for payload in ["", "not-json", r#"{"temperature":0.9,"n_predict":1}"#] {
                let response = router
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/props?model=not-a-model")
                            .body(Body::from(payload))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let value = json_body(response).await;
                if enabled {
                    assert_eq!(status, StatusCode::OK);
                    assert_eq!(value, json!({"success":true}));
                } else {
                    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
                    assert_eq!(value["error"]["type"], "not_supported_error");
                    assert_eq!(value["error"]["code"], 501);
                    assert!(
                        value["error"]["message"]
                            .as_str()
                            .unwrap()
                            .contains("--props")
                    );
                }
            }
            let response = router
                .oneshot(
                    Request::builder()
                        .uri("/props?autoload=false")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(json_body(response).await, before);
            assert!(state.registry.resolve("model-b").unwrap().is_none());
        }
        for enabled in [false, true] {
            let mut state = tiny_state();
            state.config.endpoint_props = enabled;
            let router = app(state);
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/props")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let before = json_body(response).await;
            assert_eq!(before["endpoint_props"], enabled);
            assert_eq!(before["nxrt_capabilities"]["server_tools"], false);
            assert_eq!(before["cors_proxy_enabled"], false);
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/props")
                        .body(Body::from(r#"{"temperature":0.9,"n_predict":1}"#))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                if enabled {
                    StatusCode::OK
                } else {
                    StatusCode::NOT_IMPLEMENTED
                }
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
            assert_eq!(json_body(response).await, before);
        }
    }

    #[tokio::test]
    async fn router_discovery_lifecycle_and_events_follow_registry_state() {
        let state = lazy_state(ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            enable_admin_endpoints: true,
            ..ServerConfig::default()
        });
        let router = app(state.clone());
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/props?autoload=false")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(json_body(response).await["role"], "router");
        assert!(
            state.registry.resolve("model-b").unwrap().is_none(),
            "discovery must not lazy-load"
        );
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = json_body(response).await;
        assert_eq!(body["data"].as_array().unwrap().len(), 2);
        assert_eq!(body["data"][1]["status"]["value"], "unloaded");
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/models/sse")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut stream = response.into_body().into_data_stream();
        let first = timeout(Duration::from_secs(5), stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(
            std::str::from_utf8(&first)
                .unwrap()
                .contains("model_status")
        );
        drop(stream);
        for (path, loaded) in [("/models/load", true), ("/models/unload", false)] {
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(path)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(json!({"model": "model-b"}).to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(json_body(response).await["success"], true);
            assert_eq!(state.registry.resolve("model-b").unwrap().is_some(), loaded);
        }
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/models/load")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"model": "model-b", "extra_args": ["--ctx-size", "1024"]})
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("extra_args")
        );
    }

    #[tokio::test]
    async fn malformed_props_query_and_template_overrides_are_actionable_before_inference() {
        let router = app(tiny_state());
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/props?autoload=perhaps")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("autoload")
        );
        let response = router.oneshot(Request::builder().method("POST").uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({"messages": [{"role": "user", "content": "hello"}], "chat_template_kwargs": {"messages": []}}).to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("reserved")
        );
    }
}
