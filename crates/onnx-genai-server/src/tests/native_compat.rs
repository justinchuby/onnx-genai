use super::*;

mod native_compat {
    use super::*;
    async fn request(router: axum::Router, path: &str, body: Value) -> axum::response::Response {
        router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }
    #[tokio::test]
    async fn indentation_stops_native_buffered_and_streamed_real_generation() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        copy_tree(&source, scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("tok22");
        vocab.insert("head\n bad".into(), json!(22));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("indent".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for stream in [false, true] {
            for budget in [1, 8] {
                let response=request(router.clone(),"/completion",json!({"prompt":[2,4,3],"n_predict":budget,
                    "n_indent":2,"temperature":0,"ignore_eos":true,"logit_bias":{"22":100},"stream":stream})).await;
                assert_eq!(response.status(), StatusCode::OK);
                let expected = if budget == 1 { "head\n bad" } else { "head\n " };
                let result = if stream {
                    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                    let events = sse_json_events(&bytes);
                    assert!(
                        !std::str::from_utf8(&bytes)
                            .unwrap()
                            .contains("event: error"),
                        "{}",
                        String::from_utf8_lossy(&bytes)
                    );
                    let content = events
                        .iter()
                        .filter_map(|event| event["content"].as_str())
                        .collect::<String>();
                    assert_eq!(content, expected);
                    events.last().unwrap().clone()
                } else {
                    let value = json_body(response).await;
                    assert_eq!(value["content"], expected);
                    value
                };
                assert_eq!(result["tokens_predicted"], if budget == 1 { 1 } else { 3 });
                assert_eq!(result["stop_type"], "limit");
                assert_eq!(result["generation_settings"]["n_indent"], 2);
            }
        }
    }

    #[tokio::test]
    async fn indentation_openai_streams_preserve_held_text_on_early_word_stops() {
        let scratch = tempfile::tempdir().unwrap();
        copy_tree(
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"),
            scratch.path(),
        );
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("tok22");
        vocab.insert("title\n bad".into(), json!(22));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        std::fs::write(
            scratch.path().join("tokenizer_config.json"),
            r#"{"chat_template":"."}"#,
        )
        .unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("indent".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for chat in [false, true] {
            for stream in [false, true] {
                for (budget, word, expected) in [
                    (1, false, "title\n bad"),
                    (8, false, "title\n "),
                    (8, true, "title\n b"),
                ] {
                    let mut body = json!({"max_tokens":budget,"n_indent":2,"temperature":0,"ignore_eos":true,"logit_bias":{"22":100},"stream":stream});
                    let path = if chat {
                        body["messages"] = json!([{"role":"user","content":"hello"}]);
                        "/v1/chat/completions"
                    } else {
                        body["prompt"] = json!([2, 4, 3]);
                        "/v1/completions"
                    };
                    if word {
                        body["stop"] = json!(["ad"]);
                    }
                    let response = request(router.clone(), path, body).await;
                    if response.status() != StatusCode::OK {
                        panic!(
                            "{path} chat={chat} stream={stream}: {}",
                            json_body(response).await
                        );
                    }
                    let content = if stream {
                        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                        assert!(
                            !std::str::from_utf8(&bytes)
                                .unwrap()
                                .contains("event: error"),
                            "{}",
                            String::from_utf8_lossy(&bytes)
                        );
                        sse_json_events(&bytes)
                            .iter()
                            .filter_map(|event| {
                                if chat {
                                    event["choices"][0]["delta"]["content"].as_str()
                                } else {
                                    event["choices"][0]["text"].as_str()
                                }
                            })
                            .collect::<String>()
                    } else {
                        let value = json_body(response).await;
                        if chat {
                            value["choices"][0]["message"]["content"]
                                .as_str()
                                .unwrap()
                                .to_owned()
                        } else {
                            value["choices"][0]["text"].as_str().unwrap().to_owned()
                        }
                    };
                    assert_eq!(
                        content, expected,
                        "chat={chat} stream={stream} word={word} budget={budget}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn indentation_wire_bounds_are_shared_across_generation_protocols() {
        let router = app(tiny_state());
        for (path, base) in [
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
                (json!(null), true),
                (json!(0), true),
                (json!(2.9), true),
                (json!(-0.5), true),
                (json!(i32::MAX), true),
                (json!(-1), false),
                (json!(2147483648_u64), false),
                (json!(true), false),
                (json!("2"), false),
            ] {
                let mut body = base.clone();
                body["n_indent"] = value;
                body["stream"] = json!(true);
                let response = request(router.clone(), path, body).await;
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
                if !valid {
                    assert!(
                        std::str::from_utf8(&bytes).unwrap().contains("n_indent"),
                        "{path}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn prediction_time_limit_wire_domain_is_shared_across_generation_protocols() {
        let router = app(tiny_state());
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
                (json!(i64::MAX), true),
                (json!(null), true),
                (json!(1.5), true),
                (json!(-1.9), true),
                (json!(-2), false),
                (json!(true), false),
                (json!("1"), false),
                (json!(u64::MAX), false),
            ] {
                let mut body = body.clone();
                body["t_max_predict_ms"] = value;
                body["stream"] = json!(true);
                let response = request(router.clone(), path, body).await;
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
                            .contains("t_max_predict_ms"),
                        "{path}"
                    );
                }
            }
        }
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":[2,4,3],"n_predict":0,"t_max_predict_ms":1}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await["tokens_predicted"], 0);
    }

    #[tokio::test]
    async fn native_final_metadata_reports_prepared_settings_prompt_and_visible_stop_state() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        copy_tree(&source, scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("tok22");
        vocab.insert("line\nENDtail".into(), json!(22));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("metadata".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for stream in [false, true] {
            for (stop, budget, visible_newline) in [
                ("END", 4, true),
                ("line\nENDtail", 4, false),
                ("END", 0, false),
            ] {
                let body = json!({"prompt":[2,4,3],"n_predict":budget,"stream":stream,
                    "temperature":0,"top_k":7,"top_p":0.5,"seed":17,"ignore_eos":true,
                    "samplers":["top_k","temperature"],"logit_bias":{"22":100},"stop":["tail",stop]});
                let response = request(router.clone(), "/completion", body.clone()).await;
                let response = assert_fim_ok(response).await;
                assert_eq!(response.status(), StatusCode::OK);
                let value = if stream {
                    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                    sse_json_events(&bytes).last().unwrap().clone()
                } else {
                    json_body(response).await
                };
                assert_eq!(value["prompt"], "<bos> hello <eos>");
                assert_eq!(value["has_new_line"], visible_newline);
                assert_eq!(value["tokens_predicted"], if budget == 0 { 0 } else { 1 });
                assert_eq!(value["stopping_word"], if budget == 0 { "" } else { stop });
                #[cfg(feature = "native-backend")]
                assert_eq!(value["id_slot"], 0);
                let settings = &value["generation_settings"];
                assert_eq!(settings["top_k"], 7);
                assert_eq!(settings["top_p"], 0.5);
                assert_eq!(settings["temperature"], 0.0);
                assert_eq!(settings["seed"], 17);
                assert_eq!(settings["n_predict"], budget);
                assert_eq!(settings["max_tokens"], budget);
                assert_eq!(settings["ignore_eos"], true);
                assert_eq!(settings["stream"], stream);
                assert_eq!(settings["samplers"], json!(["top_k", "temperature"]));
                assert_eq!(settings["logit_bias"], json!([{"token":22,"bias":100.0}]));
                let mut projected = body;
                projected["response_fields"] = json!([
                    "prompt",
                    "generation_settings/top_k",
                    "has_new_line",
                    "stopping_word"
                ]);
                let response = request(router.clone(), "/completion", projected).await;
                let response = assert_fim_ok(response).await;
                assert_eq!(response.status(), StatusCode::OK);
                let projected = if stream {
                    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                    sse_json_events(&bytes).last().unwrap().clone()
                } else {
                    json_body(response).await
                };
                assert_eq!(
                    projected,
                    json!({"prompt":value["prompt"],"generation_settings/top_k":7,"has_new_line":visible_newline,"stopping_word":value["stopping_word"]})
                );
            }
        }
        for path in ["/v1/completions", "/v1/chat/completions"] {
            for stream in [false, true] {
                let chat = path.contains("/chat/");
                let mut body = json!({"max_tokens":4,"temperature":0,"logit_bias":{"22":100},
                    "stop":["tail","END"],"stream":stream});
                if chat {
                    body["messages"] = json!([{"role":"user","content":"hello"}]);
                    body["logprobs"] = json!(true);
                    body["top_logprobs"] = json!(1);
                } else {
                    body["prompt"] = json!("hello");
                    body["logprobs"] = json!(1);
                }
                let response = request(router.clone(), path, body).await;
                let response = assert_fim_ok(response).await;
                assert_eq!(response.status(), StatusCode::OK);
                if stream {
                    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                    let events = sse_json_events(&bytes);
                    assert!(
                        events
                            .iter()
                            .any(|event| event["choices"][0]["finish_reason"] == "stop")
                    );
                    let text = events
                        .iter()
                        .filter_map(|event| {
                            if chat {
                                event["choices"][0]["delta"]["content"].as_str()
                            } else {
                                event["choices"][0]["text"].as_str()
                            }
                        })
                        .collect::<String>();
                    assert_eq!(text, "line\n");
                } else {
                    let value = json_body(response).await;
                    assert_eq!(value["choices"][0]["finish_reason"], "stop");
                    assert_eq!(value["usage"]["completion_tokens"], 1);
                    let text = if chat {
                        &value["choices"][0]["message"]["content"]
                    } else {
                        &value["choices"][0]["text"]
                    };
                    assert_eq!(text, "line\n");
                }
            }
        }
        for stream in [false, true] {
            let response = request(
                router.clone(),
                "/completion",
                json!({
                    "prompt":["hello","world"],"n_predict":1,"stream":stream,
                    "response_fields":["prompt","generation_settings/n_predict"]
                }),
            )
            .await;
            let response = assert_fim_ok(response).await;
            assert_eq!(response.status(), StatusCode::OK);
            let rows = if stream {
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                sse_json_events(&bytes)
                    .into_iter()
                    .filter(|row| row.get("prompt").is_some())
                    .collect::<Vec<_>>()
            } else {
                json_body(response).await.as_array().unwrap().clone()
            };
            assert_eq!(rows.len(), 2);
            for (row, text) in rows.iter().zip(["hello", "world"]) {
                assert!(row["prompt"].as_str().unwrap().contains(text));
                assert_eq!(row["generation_settings/n_predict"], 1);
            }
        }
        let (_package, state) = tiny_fim_state();
        let fim = app(state);
        for stream in [false, true] {
            let response = request(
                fim.clone(),
                "/infill",
                json!({
                    "input_prefix":"hello","input_suffix":"world","n_predict":1,"stream":stream,
                    "response_fields":["prompt","generation_settings/n_predict"]
                }),
            )
            .await;
            let response = assert_fim_ok(response).await;
            assert_eq!(response.status(), StatusCode::OK);
            let row = if stream {
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                sse_json_events(&bytes).last().unwrap().clone()
            } else {
                json_body(response).await
            };
            let prompt = row["prompt"].as_str().unwrap();
            assert!(
                prompt.contains("hello") && prompt.contains("world"),
                "{prompt}"
            );
            assert_eq!(row["generation_settings/n_predict"], 1);
        }
    }

    #[tokio::test]
    async fn native_stop_word_diagnostic_survives_a_real_eos_priority_override() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        copy_tree(&source, scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("tok22");
        vocab.insert("line\nENDtail".into(), json!(22));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let path = scratch.path().join("inference_metadata.yaml");
        let mut metadata: serde_yaml::Value =
            serde_yaml::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        metadata["schema_version"] = serde_yaml::Value::String("v1.9".into());
        metadata["pipeline"]["workflow"]["publication_mode"] =
            serde_yaml::Value::String("commit_only".into());
        for output in metadata["pipeline"]["workflow"]["outputs"]
            .as_mapping_mut()
            .unwrap()
            .values_mut()
        {
            output["family"] = serde_yaml::to_value(json!({"kind":"materialized"})).unwrap();
        }
        metadata["package"] = serde_yaml::to_value(json!({"tokenizer":{
            "algorithm":"wordlevel","vocab_size":32,"byte_level":false,
            "artifacts":[{"location":"tokenizer.json"}],"special_tokens":{"eos_token_id":[22]}
        }}))
        .unwrap();
        std::fs::write(path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("stop-eos".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for stream in [false, true] {
            let response = request(
                router.clone(),
                "/completion",
                json!({
                    "prompt":"hello","n_predict":4,"temperature":0,"logit_bias":{"22":100},
                    "preserved_tokens":["line\nENDtail"],"stop":["tail","END"],"stream":stream
                }),
            )
            .await;
            let status = response.status();
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            assert_eq!(
                status,
                StatusCode::OK,
                "{}",
                String::from_utf8_lossy(&bytes)
            );
            let result = if stream {
                sse_json_events(&bytes).last().unwrap().clone()
            } else {
                serde_json::from_slice::<Value>(&bytes).unwrap()
            };
            assert_eq!(result["stop_type"], "eos");
            assert_eq!(result["stopping_word"], "END");
            assert_eq!(result["tokens_predicted"], 1);
            assert_eq!(result["has_new_line"], true);
        }
    }

    #[tokio::test]
    async fn native_response_fields_project_actual_results_and_preserve_stream_batch_completion() {
        let router = app(tiny_state());
        let baseline = request(
            router.clone(),
            "/completion",
            json!({"prompt":"hello","n_predict":1,"return_tokens":true,"response_fields":[]}),
        )
        .await;
        assert_eq!(baseline.status(), StatusCode::OK);
        let baseline = json_body(baseline).await;
        let response=request(router.clone(),"/completion",json!({"prompt":"hello","n_predict":1,"return_tokens":true,"response_fields":["content","tokens","timings/predicted_n","missing","tokens/0"]})).await;
        let response = assert_fim_ok(response).await;
        assert_eq!(response.status(), StatusCode::OK);
        let selected = json_body(response).await;
        assert_eq!(
            selected,
            json!({"content":baseline["content"],"tokens":baseline["tokens"],"timings/predicted_n":1})
        );
        for stream in [false, true] {
            let response=request(router.clone(),"/completion",json!({"prompt":["hello","world"],"n_predict":1,"stream":stream,"response_fields":["tokens_predicted"]})).await;
            let response = assert_fim_ok(response).await;
            assert_eq!(response.status(), StatusCode::OK);
            if stream {
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                let events = sse_json_events(&bytes);
                let final_count = events
                    .iter()
                    .filter(|value| **value == json!({"tokens_predicted":1}))
                    .count();
                assert_eq!(final_count, 2, "{}", String::from_utf8_lossy(&bytes));
                assert!(
                    events
                        .iter()
                        .filter(|value| value.get("stop").is_some())
                        .all(|value| value["stop"] == false)
                );
            } else {
                assert_eq!(
                    json_body(response).await,
                    json!([{"tokens_predicted":1},{"tokens_predicted":1}])
                );
            }
        }
        for stream in [false, true] {
            let response=request(router.clone(),"/completion",json!({"prompt":[2,4,3],"n_predict":0,"stream":stream,"response_fields":["tokens_predicted","timings/predicted_n"]})).await;
            let response = assert_fim_ok(response).await;
            assert_eq!(response.status(), StatusCode::OK);
            let expected = json!({"tokens_predicted":0,"timings/predicted_n":0});
            if stream {
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                assert_eq!(sse_json_events(&bytes), vec![expected]);
            } else {
                assert_eq!(json_body(response).await, expected);
            }
        }
        let (_package, state) = tiny_fim_state();
        let fim = app(state);
        let response=request(fim,"/infill",json!({"input_prefix":"hello","input_suffix":"world","n_predict":1,"response_fields":["tokens_predicted"]})).await;
        let response = assert_fim_ok(response).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await, json!({"tokens_predicted":1}));
        for fields in [json!(null), json!("content"), json!(["content", 1])] {
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":"hello","response_fields":fields}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                json_body(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("response_fields")
            );
        }
    }

    #[tokio::test]
    async fn native_dynamic_temperature_matches_the_entropy_interval_endpoint() {
        let router = app(tiny_state());
        // Exponent zero maps every distribution to the upper endpoint. A real
        // seeded decoder must agree with that fixed temperature, not the base.
        let mut changed_from_base = false;
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    match id {
                        5 => json!(1.0),
                        6 => json!(0.0),
                        _ => json!(false),
                    },
                )
            })
            .collect();
        for seed in 0..8 {
            let mut dynamic = json!({"prompt":"hello","n_predict":4,"temperature":0.1,
                "dynatemp_range":1.4,"dynatemp_exponent":0.0,"seed":seed,"return_tokens":true,"ignore_eos":true,"logit_bias":bias});
            let response = request(router.clone(), "/completion", dynamic.clone()).await;
            let status = response.status();
            let actual = json_body(response).await;
            assert_eq!(status, StatusCode::OK, "{actual}");
            dynamic["temperature"] = json!(1.5);
            dynamic["dynatemp_range"] = json!(0.0);
            let response = request(router.clone(), "/completion", dynamic.clone()).await;
            assert_eq!(response.status(), StatusCode::OK);
            let expected = json_body(response).await;
            assert_eq!(actual["tokens"], expected["tokens"], "seed {seed}");
            assert_eq!(actual["content"], expected["content"], "seed {seed}");
            dynamic["temperature"] = json!(0.1);
            let response = request(router.clone(), "/completion", dynamic).await;
            assert_eq!(response.status(), StatusCode::OK);
            changed_from_base |= actual["tokens"] != json_body(response).await["tokens"];
        }
        assert!(
            changed_from_base,
            "this fixture must distinguish active dynamic temperature from an ignored range"
        );
        for (field, value) in [
            ("dynatemp_range", json!(-1)),
            ("dynatemp_exponent", json!(-0.1)),
            ("dynatemp_exponent", json!("steep")),
            ("dynatemp_range", json!(1e100)),
        ] {
            let mut body = json!({"prompt":"hello","n_predict":1});
            body[field] = value;
            let response = request(router.clone(), "/completion", body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                json_body(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(field)
            );
        }
    }

    #[tokio::test]
    async fn infill_sampler_merges_token_prefixes_and_selects_real_endings() {
        let router = app(tiny_state());
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    match id {
                        3 | 5 => json!(1e20),
                        _ => json!(false),
                    },
                )
            })
            .collect();
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            for seed in 0..8 {
                let mut body =
                    json!({"max_tokens":4,"samplers":["infill"],"logit_bias":bias,"seed":seed});
                if path == "/v1/chat/completions" {
                    body["messages"] = json!([{"role":"user","content":"world"}]);
                } else {
                    body["prompt"] = json!([5]);
                }
                if path == "/completion" {
                    body["return_tokens"] = json!(true);
                }
                let response = request(router.clone(), path, body).await;
                let status = response.status();
                let value = json_body(response).await;
                assert_eq!(status, StatusCode::OK, "{path}: {value}");
                if path == "/completion" {
                    assert_eq!(value["tokens"], json!([3]), "{value}");
                    assert_eq!(value["stop_type"], "eos");
                } else {
                    assert_eq!(value["choices"][0]["finish_reason"], "stop");
                    assert_eq!(value["usage"]["completion_tokens"], 1);
                }
            }
        }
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
        vocab.remove("the");
        vocab.insert("a".into(), json!(5));
        vocab.insert("ab".into(), json!(6));
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let metadata_path = scratch.path().join("inference_metadata.yaml");
        let mut metadata: serde_yaml::Value =
            serde_yaml::from_slice(&std::fs::read(&metadata_path).unwrap()).unwrap();
        metadata["schema_version"] = serde_yaml::Value::String("v1.9".into());
        metadata["pipeline"]["workflow"]["publication_mode"] =
            serde_yaml::Value::String("commit_only".into());
        for output in metadata["pipeline"]["workflow"]["outputs"]
            .as_mapping_mut()
            .unwrap()
            .values_mut()
        {
            output["family"] = serde_yaml::to_value(json!({"kind":"materialized"})).unwrap();
        }
        metadata["package"]=serde_yaml::to_value(json!({"tokenizer":{"algorithm":"wordlevel","vocab_size":32,"byte_level":false,"artifacts":[{"location":"tokenizer.json"}],"special_tokens":{"eos_token_id":[3,2],"eot_token_id":2}}})).unwrap();
        std::fs::write(metadata_path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("prefix-fixture".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    if id == 5 || id == 6 {
                        json!(1e20)
                    } else {
                        json!(false)
                    },
                )
            })
            .collect();
        let mut raw_selected_second = false;
        for seed in 0..16 {
            for stages in [json!([]), json!(["infill"])] {
                let response=request(router.clone(),"/completion",json!({"prompt":[5],"max_tokens":1,"samplers":stages,"logit_bias":bias,"seed":seed,"return_tokens":true,"ignore_eos":true})).await;
                let status = response.status();
                let value = json_body(response).await;
                assert_eq!(status, StatusCode::OK, "{value}");
                if stages == json!(["infill"]) {
                    assert_eq!(value["tokens"], json!([5]), "{value}");
                } else {
                    raw_selected_second |= value["tokens"] == json!([6]);
                }
            }
        }
        assert!(
            raw_selected_second,
            "raw categorical sampling must retain both prefix-related candidates"
        );
        let fallback_bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    if [4, 5, 7, 8, 9, 10].contains(&id) {
                        json!(1e20)
                    } else if id == 2 || id == 3 {
                        json!(0)
                    } else {
                        json!(false)
                    },
                )
            })
            .collect();
        let response=request(router,"/completion",json!({"prompt":[5],"max_tokens":1,"samplers":["infill"],"logit_bias":fallback_bias,"return_tokens":true})).await;
        let status = response.status();
        let value = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(
            value["tokens"],
            json!([2]),
            "declared end-of-turn role must take precedence over primary EOS 3: {value}"
        );
        assert_eq!(value["stop_type"], "eos");
    }

    #[tokio::test]
    async fn adaptive_p_selects_low_probability_tokens_through_all_generation_protocols() {
        let router = app(tiny_state());
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    match id {
                        5 => json!(100),
                        6 => json!(0),
                        _ => json!(false),
                    },
                )
            })
            .collect();
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            for (samplers, target, expected) in [
                (json!(["adaptive_p"]), 0.0, "the the the the"),
                (json!(["adaptive-p"]), -1.0, "world world world world"),
                (json!([]), 0.0, "world world world world"),
            ] {
                let mut body = json!({"max_tokens":4,"seed":7,"samplers":samplers,
                    "adaptive_target":target,"adaptive_decay":0.9,
                    "logit_bias":bias,"ignore_eos":true});
                if path == "/v1/chat/completions" {
                    body["messages"] = json!([{"role":"user","content":"world"}]);
                } else {
                    body["prompt"] = json!([5]);
                }
                let response = request(router.clone(), path, body).await;
                let status = response.status();
                let value = json_body(response).await;
                assert_eq!(status, StatusCode::OK, "{path}: {value}");
                let text = if path == "/completion" {
                    &value["content"]
                } else if path == "/v1/completions" {
                    &value["choices"][0]["text"]
                } else {
                    &value["choices"][0]["message"]["content"]
                };
                assert_eq!(text, expected, "{path} target={target}: {value}");
            }
        }
        // Every wire scalar is finite and one token remains available before
        // processing, but count-weighted penalties overflow that last logit.
        // The adaptive stage must return its real inference error, not token 0.
        let one_available: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    if id == 5 { json!(100) } else { json!(false) },
                )
            })
            .collect();
        let response=request(router.clone(),"/completion",json!({"prompt":[5,5],"max_tokens":1,"samplers":["penalties","adaptive_p"],"adaptive_target":0.0,"frequency_penalty":3e38,"repeat_last_n":-1,"logit_bias":one_available})).await;
        let status = response.status();
        let error = json_body(response).await.to_string();
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");
        assert!(
            error.contains("adaptive_p") && error.contains("finite unmasked"),
            "{error}"
        );
        for (field, value) in [
            ("adaptive_target", json!(1.1)),
            ("adaptive_decay", json!(-0.1)),
            ("adaptive_decay", json!(1.0)),
        ] {
            let mut body = json!({"prompt":[5],"max_tokens":1,"samplers":["adaptive_p"]});
            body[field] = value;
            let response = request(router.clone(), "/completion", body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(json_body(response).await.to_string().contains(field));
        }
    }

    #[tokio::test]
    async fn penalties_window_counts_prompt_and_disables_all_penalties_across_protocols() {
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
        assert_eq!(
            json_body(response).await["default_generation_settings"]["params"]["repeat_last_n"],
            64
        );
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    match id {
                        5 => json!(100),
                        6 => json!(99),
                        _ => json!(false),
                    },
                )
            })
            .collect();
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            for field in ["frequency_penalty", "presence_penalty"] {
                let cases: &[(i64, &str)] = if field == "frequency_penalty" {
                    &[(-1, "the"), (1, "world"), (0, "world")]
                } else {
                    &[(-1, "the"), (0, "world")]
                };
                for &(window, expected) in cases {
                    let mut body = json!({"max_tokens":1,"temperature":0,
                        "samplers":["penalties","temperature"], "repeat_last_n":window,
                        "logit_bias":bias,"ignore_eos":true});
                    body[field] = json!(2.0);
                    let (prompt, text) = if field == "frequency_penalty" {
                        (json!([5, 5, 6]), "world world the")
                    } else {
                        (json!([5]), "world")
                    };
                    if path == "/v1/chat/completions" {
                        body["messages"] = json!([{"role":"user","content":text}]);
                    } else {
                        body["prompt"] = prompt;
                    }
                    let response = request(router.clone(), path, body).await;
                    let status = response.status();
                    let value = json_body(response).await;
                    assert_eq!(status, StatusCode::OK, "{path} {field}: {value}");
                    let text = if path == "/completion" {
                        &value["content"]
                    } else if path == "/v1/completions" {
                        &value["choices"][0]["text"]
                    } else {
                        &value["choices"][0]["message"]["content"]
                    };
                    assert_eq!(text, expected, "{path} {field} window={window}: {value}");
                }
            }
            let response = request(
                router.clone(),
                path,
                if path == "/v1/chat/completions" {
                    json!({"messages":[{"role":"user","content":"world"}],"repeat_last_n":-2})
                } else {
                    json!({"prompt":[5],"repeat_last_n":-2})
                },
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                json_body(response)
                    .await
                    .to_string()
                    .contains("repeat_last_n")
            );
        }
    }

    #[tokio::test]
    async fn native_top_k_ties_retain_exactly_the_requested_candidates() {
        let router = app(tiny_state());
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    if id == 5 || id == 6 {
                        json!(1e20)
                    } else {
                        json!(false)
                    },
                )
            })
            .collect();
        // The finite bias rounds both model logits to the same f32 value.
        // With k=1, the second token can never survive; k=2 keeps both.
        let mut second_selected = false;
        for k in [1, 2] {
            for seed in 0..16 {
                let response = request(
                    router.clone(),
                    "/completion",
                    json!({
                        "prompt":[5], "max_tokens":1, "samplers":["top_k"],
                        "top_k":k, "logit_bias":bias, "seed":seed,
                        "ignore_eos":true, "return_tokens":true
                    }),
                )
                .await;
                let status = response.status();
                let value = json_body(response).await;
                assert_eq!(status, StatusCode::OK, "{value}");
                if k == 1 {
                    assert_eq!(value["tokens"], json!([5]), "seed={seed}: {value}");
                } else {
                    assert!(value["tokens"] == json!([5]) || value["tokens"] == json!([6]));
                    second_selected |= value["tokens"] == json!([6]);
                }
            }
        }
        assert!(second_selected, "k=2 must permit the tied second candidate");
    }

    #[tokio::test]
    async fn native_sampler_order_changes_actual_generation_across_protocols() {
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
        let properties = json_body(response).await;
        assert_eq!(
            properties["nxrt_capabilities"]["custom_sampler_order"],
            true
        );
        assert_eq!(
            properties["default_generation_settings"]["params"]["samplers"],
            json!([
                "penalties",
                "dry",
                "top_n_sigma",
                "top_k",
                "typ_p",
                "top_p",
                "min_p",
                "xtc",
                "temperature"
            ])
        );
        let bias: serde_json::Map<String, Value> = (0..32)
            .map(|id| {
                (
                    id.to_string(),
                    match id {
                        5 => json!(100),
                        6 => json!(99),
                        _ => json!(false),
                    },
                )
            })
            .collect();
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            let mut outputs = Vec::new();
            for samplers in [
                json!(["penalties", "temperature"]),
                json!(["temperature", "penalties"]),
            ] {
                let mut body = json!({"max_tokens":1,"temperature":0,"repeat_penalty":2.0,"repeat_last_n":-1,"samplers":samplers,"logit_bias":bias,"ignore_eos":true});
                if path == "/v1/chat/completions" {
                    body["messages"] = json!([{"role":"user","content":"world"}]);
                } else {
                    body["prompt"] = json!([5]);
                }
                let response = request(router.clone(), path, body).await;
                let status = response.status();
                let value = json_body(response).await;
                assert_eq!(status, StatusCode::OK, "{path}: {value}");
                let text = if path == "/completion" {
                    value["content"].clone()
                } else if path == "/v1/completions" {
                    value["choices"][0]["text"].clone()
                } else {
                    value["choices"][0]["message"]["content"].clone()
                };
                outputs.push(text);
            }
            assert_eq!(
                outputs,
                json!(["the", "world"]).as_array().unwrap().clone(),
                "{path}"
            );
        }
        let mut categorical_selected_second = false;
        for seed in 0..16 {
            let response=request(router.clone(),"/completion",json!({"prompt":[5],"max_tokens":1,"temperature":0,"samplers":[],"logit_bias":bias,"seed":seed,"ignore_eos":true,"return_tokens":true})).await;
            assert_eq!(response.status(), StatusCode::OK);
            let value = json_body(response).await;
            assert!(
                value["tokens"] == json!([5]) || value["tokens"] == json!([6]),
                "mandatory bias must survive an empty stage list: {value}"
            );
            categorical_selected_second |= value["tokens"] == json!([6]);
            let response=request(router.clone(),"/completion",json!({"prompt":[5],"max_tokens":1,"temperature":0,"samplers":["top_n_sigma"],"top_n_sigma":0.1,"logit_bias":bias,"seed":seed,"ignore_eos":true,"return_tokens":true})).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                json_body(response).await["tokens"],
                json!([5]),
                "sigma stage must mask the lower logit even without a temperature stage"
            );
        }
        assert!(
            categorical_selected_second,
            "an omitted temperature stage must leave the original categorical distribution"
        );
        for samplers in [json!(["unknown"]), json!(vec!["top_k"; 65]), json!(false)] {
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":"hello","max_tokens":1,"samplers":samplers}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn prompt_progress_is_opt_in_and_reports_real_cold_and_cached_prompt_work() {
        let (_package, state) = tiny_fim_state();
        let router = app(state);
        for path in [
            "/completion",
            "/v1/completions",
            "/v1/chat/completions",
            "/infill",
        ] {
            for (report, cold) in [(false, true), (true, true), (true, false)] {
                let mut body = json!({"max_tokens":1,"temperature":0,"ignore_eos":true,"stream":true,
                    "return_progress":report,"cache_prompt":!cold});
                match path {
                    "/v1/chat/completions" => {
                        body["messages"] = json!([{"role":"user","content":"hello"}])
                    }
                    "/infill" => {
                        body["input_prefix"] = json!("prefix");
                        body["input_suffix"] = json!("suffix");
                    }
                    _ => body["prompt"] = json!([2, 4, 3]),
                }
                let response = request(router.clone(), path, body).await;
                let response = assert_fim_ok(response).await;
                let status = response.status();
                let values =
                    sse_json_events(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap());
                assert_eq!(status, StatusCode::OK, "{path}: {values:?}");
                let updates = values
                    .iter()
                    .filter_map(|value| value.get("prompt_progress"))
                    .collect::<Vec<_>>();
                assert_eq!(
                    updates.len(),
                    if report { 2 } else { 0 },
                    "{path}: {values:?}"
                );
                let final_timing = values
                    .iter()
                    .filter_map(|value| value.get("timings"))
                    .next_back()
                    .expect("final decoder timing");
                if report {
                    let initial = updates[0];
                    let done = updates[1];
                    assert_eq!(initial["processed"], initial["cache"]);
                    assert_eq!(initial["time_ms"], 0);
                    assert_eq!(done["processed"], done["total"]);
                    assert_eq!(done["cache"], initial["cache"]);
                    assert_eq!(
                        done["total"].as_u64().unwrap(),
                        final_timing["cache_n"].as_u64().unwrap()
                            + final_timing["prompt_n"].as_u64().unwrap()
                    );
                    assert_eq!(done["cache"], final_timing["cache_n"]);
                    if cold {
                        assert_eq!(done["cache"], 0);
                    }
                    if !cold && path == "/completion" {
                        assert!(done["cache"].as_u64().unwrap() > 0);
                    }
                    let first_progress = values
                        .iter()
                        .position(|value| value.get("prompt_progress").is_some())
                        .unwrap();
                    let first_output = values
                        .iter()
                        .position(|value| {
                            value["tokens_predicted"]
                                .as_u64()
                                .is_some_and(|count| count > 0)
                                || value["content"]
                                    .as_str()
                                    .is_some_and(|text| !text.is_empty())
                                || value["choices"][0]["delta"]["content"]
                                    .as_str()
                                    .is_some_and(|text| !text.is_empty())
                                || value["choices"][0]["text"]
                                    .as_str()
                                    .is_some_and(|text| !text.is_empty())
                        })
                        .unwrap();
                    assert!(first_progress < first_output, "{values:?}");
                }
                assert_eq!(final_timing["predicted_n"], 1);
            }
        }
    }

    #[tokio::test]
    async fn decoder_timings_reach_native_and_chat_buffered_and_streamed_responses() {
        let router = app(tiny_state());
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            for streaming in [false, true] {
                for per_token in [false, true] {
                    let mut body = json!({"max_tokens":2,"temperature":0,"ignore_eos":true,
                        "stream":streaming,"timings_per_token":per_token});
                    if path != "/v1/chat/completions" {
                        body["prompt"] = json!([2, 4, 3]);
                    } else {
                        body["messages"] = json!([{"role":"user","content":"hello"}]);
                    }
                    let response = request(router.clone(), path, body).await;
                    let status = response.status();
                    let values = if streaming {
                        sse_json_events(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                    } else {
                        vec![json_body(response).await]
                    };
                    assert_eq!(status, StatusCode::OK, "{path}: {values:?}");
                    let measured = values
                        .iter()
                        .filter_map(|value| value.get("timings"))
                        .collect::<Vec<_>>();
                    let expected = if streaming && per_token {
                        if path == "/v1/chat/completions" {
                            // This plain-text fixture has no private channel. A
                            // real visible delta receives its sample; invisible
                            // selected tokens do not manufacture empty events.
                            assert!(values.iter().all(|value| {
                                value["choices"][0]["delta"]["reasoning_content"].is_null()
                            }));
                            let visible = values
                                .iter()
                                .filter(|value| {
                                    value["choices"][0]["delta"]["content"]
                                        .as_str()
                                        .is_some_and(|text| !text.is_empty())
                                })
                                .count();
                            assert!(
                                values
                                    .iter()
                                    .filter(|value| value.get("timings").is_some()
                                        && value["choices"][0]["finish_reason"].is_null())
                                    .all(|value| value["choices"][0]["delta"]["content"]
                                        .as_str()
                                        .is_some_and(|text| !text.is_empty())),
                                "no timing-only chat frame: {values:?}"
                            );
                            visible + 1
                        } else {
                            3
                        }
                    } else {
                        1
                    };
                    assert_eq!(measured.len(), expected, "{path}: {values:?}");
                    let final_sample = *measured.last().unwrap();
                    assert_eq!(final_sample["predicted_n"], 2);
                    assert!(final_sample["prompt_ms"].as_f64().unwrap() > 0.0);
                    assert!(final_sample["predicted_ms"].as_f64().unwrap() > 0.0);
                    let mut previous = 0.0;
                    for sample in &measured {
                        assert!(sample["predicted_ms"].as_f64().unwrap() >= previous);
                        previous = sample["predicted_ms"].as_f64().unwrap();
                        assert_eq!(sample["prompt_ms"], final_sample["prompt_ms"]);
                        for field in [
                            "prompt_per_token_ms",
                            "prompt_per_second",
                            "predicted_per_token_ms",
                            "predicted_per_second",
                        ] {
                            assert!(sample[field].as_f64().unwrap().is_finite(), "{sample}");
                        }
                    }
                    if streaming && per_token {
                        assert_eq!(measured[0]["predicted_n"], 1);
                        assert_eq!(measured[0]["predicted_per_second"], 0.0);
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn native_generation_reports_retained_cache_in_buffered_and_streamed_results() {
        let router = app(tiny_state());
        for streaming in [false, true] {
            for cache_prompt in [false, true] {
                let response = request(
                    router.clone(),
                    "/completion",
                    json!({
                        "prompt":[2,4,3], "n_predict":2, "temperature":0,
                        "stream":streaming, "cache_prompt":cache_prompt
                    }),
                )
                .await;
                assert_eq!(response.status(), StatusCode::OK);
                let value = if streaming {
                    sse_json_events(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                        .into_iter()
                        .find(|value| value["stop"] == true)
                        .expect("final SSE result")
                } else {
                    json_body(response).await
                };
                let slots = router
                    .clone()
                    .oneshot(
                        Request::builder()
                            .uri("/slots")
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(slots.status(), StatusCode::OK);
                let slots = json_body(slots).await;
                assert_eq!(
                    value["tokens_cached"], slots[0]["n_past"],
                    "{value}; {slots}"
                );
                assert!(value["tokens_cached"].as_u64().unwrap() >= 3, "{value}");
                assert_eq!(slots[0]["is_processing"], false);
                assert_eq!(value["tokens_predicted"], 2);
            }
        }
    }

    #[tokio::test]
    async fn native_prompt_only_progress_and_timings_follow_cold_cached_and_extended_work() {
        use onnx_genai_engine::EngineDecodeBackend;
        let model_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for backend in [EngineDecodeBackend::Native, EngineDecodeBackend::Ort] {
            let state = AppState::load_with_config(
                &model_dir,
                Some("tiny-llm".into()),
                ServerConfig {
                    parallel: ParallelWorkerCount::ONE,
                    engine_config: EngineConfig {
                        decode_backend: backend,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap();
            let router = app(state);
            for (stream, report, cold, tokens) in [
                (false, true, true, vec![2, 4, 3]),
                (true, false, true, vec![2, 4, 3]),
                (true, true, true, vec![2, 4, 3]),
                (true, true, false, vec![2, 4, 3]),
                (true, true, false, vec![2, 4, 3, 5]),
            ] {
                let response = request(
                    router.clone(),
                    "/completion",
                    json!({
                        "prompt":tokens,"n_predict":0,"stream":stream,"return_progress":report,
                        "cache_prompt":!cold,"return_tokens":true
                    }),
                )
                .await;
                assert_eq!(response.status(), StatusCode::OK);
                let values = if stream {
                    sse_json_events(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                } else {
                    vec![json_body(response).await]
                };
                let terminal = values.last().unwrap();
                assert_eq!(terminal["stop"], true, "{values:?}");
                assert_eq!(terminal["content"], "");
                assert_eq!(terminal["tokens"], json!([]));
                let cache = if cold {
                    0
                } else if tokens.len() == 4 || backend == EngineDecodeBackend::Native {
                    3
                } else {
                    2
                };
                let timing = &terminal["timings"];
                assert_eq!(timing["cache_n"], cache);
                assert_eq!(timing["prompt_n"], tokens.len() - cache);
                assert_eq!(timing["predicted_n"], 0);
                for name in [
                    "predicted_ms",
                    "predicted_per_token_ms",
                    "predicted_per_second",
                ] {
                    assert_eq!(timing[name].as_f64(), Some(0.0));
                }
                let updates = values
                    .iter()
                    .filter_map(|value| value.get("prompt_progress"))
                    .collect::<Vec<_>>();
                assert_eq!(
                    updates.len(),
                    if stream && report { 2 } else { 0 },
                    "{values:?}"
                );
                if stream && report {
                    assert_eq!(values.len(), 3);
                    assert_eq!(updates[0]["processed"], cache);
                    assert_eq!(updates[1]["processed"], tokens.len());
                    for update in updates {
                        assert_eq!(update["cache"], cache);
                        assert_eq!(update["total"], tokens.len());
                    }
                }
                if cache == tokens.len() {
                    assert_eq!(timing["prompt_ms"].as_f64(), Some(0.0));
                } else {
                    assert!(timing["prompt_ms"].as_f64().unwrap() > 0.0);
                }
            }
        }
    }

    #[tokio::test]
    async fn native_prompt_only_rejects_unavailable_execution_before_sse_admission() {
        let scratch = tempfile::tempdir().unwrap();
        let package = workflow_session_package(&scratch);
        let router = app(AppState::load_with_config(
            &package,
            Some("workflow".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for stream in [false, true] {
            let response = request(
                router.clone(),
                "/completion",
                json!({
                    "prompt":[2,4,3],"n_predict":0,"stream":stream,"return_progress":true
                }),
            )
            .await;
            let status = response.status();
            assert!(
                !response
                    .headers()
                    .get("content-type")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .contains("event-stream")
            );
            let error = json_body(response).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("runtime-owned decode executor"),
                "{error}"
            );
        }
    }

    #[tokio::test]
    async fn native_prompt_only_prefill_returns_zero_output_and_real_cache_reuse() {
        let router = app(tiny_state());
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":[2,4,3],"n_predict":0,"return_tokens":true}),
        )
        .await;
        let status = response.status();
        let body = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["content"], "");
        assert_eq!(body["tokens"], json!([]));
        assert_eq!(body["tokens_predicted"], 0);
        assert_eq!(body["tokens_evaluated"], 3);
        assert_eq!(body["stop"], true);
        assert_eq!(
            body["tokens_cached"], 3,
            "cold evaluation still retains the evaluated prompt"
        );
        for streaming in [false, true] {
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":[2,4,3],"n_predict":0,"stream":streaming}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let value = if streaming {
                sse_json_events(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                    .remove(0)
            } else {
                json_body(response).await
            };
            assert_eq!(value["tokens_cached"], 3, "{value}");
            assert_eq!(value["tokens_predicted"], 0);
            assert_eq!(value["content"], "");
        }
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":[2,4,3,5],"n_predict":0}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let value = json_body(response).await;
        assert_eq!(value["tokens_cached"], 4, "{value}");
        assert_eq!(value["tokens_evaluated"], 4);
        let slots = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/slots")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(slots.status(), StatusCode::OK);
        let slots = json_body(slots).await;
        assert_eq!(slots[0]["n_past"], 4, "{slots}");
        assert_eq!(slots[0]["is_processing"], false, "{slots}");
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":[2,4,3,5],"n_predict":0,"cache_prompt":false}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await["tokens_cached"], 4);
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":[2,4,3],"n_predict":2,"temperature":0,"return_tokens":true}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let generated = json_body(response).await;
        assert!(
            generated["tokens_cached"].as_u64().unwrap() > 0,
            "{generated}"
        );
        assert_eq!(generated["tokens_predicted"], 2);
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":[2,4,3],"n_predict":0,"cache_prompt":false}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await["tokens_cached"], 3);
        for streaming in [false, true] {
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":["hello","world"],"max_tokens":0,"stream":streaming}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let values = if streaming {
                sse_json_events(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
            } else {
                json_body(response).await.as_array().unwrap().clone()
            };
            assert_eq!(values.len(), 2);
            for (index, value) in values.iter().enumerate() {
                assert_eq!(value["index"], index);
                assert_eq!(value["tokens_predicted"], 0);
                assert_eq!(value["content"], "");
                assert_eq!(value["stop"], true);
            }
        }
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":vec![2;16],"n_predict":0,"cache_prompt":false}),
        )
        .await;
        let status = response.status();
        let at_limit = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{at_limit}");
        assert_eq!(at_limit["tokens_evaluated"], 16);
        assert_eq!(at_limit["tokens_predicted"], 0);
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":"hello","n_predict":0,"max_completion_tokens":1,
                "temperature":0,"ignore_eos":true,"logit_bias":{"5":100}}),
        )
        .await;
        let status = response.status();
        let generated = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{generated}");
        assert_eq!(generated["tokens_predicted"], 1);
        for invalid in [
            json!({"prompt":[999999],"n_predict":0}),
            json!({"prompt":vec![2;17],"n_predict":0}),
        ] {
            let response = request(router.clone(), "/completion", invalid).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn native_completion_aliases_return_real_counts_tokens_and_stop_state() {
        let router = app(tiny_state());
        for path in ["/completion", "/completions"] {
            let response = request(
                router.clone(),
                path,
                json!({"prompt":"hello","n_predict":2,"temperature":0,"return_tokens":true}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = json_body(response).await;
            assert_eq!(body["stop"], true);
            assert_eq!(body["model"], "tiny-llm");
            assert!(body["content"].is_string());
            assert_eq!(
                body["tokens"].as_array().unwrap().len(),
                body["tokens_predicted"].as_u64().unwrap() as usize
            );
            assert!(body["tokens_evaluated"].as_u64().unwrap() > 0);
        }
    }
    #[tokio::test]
    async fn native_mixed_tokens_follow_first_segment_special_policy_and_generate() {
        let router = app(tiny_state());
        for (input, expected) in [
            (json!(["hello", 5]), json!([2, 4, 3, 5])),
            (json!([2, "hello", 5]), json!([2, 4, 5])),
            (json!([4, "world"]), json!([4, 5])),
        ] {
            let response = request(
                router.clone(),
                "/tokenize",
                json!({"content":input,"add_special":true}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(json_body(response).await["tokens"], expected);
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":input,"n_predict":2,"temperature":0,"return_tokens":true}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let actual = json_body(response).await;
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":expected,"n_predict":2,"temperature":0,"return_tokens":true}),
            )
            .await;
            let explicit = json_body(response).await;
            assert_eq!(actual["tokens"], explicit["tokens"]);
            assert_eq!(actual["content"], explicit["content"]);
            assert_eq!(
                actual["tokens_evaluated"],
                expected.as_array().unwrap().len()
            );
        }
        for invalid in [
            json!([4, -1]),
            json!([4, 1.5]),
            json!([4, true]),
            json!([4, 4294967296u64]),
        ] {
            for path in ["/tokenize", "/completion"] {
                let body = if path == "/tokenize" {
                    json!({"content":invalid})
                } else {
                    json!({"prompt":invalid,"n_predict":1})
                };
                let response = request(router.clone(), path, body).await;
                assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                assert!(
                    json_body(response).await["error"]["message"]
                        .as_str()
                        .unwrap()
                        .contains("input[1]")
                );
            }
        }
    }
    #[tokio::test]
    async fn native_prompt_batches_preserve_indices_for_buffered_and_streamed_results() {
        let router = app(tiny_state());
        let prompts = json!(["hello", [2, "world", 3], [4, 5], {"prompt_string":"hello", "multimodal_data":[]}]);
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":prompts,"n_predict":2,"temperature":0,"return_tokens":true}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let buffered = json_body(response).await;
        assert_eq!(buffered.as_array().unwrap().len(), 4);
        let response = request(router.clone(), "/completion",
            json!({"prompt":prompts,"n_predict":2,"temperature":0,"return_tokens":true,"stream":true})).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let events = sse_json_events(&bytes);
        for index in 0..4 {
            assert_eq!(buffered[index]["index"], index);
            let rows: Vec<_> = events.iter().filter(|row| row["index"] == index).collect();
            let final_row = rows.last().unwrap();
            assert_eq!(final_row["stop"], true);
            assert_eq!(
                final_row["tokens_evaluated"],
                buffered[index]["tokens_evaluated"]
            );
            let text = rows
                .iter()
                .map(|row| row["content"].as_str().unwrap())
                .collect::<String>();
            assert_eq!(text, buffered[index]["content"].as_str().unwrap());
        }
        let response = request(
            router.clone(),
            "/completion",
            json!({"prompt":["hello"],"n_predict":1}),
        )
        .await;
        assert!(json_body(response).await.is_object());
        for invalid in [
            json!([]),
            json!(["hello", [999999]]),
            json!({"prompt_string":"hello","multimodal_data":["AAAA"]}),
            json!({"prompt_string":"hello","typo":true}),
        ] {
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":invalid,"n_predict":1,"stream":true}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
        let mut state = tiny_state();
        state.config.max_completion_prompts = std::num::NonZeroUsize::new(1).unwrap();
        let response = request(
            app(state),
            "/completion",
            json!({"prompt":["hello","world"],"n_predict":1}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("--max-completion-prompts")
        );
    }
    #[tokio::test]
    async fn native_stream_ends_with_stop_and_supports_exact_prompt_token_ids() {
        let router = app(tiny_state());
        let tokens = fixture_tokenizer().encode("hello").unwrap();
        let response = request(
            router,
            "/completion",
            json!({"prompt":tokens,"n_predict":2,"stream":true,"return_tokens":true}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let events = sse_json_events(&bytes);
        assert_eq!(events.last().unwrap()["stop"], true);
        assert!(events.iter().any(|event| event["stop"] == false));
        assert!(!std::str::from_utf8(&bytes).unwrap().contains("[DONE]"));
    }
    #[tokio::test]
    async fn native_stop_text_is_omitted_from_buffered_and_streamed_content() {
        let router = app(tiny_state());
        for (stop, count) in [("tok22", 1), ("tok22 tok22", 2)] {
            for stream in [false, true] {
                let response=request(router.clone(),"/completion",json!({
                "prompt":"hello","n_predict":4,"temperature":0,"logit_bias":{"22":100},"stop":[stop],"stream":stream
            })).await;
                assert_eq!(response.status(), StatusCode::OK);
                if stream {
                    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                    let events = sse_json_events(&bytes);
                    assert_eq!(events.last().unwrap()["stop_type"], "word");
                    assert_eq!(events.last().unwrap()["tokens_predicted"], count);
                    assert!(events.iter().all(|event| event["content"] == ""));
                } else {
                    let body = json_body(response).await;
                    assert_eq!(body["stop_type"], "word");
                    assert_eq!(body["content"], "");
                    assert_eq!(body["tokens_predicted"], count);
                }
            }
        }
    }
    #[tokio::test]
    async fn canonical_stream_text_matches_buffered_chat_and_completion_decoding() {
        let router = app(tiny_state());
        for path in ["/v1/chat/completions", "/v1/completions"] {
            let mut body = json!({"model":"tiny-llm","temperature":0,"max_tokens":2});
            if path.contains("chat") {
                body["messages"] = json!([{"role":"user","content":"hello"}]);
            } else {
                body["prompt"] = json!("hello");
            }
            let response = request(router.clone(), path, body.clone()).await;
            assert_eq!(response.status(), StatusCode::OK);
            let buffered = json_body(response).await;
            let expected = if path.contains("chat") {
                buffered["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
            } else {
                buffered["choices"][0]["text"].as_str().unwrap()
            };
            assert!(
                expected.contains(' '),
                "fixture must exercise decoder-inserted spacing: {path}: {expected:?}"
            );
            body["stream"] = json!(true);
            let response = request(router.clone(), path, body).await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            let events = sse_json_events(&bytes);
            let text = events
                .iter()
                .filter_map(|event| {
                    if path.contains("chat") {
                        event["choices"][0]["delta"]["content"].as_str()
                    } else {
                        event["choices"][0]["text"].as_str()
                    }
                })
                .collect::<String>();
            assert_eq!(text, expected, "{path}");
        }
    }
    #[tokio::test]
    async fn legacy_completion_batches_preserve_indices_token_inputs_and_total_usage() {
        let router = app(tiny_state());
        let prompts = json!(["hello",[2,"world",3],[4,5],{"prompt_string":"hello"}]);
        for probabilities in [false, true] {
            let mut body =
                json!({"prompt":prompts,"max_tokens":2,"temperature":0,"logit_bias":{"5":100}});
            if probabilities {
                body["logprobs"] = json!(2);
            }
            let response = request(router.clone(), "/v1/completions", body.clone()).await;
            let status = response.status();
            let buffered = json_body(response).await;
            assert_eq!(status, StatusCode::OK, "{buffered}");
            assert_eq!(buffered["choices"].as_array().unwrap().len(), 4);
            for index in 0..4 {
                assert!(
                    buffered["workflow_outputs"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|row| row["prompt_index"] == index && row["publication"].is_object())
                );
            }
            assert_eq!(
                buffered["usage"],
                json!({"prompt_tokens":11,"completion_tokens":8,"total_tokens":19})
            );
            for (index, choice) in buffered["choices"].as_array().unwrap().iter().enumerate() {
                assert_eq!(choice["index"], index);
                assert_eq!(choice["text"], "world world");
            }
            body["stream"] = json!(true);
            body["stream_options"] = json!({"include_usage":true});
            let response = request(router.clone(), "/v1/completions", body).await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            let events = sse_json_events(&bytes);
            assert_eq!(events.last().unwrap()["usage"], buffered["usage"]);
            for index in 0..4 {
                assert!(
                    events
                        .iter()
                        .any(|row| row["prompt_index"] == index && row["publication"].is_object())
                );
            }
            let chunks: Vec<_> = events
                .iter()
                .filter(|row| row["object"] == "text_completion")
                .collect();
            let id = chunks[0]["id"].clone();
            assert!(id.is_string());
            assert!(chunks.iter().all(|row| row["id"] == id));
            for index in 0..4 {
                let rows: Vec<_> = events
                    .iter()
                    .filter(|row| row["choices"][0]["index"] == index)
                    .collect();
                assert_eq!(
                    rows.iter()
                        .filter(|row| row["choices"][0]["finish_reason"].is_string())
                        .count(),
                    1
                );
                let text = rows
                    .iter()
                    .filter_map(|row| row["choices"][0]["text"].as_str())
                    .collect::<String>();
                assert_eq!(text, "world world");
            }
            assert_eq!(
                std::str::from_utf8(&bytes)
                    .unwrap()
                    .matches("data: [DONE]")
                    .count(),
                1
            );
        }
        for prompt in [json!([2, "hello", 3]), json!([2, 4, 3])] {
            let response = request(
                router.clone(),
                "/v1/completions",
                json!({"prompt":prompt,"max_tokens":1,"temperature":0}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = json_body(response).await;
            assert_eq!(body["choices"].as_array().unwrap().len(), 1);
            assert_eq!(body["usage"]["prompt_tokens"], 3);
        }
    }
    #[tokio::test]
    async fn legacy_completion_batch_failures_are_rejected_before_stream_headers() {
        let mut state = tiny_state();
        state.config.max_completion_prompts = std::num::NonZeroUsize::new(2).unwrap();
        let router = app(state);
        for prompt in [
            json!([]),
            json!(["hello", "world", "the"]),
            json!(["hello", [999999]]),
            json!(["hello",{"prompt_string":false}]),
        ] {
            let response = request(
                router.clone(),
                "/v1/completions",
                json!({"prompt":prompt,"max_tokens":1,"stream":true}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(
                json_body(response).await["error"]["type"],
                "invalid_request_error"
            );
        }
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("X-Session-Id", "batch-conversation")
                    .body(Body::from(
                        json!({"prompt":["hello","world"],"max_tokens":1}).to_string(),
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
                .contains("single prompt")
        );
    }
    #[tokio::test]
    async fn legacy_completion_uses_common_sampling_defaults_biases_and_stream_usage() {
        let router = app(tiny_state());
        let body = json!({"prompt":"hello","temperature":0,"max_tokens":2,
            "seed":7,"top_k":8,"typ_p":0.9,"repeat_penalty":1.1,
            "repeat_last_n":-1,"logit_bias":{"5":100},"echo":false});
        let response = request(router.clone(), "/v1/completions", body.clone()).await;
        let status = response.status();
        let buffered = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{buffered}");
        assert_eq!(buffered["model"], "tiny-llm");
        assert_eq!(buffered["choices"][0]["text"], "world world");
        assert_eq!(buffered["usage"]["completion_tokens"], 2);
        let mut streamed = body;
        streamed["stream"] = json!(true);
        streamed["stream_options"] = json!({"include_usage":true});
        let response = request(router.clone(), "/v1/completions", streamed).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let events = sse_json_events(&bytes);
        let usage = events.last().unwrap();
        assert_eq!(usage["model"], "tiny-llm");
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"], buffered["usage"]);
        assert_eq!(
            events
                .iter()
                .filter_map(|row| row["choices"][0]["text"].as_str())
                .collect::<String>(),
            "world world"
        );
        assert!(
            std::str::from_utf8(&bytes)
                .unwrap()
                .ends_with("data: [DONE]\n\n")
        );
        // -1 leaves only the server/context cap, rather than failing usize parsing.
        let response=request(router.clone(),"/v1/completions",json!({
            "prompt":"hello","temperature":0,"max_tokens":-1,"logit_bias":{"5":100},"stop":["world"]
        })).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["choices"][0]["text"], "");
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["usage"]["completion_tokens"], 1);
        let response=request(router,"/v1/completions",json!({
            "prompt":"hello","temperature":0,"max_tokens":2,"logit_bias":{"5":100},"stop":["world"],"stream":true
        })).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        assert_eq!(
            sse_json_events(&bytes)
                .iter()
                .filter_map(|row| row["choices"][0]["text"].as_str())
                .collect::<String>(),
            ""
        );
    }
    #[tokio::test]
    async fn legacy_completion_rejects_dropped_controls_and_invalid_common_sampling() {
        let router = app(tiny_state());
        for (control, field) in [
            (json!({"samplers":["unknown"]}), "samplers"),
            (json!({"misspelled_control":true}), "misspelled_control"),
            (json!({"logit_bias":{"999999":100}}), "token"),
            (json!({"seed":-2}), "seed"),
            (json!({"seed":true}), "seed"),
            (json!({"temperature":"warm"}), "temperature"),
            (json!({"echo":true}), "echo"),
            (
                json!({"chat_template_kwargs":{"x":true}}),
                "chat_template_kwargs",
            ),
            (json!({"logprobs":true}), "logprobs"),
        ] {
            let mut body = json!({"prompt":"hello","max_tokens":1});
            body.as_object_mut()
                .unwrap()
                .extend(control.as_object().unwrap().clone());
            let response = request(router.clone(), "/v1/completions", body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{field}");
            let body = json_body(response).await;
            assert_eq!(body["error"]["type"], "invalid_request_error");
            assert!(
                body["error"]["message"].as_str().unwrap().contains(field),
                "{body}"
            );
        }
    }
    #[tokio::test]
    async fn completion_routes_apply_llama_prediction_budget_and_report_its_field() {
        let router = app(tiny_state());
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            let mut body = json!({
                "n_predict": 1.0, "max_tokens": 2.0, "temperature": 0,
                "ignore_eos": true, "logit_bias": {"5": 100}
            });
            if path == "/v1/chat/completions" {
                body["messages"] = json!([{"role":"user","content":"hello"}]);
            } else {
                body["prompt"] = json!("hello");
            }
            let response = request(router.clone(), path, body.clone()).await;
            let status = response.status();
            let result = json_body(response).await;
            assert_eq!(status, StatusCode::OK, "{path}: {result}");
            if path == "/completion" {
                assert_eq!(result["tokens_predicted"], 1, "{result}");
            } else {
                assert_eq!(result["usage"]["completion_tokens"], 1, "{result}");
                assert_eq!(result["choices"][0]["finish_reason"], "length", "{result}");
                let mut streamed = body.clone();
                streamed["n_predict"] = json!(1.9);
                streamed["stream"] = json!(true);
                streamed["stream_options"] = json!({"include_usage":true});
                let response = request(router.clone(), path, streamed).await;
                assert_eq!(response.status(), StatusCode::OK, "{path}");
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                let events = sse_json_events(&bytes);
                assert_eq!(events.last().unwrap()["usage"]["completion_tokens"], 1);
                assert!(bytes.ends_with(b"data: [DONE]\n\n"), "{path}");
            }

            for (value, reason) in [
                (json!(100_000), "server cap"),
                (json!(2_147_483_648.0), "2147483647"),
                (json!(-2.0), "2147483647"),
                (json!("1"), "must be numeric"),
            ] {
                body["n_predict"] = value;
                let response = request(router.clone(), path, body.clone()).await;
                assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
                let error = json_body(response).await;
                assert_eq!(error["error"]["type"], "invalid_request_error");
                let message = error["error"]["message"].as_str().unwrap();
                assert!(
                    message.contains("n_predict") && message.contains(reason),
                    "{path}: {error}"
                );
            }

            body["max_completion_tokens"] = json!(1);
            let response = request(router.clone(), path, body).await;
            let status = response.status();
            let result = json_body(response).await;
            assert_eq!(status, StatusCode::OK, "{path}: {result}");
            if path == "/completion" {
                assert_eq!(result["tokens_predicted"], 1, "{result}");
            } else {
                assert_eq!(result["usage"]["completion_tokens"], 1, "{result}");
            }
        }
        let response = request(
            router,
            "/v1/chat/completions",
            json!({"messages":[{"role":true,"content":"hello"}],"n_predict":1}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let error = json_body(response).await;
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("messages[0].role"),
            "{error}"
        );
    }
    #[tokio::test]
    async fn native_prediction_budget_zero_overrides_max_tokens_for_prefill() {
        let router = app(tiny_state());
        let response = request(
            router,
            "/completion",
            json!({"prompt":"hello","n_predict":0,"max_tokens":2}),
        )
        .await;
        let status = response.status();
        let body = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["tokens_predicted"], 0, "{body}");
        assert!(body["tokens_evaluated"].as_u64().unwrap() > 0, "{body}");
    }
    #[tokio::test]
    async fn non_generation_chat_routes_reject_duplicate_typed_json_fields() {
        let router = app(tiny_state());
        for path in [
            "/apply-template",
            "/chat/completions/input_tokens",
            "/v1/chat/completions/input_tokens",
        ] {
            for (body, field) in [
                (
                    r#"{"messages":[{"role":"user","content":"first"}],"messages":[{"role":"user","content":"second"}]}"#,
                    "messages",
                ),
                (
                    r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":1,"max_tokens":2}"#,
                    "max_tokens",
                ),
            ] {
                let response = router
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri(path)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let error = json_body(response).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {error}");
                assert_eq!(error["error"]["type"], "invalid_request_error");
                assert!(
                    error["error"]["message"]
                        .as_str()
                        .unwrap()
                        .contains(&format!("duplicate field `{field}`")),
                    "{path}: {error}"
                );
            }
        }
    }
    #[tokio::test]
    async fn native_errors_and_token_count_are_actionable() {
        let router = app(tiny_state());
        for (body, field) in [
            (json!({"prompt":[999999],"n_predict":1}), "token id"),
            (
                json!({"prompt":"hello","n_predict":-2,"max_tokens":1}),
                "n_predict",
            ),
        ] {
            let response = request(router.clone(), "/completion", body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                json_body(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(field)
            );
        }
        let response = request(
            router.clone(),
            "/infill",
            json!({"input_prefix":"hello","input_suffix":"world","n_predict":1}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("FIM")
        );
        let response = request(
            router,
            "/v1/chat/completions/input_tokens",
            json!({"messages":[{"role":"user","content":"hello"}]}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(json_body(response).await["input_tokens"].as_u64().unwrap() > 0);
    }
    #[tokio::test]
    async fn logit_bias_controls_real_greedy_generation_and_validates_vocabulary() {
        let router = app(tiny_state());
        let target = fixture_tokenizer()
            .inner()
            .encode("world", false)
            .unwrap()
            .get_ids()[0];
        let response = request(router.clone(), "/completion", json!({"prompt":"hello","n_predict":1,"temperature":0,"return_tokens":true,"logit_bias":{(target.to_string()):1000}})).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await["tokens"], json!([target]));
        let response = request(router.clone(), "/completion", json!({"prompt":"hello","n_predict":1,"temperature":0,"return_tokens":true,"logit_bias":[["world",1000]]})).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await["tokens"], json!([target]));
        for biases in [
            json!({"999999":2}),
            json!([[target, 2], [target, false]]),
            json!([[target, true]]),
        ] {
            let response = request(
                router.clone(),
                "/completion",
                json!({"prompt":"hello","n_predict":1,"logit_bias":biases}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                json_body(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("logit_bias")
            );
        }
    }

    #[tokio::test]
    async fn speech_pcm_formats_preserve_declared_rate_channels_and_sample_values() {
        let router = app(speech_state());
        let mut wav = Vec::new();
        for (path, format, mime, width) in [
            ("/tts", "wav", "audio/wav", 0),
            (
                "/tts",
                "pcm16",
                "audio/pcm;rate=24000;channels=2;encoding=signed-int;bits=16",
                2,
            ),
            (
                "/v1/audio/speech",
                "pcm",
                "audio/pcm;rate=24000;channels=2;encoding=signed-int;bits=16",
                2,
            ),
            (
                "/audio/speech",
                "pcm",
                "audio/pcm;rate=24000;channels=2;encoding=signed-int;bits=16",
                2,
            ),
            (
                "/tts",
                "pcm",
                "audio/pcm;rate=24000;channels=2;encoding=float;bits=32",
                4,
            ),
        ] {
            let response = request(
                router.clone(),
                path,
                json!({"model":"speech-wav","input":"hello world","response_format":format}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK, "{path} {format}");
            assert_eq!(response.headers()[header::CONTENT_TYPE], mime);
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            match width {
                0 => wav = bytes.to_vec(),
                2 => assert_eq!(bytes.as_ref(), &wav[44..], "{path} {format}"),
                4 => {
                    assert_eq!(bytes.len(), (wav.len() - 44) * 2);
                    for (float, pcm) in bytes.chunks_exact(4).zip(wav[44..].chunks_exact(2)) {
                        let float = f32::from_le_bytes(float.try_into().unwrap());
                        assert!(float.is_finite());
                        assert_eq!(
                            (float.clamp(-1.0, 1.0) * 32767.0).round() as i16,
                            i16::from_le_bytes(pcm.try_into().unwrap())
                        );
                    }
                }
                _ => unreachable!(),
            }
        }
        for (path, body) in [
            ("/tts", json!({"input":"hi","response_format":"mp3"})),
            (
                "/v1/audio/speech",
                json!({"model":"speech-wav","input":"hi","response_format":"pcm16"}),
            ),
            (
                "/tts",
                json!({"input":"hi","response_format":"pcm","stream":true}),
            ),
        ] {
            let response = request(router.clone(), path, body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(json_body(response).await["error"]["message"].is_string());
        }
    }

    #[tokio::test]
    async fn native_tts_executes_declared_speech_and_rejects_ignored_controls() {
        let router = app(speech_state());
        for field in ["input", "prompt"] {
            let mut body = json!({"raw_prompt":false,"speed":1,"seed":-1});
            body[field] = json!("hello world");
            let response = request(router.clone(), "/tts", body).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()[header::CONTENT_TYPE], "audio/wav");
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            assert_eq!(&bytes[..4], b"RIFF");
            assert_eq!(&bytes[8..12], b"WAVE");
            assert!(bytes.len() > 44);
        }
        let response = request(
            router.clone(),
            "/tts",
            json!({"input":"hello world","raw_prompt":true}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "audio/wav");
        for body in [
            json!({"input":"hi","prompt":"hi"}),
            json!({"input":"hi","raw_prompt":true,"instructions":"conflict"}),
            json!({"input":"hi","voice":"unconfigured"}),
            json!({"input":"hi","speed":2}),
        ] {
            let response = request(router.clone(), "/tts", body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(json_body(response).await["error"]["message"].is_string());
        }
        let response = request(
            router,
            "/v1/audio/speech",
            json!({"model":"speech-wav","input":"hi","voice":"unconfigured"}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("voice")
        );
    }

    #[tokio::test]
    async fn client_request_failures_have_protocol_invalid_request_types() {
        let router = app(tiny_state());
        for (path, body) in [
            ("/v1/chat/completions", json!({"messages":[]})),
            (
                "/v1/completions",
                json!({"model":"tiny-llm","prompt":"hi","max_tokens":0}),
            ),
            ("/v1/embeddings", json!({"model":"tiny-llm","input":[]})),
        ] {
            let response = request(router.clone(), path, body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(
                json_body(response).await["error"]["type"],
                "invalid_request_error"
            );
        }
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from("{"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = json_body(response).await;
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"].as_str().unwrap().contains("JSON"));
    }

    #[tokio::test]
    async fn messages_errors_include_anthropic_envelopes_for_handlers_and_extractors() {
        let router = app(tiny_state());
        for (path, body, status, kind) in [
            (
                "/v1/messages",
                json!({"messages":[],"max_tokens":1}),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            ),
            (
                "/v1/messages",
                json!({"model":"absent","messages":[{"role":"user","content":"hi"}],"max_tokens":1}),
                StatusCode::NOT_FOUND,
                "not_found_error",
            ),
            (
                "/v1/messages/count_tokens",
                json!({}),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            ),
        ] {
            let response = request(router.clone(), path, body).await;
            assert_eq!(response.status(), status);
            let body = json_body(response).await;
            assert_eq!(body["type"], "error");
            assert_eq!(body["error"]["type"], kind);
            assert!(body["error"]["message"].is_string());
        }
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from("{"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = json_body(response).await;
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    async fn not_found_errors_use_native_protocol_classifications() {
        let router = app(tiny_state());
        let response = request(
            router.clone(),
            "/v1/chat/completions",
            json!({"model":"absent","messages":[{"role":"user","content":"hi"}]}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let body = json_body(response).await;
        assert_eq!(body["error"]["type"], "not_found_error");
        assert_eq!(body["error"]["code"], 404);
        let response = request(router, "/not-served", json!({})).await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let body = json_body(response).await;
        assert_eq!(body["error"]["type"], "not_found_error");
        assert_eq!(body["error"]["code"], 404);
    }

    #[tokio::test]
    async fn native_token_pieces_preserve_incomplete_utf8_bytes_over_http() {
        let scratch = tempfile::tempdir().unwrap();
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        copy_tree(&fixtures.join("tiny-llm"), scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let mut vocab = tokenizer["model"]["vocab"].as_object().unwrap().clone();
        vocab.remove("hello");
        vocab.remove("world");
        vocab.insert("<0xC3>".into(), json!(4));
        vocab.insert("<0xA9>".into(), json!(5));
        tokenizer["model"] = json!({"type":"BPE","unk_token":"<unk>","byte_fallback":true,"vocab":vocab,"merges":[]});
        tokenizer["decoder"] = json!({"type":"ByteFallback"});
        std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("byte-pieces".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let response = request(
            router.clone(),
            "/tokenize",
            json!({"content":"é","with_pieces":true}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(
            body["tokens"],
            json!([{"id":4,"piece":[195]},{"id":5,"piece":[169]}])
        );
        let response = request(router.clone(), "/detokenize", json!({"tokens":[4,5]})).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await["content"], "é");
        let response = request(
            router.clone(),
            "/completion",
            json!({
                "prompt":[2,4,3],"n_predict":2,"temperature":0,"logit_bias":{"4":100}
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let expected = json_body(response).await;
        assert!(!expected["content"].as_str().unwrap().is_empty());
        let response = request(
            router,
            "/completion",
            json!({
                "prompt":[2,4,3],"n_predict":2,"temperature":0,"logit_bias":{"4":100},"stream":true
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let events = sse_json_events(&bytes);
        assert_eq!(events.last().unwrap()["stop"], true);
        let text = events
            .iter()
            .map(|event| event["content"].as_str().unwrap())
            .collect::<String>();
        assert_eq!(text, expected["content"].as_str().unwrap());
    }

    #[tokio::test]
    async fn native_tokenization_can_treat_special_tokens_as_plain_text() {
        let scratch = tempfile::tempdir().unwrap();
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        copy_tree(&fixtures.join("tiny-llm"), scratch.path());
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        tokenizer["added_tokens"] = json!([{"id":31,"content":"tok31","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
        std::fs::write(path, serde_json::to_string(&tokenizer).unwrap()).unwrap();
        let router = app(AppState::load_with_config(
            scratch.path(),
            Some("special-policy".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        for (parse, add, expected) in [
            (true, false, json!([4, 31, 5])),
            (false, false, json!([1])),
            (true, true, json!([2, 4, 31, 5, 3])),
            (false, true, json!([2, 1, 3])),
            (true, false, json!([4, 31, 5])),
        ] {
            let response = request(
                router.clone(),
                "/tokenize",
                json!({"content":"hellotok31world","parse_special":parse,"add_special":add}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(json_body(response).await["tokens"], expected);
        }
    }

    #[tokio::test]
    async fn media_input_token_counts_match_real_multimodal_inference() {
        let scratch = tempfile::tempdir().unwrap();
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        let package = scratch.path().join("vlm");
        copy_tree(&fixtures.join("onnx_genai_workflows/vlm"), &package);
        install_workflow_text_tokenizer(&fixtures, &package);
        let tokenizer_path = package.join("tokenizer.json");
        let mut tokenizer: Value =
            serde_json::from_str(&std::fs::read_to_string(&tokenizer_path).unwrap()).unwrap();
        tokenizer["added_tokens"] = json!([{"id":31,"content":"tok31","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
        std::fs::write(&tokenizer_path, serde_json::to_string(&tokenizer).unwrap()).unwrap();
        let metadata_path = package.join("inference_metadata.yaml");
        let mut metadata: Value =
            serde_yaml::from_str(&std::fs::read_to_string(&metadata_path).unwrap()).unwrap();
        metadata["package"]["tokenizer"]["special_tokens"]["image_token_id"] = json!(31);
        std::fs::write(&metadata_path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
        let state = AppState::load_with_config(
            &package,
            Some("vlm-counter".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap();
        let router = app(state);
        let image = png_data_uri(1, 1);
        let messages = json!([{"role":"user","content":[{"type":"text","text":"describe"},{"type":"image_url","image_url":{"url":image}}]}]);
        let template = request(
            router.clone(),
            "/apply-template",
            json!({"messages":messages}),
        )
        .await;
        assert_eq!(template.status(), StatusCode::OK);
        assert!(
            json_body(template).await["prompt"]
                .as_str()
                .unwrap()
                .contains("tok31")
        );
        let response = request(
            router.clone(),
            "/v1/chat/completions",
            json!({"messages":messages,"max_tokens":1,"temperature":0}),
        )
        .await;
        let status = response.status();
        let generation = json_body(response).await;
        assert_eq!(status, StatusCode::OK, "{generation}");
        let expected = generation["usage"]["prompt_tokens"].as_u64().unwrap();
        assert!(
            expected >= 4,
            "expanded image must contribute its declared patch count"
        );
        for (path, body) in [
            (
                "/v1/chat/completions/input_tokens",
                json!({"messages":messages}),
            ),
            (
                "/v1/responses/input_tokens",
                json!({"input":[{"role":"user","content":[{"type":"input_text","text":"describe"},{"type":"input_image","image_url":image}]}]}),
            ),
            (
                "/v1/messages/count_tokens",
                json!({"messages":[{"role":"user","content":[{"type":"text","text":"describe"},{"type":"image","source":{"type":"url","url":image}}]}]}),
            ),
        ] {
            let response = request(router.clone(), path, body).await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = json_body(response).await;
            assert_eq!(body["input_tokens"], expected);
            if path.contains("messages") {
                assert!(body.get("object").is_none());
            } else {
                assert_eq!(body["object"], "response.input_tokens");
            }
        }
    }

    fn multimodal_ranking_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/reranking_multimodal")
    }
    fn ranking_image(name: &str) -> String {
        use base64::Engine as _;
        base64::engine::general_purpose::STANDARD
            .encode(std::fs::read(multimodal_ranking_root().join(name)).unwrap())
    }
    #[tokio::test]
    async fn reranking_multimodal_aliases_execute_real_ordered_images() {
        let router = app(AppState::load_with_config(
            &multimodal_ranking_root(),
            Some("vision-ranker".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let props = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/props")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(props.status(), StatusCode::OK);
        let props = json_body(props).await;
        assert_eq!(
            props["nxrt_capabilities"]["reranking_image_limits"],
            json!({"query":1,"document":2})
        );
        assert_eq!(
            props["modalities"]["vision"], false,
            "reranking application inputs do not grant chat image ownership"
        );
        let white = ranking_image("white.png");
        let black = format!("data:image/png;base64,{}", ranking_image("black.png"));
        for path in ["/rerank", "/reranking", "/v1/rerank", "/v1/reranking"] {
            let response = request(
                router.clone(),
                path,
                json!({
                    "query":{"text":"hello","image":white},
                    "documents":[
                        {"text":["hel","lo"],"image":[white,black]},
                        {"text":"hello","image":[black,white]},
                        {"text":"hello","image":[white,white]}
                    ]
                }),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = json_body(response).await;
            assert_eq!(
                body["results"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|row| row["index"].as_u64().unwrap())
                    .collect::<Vec<_>>(),
                vec![2, 1, 0]
            );
            for (row, distance) in body["results"]
                .as_array()
                .unwrap()
                .iter()
                .zip([0.0_f64, 1.0, 2.0])
            {
                assert!(
                    (row["relevance_score"].as_f64().unwrap() - 1.0 / (1.0 + distance.exp())).abs()
                        < 1e-5,
                    "{body}"
                );
            }
            assert_eq!(body["usage"]["prompt_tokens"], 15);
        }
        let response = request(
            router.clone(),
            "/rerank",
            json!({
                "query":{"image":white}, "texts":[{"image":[white,white]}], "return_text":true
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body[0]["text"], "");
        assert!((body[0]["score"].as_f64().unwrap() - 0.5).abs() < 1e-6);
    }
    #[tokio::test]
    async fn reranking_multimodal_admits_counts_before_fetch_and_enforces_media_budget() {
        let root = multimodal_ranking_root();
        let white = ranking_image("white.png");
        let black = ranking_image("black.png");
        let limit = std::fs::read(root.join("white.png")).unwrap().len();
        let state = AppState::load_with_config(
            &root,
            Some("limited-vision-ranker".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_rerank_media_bytes: std::num::NonZeroUsize::new(limit).unwrap(),
                ..Default::default()
            },
        )
        .unwrap();
        let router = app(state);
        // Shared sources occupy one allocation even across query and multiple pairs.
        let response=request(router.clone(),"/rerank",json!({"query":{"image":white},"documents":[{"image":[white,white]},{"image":[white,white]}]})).await;
        assert_eq!(response.status(), StatusCode::OK);
        for (body, expected) in [
            (
                json!({"query":{"image":white},"documents":[{"image":[white,black]}]}),
                "--max-rerank-media-bytes",
            ),
            (
                json!({"query":{"image":white},"documents":[{"image":["http://127.0.0.1:9/unreachable",white,white]}]}),
                "declares 2",
            ),
            (
                json!({"query":"hello","documents":[{"image":[white,white]}]}),
                "query.image",
            ),
            (
                json!({"query":{"image":"AAAA"},"documents":[{"image":[white,white]}]}),
                "not a supported encoded image",
            ),
            (
                json!({"query":{"image":[1]},"documents":[{"image":[white,white]}]}),
                "query.image[0]",
            ),
            (
                json!({"query":{"image":white,"video":"clip"},"documents":[{"image":[white,white]}]}),
                "video/fps/max_frames",
            ),
        ] {
            let response = request(router.clone(), "/rerank", body).await;
            assert!(response.status().is_client_error());
            let body = json_body(response).await;
            assert!(
                body["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(expected),
                "{body}"
            );
        }
    }
    #[tokio::test]
    async fn reranking_multimodal_fetches_reused_http_images_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&calls);
        let bytes = std::fs::read(multimodal_ranking_root().join("white.png")).unwrap();
        let upstream = axum::Router::new().route(
            "/image.png",
            axum::routing::get(move || {
                let bytes = bytes.clone();
                let count = Arc::clone(&count);
                async move {
                    count.fetch_add(1, Ordering::Relaxed);
                    ([(axum::http::header::CONTENT_TYPE, "image/png")], bytes)
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, upstream).await.unwrap();
        });
        let url = format!("http://{address}/image.png");
        let router = app(AppState::load_with_config(
            &multimodal_ranking_root(),
            Some("http-vision-ranker".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let response = request(
            router,
            "/rerank",
            json!({"query":{"image":url},"documents":[{"image":[url,url]},{"image":[url,url]}]}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        task.abort();
    }

    #[tokio::test]
    async fn reranking_multimodal_validates_pixel_payload_before_submission() {
        use base64::Engine as _;
        let bytes = std::fs::read(multimodal_ranking_root().join("truncated_pixels.png")).unwrap();
        assert_eq!(
            image::ImageReader::new(Cursor::new(&bytes))
                .with_guessed_format()
                .unwrap()
                .into_dimensions()
                .unwrap(),
            (1, 1),
            "the fixture must pass header-only validation"
        );
        let truncated = base64::engine::general_purpose::STANDARD.encode(bytes);
        let white = ranking_image("white.png");
        let router = app(AppState::load_with_config(
            &multimodal_ranking_root(),
            Some("truncated-media".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap());
        let response = request(
            router,
            "/rerank",
            json!({"query":{"image":truncated},"documents":[{"image":[white,white]}]}),
        )
        .await;
        let status = response.status();
        let body = json_body(response).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("query.image[0]"),
            "{body}"
        );
    }

    fn ranking_state() -> AppState {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/reranking");
        AppState::load_with_config(
            &root,
            Some("pair-ranker".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap()
    }
    #[tokio::test]
    async fn reranking_aliases_execute_real_pairs_and_return_native_jina_and_tei_shapes() {
        let router = app(ranking_state());
        for path in ["/reranking", "/rerank", "/v1/rerank", "/v1/reranking"] {
            let response = request(
                router.clone(),
                path,
                json!({"query":"hello","documents":["world","hello","the"],"top_n":2}),
            )
            .await;
            let status = response.status();
            let body = json_body(response).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            assert_eq!(body["model"], "pair-ranker");
            assert_eq!(body["object"], "list");
            assert_eq!(body["results"][0]["index"], 1);
            assert_eq!(body["results"][1]["index"], 0);
            assert_eq!(body["results"].as_array().unwrap().len(), 2);
            assert_eq!(body["usage"]["prompt_tokens"], 15);
            assert!((body["results"][0]["relevance_score"].as_f64().unwrap() - 0.5).abs() < 1e-6);
        }
        let response=request(router.clone(),"/v1/rerank",json!({"query":{"text":["wor","ld"]},"texts":[{"text":["hel","lo"]},"world"],"return_text":true})).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert!(body.is_array());
        assert_eq!(body[0]["index"], 1);
        assert_eq!(body[0]["text"], "world");
        assert!(body[0].get("relevance_score").is_none());
        let response = request(
            router.clone(),
            "/rerank",
            json!({"query":"hello","documents":["world","hello"],"top_n":0}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["results"], json!([]));
        assert_eq!(body["usage"]["prompt_tokens"], 10);
        let response = request(
            router.clone(),
            "/rerank",
            json!({"query":"hello","documents":["hello"],"texts":["world"],"return_text":true}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert!(body.is_array());
        assert_eq!(body[0]["text"], "hello");
        let response = router
            .oneshot(
                Request::builder()
                    .uri("/props")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            json_body(response).await["nxrt_capabilities"]["reranking"],
            true
        );
    }
    #[tokio::test]
    async fn reranking_rejects_unsupported_models_media_and_resource_overruns() {
        let router = app(ranking_state());
        for body in [
            json!({"query":"hello","documents":[]}),
            json!({"query":{"image":"data:image/png;base64,AAAA"},"documents":["hello"]}),
            json!({"query":"hello","documents":["hello"],"top_n":-1}),
            json!({"query":"hello","documents":[{"text":[1]}]}),
        ] {
            let response = request(router.clone(), "/rerank", body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(
                json_body(response).await["error"]["type"],
                "invalid_request_error"
            );
        }
        let response = request(
            app(tiny_state()),
            "/rerank",
            json!({"query":"hello","documents":["hello"]}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            json_body(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains("reranking profile")
        );
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/reranking");
        let state = AppState::load_with_config(
            &root,
            Some("pair-ranker".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                max_rerank_input_tokens: std::num::NonZeroUsize::new(4).unwrap(),
                max_rerank_documents: std::num::NonZeroUsize::new(1).unwrap(),
                ..Default::default()
            },
        )
        .unwrap();
        for documents in [json!(["hello"]), json!(["hello", "world"])] {
            let response = request(
                app(state.clone()),
                "/rerank",
                json!({"query":"hello","documents":documents}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let body = json_body(response).await;
            assert!(
                body["error"]["message"].as_str().unwrap().contains("limit")
                    || body["error"]["message"].as_str().unwrap().contains("items")
            );
        }
    }

    #[tokio::test]
    async fn alternate_protocols_use_real_generation_and_usage() {
        let router = app(tiny_state());
        for (path, body, protocol) in [
            (
                "/v1/responses",
                json!({"input":"hello","max_output_tokens":2,"temperature":0}),
                "response",
            ),
            (
                "/v1/messages",
                json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":2,"temperature":0}),
                "message",
            ),
        ] {
            let response = request(router.clone(), path, body.clone()).await;
            assert_eq!(response.status(), StatusCode::OK);
            let result = json_body(response).await;
            assert!(result["usage"]["input_tokens"].as_u64().unwrap() > 0);
            assert!(result["usage"]["output_tokens"].as_u64().unwrap() > 0);
            assert_eq!(
                result[if protocol == "response" {
                    "object"
                } else {
                    "type"
                }],
                protocol
            );
            let mut streaming = body;
            streaming["stream"] = json!(true);
            let response = request(router.clone(), path, streaming).await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            let events = sse_json_events(&bytes);
            assert!(
                !events.iter().any(|event| event["type"] == "error"),
                "{events:?}"
            );
            assert!(
                events.iter().any(|event| event["type"]
                    == if protocol == "response" {
                        "response.completed"
                    } else {
                        "message_stop"
                    })
                    || events
                        .iter()
                        .any(|event| event["type"] == "response.incomplete")
            );
        }
        for (path, body) in [
            ("/v1/responses/input_tokens", json!({"input":"hello"})),
            (
                "/v1/messages/count_tokens",
                json!({"messages":[{"role":"user","content":"hello"}]}),
            ),
        ] {
            let response = request(router.clone(), path, body).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert!(json_body(response).await["input_tokens"].as_u64().unwrap() > 0);
        }
    }
    #[tokio::test]
    async fn conversation_replay_http_contract_is_byte_exact_and_non_enumerable() {
        let router = app(tiny_state());
        let response = router.clone().oneshot(Request::builder().method("POST").uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE,"application/json").header("x-conversation-id","known::tiny-llm")
            .body(Body::from(json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":2,"stream":true,"return_progress":true,"timings_per_token":true}).to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let original = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let events = sse_json_events(&original);
        assert_eq!(
            events
                .iter()
                .filter(|event| event.get("prompt_progress").is_some())
                .count(),
            2
        );
        assert!(events.iter().any(|event| event.get("timings").is_some()));
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/stream?conv_id=known::tiny-llm&from=0")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            to_bytes(response.into_body(), usize::MAX).await.unwrap(),
            original
        );
        let response = request(
            router.clone(),
            "/v1/streams/lookup",
            json!({"conversation_ids":["unknown"]}),
        )
        .await;
        assert_eq!(json_body(response).await, json!([]));
        let response = request(
            router.clone(),
            "/v1/streams/lookup",
            json!({"conversation_ids":["known"]}),
        )
        .await;
        let body = json_body(response).await;
        assert_eq!(body[0]["conversation_id"], "known::tiny-llm");
        assert_eq!(body[0]["is_done"], true);
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri("/v1/stream?conv_id=known::tiny-llm")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NO_CONTENT);
        let response = router
            .oneshot(
                Request::builder()
                    .uri("/v1/stream?conv_id=known::tiny-llm")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }
}

async fn assert_declared_output_projection(
    prefix: &str,
    generated: &str,
    cases: &[(Option<&str>, &str, &str)],
) {
    let scratch = tempfile::tempdir().unwrap();
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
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
    vocab.insert(generated.into(), json!(22));
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    std::fs::write(
        scratch.path().join("tokenizer_config.json"),
        json!({
            "chat_template":(["{% for m in messages %}{{ m.content }}{% endfor %}<assistant>", prefix].concat()),
            "response_template":{"start_anchor":"<assistant>","fields":{
                "content":{"content":"text"},
                "reasoning_content":{"open":"<think>","close":"</think>","content":"text"}
            }}
        })
        .to_string(),
    )
    .unwrap();
    let router = app(AppState::load_with_config(
        scratch.path(),
        Some("declared-output".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .unwrap());
    for &(stop, expected_content, expected_reasoning) in cases {
        for stream in [false, true] {
            for logprobs in [false, true] {
                let mut body = json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1,"temperature":0,
                "logit_bias":{"22":1000},"stream":stream,"logprobs":logprobs});
                if let Some(stop) = stop {
                    body["stop"] = json!(stop);
                }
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
                if stream {
                    let text = std::str::from_utf8(&bytes).unwrap();
                    let mut content = String::new();
                    let mut reasoning = String::new();
                    for line in text.lines().filter_map(|line| line.strip_prefix("data: ")) {
                        if line == "[DONE]" {
                            continue;
                        }
                        let chunk: Value = serde_json::from_str(line).unwrap();
                        assert!(chunk.get("error").is_none(), "{chunk}");
                        content.push_str(
                            chunk["choices"][0]["delta"]["content"]
                                .as_str()
                                .unwrap_or(""),
                        );
                        reasoning.push_str(
                            chunk["choices"][0]["delta"]["reasoning_content"]
                                .as_str()
                                .unwrap_or(""),
                        );
                    }
                    assert_eq!(content, expected_content, "{text}");
                    assert_eq!(reasoning, expected_reasoning, "{text}");
                } else {
                    let value: Value = serde_json::from_slice(&bytes).unwrap();
                    assert_eq!(
                        value["choices"][0]["message"]["content"], expected_content,
                        "{value}"
                    );
                    assert_eq!(
                        value["choices"][0]["message"]["reasoning_content"]
                            .as_str()
                            .unwrap_or(""),
                        expected_reasoning,
                        "{value}"
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn declared_response_template_projects_real_generation_for_buffered_and_streamed_chat() {
    assert_declared_output_projection(
        "",
        "<think>秘密</think>答案",
        &[
            (None, "答案", "秘密"),
            (Some("密"), "", "秘"),
            (Some("案"), "答", "秘密"),
        ],
    )
    .await;
}

#[tokio::test]
async fn ordinary_template_prefill_is_emitted_for_buffered_streamed_and_logprob_chat() {
    assert_declared_output_projection(
        "<think>预填",
        "秘密</think>答案",
        &[
            (None, "答案", "预填秘密"),
            (Some("密"), "", "预填秘"),
            (Some("案"), "答", "预填秘密"),
        ],
    )
    .await;
    assert_declared_output_projection(
        "预填",
        "答案",
        &[
            (None, "预填答案", ""),
            (Some("案"), "预填答", ""),
            (Some("答"), "预填", ""),
        ],
    )
    .await;
}
