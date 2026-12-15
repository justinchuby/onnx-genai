use super::*;

fn context_fixture(kind: &str) -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/hosted_token_policy");
    for entry in std::fs::read_dir(&source).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), root.path().join(entry.file_name())).unwrap();
    }
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    metadata["model"] = json!({"max_sequence_length":32});
    // A literal authored input lets the real text HTTP transport run the same
    // hosted Native graph without inventing a media attachment protocol.
    let media = &mut metadata["pipeline"]["workflow"]["inputs"]["request.media"];
    media["role"] = json!({"kind":"opaque"});
    media["source"] = json!({"kind":"literal"});
    media["required"] = json!(false);
    let mut logits = vec![-20.0; 32];
    logits[4] = 20.0;
    media["default"] = json!(logits);
    if kind == "graph-owned" {
        let select = &mut metadata["pipeline"]["workflow"]["components"]["select"];
        select.as_object_mut().unwrap().remove("contract");
        select["implementation"] = json!({"kind":"onnx","artifact":"sampler.onnx.textproto"});
        std::fs::write(root.path().join("sampler.onnx.textproto"), r#"ir_version: 10
opset_import { domain: "" version: 21 }
graph {name: "authored_sampler"
 node {input: "logits" output: "token" op_type: "ArgMax" attribute {name: "axis" i: -1 type: INT} attribute {name: "keepdims" i: 1 type: INT}}
 node {output: "active" op_type: "Constant" attribute {name: "value" type: TENSOR t {data_type: 9 dims: 1 int32_data: 1}}}
 input {name: "logits" type {tensor_type {elem_type: 1 shape {dim {dim_value: 1} dim {dim_value: 32}}}}}
 output {name: "token" type {tensor_type {elem_type: 7 shape {dim {dim_value: 1} dim {dim_value: 1}}}}}
 output {name: "active" type {tensor_type {elem_type: 9 shape {dim {dim_value: 1}}}}}
}"#).unwrap();
    } else if kind == "backend-fault" {
        // Dynamic indices are graph inputs, so admission succeeds and actual
        // Native Gather execution discovers the invalid index20 against extent1.
        std::fs::write(
            root.path().join("negate.onnx.textproto"),
            r#"ir_version: 10
opset_import { domain: "" version: 21 }
graph {name: "dynamic_gather_failure"
 node {input:"x" output:"indices" op_type:"Cast" attribute{name:"to" i:7 type:INT}}
 node {input:"data" input:"indices" output:"y" op_type:"Gather" attribute{name:"axis" i:0 type:INT}}
 initializer {name:"data" data_type:1 dims:1 float_data:1}
 input {name:"x" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:32}}}}}
 output {name:"y" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:32}}}}}
}"#,
        )
        .unwrap();
    }
    std::fs::write(&path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
    root
}

async fn context_completion(
    router: axum::Router,
    model: &str,
    prompt: Vec<u32>,
) -> axum::response::Response {
    router
        .oneshot(
            Request::post("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({"model":model,"prompt":prompt,"max_tokens":1,"temperature":0})
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn native_context_refusals_return_http400_before_forward_and_healthy_retry_runs() {
    let hosted = context_fixture("hosted");
    let owned = context_fixture("graph-owned");
    let backend = context_fixture("backend-fault");
    let config = ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        engine_config: EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            context_limit: std::num::NonZeroUsize::new(16),
            ..Default::default()
        },
        ..Default::default()
    };
    let metrics = config.execution_metrics.clone();
    let specs = [
        ("hosted", hosted.path()),
        ("owned", owned.path()),
        ("backend", backend.path()),
    ]
    .into_iter()
    .map(|(id, path)| ModelSpec {
        preset: None,
        id: id.into(),
        path: Arc::from(path),
        package_variant: None,
        eager: true,
        warmup: false,
        pinned: false,
    })
    .collect();
    let router = app(AppState::load_from_specs(specs, config).unwrap());
    let before = metrics.snapshot();
    let response = context_completion(router.clone(), "owned", vec![4]).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 64 * 1024).await.unwrap()).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("context_limit")
    );
    let response = context_completion(router.clone(), "hosted", vec![4; 16]).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let rejected = metrics.snapshot();
    assert_eq!(rejected.ordinary_forwards, before.ordinary_forwards);
    assert_eq!(rejected.unclassified_forwards, before.unclassified_forwards);
    let response = context_completion(router.clone(), "hosted", vec![4]).await;
    assert_eq!(response.status(), StatusCode::OK);
    let successful = metrics.snapshot();
    assert!(
        successful.ordinary_forwards + successful.unclassified_forwards
            > rejected.ordinary_forwards + rejected.unclassified_forwards
    );
    let response = context_completion(router.clone(), "backend", vec![4]).await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 64 * 1024).await.unwrap()).unwrap();
    assert_eq!(body["error"]["type"], "server_error");
    // A real backend fault must not poison a healthy worker/model.
    assert_eq!(
        context_completion(router, "hosted", vec![4]).await.status(),
        StatusCode::OK
    );
}
