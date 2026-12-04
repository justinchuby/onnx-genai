use super::*;

fn set_router(mode: &str, protected: bool) -> (tempfile::TempDir, axum::Router) {
    set_router_custom(mode,protected,4*1024*1024,false,false)
}
fn set_router_custom(mode:&str,protected:bool,prompt_bytes:usize,media:bool,broken:bool)->(tempfile::TempDir,axum::Router) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(if media {"../../tests/fixtures/onnx_genai_workflows/decision_sets_media"}else{"../../tests/fixtures/onnx_genai_workflows/decision_sets"});
    let dir = tempfile::tempdir().unwrap();
    for file in if media {vec!["tokenizer.json", "model.onnx.textproto","model-spoken.onnx.textproto","white.png","black.png"]}else{vec!["tokenizer.json", "model.onnx.textproto"]} { std::fs::copy(root.join(file), dir.path().join(file)).unwrap(); }
    let mut metadata: Value = serde_json::from_slice(&std::fs::read(root.join("inference_metadata.json")).unwrap()).unwrap();
    metadata["profiles"]["decision_head"]["decision"]["set"]["execution"] = if mode == "joint" { json!({"mode":"joint"}) } else { json!({"mode":"packed","max_questions":2,"spoken":"reject"}) };
    if broken {metadata["profiles"]["decision_head"]["decision"]["set"]["recipe"]["shared"]["template"]=json!("{{ raise_exception('authored model failure') }}");}
    std::fs::write(dir.path().join("inference_metadata.json"), serde_json::to_vec(&metadata).unwrap()).unwrap();
    let mut config = ServerConfig { parallel: ParallelWorkerCount::ONE,
        engine_config: EngineConfig { decode_backend: EngineDecodeBackend::Native, native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu), ..Default::default() }, ..Default::default() };
    config.engine_config.limits.host_ram_limit = onnx_genai_engine::ResourceLimit::Bytes(4 * 1024 * 1024);
    config.max_decision_prompt_bytes=std::num::NonZeroUsize::new(prompt_bytes).unwrap();
    config.max_decision_input_tokens = std::num::NonZeroUsize::new(64).unwrap();
    if protected { config.api_keys = crate::ApiKeys::from_keys(["set-key"]).unwrap(); }
    let state = AppState::load_with_config(dir.path(), Some("set-fixture".into()), config).unwrap();
    (dir, app(state))
}
fn set_request(first: &str) -> Value {
    json!({"state":"hello","questions":{
        "q0":{"type":"choice","instructions":first,"criteria":{"a":"hello","b":"world"}},
        "q1":{"type":"score","instructions":"world","criteria":["hello","world","the"]},
        "q2":{"type":"noul","instructions":"world","criteria":{"false":"hello","true":"world"}}
    }})
}
async fn set_call(router: axum::Router, body: Value, authenticated: bool) -> (StatusCode,Value) {
    let mut request = Request::post("/v1/systemone").header(header::CONTENT_TYPE,"application/json");
    if authenticated { request = request.header(header::AUTHORIZATION,"Bearer set-key"); }
    let response = router.oneshot(request.body(Body::from(body.to_string())).unwrap()).await.unwrap();
    (response.status(), json_body(response).await)
}
fn assert_set_response(value: &Value, packed: bool, first: u32) {
    let (expected,usage) = reference(packed,false,first,false);
    assert_eq!(value["model"],"set-fixture");
    assert_eq!(value["answers"].as_object().unwrap().len(),3);
    assert_eq!(value["usage"],json!({"input_tokens":usage,"output_tokens":0}));
    for (row,keys) in [(0,vec!["a","b"]),(1,vec!["0","1","2"])] {
        let actual=&value["answers"][format!("q{row}")]["probabilities"];
        assert_eq!(actual.as_object().unwrap().len(),keys.len());
        for (index,key) in keys.iter().enumerate() { let p=actual[key].as_f64().unwrap();assert!((p-expected[row][index]).abs()<2e-6,"{value}"); }
    }
    let score=expected[1].iter().enumerate().map(|(i,p)|i as f64*p).sum::<f64>();
    assert!((value["answers"]["q1"]["score"].as_f64().unwrap()-score).abs()<2e-6);
    assert_eq!(value["answers"]["q1"]["legend"],json!({"0":"hello","1":"world","2":"the"}));
    assert!((value["answers"]["q2"]["noul"].as_f64().unwrap()-expected[2][1]).abs()<2e-6);
}
#[tokio::test]
async fn native_systemone_joint_and_packed_http_consume_real_unequal_sets_with_once_usage() {
    for (mode,packed) in [("joint",false),("packed",true)] {
        let (_dir,router)=set_router(mode,false);
        let (status,value)=set_call(router.clone(),set_request("world"),false).await;
        assert_eq!(status,StatusCode::OK,"{value}");assert_set_response(&value,packed,5);
        let (status,value)=set_call(router,set_request("tok31"),false).await;
        assert_eq!(status,StatusCode::OK,"{value}");assert_set_response(&value,packed,31);
    }
}
#[tokio::test]
async fn native_systemone_set_http_auth_and_late_invalid_question_refuse_atomically_then_retry() {
    let (_dir,router)=set_router("packed",true);
    let (status,error)=set_call(router.clone(),set_request("world"),false).await;
    assert_eq!(status,StatusCode::UNAUTHORIZED,"{error}");
    let mut request=set_request("world");request["questions"]["q2"]["type"]=json!("invented");
    let (status,error)=set_call(router.clone(),request,true).await;
    assert_eq!(status,StatusCode::BAD_REQUEST,"{error}");assert!(error.get("answers").is_none(),"{error}");
    let (status,value)=set_call(router,set_request("world"),true).await;
    assert_eq!(status,StatusCode::OK,"{value}");assert_set_response(&value,true,5);
}

// Independent F64 fixture oracle; no production layout/attention helper.
fn reference(
    packed: bool,
    bidirectional: bool,
    first: u32,
    multi_label: bool,
) -> (Vec<Vec<f64>>, usize) {
    let groups = if packed { vec![0..2, 2..3] } else { std::iter::once(0..3).collect::<Vec<_>>() };
    let options = [vec![4u32, 5], vec![4u32, 5, 6], vec![4u32, 5]];
    let mut answer = Vec::new();
    let mut usage = 0;
    for group in groups {
        let mut values = vec![0.0];
        let mut scopes = vec![0usize];
        let mut positions = Vec::new();
        for original in group.clone() {
            let scope = original + 1;
            let instruction = if original == 0 { first } else { 5 };
            let prefix_scale = [2.0, 3.0, 4.0][original];
            values.push((f64::from(instruction) - 4.0) / 8.0 * prefix_scale);
            scopes.push(scope);
            for &id in &options[original] {
                values.push((f64::from(id) - 4.0) / 8.0 * 5.0);
                scopes.push(scope);
            }
            values.push(0.25 * 6.0);
            scopes.push(scope);
            positions.push(values.len() - 1);
        }
        usage += values.len();
        for (local, original) in group.enumerate() {
            let position = positions[local];
            let allowed = (0..values.len())
                .filter(|&key| {
                    (bidirectional || key <= position)
                        && (!packed || scopes[key] == 0 || scopes[key] == original + 1)
                })
                .collect::<Vec<_>>();
            let context = allowed.iter().map(|&i| values[i]).sum::<f64>() / allowed.len() as f64;
            let groups = [
                vec![4u32],
                vec![5],
                if multi_label { vec![4, 5] } else { vec![6] },
            ];
            let scores = groups[..options[original].len()]
                .iter()
                .map(|group| {
                    context
                        * group
                            .iter()
                            .map(|&id| {
                                if id % 2 == 0 {
                                    f64::from(id + 1) / 16.0
                                } else {
                                    -f64::from(id + 1) / 16.0
                                }
                            })
                            .sum::<f64>()
                })
                .collect::<Vec<_>>();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exponentials = scores
                .iter()
                .map(|v| (v - maximum).exp())
                .collect::<Vec<_>>();
            let sum = exponentials.iter().sum::<f64>();
            answer.push(exponentials.into_iter().map(|v| v / sum).collect());
        }
    }
    (answer, usage)
}

#[tokio::test]
async fn native_systemone_set_http_prompt_limit_is_client_refusal_and_same_model_retries() {
    let (_dir,router)=set_router_custom("packed",false,128,false,false);let mut oversized=set_request("world");oversized["state"]=json!("hello ".repeat(100));
    let (status,error)=set_call(router.clone(),oversized,false).await;assert_eq!(status,StatusCode::BAD_REQUEST,"{error}");assert!(error.get("answers").is_none());assert!(error["error"]["message"].as_str().unwrap().contains("template limit"),"{error}");
    let(status,value)=set_call(router,set_request("world"),false).await;assert_eq!(status,StatusCode::OK,"{value}");assert_set_response(&value,true,5);
}
#[tokio::test]
async fn native_systemone_set_http_spoken_policy_is_client_refusal_and_text_retries() {
    use base64::Engine as _;
    let(dir,router)=set_router_custom("packed",false,4096,true,false);let wav=onnx_genai_preprocess::audio::encode_wav_pcm16(&[0.25;64],16000,1).unwrap();let audio=base64::engine::general_purpose::STANDARD.encode(&wav);let image=base64::engine::general_purpose::STANDARD.encode(std::fs::read(dir.path().join("white.png")).unwrap());
    let mut valid=set_request("world");valid["files"]=json!([format!("data:image/png;base64,{image}"),format!("data:audio/wav;base64,{audio}")]);let mut spoken=valid.clone();spoken["questions"]["q1"]["instructions"]=json!({"type":"input_audio","input_audio":{"data":audio,"format":"wav"}});
    let(status,error)=set_call(router.clone(),spoken,false).await;assert_eq!(status,StatusCode::BAD_REQUEST,"{error}");assert!(error.get("answers").is_none());assert!(error["error"]["message"].as_str().unwrap().contains("spoken=reject"),"{error}");
    let(status,value)=set_call(router,valid,false).await;assert_eq!(status,StatusCode::OK,"{value}");assert_eq!(value["answers"].as_object().unwrap().len(),3);assert_eq!(value["usage"],json!({"input_tokens":15,"output_tokens":0}));
}
#[tokio::test]
async fn native_systemone_set_http_authored_template_failure_remains_server_error() {
    let(_dir,router)=set_router_custom("joint",false,4096,false,true);let(status,error)=set_call(router,set_request("world"),false).await;assert_eq!(status,StatusCode::INTERNAL_SERVER_ERROR,"{error}");assert!(error.get("answers").is_none());assert!(error["error"]["message"].as_str().unwrap().contains("authored model failure"),"{error}");
}
