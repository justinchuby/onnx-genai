//! HF PEFT-only and GGUF-only catalogues must select the same actual portable source.
#![cfg(feature = "native-backend")]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use onnx_genai_server::{AppState, ServerConfig, app};
use serde_json::{Value, json};
use std::path::PathBuf;
use tower::ServiceExt;
mod decoder {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_lora_decoder.rs"
    ));
}
mod wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/build_gguf_lora.rs"
    ));
}
fn package_with_original(
    format: &str,
    storage: &str,
    embedding: bool,
    unity: Option<Option<f32>>,
    source_alpha: f32,
) -> (tempfile::TempDir, Value) {
    let root = tempfile::tempdir().unwrap();
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    if embedding {
        decoder::embedding(root.path(), &fixtures).unwrap();
    } else {
        decoder::build(root.path(), &fixtures).unwrap();
    }
    let path = root.path().join("inference_metadata.yaml");
    let mut doc: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let original: Value = serde_json::from_slice(
        &std::fs::read(root.path().join("adapters/red/adapter.json")).unwrap(),
    )
    .unwrap();
    let a = original["targets"]["projection"]["a"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect::<Vec<_>>();
    let width = original["targets"]["projection"]["b"]
        .as_array()
        .unwrap()
        .len();
    let mut b = vec![0f32; width];
    let magnitude = if format == "hf_peft" || storage != "F32" {
        8192.0
    } else {
        10000.0
    };
    b[4] = magnitude;
    b[6] = -magnitude;
    // Deterministic actual Native base projection: only appended constant feature
    // contributes, so no adapter always selects token7. +/- scales select4/6.
    let mut projection = vec![0f32; a.len() * width];
    projection[(a.len() - 1) * width + 7] = 3.;
    std::fs::write(
        root.path().join("projection.data"),
        projection
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut artifact = doc["adapters"]["artifacts"]["red"].clone();
    artifact["index"] = serde_yaml::to_value(0).unwrap();
    artifact["alpha"] = serde_yaml::to_value(source_alpha).unwrap();
    doc["adapters"]["targets"]["manifest"]["targets"][0]["alpha"] =
        serde_yaml::to_value(source_alpha).unwrap();
    let prefix = if format == "gguf" {
        "exported.projection"
    } else {
        "base_model.model.explicit.projection"
    };
    artifact["bindings"][0]["weight_key"] = serde_yaml::Value::String(prefix.into());
    let filename = if format == "gguf" {
        "adapters/red/adapter.gguf"
    } else {
        "adapters/red/adapter_model.safetensors"
    };
    let mut weight = json!({"format":format,"location":filename,"scale_encoding":"alpha_over_rank","loader_capability":if format=="gguf" {"onnx-genai.adapters.gguf@1"} else {"onnx-genai.adapters.hf-peft@1"}});
    artifact["dtype"] = serde_yaml::to_value(match storage {
        "F32" => "float32",
        "F16" => "float16",
        "BF16" => "bfloat16",
        _ => unreachable!(),
    })
    .unwrap();
    // Independent exact wire patterns for the fixture's 0, 1 and +/-8192.
    // These are not produced by the runtime's half conversion implementation.
    let mut payload = Vec::new();
    let element_bytes = if storage == "F32" { 4 } else { 2 };
    for value in a.iter().chain(&b) {
        if storage == "F32" {
            payload.extend(value.to_le_bytes());
            continue;
        }
        let bits: u16 = match (storage, value.to_bits()) {
            ("F16", 0) | ("BF16", 0) => 0,
            ("F16", 0x3f800000) => 0x3c00,
            ("BF16", 0x3f800000) => 0x3f80,
            ("F16", 0x46000000) => 0x7000,
            ("BF16", 0x46000000) => 0x4600,
            ("F16", 0xc6000000) => 0xf000,
            ("BF16", 0xc6000000) => 0xc600,
            _ => panic!(
                "fixture requires an independently specified exact half pattern: {storage} {value}"
            ),
        };
        payload.extend(bits.to_le_bytes());
    }
    if format == "hf_peft" {
        weight["config_location"] = json!("adapters/red/adapter_config.json");
        std::fs::write(root.path().join("adapters/red/adapter_config.json"),serde_json::to_vec(&json!({"peft_type":"LORA","r":1,"lora_alpha":source_alpha,"target_modules":["projection"],"bias":"none","fan_in_fan_out":false})).unwrap()).unwrap();
        let header=serde_json::to_vec(&json!({format!("{prefix}.lora_A.weight"):{"dtype":storage,"shape":[1,a.len()],"data_offsets":[0,a.len()*element_bytes]},format!("{prefix}.lora_B.weight"):{"dtype":storage,"shape":[width,1],"data_offsets":[a.len()*element_bytes,(a.len()+b.len())*element_bytes]}})).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(payload);
        std::fs::write(root.path().join(filename), bytes).unwrap();
    } else {
        let mut facts = vec![
            ("general.type".into(), 8, wire::string("adapter")),
            ("adapter.type".into(), 8, wire::string("lora")),
            (
                "adapter.lora.alpha".into(),
                6,
                source_alpha.to_le_bytes().to_vec(),
            ),
            ("general.architecture".into(), 8, wire::string("llama")),
        ];
        if let Some(alpha) = unity {
            weight["scale_encoding"] = json!("baked");
            // Deliberately nonunity manifest factor proves baked bypasses alpha/r.
            artifact["alpha"] = serde_yaml::to_value(4.0).unwrap();
            doc["adapters"]["targets"]["manifest"]["targets"][0]["alpha"] =
                serde_yaml::to_value(4.0).unwrap();
            if let Some(alpha) = alpha {
                facts[2].2 = alpha.to_le_bytes().to_vec();
            } else {
                facts.remove(2);
            }
        }
        let tensors = vec![
            (
                format!("{prefix}.lora_a"),
                match storage {
                    "F32" => 0,
                    "F16" => 1,
                    "BF16" => 30,
                    _ => unreachable!(),
                },
                vec![1, a.len() as u64],
                payload[..a.len() * element_bytes].to_vec(),
            ),
            (
                format!("{prefix}.lora_b"),
                match storage {
                    "F32" => 0,
                    "F16" => 1,
                    "BF16" => 30,
                    _ => unreachable!(),
                },
                vec![width as u64, 1],
                payload[a.len() * element_bytes..].to_vec(),
            ),
        ];
        std::fs::write(
            root.path().join(filename),
            wire::container(&facts, &tensors),
        )
        .unwrap();
    }
    artifact["weights"] = serde_yaml::to_value(vec![weight]).unwrap();
    doc["adapters"]["artifacts"] = serde_yaml::to_value(json!({})).unwrap();
    doc["adapters"]["artifacts"]["red"] = artifact;
    doc["schema_version"] =
        serde_yaml::Value::String(if source_alpha < 0.0 { "1.21" } else { "1.19" }.into());
    doc["pipeline"]["workflow"]["publication_mode"] =
        serde_yaml::Value::String("commit_only".into());
    for output in doc["pipeline"]["workflow"]["outputs"]
        .as_mapping_mut()
        .unwrap()
        .values_mut()
    {
        output["family"] = serde_yaml::to_value(json!({"kind":"materialized"})).unwrap();
    }
    std::fs::write(path, serde_yaml::to_string(&doc).unwrap()).unwrap();
    std::fs::remove_file(root.path().join("adapters/red/adapter.json")).unwrap();
    (root, original)
}
fn package(
    format: &str,
    storage: &str,
    embedding: bool,
    unity: Option<Option<f32>>,
) -> tempfile::TempDir {
    package_with_original(format, storage, embedding, unity, 1.0).0
}
async fn call(router: axum::Router, method: &str, path: &str, body: Value) -> (StatusCode, Value) {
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
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}
fn generation() -> Value {
    json!({"prompt":[2,4],"n_predict":2,"temperature":0,"ignore_eos":true,"return_tokens":true,"cache_prompt":false})
}
mod q45_wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_q4_q5_blocks.rs"
    ));
}
mod k_wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_k_blocks.rs"
    ));
}
#[derive(Clone, Copy)]
enum HttpPackedEncoding {
    Q8_0,
    Q45(q45_wire::Encoding),
    K(k_wire::Encoding),
}
impl HttpPackedEncoding {
    fn rank(self) -> usize {
        match self {
            Self::Q8_0 | Self::Q45(_) => 32,
            Self::K(_) => 256,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Q8_0 => "gguf:q8_0",
            Self::Q45(encoding) => encoding.name(),
            Self::K(encoding) => encoding.name(),
        }
    }
    fn tag(self) -> u32 {
        match self {
            Self::Q8_0 => 8,
            Self::Q45(encoding) => encoding.tag(),
            Self::K(encoding) => encoding.tag(),
        }
    }
}
fn packed_http_package(
    embedding: bool,
    unity: Option<Option<f32>>,
    encoding: HttpPackedEncoding,
    sign: f32,
) -> tempfile::TempDir {
    // The fixture has 33 input features, so preserve A as scalar and give B
    // a rank equal to its explicitly selected wire format's block width.
    let (root, original) = package_with_original("gguf", "F16", embedding, unity, 1.0);
    let file = root.path().join("inference_metadata.yaml");
    let mut doc: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    let values = original["targets"]["projection"]["a"].as_array().unwrap();
    let width = original["targets"]["projection"]["b"]
        .as_array()
        .unwrap()
        .len();
    let rank = encoding.rank();
    let alpha = if unity.is_some() {
        4.0
    } else {
        sign * rank as f32
    };
    doc["schema_version"] = serde_yaml::to_value(if sign < 0.0 { "1.21" } else { "1.20" }).unwrap();
    doc["adapters"]["artifacts"]["red"]["rank"] = serde_yaml::to_value(rank).unwrap();
    doc["adapters"]["artifacts"]["red"]["alpha"] = serde_yaml::to_value(alpha).unwrap();
    doc["adapters"]["artifacts"]["red"]["weights"][0]["loader_capability"] =
        serde_yaml::to_value("onnx-genai.adapters.gguf@1").unwrap();
    doc["adapters"]["artifacts"]["red"]["bindings"][0]["factor_storage"] =
        serde_yaml::to_value(json!({"a":"float16","b":encoding.name()})).unwrap();
    doc["adapters"]["targets"]["manifest"]["targets"][0]["rank"] =
        serde_yaml::to_value(rank).unwrap();
    doc["adapters"]["targets"]["manifest"]["targets"][0]["alpha"] =
        serde_yaml::to_value(alpha).unwrap();
    std::fs::write(file, serde_yaml::to_string(&doc).unwrap()).unwrap();
    let mut a = Vec::new();
    for row in 0..rank {
        for value in values {
            let bits: u16 = if row != 0 || value.as_f64() == Some(0.0) {
                0
            } else {
                assert_eq!(value.as_f64().unwrap(), 1.0);
                0x3c00
            };
            a.extend(bits.to_le_bytes());
        }
    }
    let mut b = Vec::new();
    for output in 0..width {
        match encoding {
            HttpPackedEncoding::Q8_0 => {
                b.extend(0x5800_u16.to_le_bytes()); // independent fp16 scale128
                let mut lanes = [0_u8; 32];
                lanes[0] = if output == 4 {
                    64
                } else if output == 6 {
                    192
                } else {
                    0
                };
                b.extend(lanes);
            }
            HttpPackedEncoding::Q45(format) => {
                // scale2048 * signed4 = +/-8192, with nonzero affine
                // minima -16384(Q4) / -32768(Q5), all exact fp16 constants.
                let mut lanes = [0_i8; 32];
                lanes[0] = if output == 4 {
                    4
                } else if output == 6 {
                    -4
                } else {
                    0
                };
                let minimum =
                    if matches!(format, q45_wire::Encoding::Q5_0 | q45_wire::Encoding::Q5_1) {
                        0xf800
                    } else {
                        0xf400
                    };
                b.extend(format.block_with_scale(0x6800, minimum, lanes));
            }
            HttpPackedEncoding::K(format) => {
                // Exact half scale8192 and signed +/-1, with affine minimum
                // equal to scale, independently imply +/-8192 raw factors.
                let mut lanes = [0_i8; 256];
                lanes[0] = if output == 4 {
                    1
                } else if output == 6 {
                    -1
                } else {
                    0
                };
                b.extend(format.block(0x7000, lanes));
            }
        }
    }
    let mut facts = vec![
        ("general.type".into(), 8, wire::string("adapter")),
        ("adapter.type".into(), 8, wire::string("lora")),
        (
            "general.quantization_version".into(),
            4,
            2_u32.to_le_bytes().to_vec(),
        ),
    ];
    match unity {
        None => facts.push((
            "adapter.lora.alpha".into(),
            6,
            (sign * rank as f32).to_le_bytes().to_vec(),
        )),
        Some(Some(alpha)) => {
            facts.push(("adapter.lora.alpha".into(), 6, alpha.to_le_bytes().to_vec()))
        }
        Some(None) => {}
    }
    let tensors = vec![
        (
            "exported.projection.lora_a".into(),
            1,
            vec![rank as u64, values.len() as u64],
            a,
        ),
        (
            "exported.projection.lora_b".into(),
            encoding.tag(),
            vec![width as u64, rank as u64],
            b,
        ),
    ];
    std::fs::write(
        root.path().join("adapters/red/adapter.gguf"),
        wire::container(&facts, &tensors),
    )
    .unwrap();
    root
}
async fn exercise(
    format: &str,
    storage: &str,
    unity: Option<Option<f32>>,
    packed: Option<HttpPackedEncoding>,
) {
    let root = if let Some(encoding) = packed {
        packed_http_package(false, unity, encoding, 1.0)
    } else {
        package(format, storage, false, unity)
    };
    let router = app(AppState::load_with_config(
        root.path(),
        Some("containers".into()),
        ServerConfig {
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap());
    let (status, catalog) = call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{catalog}");
    assert_eq!(catalog.as_array().unwrap().len(), 1);
    assert_eq!(catalog[0]["id"], 0);
    assert_eq!(catalog[0]["scale"], 1.0);
    assert!(
        catalog[0]["path"]
            .as_str()
            .unwrap()
            .ends_with(if format == "gguf" {
                "adapter.gguf"
            } else {
                "adapter_model.safetensors"
            })
    );
    let (status, positive) = call(router.clone(), "POST", "/completion", generation()).await;
    assert_eq!(status, StatusCode::OK, "{positive}");
    assert_eq!(positive["tokens"], json!([4, 4]));
    for (scale, expected) in [
        (0.5, json!([4, 4])),
        (-0.5, json!([6, 6])),
        (0., json!([7, 7])),
    ] {
        let mut request = generation();
        request["lora"] = json!([{"id":0,"scale":scale}]);
        let (status, result) = call(router.clone(), "POST", "/completion", request).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["tokens"], expected, "{format}, scale={scale}");
        let (_, catalog) = call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
        assert_eq!(
            catalog[0]["scale"], 1.0,
            "request override must not mutate default"
        );
    }
    for (scale, expected) in [
        (-0.5, json!([6, 6])),
        (0., json!([7, 7])),
        (0.5, json!([4, 4])),
    ] {
        let (status, changed) = call(
            router.clone(),
            "POST",
            "/lora-adapters",
            json!([{"id":0,"scale":scale}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{changed}");
        let (status, result) = call(router.clone(), "POST", "/completion", generation()).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["tokens"], expected);
    }
    let (status, error) = call(
        router.clone(),
        "POST",
        "/lora-adapters",
        json!([{"id":99,"scale":1}]),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    let mut invalid = generation();
    invalid["lora"] = json!([{"id":99,"scale":1}]);
    assert_eq!(
        call(router.clone(), "POST", "/completion", invalid).await.0,
        StatusCode::BAD_REQUEST
    );
    let (_, catalog) = call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
    assert_eq!(catalog[0]["scale"], 0.5);
    let (status, result) = call(router, "POST", "/completion", generation()).await;
    assert_eq!(status, StatusCode::OK, "{result}");
    assert_eq!(
        result["tokens"],
        json!([4, 4]),
        "invalid selection cannot corrupt active default"
    );
    let embeddings = if let Some(encoding) = packed {
        packed_http_package(true, unity, encoding, 1.0)
    } else {
        package(format, storage, true, unity)
    };
    let router = app(AppState::load_with_config(
        embeddings.path(),
        Some("containers".into()),
        ServerConfig {
            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap());
    for scale in [0.5, -0.5, 0.0] {
        let (status, result) = call(
            router.clone(),
            "POST",
            "/embedding",
            json!({"content":[2,4],"embd_normalize":-1,"lora":[{"id":0,"scale":scale}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(
            result[0]["embedding"][0][4],
            json!(
                scale
                    * if format == "hf_peft" || storage != "F32" {
                        8192.0
                    } else {
                        10000.0
                    }
            ),
            "{format}: raw Native embedding positive factor"
        );
        assert_eq!(
            result[0]["embedding"][0][6],
            json!(
                -scale
                    * if format == "hf_peft" || storage != "F32" {
                        8192.0
                    } else {
                        10000.0
                    }
            ),
            "{format}: raw Native embedding negative factor"
        );
        assert_eq!(
            result[0]["embedding"][0][7],
            json!(3.0),
            "actual Native base projection retained"
        );
    }
}
#[tokio::test]
async fn native_http_hf_peft_only_catalogue_defaults_and_request_scales_use_actual_factors() {
    for storage in ["F32", "F16", "BF16"] {
        exercise("hf_peft", storage, None, None).await;
    }
}

#[tokio::test]
async fn native_http_peft_patterns_drive_actual_rank_two_generation_and_raw_embeddings() {
    for embedding in [false, true] {
        let root = package_with_original("hf_peft", "F32", embedding, None, 4.0).0;
        let metadata_path = root.path().join("inference_metadata.yaml");
        let mut metadata: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&metadata_path).unwrap()).unwrap();
        // Artifact defaults remain rank1; explicit binding/target policy is rank2.
        metadata["adapters"]["artifacts"]["red"]["bindings"][0]["rank"] =
            serde_yaml::to_value(2).unwrap();
        metadata["adapters"]["targets"]["manifest"]["targets"][0]["rank"] =
            serde_yaml::to_value(2).unwrap();
        std::fs::write(metadata_path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
        let prefix = "base_model.model.explicit.projection";
        let path = root.path().join("adapters/red/adapter_model.safetensors");
        let bytes = std::fs::read(&path).unwrap();
        let length = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&bytes[8..8 + length]).unwrap();
        let input = header[format!("{prefix}.lora_A.weight")]["shape"][1]
            .as_u64()
            .unwrap() as usize;
        let width = header[format!("{prefix}.lora_B.weight")]["shape"][0]
            .as_u64()
            .unwrap() as usize;
        let payload = &bytes[8 + length..];
        let a_bytes = input * 4;
        let mut expanded = Vec::new();
        expanded.extend_from_slice(&payload[..a_bytes]);
        expanded.resize(a_bytes * 2, 0); // A second row is independently zero.
        for factor in payload[a_bytes..].chunks_exact(4) {
            expanded.extend_from_slice(factor);
            expanded.extend_from_slice(&0_f32.to_le_bytes());
        }
        let header = serde_json::to_vec(&json!({
            format!("{prefix}.lora_A.weight"):{"dtype":"F32","shape":[2,input],"data_offsets":[0,a_bytes*2]},
            format!("{prefix}.lora_B.weight"):{"dtype":"F32","shape":[width,2],"data_offsets":[a_bytes*2,expanded.len()]}
        })).unwrap();
        let mut factors = (header.len() as u64).to_le_bytes().to_vec();
        factors.extend(header);
        factors.extend(expanded);
        std::fs::write(path, factors).unwrap();
        // Independent rank/alpha matches; globals deliberately disagree.
        std::fs::write(
            root.path().join("adapters/red/adapter_config.json"),
            serde_json::to_vec(&json!({"peft_type":"LORA","r":1,"lora_alpha":1,
                "target_modules":["projection"],"bias":"none",
                "rank_pattern":{"projection":2},"alpha_pattern":{"^explicit\\.projection":4}}))
            .unwrap(),
        )
        .unwrap();
        let router = app(AppState::load_with_config(
            root.path(),
            Some("patterns".into()),
            ServerConfig {
                parallel: onnx_genai_server::ParallelWorkerCount::ONE,
                engine_config: EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap());
        let (status, catalog) = call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{catalog}");
        assert_eq!(catalog[0]["scale"], 1.0);
        for scale in [0.5, -0.5, 0.0] {
            let (status, result) = if embedding {
                call(
                    router.clone(),
                    "POST",
                    "/embedding",
                    json!({"content":[2,4],"embd_normalize":-1,
                    "lora":[{"id":0,"scale":scale}]}),
                )
                .await
            } else {
                let mut request = generation();
                request["lora"] = json!([{"id":0,"scale":scale}]);
                call(router.clone(), "POST", "/completion", request).await
            };
            assert_eq!(status, StatusCode::OK, "{result}");
            if embedding {
                // Ax=1, B=+/-8192, resolved alpha/r=4/2. Independent
                // exact coordinates distinguish the effective source values.
                assert_eq!(result[0]["embedding"][0][4], json!(scale * 16384.0));
                assert_eq!(result[0]["embedding"][0][6], json!(-scale * 16384.0));
                assert_eq!(result[0]["embedding"][0][7], json!(3.0));
            } else {
                assert_eq!(
                    result["tokens"],
                    if scale > 0.0 {
                        json!([4, 4])
                    } else if scale < 0.0 {
                        json!([6, 6])
                    } else {
                        json!([7, 7])
                    }
                );
            }
        }
        let (status, catalog) = call(router, "GET", "/lora-adapters", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{catalog}");
        assert_eq!(catalog[0]["scale"], 1.0, "request scales preserve defaults");
    }
}
#[tokio::test]
async fn native_http_gguf_only_catalogue_defaults_and_request_scales_use_actual_factors() {
    for storage in ["F32", "F16", "BF16"] {
        exercise("gguf", storage, None, None).await;
    }
}

#[tokio::test]
async fn native_http_gguf_baked_zero_and_missing_alpha_drive_generation_and_raw_embeddings() {
    for storage in ["F32", "F16", "BF16"] {
        for alpha in [Some(0.0), None] {
            exercise("gguf", storage, Some(alpha), None).await;
        }
    }
}

#[tokio::test]
async fn native_http_gguf_mixed_f16_q8_factors_drive_generation_and_raw_embeddings() {
    for unity in [None, Some(Some(0.0)), Some(None)] {
        exercise("gguf", "F16", unity, Some(HttpPackedEncoding::Q8_0)).await;
    }
}

#[tokio::test]
async fn native_http_gguf_mixed_f16_q4_q5_factors_preserve_generation_and_raw_embedding_goldens() {
    for encoding in q45_wire::Encoding::ALL {
        for unity in [None, Some(Some(0.0)), Some(None)] {
            exercise(
                "gguf",
                "F16",
                unity,
                Some(HttpPackedEncoding::Q45(encoding)),
            )
            .await;
        }
    }
}

#[tokio::test]
async fn native_http_gguf_mixed_f16_k_factors_preserve_selection_generation_and_raw_embedding_goldens()
 {
    for encoding in k_wire::Encoding::ALL {
        for unity in [None, Some(Some(0.0)), Some(None)] {
            exercise("gguf", "F16", unity, Some(HttpPackedEncoding::K(encoding))).await;
        }
    }
}

#[tokio::test]
async fn native_http_signed_source_alpha_preserves_catalogue_selection_generation_and_ranked_raw_embeddings()
 {
    for format in ["gguf", "hf_peft"] {
        for packed in [
            None,
            Some(HttpPackedEncoding::Q8_0),
            Some(HttpPackedEncoding::K(k_wire::Encoding::Q4K)),
        ] {
            if format == "hf_peft" && packed.is_some() {
                continue;
            }
            for sign in [1_f32, -1.0] {
                for embedding in [false, true] {
                    let root = if let Some(encoding) = packed {
                        packed_http_package(embedding, None, encoding, sign)
                    } else {
                        package_with_original(format, "F16", embedding, None, sign).0
                    };
                    let router = app(AppState::load_with_config(
                        root.path(),
                        Some("containers".into()),
                        ServerConfig {
                            parallel: onnx_genai_server::ParallelWorkerCount::ONE,
                            engine_config: EngineConfig {
                                decode_backend: EngineDecodeBackend::Native,
                                native_device: Some(NativeDecodeDevice::Cpu),
                                ..Default::default()
                            },
                            ..Default::default()
                        },
                    )
                    .unwrap());
                    let (status, catalogue) =
                        call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
                    assert_eq!(status, StatusCode::OK, "{catalogue}");
                    assert_eq!(catalogue[0]["scale"], 1.0);
                    if !embedding {
                        let (status, result) =
                            call(router.clone(), "POST", "/completion", generation()).await;
                        assert_eq!(status, StatusCode::OK, "{result}");
                        assert_eq!(
                            result["tokens"],
                            if sign < 0.0 {
                                json!([6, 6])
                            } else {
                                json!([4, 4])
                            }
                        );
                    }
                    for scale in [0.5_f32, -0.5, 0.0] {
                        if embedding {
                            let (status,result)=call(router.clone(),"POST","/embedding",json!({"content":[2,4],"embd_normalize":-1,"lora":[{"id":0,"scale":scale}]})).await;
                            assert_eq!(status, StatusCode::OK, "{result}");
                            assert_eq!(
                                result[0]["embedding"][0][4],
                                json!(f64::from(sign) * f64::from(scale) * 8192.0)
                            );
                            assert_eq!(
                                result[0]["embedding"][0][6],
                                json!(-f64::from(sign) * f64::from(scale) * 8192.0)
                            );
                            assert_eq!(result[0]["embedding"][0][7], 3.0);
                        } else {
                            let mut request = generation();
                            request["lora"] = json!([{"id":0,"scale":scale}]);
                            let (status, result) =
                                call(router.clone(), "POST", "/completion", request).await;
                            assert_eq!(status, StatusCode::OK, "{result}");
                            let expected = if scale == 0.0 {
                                7
                            } else if sign * scale > 0.0 {
                                4
                            } else {
                                6
                            };
                            assert_eq!(result["tokens"], json!([expected, expected]));
                        }
                    }
                    if !embedding {
                        let (status, result) = call(
                            router.clone(),
                            "POST",
                            "/lora-adapters",
                            json!([{"id":0,"scale":-0.5}]),
                        )
                        .await;
                        assert_eq!(status, StatusCode::OK, "{result}");
                        let (status, result) =
                            call(router.clone(), "POST", "/completion", generation()).await;
                        assert_eq!(status, StatusCode::OK, "{result}");
                        assert_eq!(
                            result["tokens"],
                            if sign < 0.0 {
                                json!([4, 4])
                            } else {
                                json!([6, 6])
                            }
                        );
                        let (status, error) = call(
                            router.clone(),
                            "POST",
                            "/lora-adapters",
                            json!([{"id":99,"scale":1.0}]),
                        )
                        .await;
                        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
                        let (_, catalogue) =
                            call(router.clone(), "GET", "/lora-adapters", Value::Null).await;
                        assert_eq!(catalogue[0]["scale"], -0.5);
                        let (status, result) =
                            call(router, "POST", "/completion", generation()).await;
                        assert_eq!(status, StatusCode::OK, "{result}");
                        assert_eq!(
                            result["tokens"],
                            if sign < 0.0 {
                                json!([4, 4])
                            } else {
                                json!([6, 6])
                            }
                        );
                    }
                }
            }
        }
    }
}
