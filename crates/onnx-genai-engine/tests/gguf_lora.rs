//! Real F32 GGUF LoRA through a non-square Native ONNX projection.
#![cfg(feature = "native-backend")]
use onnx_genai_engine::{
    AdapterActivation, AdapterSelection, Engine, EngineConfig, EngineDecodeBackend,
    GenerateOptions, GeneratePrompt, GenerateRequest, NativeDecodeDevice, PipelineGenerateRequest,
};
use onnx_genai_model_io::Value;
use serde_json::json;
use std::path::{Path, PathBuf};
mod wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/build_gguf_lora.rs"
    ));
}
const PREFIX: &str = "arbitrary.saved.parameter";
fn facts() -> Vec<wire::Fact> {
    vec![
        ("general.type".into(), 8, wire::string("adapter")),
        ("adapter.type".into(), 8, wire::string("lora")),
        ("adapter.lora.alpha".into(), 6, 4f32.to_le_bytes().to_vec()),
        (
            "general.author".into(),
            8,
            wire::string("fixture provenance"),
        ),
        ("general.architecture".into(), 8, wire::string("llama")),
    ]
}
fn tensors() -> Vec<wire::Tensor> {
    vec![
        (
            format!("{PREFIX}.lora_a"),
            0,
            vec![2, 3],
            [1f32, -1., 2., 0.5, 2., -1.]
                .iter()
                .flat_map(|n| n.to_le_bytes())
                .collect(),
        ),
        (
            format!("{PREFIX}.lora_b"),
            0,
            vec![2, 2],
            [1f32, 0.5, -0.5, 1.]
                .iter()
                .flat_map(|n| n.to_le_bytes())
                .collect(),
        ),
    ]
}
fn path(root: &Path) -> PathBuf {
    root.join("adapters/gguf/adapter.gguf")
}
fn package() -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/adapter/inference_metadata.yaml");
    let mut doc: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(source).unwrap()).unwrap();
    let mut artifact = doc["adapters"]["artifacts"]["peft"].clone();
    artifact["index"] = serde_yaml::to_value(0).unwrap();
    artifact["identity"] = serde_yaml::Value::String("gguf".into());
    artifact["rank"] = serde_yaml::to_value(2).unwrap();
    artifact["alpha"] = serde_yaml::to_value(4.0).unwrap();
    artifact["weights"]=serde_yaml::to_value(json!([{"location":"adapters/gguf/adapter.gguf","loader_capability":"onnx-genai.adapters.gguf@1","format":"gguf","scale_encoding":"alpha_over_rank"}])).unwrap();
    artifact["bindings"][0]["weight_key"] = serde_yaml::Value::String(PREFIX.into());
    doc["adapters"]["artifacts"] = serde_yaml::to_value(json!({})).unwrap();
    doc["adapters"]["artifacts"]["gguf"] = artifact;
    doc["adapters"]["targets"]["manifest"]["targets"][0]["input_features"] =
        serde_yaml::to_value(3).unwrap();
    doc["adapters"]["targets"]["manifest"]["targets"][0]["rank"] = serde_yaml::to_value(2).unwrap();
    doc["adapters"]["targets"]["manifest"]["targets"][0]["alpha"] =
        serde_yaml::to_value(4.0).unwrap();
    doc["schema_version"] = serde_yaml::Value::String("1.19".into());
    doc["pipeline"]["workflow"]["publication_mode"] =
        serde_yaml::Value::String("commit_only".into());
    doc["pipeline"]["workflow"]["outputs"]["result"]["family"] =
        serde_yaml::to_value(json!({"kind":"materialized"})).unwrap();
    doc["pipeline"]["workflow"]["inputs"]["activations"]["contract"]["shape"][1] =
        serde_yaml::to_value(3).unwrap();
    doc["pipeline"]["workflow"]["components"]["overlay"]["ports"]["inputs"]["input"]["shape"][1] =
        serde_yaml::to_value(3).unwrap();
    for component in ["decoder", "overlay"] {
        doc["pipeline"]["workflow"]["components"][component]["batch_capacity"] =
            serde_yaml::to_value(json!({"budgets":[{"dimensions":["batch"],"max_total":2}]}))
                .unwrap();
    }
    let input = json!({"dtype":"float32","shape":["batch",3],"batch_layout":{"kind":"request_aligned","axis":0}});
    let output = json!({"dtype":"float32","shape":["batch",2],"batch_layout":{"kind":"request_aligned","axis":0}});
    doc["pipeline"]["workflow"]["components"]["decoder"]["ports"] = serde_yaml::to_value(
        json!({"inputs":{"activations":input},"outputs":{"projection.output":output}}),
    )
    .unwrap();
    doc["pipeline"]["workflow"]["steps"]=serde_yaml::to_value(json!([
        {"kind":"invoke","component":"decoder","inputs":{"activations":"activations"},"outputs":{"projection.output":"projected"}},
        {"kind":"invoke","component":"overlay","inputs":{"input":"activations","base":"projected"},"outputs":{"output":"adapted"}},
        {"kind":"emit","value":"adapted","output":"result","mode":"replace"}
    ])).unwrap();
    std::fs::write(
        root.path().join("inference_metadata.yaml"),
        serde_yaml::to_string(&doc).unwrap(),
    )
    .unwrap();
    std::fs::write(root.path().join("model.onnx.textproto"),r#"ir_version:11
opset_import { domain:"" version:24 }
graph {
 name:"explicit_projection"
 initializer { name:"projection" data_type:1 dims:3 dims:2 float_data:2 float_data:0 float_data:0 float_data:3 float_data:0 float_data:0 }
 node { name:"projection" op_type:"MatMul" input:"activations" input:"projection" output:"projection.output" }
 input { name:"activations" type { tensor_type { elem_type:1 shape { dim { dim_param:"batch" } dim { dim_value:3 } } } } }
 output { name:"projection.output" type { tensor_type { elem_type:1 shape { dim { dim_param:"batch" } dim { dim_value:2 } } } } }
}"#).unwrap();
    std::fs::create_dir_all(root.path().join("adapters/gguf")).unwrap();
    std::fs::write(path(root.path()), wire::container(&facts(), &tensors())).unwrap();
    root
}
fn engine(root: &Path) -> Engine {
    Engine::from_dir(
        root,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
    .unwrap()
}
fn run(engine: &mut Engine, scales: &[Option<f32>]) -> anyhow::Result<Vec<f32>> {
    let mut selection = AdapterSelection::default();
    for scale in scales {
        selection = selection.with_row(scale.map(|s| AdapterActivation::new("gguf", s)));
    }
    let input = if scales.len() == 1 {
        vec![2f32, 5., 7.]
    } else {
        vec![2f32, 5., 7., 7., 11., 13.]
    };
    let request = PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![]),
        options: GenerateOptions {
            adapter_selection: Some(selection),
            ..Default::default()
        },
    })
    .with_input(
        "activations",
        Value::from_slice_f32(&input, &[scales.len() as i64, 3])?,
    );
    Ok(engine.run_pipeline(request)?["result"].to_vec_f32()?)
}
#[test]
fn native_gguf_rank_two_rectangular_factors_preserve_alpha_and_independent_row_scales() {
    let root = package();
    let mut native = engine(root.path());
    assert_eq!(
        run(&mut native, &[None, None]).unwrap(),
        [4., 15., 14., 33.]
    );
    // A*x=[11,4]/[22,12.5]; B*(A*x)=[13,-1.5]/[28.25,1.5]. alpha/r=2.
    assert_eq!(
        run(&mut native, &[Some(0.5), Some(-0.25)]).unwrap(),
        [17., 13.5, -0.125, 32.25]
    );
    assert_eq!(
        run(&mut native, &[Some(0.0), None]).unwrap(),
        [4., 15., 14., 33.]
    );
}
#[test]
fn native_gguf_embedded_metadata_changes_cannot_hide_behind_cached_factors() {
    let root = package();
    let original = std::fs::read(path(root.path())).unwrap();
    let mut native = engine(root.path());
    assert_eq!(run(&mut native, &[Some(0.5)]).unwrap(), [17., 13.5]);
    let mut changed = facts();
    changed[2].2 = 8f32.to_le_bytes().to_vec();
    let mut changed_factor = tensors();
    changed_factor[0].3[..4].copy_from_slice(&9f32.to_le_bytes());
    for bytes in [
        wire::container(&changed, &tensors()),
        wire::container(&facts(), &changed_factor),
    ] {
        assert_eq!(
            bytes.len(),
            original.len(),
            "same-length metadata/factor mutation"
        );
        std::fs::write(path(root.path()), bytes).unwrap();
        let error = run(&mut native, &[Some(0.5)]).unwrap_err();
        assert!(
            format!("{error:#}").contains("changed after loading"),
            "{error:#}"
        );
        assert_eq!(run(&mut native, &[None]).unwrap(), [4., 15.]);
        std::fs::write(path(root.path()), &original).unwrap();
        assert_eq!(run(&mut native, &[Some(0.5)]).unwrap(), [17., 13.5]);
    }
}
#[test]
fn native_gguf_rejects_bad_metadata_storage_and_truncation_then_recovers() {
    let mut cases = Vec::new();
    for (index, kind, bytes, message) in [
        (0, 8, wire::string("model"), "general.type"),
        (1, 8, wire::string("dora"), "adapter.type"),
        (0, 4, 0u32.to_le_bytes().to_vec(), "STRING"),
        (1, 6, 1f32.to_le_bytes().to_vec(), "STRING"),
        (2, 4, 4u32.to_le_bytes().to_vec(), "FLOAT32"),
        (2, 6, 0f32.to_le_bytes().to_vec(), "finite and nonzero"),
        (2, 6, f32::NAN.to_le_bytes().to_vec(), "finite and nonzero"),
        (2, 6, 8f32.to_le_bytes().to_vec(), "disagrees"),
    ] {
        let mut f = facts();
        f[index].1 = kind;
        f[index].2 = bytes;
        cases.push((wire::container(&f, &tensors()), message));
    }
    for index in 0..3 {
        let mut missing = facts();
        missing.remove(index);
        cases.push((wire::container(&missing, &tensors()), "is missing"));
    }
    let mut wrong_shape = tensors();
    wrong_shape[0].2 = vec![3, 2];
    cases.push((
        wire::container(&facts(), &wrong_shape),
        "canonical row-major shape",
    ));
    let mut quantized = tensors();
    quantized[0].1 = 2;
    quantized[0].2 = vec![2, 32];
    quantized[0].3 = vec![0; 36];
    let mut quant_facts = facts();
    quant_facts.push((
        "general.quantization_version".into(),
        4,
        2u32.to_le_bytes().to_vec(),
    ));
    cases.push((
        wire::container(&quant_facts, &quantized),
        "declared storage dtype",
    ));
    let mut duplicate = facts();
    duplicate.push(duplicate[2].clone());
    cases.push((
        wire::container(&duplicate, &tensors()),
        "repeated GGUF metadata",
    ));
    let mut variant = facts();
    variant.push((
        "adapter.alora.invocation_tokens".into(),
        8,
        wire::string("unsupported"),
    ));
    cases.push((
        wire::container(&variant, &tensors()),
        "unsupported semantics",
    ));
    for dtype in [1u32, 30] {
        let mut t = tensors();
        for tensor in &mut t {
            tensor.1 = dtype;
            tensor.3 = vec![0; tensor.3.len() / 2];
        }
        cases.push((wire::container(&facts(), &t), "declared storage dtype"));
    }
    let mut nonfinite = tensors();
    nonfinite[0].3[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    cases.push((wire::container(&facts(), &nonfinite), "nonfinite"));
    let mut truncated = wire::container(&facts(), &tensors());
    truncated.pop();
    cases.push((truncated, "beyond the file"));
    let mut extra = tensors();
    extra.push((
        "unmapped.lora_a".into(),
        0,
        vec![1, 1],
        0f32.to_le_bytes().to_vec(),
    ));
    cases.push((
        wire::container(&facts(), &extra),
        "without exact manifest bindings",
    ));
    for (bytes, message) in cases {
        let root = package();
        let original = std::fs::read(path(root.path())).unwrap();
        std::fs::write(path(root.path()), bytes).unwrap();
        let mut native = engine(root.path());
        let error = run(&mut native, &[Some(0.5)]).unwrap_err();
        assert!(
            format!("{error:#}").contains(message),
            "{message}: {error:#}"
        );
        assert_eq!(run(&mut native, &[None]).unwrap(), [4., 15.]);
        std::fs::write(path(root.path()), original).unwrap();
        assert_eq!(run(&mut native, &[Some(0.5)]).unwrap(), [17., 13.5]);
    }
}
#[test]
fn native_gguf_governor_rejects_before_factor_decode_and_keeps_base_usable() {
    let root = package();
    let original = std::fs::read(path(root.path())).unwrap();
    let mut provenance = facts();
    provenance.push((
        "general.description".into(),
        8,
        wire::string(&"x".repeat(8 * 1024 * 1024)),
    ));
    std::fs::write(path(root.path()), wire::container(&provenance, &tensors())).unwrap();
    let mut native = Engine::from_dir(
        root.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            limits: onnx_genai_engine::ResourceLimits {
                host_ram_limit: onnx_genai_engine::ResourceLimit::Bytes(64 * 1024 * 1024),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let error = run(&mut native, &[Some(0.5)]).unwrap_err();
    assert!(
        format!("{error:#}").contains("reserve adapter container parsing memory"),
        "{error:#}"
    );
    assert_eq!(run(&mut native, &[None]).unwrap(), [4., 15.]);
    std::fs::write(path(root.path()), original).unwrap();
    assert_eq!(run(&mut native, &[Some(0.5)]).unwrap(), [17., 13.5]);
}

// Exact authored half payloads for A=[1,-1,2,.5,2,-1], B=[1,.5,-.5,1].
fn half_tensors(storage: &str) -> Vec<wire::Tensor> {
    let (kind, a, b): (u32, [u16; 6], [u16; 4]) = match storage {
        "float16" => (
            1,
            [0x3c00, 0xbc00, 0x4000, 0x3800, 0x4000, 0xbc00],
            [0x3c00, 0x3800, 0xb800, 0x3c00],
        ),
        "bfloat16" => (
            30,
            [0x3f80, 0xbf80, 0x4000, 0x3f00, 0x4000, 0xbf80],
            [0x3f80, 0x3f00, 0xbf00, 0x3f80],
        ),
        _ => unreachable!(),
    };
    let mut saved = tensors();
    saved[0].1 = kind;
    saved[0].3 = a.iter().flat_map(|n| n.to_le_bytes()).collect();
    saved[1].1 = kind;
    saved[1].3 = b.iter().flat_map(|n| n.to_le_bytes()).collect();
    saved
}
fn half_package(storage: &str) -> tempfile::TempDir {
    let root = package();
    let metadata = root.path().join("inference_metadata.yaml");
    let mut doc: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata).unwrap()).unwrap();
    doc["adapters"]["artifacts"]["gguf"]["dtype"] = serde_yaml::to_value(storage).unwrap();
    std::fs::write(metadata, serde_yaml::to_string(&doc).unwrap()).unwrap();
    std::fs::write(
        path(root.path()),
        wire::container(&facts(), &half_tensors(storage)),
    )
    .unwrap();
    root
}
#[test]
fn native_gguf_half_rank_two_factors_preserve_f32_computation_and_independent_rows() {
    for storage in ["float16", "bfloat16"] {
        let root = half_package(storage);
        let mut native = engine(root.path());
        assert_eq!(
            run(&mut native, &[None, None]).unwrap(),
            [4., 15., 14., 33.]
        );
        assert_eq!(
            run(&mut native, &[Some(0.5), Some(-0.25)]).unwrap(),
            [17., 13.5, -0.125, 32.25]
        );
        assert_eq!(
            run(&mut native, &[Some(0.), None]).unwrap(),
            [4., 15., 14., 33.]
        );
        let original = std::fs::read(path(root.path())).unwrap();
        let mut changed = half_tensors(storage);
        changed[0].3[..2].copy_from_slice(&0u16.to_le_bytes());
        let changed = wire::container(&facts(), &changed);
        assert_eq!(changed.len(), original.len());
        std::fs::write(path(root.path()), changed).unwrap();
        let error = run(&mut native, &[Some(0.5)]).unwrap_err();
        assert!(
            format!("{error:#}").contains("changed after loading"),
            "{error:#}"
        );
        assert_eq!(run(&mut native, &[None]).unwrap(), [4., 15.]);
        std::fs::write(path(root.path()), original).unwrap();
        assert_eq!(run(&mut native, &[Some(0.5)]).unwrap(), [17., 13.5]);
    }
}
#[test]
fn native_gguf_half_invalid_storage_nonfinite_and_staging_denial_recover() {
    for storage in ["float16", "bfloat16"] {
        let valid = half_tensors(storage);
        let mut mixed = valid.clone();
        mixed[1].1 = if storage == "float16" { 30 } else { 1 };
        let mut cases = vec![(wire::container(&facts(), &mixed), "declared storage dtype")];
        for bits in if storage == "float16" {
            [0x7c00u16, 0x7e00]
        } else {
            [0x7f80u16, 0x7fc0]
        } {
            let mut invalid = valid.clone();
            invalid[0].3[..2].copy_from_slice(&bits.to_le_bytes());
            cases.push((wire::container(&facts(), &invalid), "nonfinite"));
        }
        let mut provenance = facts();
        provenance.push((
            "general.description".into(),
            8,
            wire::string(&"x".repeat(8 * 1024 * 1024)),
        ));
        cases.push((
            wire::container(&provenance, &valid),
            "reserve adapter container parsing memory",
        ));
        for (bytes, message) in cases {
            let root = half_package(storage);
            let original = std::fs::read(path(root.path())).unwrap();
            std::fs::write(path(root.path()), bytes).unwrap();
            let mut native = Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    limits: onnx_genai_engine::ResourceLimits {
                        host_ram_limit: onnx_genai_engine::ResourceLimit::Bytes(64 * 1024 * 1024),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap();
            let error = run(&mut native, &[Some(0.5)]).unwrap_err();
            assert!(
                format!("{error:#}").contains(message),
                "{message}: {error:#}"
            );
            assert_eq!(run(&mut native, &[None]).unwrap(), [4., 15.]);
            std::fs::write(path(root.path()), original).unwrap();
            assert_eq!(run(&mut native, &[Some(0.5)]).unwrap(), [17., 13.5]);
        }
    }
}

fn unity_package(storage: &str, alpha: Option<f32>) -> tempfile::TempDir {
    let root = if storage == "float32" {
        package()
    } else {
        half_package(storage)
    };
    let metadata = root.path().join("inference_metadata.yaml");
    let mut doc: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata).unwrap()).unwrap();
    // Manifest alpha remains4/rank2 deliberately: baked explicitly bypasses it.
    doc["adapters"]["artifacts"]["gguf"]["weights"][0]["scale_encoding"] =
        serde_yaml::to_value("baked").unwrap();
    std::fs::write(metadata, serde_yaml::to_string(&doc).unwrap()).unwrap();
    let mut f = facts();
    if let Some(alpha) = alpha {
        f[2].2 = alpha.to_le_bytes().to_vec();
    } else {
        f.remove(2);
    }
    let t = if storage == "float32" {
        tensors()
    } else {
        half_tensors(storage)
    };
    std::fs::write(path(root.path()), wire::container(&f, &t)).unwrap();
    root
}
#[test]
fn native_gguf_explicit_baked_zero_or_missing_alpha_uses_unity_across_storage() {
    for storage in ["float32", "float16", "bfloat16"] {
        for alpha in [Some(0.0), Some(-0.0), None] {
            let root = unity_package(storage, alpha);
            let mut native = engine(root.path());
            assert_eq!(
                run(&mut native, &[Some(0.5), Some(-0.25)]).unwrap(),
                [10.5, 14.25, 6.9375, 32.625]
            );
            assert_eq!(
                run(&mut native, &[Some(0.0), None]).unwrap(),
                [4., 15., 14., 33.]
            );
            let original = std::fs::read(path(root.path())).unwrap();
            let mut changed = facts();
            changed[2].2 = 0f32.to_le_bytes().to_vec();
            if alpha.is_some() {
                changed.remove(2);
            }
            let t = if storage == "float32" {
                tensors()
            } else {
                half_tensors(storage)
            };
            std::fs::write(path(root.path()), wire::container(&changed, &t)).unwrap();
            let error = run(&mut native, &[Some(0.5)]).unwrap_err();
            assert!(
                format!("{error:#}").contains("changed after loading"),
                "{error:#}"
            );
            assert_eq!(run(&mut native, &[None]).unwrap(), [4., 15.]);
            std::fs::write(path(root.path()), original).unwrap();
            assert_eq!(run(&mut native, &[Some(0.5)]).unwrap(), [10.5, 14.25]);
        }
    }
}
#[test]
fn native_gguf_baked_rejects_nonzero_nonfinite_and_wrong_type_then_recovers() {
    for storage in ["float32", "float16", "bfloat16"] {
        for (kind, bytes, message) in [
            (6, 4f32.to_le_bytes().to_vec(), "baked scaling requires"),
            (6, (-4f32).to_le_bytes().to_vec(), "baked scaling requires"),
            (6, f32::NAN.to_le_bytes().to_vec(), "baked scaling requires"),
            (4, 0u32.to_le_bytes().to_vec(), "FLOAT32 wire type"),
        ] {
            let root = unity_package(storage, None);
            let original = std::fs::read(path(root.path())).unwrap();
            let mut f = facts();
            f[2].1 = kind;
            f[2].2 = bytes;
            let t = if storage == "float32" {
                tensors()
            } else {
                half_tensors(storage)
            };
            std::fs::write(path(root.path()), wire::container(&f, &t)).unwrap();
            let mut native = engine(root.path());
            let error = run(&mut native, &[Some(0.5)]).unwrap_err();
            assert!(format!("{error:#}").contains(message), "{error:#}");
            assert_eq!(run(&mut native, &[None]).unwrap(), [4., 15.]);
            std::fs::write(path(root.path()), original).unwrap();
            assert_eq!(run(&mut native, &[Some(0.5)]).unwrap(), [10.5, 14.25]);
        }
    }
}

fn q8_tensors(both: bool) -> Vec<wire::Tensor> {
    let rank = if both { 32 } else { 2 };
    let mut a = Vec::new();
    for row in 0..rank {
        // Independent wire facts: scales 1 and 0.5; signed lanes are authored,
        // never obtained from the runtime quantizer/dequantizer.
        a.extend(if row == 1 { 0x3800_u16 } else { 0x3c00 }.to_le_bytes());
        let mut lanes = [0_u8; 32];
        if row == 0 {
            lanes[..3].copy_from_slice(&[1, 255, 2]);
        }
        if row == 1 {
            lanes[..3].copy_from_slice(&[1, 4, 254]);
        }
        a.extend(lanes);
    }
    let (b_kind, b) = if both {
        let mut bytes = Vec::new();
        for lanes in [[2_u8, 1], [255_u8, 2]] {
            bytes.extend(0x3800_u16.to_le_bytes());
            let mut row = [0_u8; 32];
            row[..2].copy_from_slice(&lanes);
            bytes.extend(row);
        }
        (8, bytes)
    } else {
        (
            1,
            [0x3c00_u16, 0x3800, 0xb800, 0x3c00]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        )
    };
    vec![
        (format!("{PREFIX}.lora_a"), 8, vec![rank, 32], a),
        (format!("{PREFIX}.lora_b"), b_kind, vec![2, rank], b),
    ]
}
fn q8_facts(both: bool, baked: bool) -> Vec<wire::Fact> {
    let mut f = facts();
    f[2].2 = (if baked {
        0_f32
    } else if both {
        64.0
    } else {
        4.0
    })
    .to_le_bytes()
    .to_vec();
    f.push((
        "general.quantization_version".into(),
        4,
        2_u32.to_le_bytes().to_vec(),
    ));
    f
}
fn q8_package(both: bool, baked: bool) -> tempfile::TempDir {
    let root = package();
    let path = root.path().join("inference_metadata.yaml");
    let mut doc: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    doc["schema_version"] = serde_yaml::to_value("1.20").unwrap();
    let rank = if both { 32 } else { 2 };
    let alpha = if both { 64.0 } else { 4.0 };
    doc["adapters"]["artifacts"]["gguf"]["rank"] = serde_yaml::to_value(rank).unwrap();
    doc["adapters"]["artifacts"]["gguf"]["alpha"] = serde_yaml::to_value(alpha).unwrap();
    doc["adapters"]["artifacts"]["gguf"]["weights"][0]["loader_capability"] =
        serde_yaml::to_value("onnx-genai.adapters.gguf@1").unwrap();
    doc["adapters"]["artifacts"]["gguf"]["weights"][0]["scale_encoding"] =
        serde_yaml::to_value(if baked { "baked" } else { "alpha_over_rank" }).unwrap();
    doc["adapters"]["artifacts"]["gguf"]["bindings"][0]["factor_storage"] =
        serde_yaml::to_value(json!({"a":"gguf:q8_0","b":if both {"gguf:q8_0"}else{"float16"}}))
            .unwrap();
    for (field, value) in [
        ("input_features", json!(32)),
        ("rank", json!(rank)),
        ("alpha", json!(alpha)),
    ] {
        doc["adapters"]["targets"]["manifest"]["targets"][0][field] =
            serde_yaml::to_value(value).unwrap();
    }
    doc["pipeline"]["workflow"]["inputs"]["activations"]["contract"]["shape"][1] =
        serde_yaml::to_value(32).unwrap();
    doc["pipeline"]["workflow"]["components"]["overlay"]["ports"]["inputs"]["input"]["shape"][1] =
        serde_yaml::to_value(32).unwrap();
    doc["pipeline"]["workflow"]["components"]["decoder"]["ports"]["inputs"]["activations"]["shape"]
        [1] = serde_yaml::to_value(32).unwrap();
    std::fs::write(path, serde_yaml::to_string(&doc).unwrap()).unwrap();
    let mut projection = vec![0_f32; 64];
    projection[0] = 2.0;
    projection[3] = 3.0;
    let data = projection
        .iter()
        .map(|v| format!("float_data:{v} "))
        .collect::<String>();
    let graph=std::fs::read_to_string(root.path().join("model.onnx.textproto")).unwrap()
        .replace("dims:3 dims:2 float_data:2 float_data:0 float_data:0 float_data:3 float_data:0 float_data:0",&format!("dims:32 dims:2 {data}"))
        .replace("dim_value:3","dim_value:32");
    std::fs::write(root.path().join("model.onnx.textproto"), graph).unwrap();
    std::fs::write(
        self::path(root.path()),
        wire::container(&q8_facts(both, baked), &q8_tensors(both)),
    )
    .unwrap();
    root
}
fn run_q8(engine: &mut Engine, scales: &[Option<f32>]) -> anyhow::Result<Vec<f32>> {
    let mut selection = AdapterSelection::default();
    let mut values = Vec::new();
    for (row, scale) in scales.iter().enumerate() {
        selection = selection.with_row(scale.map(|scale| AdapterActivation::new("gguf", scale)));
        let mut input = [0_f32; 32];
        input[..3].copy_from_slice(if row == 0 {
            &[2.0, 5.0, 7.0]
        } else {
            &[7.0, 11.0, 13.0]
        });
        values.extend(input);
    }
    let request = PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![]),
        options: GenerateOptions {
            adapter_selection: Some(selection),
            ..Default::default()
        },
    })
    .with_input(
        "activations",
        Value::from_slice_f32(&values, &[scales.len() as i64, 32])?,
    );
    Ok(engine.run_pipeline(request)?["result"].to_vec_f32()?)
}
#[test]
fn native_gguf_q8_mixed_and_both_packed_preserve_analytical_rows_and_scale_modes() {
    for both in [false, true] {
        for baked in [false, true] {
            let root = q8_package(both, baked);
            let mut native = engine(root.path());
            assert_eq!(
                run_q8(&mut native, &[Some(0.5), Some(-0.25)]).unwrap(),
                if baked {
                    [10.5, 14.25, 6.9375, 32.625]
                } else {
                    [17.0, 13.5, -0.125, 32.25]
                }
            );
            assert_eq!(
                run_q8(&mut native, &[Some(0.0), None]).unwrap(),
                [4.0, 15.0, 14.0, 33.0]
            );
            let original = std::fs::read(path(root.path())).unwrap();
            let mut changed = q8_tensors(both);
            changed[0].3[2] = 2;
            let bytes = wire::container(&q8_facts(both, baked), &changed);
            assert_eq!(bytes.len(), original.len());
            std::fs::write(path(root.path()), bytes).unwrap();
            let error = run_q8(&mut native, &[Some(0.5)]).unwrap_err();
            assert!(
                format!("{error:#}").contains("changed after loading"),
                "{error:#}"
            );
            assert_eq!(run_q8(&mut native, &[None]).unwrap(), [4.0, 15.0]);
            std::fs::write(path(root.path()), original).unwrap();
            assert_eq!(
                run_q8(&mut native, &[Some(0.5)]).unwrap(),
                if baked { [10.5, 14.25] } else { [17.0, 13.5] }
            );
        }
    }
}
#[test]
fn native_gguf_q8_bad_geometry_encoding_spans_versions_nonfinite_and_staging_recover() {
    let valid = q8_tensors(false);
    let f = q8_facts(false, false);
    let mut cases = Vec::new();
    let mut wrong = valid.clone();
    wrong[0].2 = vec![1, 64];
    cases.push((wire::container(&f, &wrong), "decoded shape"));
    let mut wrong = valid.clone();
    wrong[0].1 = 2;
    wrong[0].3 = vec![0; 36];
    cases.push((wire::container(&f, &wrong), "gguf:q8_0"));
    let mut wrong = valid.clone();
    wrong[1].1 = 0;
    wrong[1].3 = vec![0; 16];
    cases.push((wire::container(&f, &wrong), "declared storage dtype"));
    let mut wrong = f.clone();
    wrong.last_mut().unwrap().2 = 1_u32.to_le_bytes().to_vec();
    cases.push((wire::container(&wrong, &valid), "version-2"));
    let mut wrong = f.clone();
    wrong.pop();
    cases.push((wire::container(&wrong, &valid), "version-2"));
    for bits in [0x7c00_u16, 0x7e00] {
        let mut wrong = valid.clone();
        wrong[0].3[..2].copy_from_slice(&bits.to_le_bytes());
        cases.push((wire::container(&f, &wrong), "nonfinite"));
    }
    let mut wrong = valid.clone();
    wrong[1].3.pop();
    cases.push((wire::container(&f, &wrong), "GGUF"));
    let mut huge = f.clone();
    huge.push((
        "general.description".into(),
        8,
        wire::string(&"x".repeat(8 * 1024 * 1024)),
    ));
    cases.push((
        wire::container(&huge, &valid),
        "reserve adapter container parsing memory",
    ));
    for (bytes, message) in cases {
        let root = q8_package(false, false);
        let original = std::fs::read(path(root.path())).unwrap();
        std::fs::write(path(root.path()), bytes).unwrap();
        let mut native = Engine::from_dir(
            root.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                limits: onnx_genai_engine::ResourceLimits {
                    host_ram_limit: onnx_genai_engine::ResourceLimit::Bytes(64 * 1024 * 1024),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let error = run_q8(&mut native, &[Some(0.5)]).unwrap_err();
        assert!(
            format!("{error:#}").contains(message),
            "{message}: {error:#}"
        );
        assert_eq!(run_q8(&mut native, &[None]).unwrap(), [4.0, 15.0]);
        std::fs::write(path(root.path()), original).unwrap();
        assert_eq!(run_q8(&mut native, &[Some(0.5)]).unwrap(), [17.0, 13.5]);
    }
}

mod q45_wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_q4_q5_blocks.rs"
    ));
}
fn q45_tensors(encoding: q45_wire::Encoding, both: bool) -> Vec<wire::Tensor> {
    let rank = if both { 32 } else { 2 };
    let mut a = Vec::new();
    for row in 0..rank {
        let mut lanes = [0_i8; 32];
        if row == 0 {
            lanes[..3].copy_from_slice(&[1, -1, 2]);
        }
        if row == 1 {
            lanes[..3].copy_from_slice(&[1, 4, -2]);
        }
        a.extend(encoding.block(row == 1, lanes));
    }
    let mut tensors = q8_tensors(both);
    tensors[0].1 = encoding.tag();
    tensors[0].3 = a;
    if both {
        let mut b = Vec::new();
        for values in [[2_i8, 1], [-1, 2]] {
            let mut lanes = [0_i8; 32];
            lanes[..2].copy_from_slice(&values);
            let minimum = if matches!(
                encoding,
                q45_wire::Encoding::Q5_0 | q45_wire::Encoding::Q5_1
            ) {
                0xc800
            } else {
                0xc400
            };
            b.extend(encoding.block_with_scale(0x3800, minimum, lanes));
        }
        tensors[1].1 = encoding.tag();
        tensors[1].3 = b;
    }
    tensors
}
fn q45_package(encoding: q45_wire::Encoding, both: bool, baked: bool) -> tempfile::TempDir {
    let root = q8_package(both, baked);
    let file = root.path().join("inference_metadata.yaml");
    let mut document: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    document["adapters"]["artifacts"]["gguf"]["bindings"][0]["factor_storage"] =
        serde_yaml::to_value(
            json!({"a":encoding.name(),"b":if both {encoding.name()}else{"float16"}}),
        )
        .unwrap();
    std::fs::write(file, serde_yaml::to_string(&document).unwrap()).unwrap();
    std::fs::write(
        path(root.path()),
        wire::container(&q8_facts(both, baked), &q45_tensors(encoding, both)),
    )
    .unwrap();
    root
}
#[test]
fn native_gguf_q4_q5_mixed_and_both_packed_preserve_independent_rows_scales_and_cache_integrity() {
    for encoding in q45_wire::Encoding::ALL {
        for both in [false, true] {
            for baked in [false, true] {
                let root = q45_package(encoding, both, baked);
                let mut native = engine(root.path());
                assert_eq!(
                    run_q8(&mut native, &[Some(0.5), Some(-0.25)]).unwrap(),
                    if baked {
                        [10.5, 14.25, 6.9375, 32.625]
                    } else {
                        [17.0, 13.5, -0.125, 32.25]
                    },
                    "{encoding:?}/{both}/{baked}"
                );
                assert_eq!(
                    run_q8(&mut native, &[Some(0.0), None]).unwrap(),
                    [4.0, 15.0, 14.0, 33.0]
                );
                let original = std::fs::read(path(root.path())).unwrap();
                let mut tensors = q45_tensors(encoding, both);
                *tensors[0].3.last_mut().unwrap() ^= 1;
                let changed = wire::container(&q8_facts(both, baked), &tensors);
                assert_eq!(changed.len(), original.len());
                std::fs::write(path(root.path()), changed).unwrap();
                let error = run_q8(&mut native, &[Some(0.5)]).unwrap_err();
                assert!(
                    format!("{error:#}").contains("changed after loading"),
                    "{error:#}"
                );
                assert_eq!(run_q8(&mut native, &[None]).unwrap(), [4.0, 15.0]);
                std::fs::write(path(root.path()), original).unwrap();
                assert_eq!(
                    run_q8(&mut native, &[Some(0.5)]).unwrap(),
                    if baked { [10.5, 14.25] } else { [17.0, 13.5] }
                );
            }
        }
    }
}
#[test]
fn native_gguf_q4_q5_geometry_storage_versions_nonfinite_and_quota_failures_recover() {
    for encoding in q45_wire::Encoding::ALL {
        let valid = q45_tensors(encoding, false);
        let facts = q8_facts(false, false);
        let mut cases = Vec::new();
        let mut wrong = valid.clone();
        wrong[0].2 = vec![1, 64];
        cases.push((wire::container(&facts, &wrong), "decoded shape"));
        let mut wrong = valid.clone();
        wrong[0] = q8_tensors(false)[0].clone();
        cases.push((wire::container(&facts, &wrong), "explicitly declared"));
        let mut wrong = valid.clone();
        wrong[0].2 = vec![2, 31];
        cases.push((wire::container(&facts, &wrong), "GGUF"));
        // Put the packed factor last, then truncate the actual container. A
        // short nonterminal payload can otherwise be completed by alignment
        // padding and is not a genuinely truncated canonical byte span.
        let mut wrong = valid.clone();
        wrong.swap(0, 1);
        let mut truncated = wire::container(&facts, &wrong);
        truncated.pop();
        cases.push((truncated, "GGUF"));
        let mut wrong = facts.clone();
        wrong.pop();
        cases.push((wire::container(&wrong, &valid), "version-2"));
        let mut wrong = facts.clone();
        wrong.last_mut().unwrap().2 = 1_u32.to_le_bytes().to_vec();
        cases.push((wire::container(&wrong, &valid), "version-2"));
        for bits in [0x7c00_u16, 0x7e00] {
            let mut wrong = valid.clone();
            wrong[0].3[..2].copy_from_slice(&bits.to_le_bytes());
            cases.push((wire::container(&facts, &wrong), "nonfinite"));
        }
        if matches!(
            encoding,
            q45_wire::Encoding::Q4_1 | q45_wire::Encoding::Q5_1
        ) {
            let mut wrong = valid.clone();
            wrong[0].3[2..4].copy_from_slice(&0x7e00_u16.to_le_bytes());
            cases.push((wire::container(&facts, &wrong), "nonfinite"));
        }
        let mut huge = facts.clone();
        huge.push((
            "general.description".into(),
            8,
            wire::string(&"x".repeat(8 * 1024 * 1024)),
        ));
        cases.push((
            wire::container(&huge, &valid),
            "reserve adapter container parsing memory",
        ));
        for (bytes, message) in cases {
            let root = q45_package(encoding, false, false);
            let original = std::fs::read(path(root.path())).unwrap();
            std::fs::write(path(root.path()), bytes).unwrap();
            let mut native = Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    limits: onnx_genai_engine::ResourceLimits {
                        host_ram_limit: onnx_genai_engine::ResourceLimit::Bytes(64 * 1024 * 1024),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap();
            let error = run_q8(&mut native, &[Some(0.5)]).unwrap_err();
            assert!(
                format!("{error:#}").contains(message),
                "{encoding:?}/{message}: {error:#}"
            );
            assert_eq!(run_q8(&mut native, &[None]).unwrap(), [4.0, 15.0]);
            std::fs::write(path(root.path()), original).unwrap();
            assert_eq!(run_q8(&mut native, &[Some(0.5)]).unwrap(), [17.0, 13.5]);
        }
    }
}

mod k_wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_k_blocks.rs"
    ));
}
fn k_tensors(encoding: k_wire::Encoding, both: bool) -> Vec<wire::Tensor> {
    let rank = if both { 256 } else { 2 };
    let mut a = Vec::new();
    for row in 0..rank {
        let mut lanes = [0_i8; 256];
        if row == 0 {
            lanes[..3].copy_from_slice(&[1, -1, 2]);
        }
        if row == 1 {
            lanes[..3].copy_from_slice(&[1, 2, -1]);
        }
        a.extend(encoding.block(if row == 1 { 0x3800 } else { 0x3c00 }, lanes));
    }
    let (b_kind, b) = if both {
        let mut b = Vec::new();
        for values in [[2_i8, 1], [-1, 2]] {
            let mut lanes = [0_i8; 256];
            lanes[..2].copy_from_slice(&values);
            b.extend(encoding.block(0x3800, lanes));
        }
        (encoding.tag(), b)
    } else {
        let scalar = q8_tensors(false);
        (scalar[1].1, scalar[1].3.clone())
    };
    vec![
        (
            format!("{PREFIX}.lora_a"),
            encoding.tag(),
            vec![rank, 256],
            a,
        ),
        (format!("{PREFIX}.lora_b"), b_kind, vec![2, rank], b),
    ]
}
fn k_facts(both: bool, baked: bool) -> Vec<wire::Fact> {
    let mut facts = q8_facts(false, baked);
    facts[2].2 = (if baked {
        0_f32
    } else if both {
        512.0
    } else {
        4.0
    })
    .to_le_bytes()
    .to_vec();
    facts
}
fn k_package(encoding: k_wire::Encoding, both: bool, baked: bool) -> tempfile::TempDir {
    let root = q8_package(false, baked);
    let file = root.path().join("inference_metadata.yaml");
    let mut doc: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    let rank = if both { 256 } else { 2 };
    let alpha = if both { 512.0 } else { 4.0 };
    doc["adapters"]["artifacts"]["gguf"]["rank"] = serde_yaml::to_value(rank).unwrap();
    doc["adapters"]["artifacts"]["gguf"]["alpha"] = serde_yaml::to_value(alpha).unwrap();
    doc["adapters"]["artifacts"]["gguf"]["bindings"][0]["factor_storage"] = serde_yaml::to_value(
        json!({"a":encoding.name(),"b":if both {encoding.name()}else{"float16"}}),
    )
    .unwrap();
    for (field, value) in [
        ("input_features", json!(256)),
        ("rank", json!(rank)),
        ("alpha", json!(alpha)),
    ] {
        doc["adapters"]["targets"]["manifest"]["targets"][0][field] =
            serde_yaml::to_value(value).unwrap();
    }
    doc["pipeline"]["workflow"]["inputs"]["activations"]["contract"]["shape"][1] =
        serde_yaml::to_value(256).unwrap();
    doc["pipeline"]["workflow"]["components"]["overlay"]["ports"]["inputs"]["input"]["shape"][1] =
        serde_yaml::to_value(256).unwrap();
    doc["pipeline"]["workflow"]["components"]["decoder"]["ports"]["inputs"]["activations"]["shape"]
        [1] = serde_yaml::to_value(256).unwrap();
    std::fs::write(file, serde_yaml::to_string(&doc).unwrap()).unwrap();
    let graph_path = root.path().join("model.onnx.textproto");
    let graph = std::fs::read_to_string(&graph_path).unwrap();
    let mut projection = vec![0_f32; 512];
    projection[0] = 2.0;
    projection[3] = 3.0;
    let data = projection
        .iter()
        .map(|v| format!("float_data:{v} "))
        .collect::<String>();
    // Replace the complete initializer payload, preserving its independently
    // authored base projection instead of reshaping only the graph's inputs.
    let start = graph.find("dims:32 dims:2 ").unwrap();
    let end = graph[start..].find('}').unwrap() + start;
    let graph = format!("{}dims:256 dims:2 {data}{}", &graph[..start], &graph[end..])
        .replace("dim_value:32", "dim_value:256");
    std::fs::write(graph_path, graph).unwrap();
    std::fs::write(
        path(root.path()),
        wire::container(&k_facts(both, baked), &k_tensors(encoding, both)),
    )
    .unwrap();
    root
}
fn run_k(engine: &mut Engine, scales: &[Option<f32>]) -> anyhow::Result<Vec<f32>> {
    let mut selection = AdapterSelection::default();
    let mut values = Vec::new();
    for (row, scale) in scales.iter().enumerate() {
        selection = selection.with_row(scale.map(|scale| AdapterActivation::new("gguf", scale)));
        let mut input = [0_f32; 256];
        input[..3].copy_from_slice(if row == 0 {
            &[2.0, 5.0, 7.0]
        } else {
            &[7.0, 11.0, 13.0]
        });
        values.extend(input);
    }
    let request = PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![]),
        options: GenerateOptions {
            adapter_selection: Some(selection),
            ..Default::default()
        },
    })
    .with_input(
        "activations",
        Value::from_slice_f32(&values, &[scales.len() as i64, 256])?,
    );
    Ok(engine.run_pipeline(request)?["result"].to_vec_f32()?)
}
#[test]
fn native_gguf_k_mixed_and_both_packed_preserve_analytical_rows_scaling_and_cache_identity() {
    for encoding in k_wire::Encoding::ALL {
        for both in [false, true] {
            for baked in [false, true] {
                let root = k_package(encoding, both, baked);
                let mut native = engine(root.path());
                assert_eq!(
                    run_k(&mut native, &[Some(0.5), Some(-0.25)]).unwrap(),
                    if baked {
                        [10.125, 13.5, 7.5, 33.75]
                    } else {
                        [16.25, 12.0, 1.0, 34.5]
                    },
                    "{encoding:?}/{both}/{baked}"
                );
                assert_eq!(
                    run_k(&mut native, &[Some(0.0), None]).unwrap(),
                    [4.0, 15.0, 14.0, 33.0]
                );
                let original = std::fs::read(path(root.path())).unwrap();
                let mut wrong = k_tensors(encoding, both);
                *wrong[0].3.last_mut().unwrap() ^= 1;
                let changed = wire::container(&k_facts(both, baked), &wrong);
                assert_eq!(changed.len(), original.len());
                std::fs::write(path(root.path()), changed).unwrap();
                let error = run_k(&mut native, &[Some(0.5)]).unwrap_err();
                assert!(
                    format!("{error:#}").contains("changed after loading"),
                    "{error:#}"
                );
                assert_eq!(run_k(&mut native, &[None]).unwrap(), [4.0, 15.0]);
                std::fs::write(path(root.path()), original).unwrap();
                assert_eq!(
                    run_k(&mut native, &[Some(0.5)]).unwrap(),
                    if baked { [10.125, 13.5] } else { [16.25, 12.0] }
                );
            }
        }
    }
}
#[test]
fn native_gguf_k_geometry_storage_span_version_finite_and_quota_errors_preserve_retry() {
    for encoding in k_wire::Encoding::ALL {
        let facts = k_facts(false, false);
        let valid = k_tensors(encoding, false);
        let mut cases = Vec::new();
        let mut wrong = valid.clone();
        wrong[0].2 = vec![1, 512];
        cases.push((wire::container(&facts, &wrong), "decoded shape"));
        let mut wrong = valid.clone();
        wrong[0].2 = vec![2, 255];
        cases.push((wire::container(&facts, &wrong), "GGUF"));
        let mut wrong = valid.clone();
        wrong[0].1 = 8;
        wrong[0].3 = [0_u8; 34].repeat(16);
        cases.push((wire::container(&facts, &wrong), "explicitly declared"));
        let mut wrong = valid.clone();
        wrong.swap(0, 1);
        let mut truncated = wire::container(&facts, &wrong);
        truncated.pop();
        cases.push((truncated, "GGUF"));
        let mut wrong = facts.clone();
        wrong.pop();
        cases.push((wire::container(&wrong, &valid), "version-2"));
        let mut wrong = facts.clone();
        wrong.last_mut().unwrap().2 = 1_u32.to_le_bytes().to_vec();
        cases.push((wire::container(&wrong, &valid), "version-2"));
        let offset = match encoding {
            k_wire::Encoding::Q2K => 80,
            k_wire::Encoding::Q3K => 108,
            k_wire::Encoding::Q4K | k_wire::Encoding::Q5K => 0,
            k_wire::Encoding::Q6K => 208,
        };
        for bits in [0x7c00_u16, 0x7e00] {
            let mut wrong = valid.clone();
            wrong[0].3[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
            cases.push((wire::container(&facts, &wrong), "nonfinite"));
        }
        if let Some(minimum) = match encoding {
            k_wire::Encoding::Q2K => Some(82),
            k_wire::Encoding::Q4K | k_wire::Encoding::Q5K => Some(2),
            _ => None,
        } {
            let mut wrong = valid.clone();
            wrong[0].3[minimum..minimum + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
            cases.push((wire::container(&facts, &wrong), "nonfinite"));
        }
        let mut huge = facts.clone();
        huge.push((
            "general.description".into(),
            8,
            wire::string(&"x".repeat(8 * 1024 * 1024)),
        ));
        cases.push((
            wire::container(&huge, &valid),
            "reserve adapter container parsing memory",
        ));
        for (bytes, message) in cases {
            let root = k_package(encoding, false, false);
            let original = std::fs::read(path(root.path())).unwrap();
            std::fs::write(path(root.path()), bytes).unwrap();
            let mut native = Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    limits: onnx_genai_engine::ResourceLimits {
                        host_ram_limit: onnx_genai_engine::ResourceLimit::Bytes(64 * 1024 * 1024),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap();
            let error = run_k(&mut native, &[Some(0.5)]).unwrap_err();
            assert!(
                format!("{error:#}").contains(message),
                "{encoding:?}/{message}: {error:#}"
            );
            assert_eq!(run_k(&mut native, &[None]).unwrap(), [4.0, 15.0]);
            std::fs::write(path(root.path()), original).unwrap();
            assert_eq!(run_k(&mut native, &[Some(0.5)]).unwrap(), [16.25, 12.0]);
        }
    }
}

fn signed_metadata(root: &Path, name: &str, alpha: f64) {
    let file = root.join("inference_metadata.yaml");
    let mut doc: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    doc["schema_version"] = serde_yaml::to_value("1.21").unwrap();
    doc["adapters"]["artifacts"][name]["alpha"] = serde_yaml::to_value(alpha).unwrap();
    doc["adapters"]["artifacts"][name]["bindings"][0]["alpha"] =
        serde_yaml::to_value(alpha).unwrap();
    doc["adapters"]["targets"]["manifest"]["targets"][0]["alpha"] =
        serde_yaml::to_value(alpha).unwrap();
    std::fs::write(file, serde_yaml::to_string(&doc).unwrap()).unwrap();
}
#[test]
fn native_gguf_signed_source_alpha_preserves_request_signs_and_independent_rank_goldens() {
    for sign in [1_f32, -1.0] {
        for case in 0..5 {
            let (root, mut f, t, alpha) = match case {
                0 => (package(), facts(), tensors(), 4.0),
                1 => (
                    half_package("float16"),
                    facts(),
                    half_tensors("float16"),
                    4.0,
                ),
                2 => (
                    half_package("bfloat16"),
                    facts(),
                    half_tensors("bfloat16"),
                    4.0,
                ),
                3 => (
                    q8_package(true, false),
                    q8_facts(true, false),
                    q8_tensors(true),
                    64.0,
                ),
                _ => (
                    k_package(k_wire::Encoding::Q4K, true, false),
                    k_facts(true, false),
                    k_tensors(k_wire::Encoding::Q4K, true),
                    512.0,
                ),
            };
            f[2].2 = (sign * alpha).to_le_bytes().to_vec();
            signed_metadata(root.path(), "gguf", f64::from(sign * alpha));
            std::fs::write(path(root.path()), wire::container(&f, &t)).unwrap();
            let mut native = engine(root.path());
            let mut run_case = |scales: &[Option<f32>]| {
                if case == 4 {
                    run_k(&mut native, scales)
                } else if case == 3 {
                    run_q8(&mut native, scales)
                } else {
                    run(&mut native, scales)
                }
            };
            let expected = match (case == 4, sign < 0.0) {
                (false, false) => [17.0, 13.5, -0.125, 32.25],
                (false, true) => [-9.0, 16.5, 28.125, 33.75],
                (true, false) => [16.25, 12.0, 1.0, 34.5],
                (true, true) => [-8.25, 18.0, 27.0, 31.5],
            };
            assert_eq!(
                run_case(&[Some(0.5), Some(-0.25)]).unwrap(),
                expected,
                "case{case}/alpha{}",
                sign * alpha
            );
            assert_eq!(
                run_case(&[Some(0.0), None]).unwrap(),
                [4.0, 15.0, 14.0, 33.0]
            );
        }
    }
}
#[test]
fn native_negative_gguf_alpha_bad_wire_zero_nonfinite_and_mismatch_preserve_base_and_retry() {
    let mut cases = Vec::new();
    for value in [0_f32, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut f = facts();
        f[2].2 = value.to_le_bytes().to_vec();
        cases.push((wire::container(&f, &tensors()), "finite and nonzero"));
    }
    for value in [4_f32, -8.0] {
        let mut f = facts();
        f[2].2 = value.to_le_bytes().to_vec();
        cases.push((wire::container(&f, &tensors()), "disagrees"));
    }
    let mut f = facts();
    f[2].1 = 4;
    f[2].2 = 4_u32.to_le_bytes().to_vec();
    cases.push((wire::container(&f, &tensors()), "FLOAT32 wire type"));
    let mut f = facts();
    f.remove(2);
    cases.push((wire::container(&f, &tensors()), "missing"));
    for (bytes, message) in cases {
        let root = package();
        signed_metadata(root.path(), "gguf", -4.0);
        let mut good = facts();
        good[2].2 = (-4_f32).to_le_bytes().to_vec();
        std::fs::write(path(root.path()), bytes).unwrap();
        let mut native = engine(root.path());
        let error = run(&mut native, &[Some(0.5)]).unwrap_err();
        assert!(
            format!("{error:#}").contains(message),
            "{message}: {error:#}"
        );
        assert_eq!(run(&mut native, &[None]).unwrap(), [4.0, 15.0]);
        std::fs::write(path(root.path()), wire::container(&good, &tensors())).unwrap();
        assert_eq!(run(&mut native, &[Some(0.5)]).unwrap(), [-9.0, 16.5]);
    }
}

#[test]
fn native_gguf_baked_unity_preserves_zero_missing_source_with_signed_manifest_markers() {
    for alpha in [Some(0.0), Some(-0.0), None] {
        let root = unity_package("float32", alpha);
        signed_metadata(root.path(), "gguf", -4.0);
        let mut native = engine(root.path());
        assert_eq!(
            run(&mut native, &[Some(0.5), Some(-0.25)]).unwrap(),
            [10.5, 14.25, 6.9375, 32.625]
        );
    }
}
