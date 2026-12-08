//! StableLM Native/original-wire full scalar and source-bound observation tests.
// HeaderInspection graphs below are used only for explicit counterfactual IR
// controls. Canonical positive Native graphs use the original admitted group.

use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_genai_mobius::models::dense::QueryKeyNorm;
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{KeyedWeightFile, OpenedWeightSource};
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/stablelm_source.rs"
    ));
}
use oracle::Fixture;

#[test]
fn downstream_query_key_norm_match_remains_exhaustive() {
    fn has_original_pair(norm: QueryKeyNorm) -> bool {
        match norm {
            QueryKeyNorm::None => false,
            QueryKeyNorm::PerHeadRms { query, key, .. }
            | QueryKeyNorm::PerHeadLayer { query, key, .. }
            | QueryKeyNorm::FullRms { query, key, .. } => query == "q" && key == "k",
        }
    }
    assert!(has_original_pair(QueryKeyNorm::PerHeadLayer {
        query: "q".to_owned(),
        key: "k".to_owned(),
        epsilon: 1e-5,
    }));
}

#[derive(Debug, Default)]
struct MappingPolicy {
    reserves: AtomicUsize,
    live: Arc<AtomicUsize>,
}
#[derive(Debug)]
struct MappingLease(Arc<AtomicUsize>);
impl Drop for MappingLease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}
impl ExternalMappingAdmission for MappingPolicy {
    fn reserve(
        &self,
        _path: &Path,
        _bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        self.reserves.fetch_add(1, Ordering::SeqCst);
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(MappingLease(self.live.clone())))
    }
}
fn values(tensor: &Tensor) -> Vec<f32> {
    match tensor.dtype {
        DataType::Float32 => tensor.to_vec_f32(),
        DataType::Float16 => tensor
            .as_bytes()
            .chunks_exact(2)
            .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        DataType::BFloat16 => tensor
            .as_bytes()
            .chunks_exact(2)
            .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        dtype => panic!("unexpected numeric output dtype {dtype:?}"),
    }
}
fn near(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && e.is_finite() && (a - e).abs() <= 0.00015 * (1. + e.abs()),
            "{label}[{i}] Native={a} scalar={e}"
        );
    }
}
fn execute(
    session: &mut InferenceSession,
    ids: &[i64],
    offset: usize,
    cache: &BTreeMap<String, Tensor>,
    fixture: &Fixture,
    dtype: DataType,
) -> BTreeMap<String, Tensor> {
    let tokens = Tensor::from_i64(&[1, ids.len()], ids).unwrap();
    let positions = Tensor::from_i64(
        &[1, ids.len()],
        &(offset..offset + ids.len())
            .map(|v| v as i64)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut cold = BTreeMap::new();
    if offset == 0 {
        for (i, &d) in fixture.head_dims.iter().enumerate() {
            for kind in ["key", "value"] {
                cold.insert(
                    format!("past_key_values.{i}.{kind}"),
                    Tensor::zeros(dtype, vec![1, fixture.kv_heads, 0, d]).unwrap(),
                );
            }
        }
    }
    let mut inputs = vec![("input_ids", &tokens), ("position_ids", &positions)];
    for (name, tensor) in &cold {
        inputs.push((name.as_str(), tensor));
    }
    let renamed = cache
        .keys()
        .map(|name| name.replacen("present.", "past_key_values.", 1))
        .collect::<Vec<_>>();
    for ((_, tensor), name) in cache.iter().zip(&renamed) {
        inputs.push((name.as_str(), tensor));
    }
    let names = session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect::<Vec<_>>();
    names
        .into_iter()
        .zip(session.run(&inputs).unwrap())
        .collect()
}
fn assert_outputs(
    outputs: &BTreeMap<String, Tensor>,
    expected: &BTreeMap<String, Vec<f32>>,
    current_tokens: usize,
    total_tokens: usize,
    fixture: &Fixture,
    dtype: DataType,
) {
    assert_eq!(outputs.len(), expected.len());
    for (name, reference) in expected {
        let tensor = &outputs[name];
        let data = values(tensor);
        if name.starts_with("present.") {
            let layer = name.split('.').nth(1).unwrap().parse::<usize>().unwrap();
            assert_eq!(
                tensor.shape,
                vec![1, fixture.kv_heads, total_tokens, fixture.head_dims[layer]]
            );
            assert_eq!(tensor.dtype, dtype);
            near(&data, reference, name);
        } else {
            assert_eq!(tensor.dtype, DataType::Float32);
            let width = if name == "logits" {
                fixture.weights["output.weight"].len() / fixture.hidden
            } else {
                fixture.hidden
            };
            assert_eq!(tensor.shape, vec![1, current_tokens, width]);
            near(
                &data,
                &reference[reference.len() - current_tokens * width..],
                name,
            );
        }
    }
}
fn options(dtype: DataType) -> BuildOptions {
    BuildOptions {
        sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
        cache_dtype: dtype,
        context_limit: None,
        max_layers: 16,
        max_tensors: 1000,
        max_nodes: 3000,
        max_inline_bytes: 65536,
    }
}
fn check(parallel: bool, qk: bool, fused: bool) {
    check_with_ffn_bias(parallel, qk, fused, true);
}
fn check_with_ffn_bias(parallel: bool, qk: bool, fused: bool, ffn_bias: bool) {
    check_with_missing_qk(parallel, qk, fused, ffn_bias, None);
}
fn check_with_missing_qk(
    parallel: bool,
    qk: bool,
    fused: bool,
    ffn_bias: bool,
    missing: Option<&str>,
) {
    let mut fixture = Fixture::stablelm(parallel, qk);
    if let Some(kind) = missing {
        assert!(qk && matches!(kind, "q" | "k"));
        fixture.qk_layer_norm = Some(match kind {
            "q" => oracle::QkLayerNorm::KeyOnly,
            "k" => oracle::QkLayerNorm::QueryOnly,
            _ => unreachable!(),
        });
        for layer in 0..fixture.head_dims.len() {
            let name = format!("blk.{layer}.attn_{kind}_norm.weight");
            assert!(fixture.weights.remove(&name).is_some());
            fixture.wire.retain(|t| t.0 != name);
        }
    }
    if !ffn_bias {
        assert!(
            !parallel && !qk,
            "scoped optional-bias scalar/Native cohort"
        );
        for layer in 0..fixture.head_dims.len() {
            let name = format!("blk.{layer}.ffn_norm.bias");
            fixture.weights.remove(&name);
            fixture.wire.retain(|t| t.0 != name);
        }
    }
    let bytes = fixture.stablelm_bytes(fused);
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("original.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let policy = Arc::new(MappingPolicy::default());
    let source = OpenedWeightSource::open_confined(root.path(), "original.gguf", "source.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let mut index =
        onnx_runtime_loader::gguf_index(source.bytes(), source.bytes().len() as u64).unwrap();
    let admitted_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let model = gguf::build(&admitted_group, options(DataType::Float32)).unwrap();
    let make = |graph| {
        InferenceSession::builder()
            .model_graph_with_keyed_weights(
                graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap()
    };
    let mut session = make(model.graph);
    for name in index.tensors.keys() {
        let weight = session.initializer_store().named_initializer(name).unwrap();
        assert_eq!(
            session
                .initializer_store()
                .external_mmap_provenance(weight.weight())
                .unwrap()
                .0,
            source.mapping().identity()
        );
    }
    let capture = |output: &BTreeMap<String, Tensor>| {
        output
            .iter()
            .map(|(name, t)| {
                (
                    name.clone(),
                    serde_json::json!({"shape":t.shape,"dtype":"float32","values":values(t)}),
                )
            })
            .collect::<BTreeMap<_, _>>()
    };
    let mut history = vec![];
    let mut cache = BTreeMap::new();
    let mut observed = vec![];
    for chunk in [&[1i64, 3][..], &[2i64][..], &[5i64][..]] {
        let offset = history.len();
        history.extend(chunk.iter().map(|&v| v as usize));
        let output = execute(
            &mut session,
            chunk,
            offset,
            &cache,
            &fixture,
            DataType::Float32,
        );
        assert_outputs(
            &output,
            &fixture.reference(&history, 1., 1),
            chunk.len(),
            history.len(),
            &fixture,
            DataType::Float32,
        );
        observed.push(capture(&output));
        cache = output
            .into_iter()
            .filter(|(n, _)| n.starts_with("present."))
            .collect();
    }
    let ids = [1i64, 3, 2, 5];
    let mut full = make(
        gguf::build(&admitted_group, options(DataType::Float32))
            .unwrap()
            .graph,
    );
    let output = execute(
        &mut full,
        &ids,
        0,
        &BTreeMap::new(),
        &fixture,
        DataType::Float32,
    );
    assert_outputs(
        &output,
        &fixture.reference(&ids.map(|v| v as usize), 1., 1),
        4,
        4,
        &fixture,
        DataType::Float32,
    );
    let original = index
        .metadata
        .insert(
            "stablelm.rope.dimension_count",
            onnx_runtime_loader::GgufMetadataValue::Uint32(8),
        )
        .unwrap();
    let mut wrong = make(
        gguf::inspect_headers(&index, options(DataType::Float32), None)
            .unwrap()
            .graph()
            .clone(),
    );
    index
        .metadata
        .insert("stablelm.rope.dimension_count", original);
    let wrong_output = execute(
        &mut wrong,
        &ids,
        0,
        &BTreeMap::new(),
        &fixture,
        DataType::Float32,
    );
    assert!(
        values(&output["logits"])
            .iter()
            .zip(values(&wrong_output["logits"]))
            .any(|(a, b)| (a - b).abs() > 0.00015 * (1. + b.abs())),
        "actual wrong full-RoPE graph must be observable"
    );
    if qk {
        let mut no_norm = Fixture::stablelm(parallel, qk);
        no_norm.qk_layer_norm = None;
        let wrong = no_norm.reference(&ids.map(|v| v as usize), 1., 1);
        assert!(
            values(&output["logits"])
                .iter()
                .zip(&wrong["logits"])
                .any(|(a, b)| (a - b).abs() > 0.00015 * (1. + b.abs())),
            "real head-specific centered normalization must affect output"
        );
    }
    if ffn_bias
        && missing.is_none()
        && let Ok(directory) = std::env::var("NXRT_STABLELM_EXPORT_DIR")
    {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        let label = format!(
            "{}-{}-{}",
            if parallel { "parallel" } else { "sequential" },
            if qk { "qk" } else { "plain" },
            if fused { "fused" } else { "separate" }
        );
        std::fs::write(
            directory.join(format!("stablelm-{label}.gguf")),
            source.bytes(),
        )
        .unwrap();
        let hash = source
            .digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let record = serde_json::json!({"source_sha256":hash,"source_bytes":source.bytes().len(),"chunks":[[1,3],[2],[5]],"steps":observed,"whole":capture(&output)});
        std::fs::write(
            directory.join(format!("stablelm-{label}.native.json")),
            serde_json::to_vec_pretty(&record).unwrap(),
        )
        .unwrap();
    }
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    // Malformed explicit metadata must refuse; an unmodified healthy retry follows.
    let old = index
        .metadata
        .insert(
            "stablelm.use_parallel_residual",
            onnx_runtime_loader::GgufMetadataValue::Bool(!parallel),
        )
        .unwrap();
    assert!(gguf::inspect_headers(&index, options(DataType::Float32), None).is_err());
    index.metadata.insert("stablelm.use_parallel_residual", old);
    assert!(gguf::inspect_headers(&index, options(DataType::Float32), None).is_ok());
}
#[test]
fn stablelm_native_sequential_parallel_head_layernorm_and_original_fused_sources() {
    for parallel in [false, true] {
        for qk in [false, true] {
            for fused in [false, true] {
                check(parallel, qk, fused);
            }
        }
    }
    check_with_ffn_bias(false, false, false, false);
}
#[test]
fn stablelm_native_independent_query_or_key_layernorm() {
    for missing in ["q", "k"] {
        for fused in [false, true] {
            check_with_missing_qk(false, true, fused, true, Some(missing));
        }
    }
}
#[test]
fn stablelm_invalid_norm_geometry_fact_and_container_refuse_then_retry() {
    let f = Fixture::stablelm(false, true);
    let bytes = f.stablelm_bytes(false);
    let mut index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    let old = index
        .metadata
        .insert(
            "stablelm.attention.head_count",
            onnx_runtime_loader::GgufMetadataValue::Uint32(0),
        )
        .unwrap();
    assert!(gguf::inspect_headers(&index, options(DataType::Float32), None).is_err());
    index.metadata.insert("stablelm.attention.head_count", old);
    let q = index.tensors.remove("blk.0.attn_q_norm.weight").unwrap();
    assert!(gguf::inspect_headers(&index, options(DataType::Float32), None).is_ok());
    index.tensors.insert("blk.0.attn_q_norm.weight".into(), q);
    index.metadata.insert(
        "stablelm.unimplemented_fact",
        onnx_runtime_loader::GgufMetadataValue::Uint32(1),
    );
    assert!(gguf::inspect_headers(&index, options(DataType::Float32), None).is_err());
    index.metadata.remove("stablelm.unimplemented_fact");
    index.metadata.insert(
        "general.type",
        onnx_runtime_loader::GgufMetadataValue::String("adapter"),
    );
    assert!(gguf::inspect_headers(&index, options(DataType::Float32), None).is_err());
    index.metadata.remove("general.type");
    assert!(gguf::inspect_headers(&index, options(DataType::Float32), None).is_ok());
    let mut wrong_shape = Fixture::stablelm(false, true);
    wrong_shape
        .wire
        .iter_mut()
        .find(|t| t.0 == "blk.0.attn_q_norm.weight")
        .unwrap()
        .2 = vec![16];
    let wrong_bytes = wrong_shape.stablelm_bytes(false);
    let wrong_index =
        onnx_runtime_loader::gguf_index(&wrong_bytes, wrong_bytes.len() as u64).unwrap();
    assert!(
        gguf::inspect_headers(&wrong_index, options(DataType::Float32), None).is_err(),
        "rank-one same-count shared scale must not impersonate original head-specific scale"
    );
}
