//! Original Gemma2 folded norms, postnorm residuals, softcaps and local/global attention.
//! The authored/exported source is also consumed unchanged by the Python oracle driver.
// HeaderInspection graphs below are used only for explicit counterfactual IR
// controls. Canonical positive Native graphs use the original admitted group.

use onnx_genai_mobius::gguf::{self, BuildOptions};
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
        "/tests/support/gemma2_source.rs"
    ));
    impl Fixture {
        pub fn source_with_window_pattern(&self, pattern: Option<u32>) -> Vec<u8> {
            let mut facts = self.gemma2_facts(false);
            facts.retain(|fact| fact.0 != "gemma2.attention.sliding_window_pattern");
            if let Some(pattern) = pattern {
                facts.push((
                    "gemma2.attention.sliding_window_pattern".into(),
                    4,
                    pattern.to_le_bytes().to_vec(),
                ));
            }
            wire::container(&facts, &self.wire)
        }
    }
}
use oracle::Fixture;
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
fn near(actual: &[f32], expected: &[f32], dtype: DataType, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        // Float32 accumulation can straddle a BF16 rounding boundary.
        let adjacent_bf16 = dtype == DataType::BFloat16
            && half::bf16::from_f32(a)
                .to_bits()
                .abs_diff(half::bf16::from_f32(e).to_bits())
                == 1;
        assert!(
            a.is_finite()
                && e.is_finite()
                && ((a - e).abs() <= 0.00015 * (1. + e.abs()) || adjacent_bf16),
            "{label}[{i}] {dtype:?} Native={a} scalar={e}"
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
            near(&data, reference, dtype, name);
        } else {
            assert_eq!(tensor.dtype, DataType::Float32);
            let width = if name == "logits" {
                fixture.vocab
            } else {
                fixture.hidden
            };
            assert_eq!(tensor.shape, vec![1, current_tokens, width]);
            near(
                &data,
                &reference[reference.len() - current_tokens * width..],
                tensor.dtype,
                name,
            );
        }
    }
}
fn options(dtype: DataType) -> BuildOptions {
    BuildOptions {
        sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
        context_limit: None,
        cache_dtype: dtype,
        max_layers: 16,
        max_tensors: 1000,
        max_nodes: 6000,
        max_inline_bytes: 65536,
    }
}
fn assert_diverges(left: &[f32], right: &[f32], label: &str) {
    assert_eq!(left.len(), right.len());
    assert!(
        left.iter()
            .zip(right)
            .any(|(&a, &b)| (a - b).abs() > 0.00015 * (1.0 + b.abs())),
        "{label}: fixture must distinguish the wrong semantics"
    );
}
fn execute_fixture(hidden: usize, dtype: DataType, export: bool, implicit_scale: bool) {
    execute_fixture_layout(hidden, dtype, export, implicit_scale, false);
}
fn execute_fixture_layout(
    hidden: usize,
    dtype: DataType,
    export: bool,
    implicit_scale: bool,
    multiplier: bool,
) {
    let mut fixture = Fixture::gemma2(hidden);
    if implicit_scale {
        fixture.attention_scale = None;
    }
    let bytes = fixture.gguf_bytes_with_multiplier(multiplier);
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("original.gguf"), &bytes).unwrap();
    let policy = Arc::new(MappingPolicy::default());
    let source =
        OpenedWeightSource::open_confined(directory.path(), "original.gguf", "original.gguf")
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
    let graph = gguf::build(&admitted_group, options(dtype)).unwrap().graph;
    index.metadata.insert(
        "gemma2.attention.sliding_window_pattern",
        onnx_runtime_loader::GgufMetadataValue::Uint32(1),
    );
    let full_attention_graph = gguf::inspect_headers(&index, options(dtype), None)
        .unwrap()
        .graph()
        .clone();
    let make_session = |graph| {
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
    let mut session = make_session(graph);
    assert_eq!(policy.reserves.load(Ordering::SeqCst), 1);
    for name in index.tensors.keys() {
        let initializer = session.initializer_store().named_initializer(name).unwrap();
        assert_eq!(
            session
                .initializer_store()
                .external_mmap_provenance(initializer.weight())
                .unwrap()
                .0,
            source.mapping().identity()
        );
    }
    let ids = [1i64, 3, 2, 5, 1, 6, 4];
    let expected = fixture.reference(&ids.map(|id| id as usize), 1.0, dtype.to_onnx());
    let mut history = Vec::new();
    let mut cache = BTreeMap::new();
    let mut exported = Vec::new();
    for chunk in [&ids[..2], &ids[2..3], &ids[3..5], &ids[5..]] {
        let offset = history.len();
        history.extend(chunk.iter().map(|&id| id as usize));
        let outputs = execute(&mut session, chunk, offset, &cache, &fixture, dtype);
        for (name, past) in &cache {
            let present = &outputs[name];
            let past_head_bytes = past.as_bytes().len() / fixture.kv_heads;
            let present_head_bytes = present.as_bytes().len() / fixture.kv_heads;
            for (head, past_head) in past.as_bytes().chunks_exact(past_head_bytes).enumerate() {
                let start = head * present_head_bytes;
                assert_eq!(
                    &present.as_bytes()[start..start + past_head_bytes],
                    past_head,
                    "{name} head {head}: cache append must preserve existing KV bytes"
                );
            }
        }
        assert_outputs(
            &outputs,
            &fixture.reference(&history, 1.0, dtype.to_onnx()),
            chunk.len(),
            history.len(),
            &fixture,
            dtype,
        );
        exported.push(outputs.iter().map(|(name,value)|(name.clone(),serde_json::json!({"shape":value.shape,"dtype":value.dtype.to_onnx(),"values":values(value)}))).collect::<BTreeMap<_,_>>());
        cache = outputs
            .into_iter()
            .filter(|(name, _)| name.starts_with("present."))
            .collect();
    }
    let mut whole = make_session(gguf::build(&admitted_group, options(dtype)).unwrap().graph);
    let whole_outputs = execute(&mut whole, &ids, 0, &BTreeMap::new(), &fixture, dtype);
    assert_outputs(
        &whole_outputs,
        &expected,
        ids.len(),
        ids.len(),
        &fixture,
        dtype,
    );
    let mut wrong_full = make_session(full_attention_graph);
    let wrong_outputs = execute(&mut wrong_full, &ids, 0, &BTreeMap::new(), &fixture, dtype);
    let mut full_fixture = fixture.clone();
    full_fixture.layer_windows = Some(vec![None; 3]);
    assert_outputs(
        &wrong_outputs,
        &full_fixture.reference(&ids.map(|id| id as usize), 1.0, dtype.to_onnx()),
        ids.len(),
        ids.len(),
        &full_fixture,
        dtype,
    );
    assert_diverges(
        &values(&wrong_outputs["logits"]),
        &expected["logits"],
        "executed wrong all-full attention graph",
    );
    if dtype == DataType::Float32 && !implicit_scale {
        let mut controls = Vec::new();
        let mut wrong = fixture.clone();
        wrong.layer_windows = Some(vec![None, Some(2), None]);
        controls.push(("inverted local/global schedule", wrong));
        let mut wrong = fixture.clone();
        wrong.post_attention_norm = false;
        controls.push(("missing attention postnorm", wrong));
        let mut wrong = fixture.clone();
        wrong.post_ffn_norm = false;
        controls.push(("missing FFN postnorm", wrong));
        let mut wrong = fixture.clone();
        wrong.attention_softcap = None;
        controls.push(("missing attention softcap", wrong));
        let mut wrong = fixture.clone();
        wrong.final_softcap = None;
        controls.push(("missing final softcap", wrong));
        let mut wrong = fixture.clone();
        wrong.attention_scale = None;
        controls.push(("guessed head-width scale", wrong));
        let mut wrong = fixture.clone();
        for (name, values) in &mut wrong.weights {
            if name.ends_with("norm.weight") {
                for value in values {
                    *value += 1.0;
                }
            }
        }
        controls.push(("double norm offset", wrong));
        for (label, wrong) in controls {
            assert_diverges(
                &wrong.reference(&ids.map(|id| id as usize), 1.0, 1)["logits"],
                &expected["logits"],
                label,
            );
        }
    }
    if export && let Some(path) = std::env::var_os("NXRT_GEMMA2_ORACLE_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path).unwrap();
        let label = if implicit_scale {
            format!("hidden{hidden}-implicit")
        } else {
            format!("hidden{hidden}-explicit")
        };
        std::fs::write(path.join(format!("{label}.gguf")), &bytes).unwrap();
        let whole = whole_outputs.iter().map(|(name,value)|(name.clone(),serde_json::json!({"shape":value.shape,"dtype":value.dtype.to_onnx(),"values":values(value)}))).collect::<BTreeMap<_,_>>();
        std::fs::write(path.join(format!("{label}-native.json")),serde_json::to_vec_pretty(&serde_json::json!({"source_sha256":source.digest().iter().map(|byte|format!("{byte:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"chunks":[[1,3],[2],[5,1],[6,4]],"steps":exported,"whole":whole})).unwrap()).unwrap();
    }
    assert_eq!(
        std::fs::read_dir(directory.path()).unwrap().count(),
        1,
        "no serialized ONNX/metadata/cache"
    );
    drop(index);
    drop(cache);
    drop(session);
    drop(whole);
    drop(wrong_full);
    drop(admitted_group);
    drop(source);
    assert_eq!(policy.live.load(Ordering::SeqCst), 0);
}
#[test]
fn gemma2_original_folded_norms_softcaps_alternating_windows_full_and_cached_match_scalar() {
    execute_fixture(64, DataType::Float32, true, false);
}
#[test]
fn gemma2_half_kv_rounding_keeps_complete_original_gqa_state() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        execute_fixture(64, dtype, false, false);
    }
}
#[test]
fn gemma2_source_geometry_proves_implicit_scale_and_exact_unrounded_embedding_gain() {
    execute_fixture(32, DataType::Float32, true, true);
    let mut fixture = Fixture::gemma2(32);
    fixture.attention_scale = None;
    let expected = fixture.reference(&[1, 3, 2, 5, 1, 6, 4], 1.0, 1);
    let mut rounded = fixture.clone();
    rounded.embedding_gain = (rounded.embedding_gain * 100.0).round() / 100.0;
    assert!(
        rounded.reference(&[1, 3, 2, 5, 1, 6, 4], 1.0, 1)["last_hidden_state"]
            .iter()
            .zip(&expected["last_hidden_state"])
            .any(|(&a, &b)| (a - b).abs() > 1e-6),
        "rounded embedding gain must differ from source-derived sqrt(hidden)"
    );
}
#[test]
fn gemma2_missing_scale_norms_bad_caps_schedules_and_unknown_facts_refuse_then_retry() {
    let bytes = Fixture::gemma2(64).gguf_bytes();
    let mut index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    let config = options(DataType::Float32);
    let original = index
        .metadata
        .remove("gemma2.attention.query_pre_attn_scalar")
        .unwrap();
    let error = gguf::inspect_headers(&index, config, None)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("attention.scale") && error.contains("re-export"),
        "{error}"
    );
    index
        .metadata
        .insert("gemma2.attention.query_pre_attn_scalar", original);
    index.metadata.insert(
        "gemma2.attention.scale",
        onnx_runtime_loader::GgufMetadataValue::Float32(6.0f32.sqrt().recip()),
    );
    assert!(
        gguf::inspect_headers(&index, config, None)
            .err()
            .unwrap()
            .to_string()
            .contains("overlapping")
    );
    index.metadata.remove("gemma2.attention.scale");
    for cap in [-1.0, f32::NAN, f32::INFINITY] {
        let old = index
            .metadata
            .insert(
                "gemma2.attn_logit_softcapping",
                onnx_runtime_loader::GgufMetadataValue::Float32(cap),
            )
            .unwrap();
        assert!(gguf::inspect_headers(&index, config, None).is_err());
        index.metadata.insert("gemma2.attn_logit_softcapping", old);
    }
    for name in [
        "blk.0.post_attention_norm.weight",
        "blk.0.post_ffw_norm.weight",
    ] {
        let original = index.tensors.remove(name).unwrap();
        assert!(gguf::inspect_headers(&index, config, None).is_err());
        index.tensors.insert(name.into(), original);
    }
    index.metadata.insert(
        "gemma2.unhandled_fact",
        onnx_runtime_loader::GgufMetadataValue::Bool(true),
    );
    assert!(
        gguf::inspect_headers(&index, config, None)
            .err()
            .unwrap()
            .to_string()
            .contains("unhandled_fact")
    );
    index.metadata.remove("gemma2.unhandled_fact");
    index.metadata.insert(
        "gemma2.rope.freq_base_swa",
        onnx_runtime_loader::GgufMetadataValue::Float32(20000.0),
    );
    assert!(
        gguf::inspect_headers(&index, config, None)
            .err()
            .unwrap()
            .to_string()
            .contains("per-layer rotary")
    );
    index.metadata.remove("gemma2.rope.freq_base_swa");
    let old_pattern = index.metadata.insert(
        "gemma2.attention.sliding_window_pattern",
        onnx_runtime_loader::GgufMetadataValue::String("local"),
    );
    assert!(
        gguf::inspect_headers(&index, config, None)
            .err()
            .unwrap()
            .to_string()
            .contains("sliding_window_pattern")
    );
    if let Some(old_pattern) = old_pattern {
        index
            .metadata
            .insert("gemma2.attention.sliding_window_pattern", old_pattern);
    }
    let original_output = index.tensors.remove("blk.0.attn_output.weight").unwrap();
    let wrong_shape = index.tensors.remove("blk.0.ffn_up.weight").unwrap();
    index
        .tensors
        .insert("blk.0.attn_output.weight".into(), wrong_shape);
    assert!(gguf::inspect_headers(&index, config, None).is_err());
    let wrong_shape = index.tensors.remove("blk.0.attn_output.weight").unwrap();
    index
        .tensors
        .insert("blk.0.ffn_up.weight".into(), wrong_shape);
    index
        .tensors
        .insert("blk.0.attn_output.weight".into(), original_output);
    assert!(gguf::inspect_headers(&index, config, None).is_ok());
    // An actual source header with too few schedule entries, no invented array view.
    let mut malformed = Fixture::gemma2(64);
    malformed.layer_windows = Some(vec![Some(2)]);
    let malformed = malformed.gguf_bytes();
    let malformed_index =
        onnx_runtime_loader::gguf_index(&malformed, malformed.len() as u64).unwrap();
    assert!(
        gguf::inspect_headers(&malformed_index, config, None)
            .err()
            .unwrap()
            .to_string()
            .contains("stored blocks")
    );
}

#[test]
fn gemma2_original_explicit_attention_multiplier_executes_same_declared_math() {
    execute_fixture_layout(64, DataType::Float32, false, false, true);
}

#[test]
fn gemma2_architecture_default_and_explicit_scalar_window_patterns_execute_actual_masks() {
    let fixture = Fixture::gemma2(64);
    for pattern in [None, Some(0u32), Some(1), Some(2)] {
        // Each positive semantic variant is an actual immutable source container,
        // not edited headers blessed with a foreign mapping.
        let bytes = fixture.source_with_window_pattern(pattern);
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("original.gguf"), &bytes).unwrap();
        let source =
            OpenedWeightSource::open_confined(root.path(), "original.gguf", "original.gguf")
                .unwrap()
                .admit_and_map(Arc::new(MappingPolicy::default()), || Ok(()))
                .unwrap();
        let admitted_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
            std::slice::from_ref(&source),
            1,
            source.bytes().len(),
            || Ok(()),
        )
        .unwrap();
        let graph = gguf::build(&admitted_group, options(DataType::Float32))
            .unwrap()
            .graph;
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let mut expected = fixture.clone();
        expected.layer_windows = Some(match pattern {
            Some(0) => vec![Some(2); 3],
            Some(1) => vec![None; 3],
            _ => vec![Some(2), None, Some(2)],
        });
        let ids = [1i64, 3, 2, 5, 1, 6, 4];
        let outputs = execute(
            &mut session,
            &ids,
            0,
            &BTreeMap::new(),
            &expected,
            DataType::Float32,
        );
        assert_outputs(
            &outputs,
            &expected.reference(&ids.map(|id| id as usize), 1.0, 1),
            7,
            7,
            &expected,
            DataType::Float32,
        );
    }
}

#[test]
fn reusable_softcap_native_floating_dtypes_follow_explicit_per_operation_rounding() {
    use onnx_genai_mobius::{
        builder::{GraphBuilder, Limits, Module},
        nn::Softcap,
    };
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let round = |value| match dtype {
            DataType::Float16 => half::f16::from_f32(value).to_f32(),
            DataType::BFloat16 => half::bf16::from_f32(value).to_f32(),
            _ => value,
        };
        let data = [-3.0f32, -0.5, 0.25, 2.0];
        let expected = data.map(|value| round(round(round(value / 0.75).tanh()) * 0.75));
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 16,
            max_inline_bytes: 64,
        });
        let input = graph.input("input", dtype, vec![4.into()]).unwrap();
        let result = Softcap::new(0.75)
            .unwrap()
            .forward(&mut graph.ops(), input)
            .unwrap();
        graph.output("output", &result).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(graph.finish().unwrap(), vec![])
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let bytes = data
            .iter()
            .flat_map(|&value| match dtype {
                DataType::Float16 => half::f16::from_f32(value).to_bits().to_le_bytes().to_vec(),
                DataType::BFloat16 => half::bf16::from_f32(value).to_bits().to_le_bytes().to_vec(),
                _ => value.to_le_bytes().to_vec(),
            })
            .collect::<Vec<_>>();
        let input = Tensor::from_raw(dtype, vec![4], &bytes).unwrap();
        let outputs = session.run(&[("input", &input)]).unwrap();
        assert_eq!(outputs[0].dtype, dtype);
        assert_eq!(outputs[0].shape, vec![4]);
        for (actual, expected) in values(&outputs[0]).into_iter().zip(expected) {
            if dtype == DataType::Float32 {
                assert!((actual - expected).abs() < 2e-6);
            } else {
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn gemma2_explicit_companion_closes_missing_scale_with_native_complete_states_and_retry() {
    let fixture = Fixture::gemma2(64);
    // An authored source with its scale carried ONLY by the selected companion.
    let bytes = fixture.gemma2_missing_scale_bytes();
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("original.gguf"), &bytes).unwrap();
    let policy = Arc::new(MappingPolicy::default());
    let source =
        OpenedWeightSource::open_confined(directory.path(), "original.gguf", "original.gguf")
            .unwrap()
            .admit_and_map(policy.clone(), || Ok(()))
            .unwrap();
    let index = source.gguf_index().unwrap();
    let admitted_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let mut opts = options(DataType::Float32);
    opts.context_limit = std::num::NonZeroUsize::new(7);
    assert!(
        gguf::inspect_headers(&index, opts, None)
            .err()
            .unwrap()
            .to_string()
            .contains("missing authoritative attention scale")
    );
    let config_value = fixture.gemma2_derived_config();
    let parse = |value: &serde_json::Value| {
        gguf::CompanionModelConfig::parse(
            &serde_json::to_vec(value).unwrap(),
            "authored/derived-original-config.json",
            4096,
        )
        .unwrap()
    };
    let config = parse(&config_value);
    let module = gguf::resolve(&admitted_group, opts, Some(&config)).unwrap();
    assert_eq!(
        module.source_context(),
        64,
        "config matches original source context, never load cap7"
    );
    let built = module
        .build(
            opts.sequence_source,
            onnx_genai_mobius::builder::Limits {
                max_nodes: opts.max_nodes,
                max_inline_bytes: opts.max_inline_bytes,
            },
        )
        .unwrap();
    assert_eq!(built.max_sequence_length, 7);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            built.graph,
            vec![KeyedWeightFile::gguf_source(source.clone())],
        )
        .external_weight_mapping_admission(policy.clone())
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let ids = [1i64, 3, 2, 5, 1, 6, 4];
    let mut history = Vec::new();
    let mut cache = BTreeMap::new();
    for chunk in [&ids[..2], &ids[2..3], &ids[3..5], &ids[5..]] {
        let offset = history.len();
        history.extend(chunk.iter().map(|&id| id as usize));
        let actual = execute(
            &mut session,
            chunk,
            offset,
            &cache,
            &fixture,
            DataType::Float32,
        );
        assert_outputs(
            &actual,
            &fixture.reference(&history, 1., DataType::Float32.to_onnx()),
            chunk.len(),
            history.len(),
            &fixture,
            DataType::Float32,
        );
        cache = actual
            .into_iter()
            .filter(|(name, _)| name.starts_with("present."))
            .collect();
    }
    for (field, value) in [
        ("model_type", serde_json::json!("llama")),
        (
            "architectures",
            serde_json::json!(["Gemma2ForSequenceClassification"]),
        ),
        ("query_pre_attn_scalar", serde_json::json!("6")),
        ("head_dim", serde_json::json!(true)),
        ("hidden_size", serde_json::json!(64.0)),
        (
            "rope_parameters",
            serde_json::json!({"rope_type":"default","rope_theta":20000}),
        ),
        (
            "layer_types",
            serde_json::json!(["full_attention", "full_attention", "full_attention"]),
        ),
        ("hidden_size", serde_json::json!(65)),
        ("num_hidden_layers", serde_json::json!(u64::MAX)),
        ("num_attention_heads", serde_json::json!(8)),
        ("num_key_value_heads", serde_json::json!(1)),
        ("head_dim", serde_json::json!(16)),
        ("intermediate_size", serde_json::json!(41)),
        ("vocab_size", serde_json::json!(8)),
        ("max_position_embeddings", serde_json::json!(7)),
        ("rms_norm_eps", serde_json::json!(0.003)),
        ("sliding_window", serde_json::json!(3)),
        ("attn_logit_softcapping", serde_json::json!(50)),
        ("final_logit_softcapping", serde_json::json!(30)),
        ("rope_theta", serde_json::json!(20000)),
        ("hidden_act", serde_json::json!("gelu")),
        ("attention_bias", serde_json::json!(true)),
        ("tie_word_embeddings", serde_json::json!(false)),
        ("query_pre_attn_scalar", serde_json::json!(0)),
    ] {
        let mut wrong = config_value.clone();
        wrong[field] = value;
        let wrong = parse(&wrong);
        let error = gguf::inspect_headers(&index, opts, Some(&wrong))
            .err()
            .unwrap();
        assert!(
            error.to_string().contains("derived-original-config.json"),
            "{field}: {error}"
        );
        assert!(
            gguf::inspect_headers(&index, opts, Some(&config)).is_ok(),
            "healthy original config must retry after {field}"
        );
    }
    // Admitted source metadata stays immutable. Author only this negative
    // conflicting-fact variant in a fresh plain index after Native execution.
    let mut index = onnx_runtime_loader::gguf_index(
        source.bytes(),
        u64::try_from(source.bytes().len()).unwrap(),
    )
    .unwrap();
    index.metadata.insert(
        "gemma2.attention.query_pre_attn_scalar",
        onnx_runtime_loader::GgufMetadataValue::Float32(9.),
    );
    assert!(
        gguf::inspect_headers(&index, opts, Some(&config))
            .err()
            .unwrap()
            .to_string()
            .contains("conflicts with companion")
    );
    index
        .metadata
        .remove("gemma2.attention.query_pre_attn_scalar");
    assert!(gguf::inspect_headers(&index, opts, Some(&config)).is_ok());
    source.verify_unchanged().unwrap();
}
