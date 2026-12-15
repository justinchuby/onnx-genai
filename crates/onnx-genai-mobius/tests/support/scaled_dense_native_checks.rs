// Original scaled dense GGUF, independent RMS scalar and actual Native arrays.
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{KeyedWeightFile, OpenedWeightSource};
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{collections::BTreeMap, path::Path, sync::Arc};
#[allow(dead_code)] // Shared scalar fixture exposes features used by other profiles.
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/scaled_dense_source.rs"
    ));
}
use oracle::ScaledDenseSource;
#[derive(Debug)]
struct Mapping;
impl ExternalMappingAdmission for Mapping {
    fn reserve(
        &self,
        _: &Path,
        _: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Box::new(()))
    }
}
fn options(embeds: bool) -> BuildOptions {
    BuildOptions {
        sequence_source: if embeds {
            onnx_genai_metadata::SequenceInputKind::InputsEmbeds
        } else {
            onnx_genai_metadata::SequenceInputKind::TokenIds
        },
        cache_dtype: DataType::Float32,
        context_limit: std::num::NonZeroUsize::new(6),
        max_layers: 16,
        max_tensors: 1000,
        max_nodes: 10000,
        max_inline_bytes: 65536,
    }
}
fn near(a: &[f32], e: &[f32], label: &str) {
    assert_eq!(a.len(), e.len(), "{label}");
    for (i, (&a, &e)) in a.iter().zip(e).enumerate() {
        assert!(
            a.is_finite() && e.is_finite() && (a - e).abs() <= 0.00015 * (1. + e.abs()),
            "{label}[{i}] Native={a} scalar={e}"
        );
    }
}
fn check(authored: ScaledDenseSource, export: bool) {
    let label = if export { authored.label } else { "" };
    let f = &authored.canonical;
    let h = f.hidden;
    let kv = f.kv_heads;
    let layers = f.head_dims.len();
    let d = f.head_dims[0];
    assert!(f.head_dims.iter().all(|width| *width == d));
    let bytes = authored.bytes();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("original.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let admission = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(root.path(), "original.gguf", "original.gguf")
        .unwrap()
        .admit_and_map(admission.clone(), || Ok(()))
        .unwrap();
    let index = source.gguf_index().unwrap();
    let admitted_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    assert_eq!(
        gguf::resolve(&admitted_group, options(false), None)
            .unwrap()
            .source_context(),
        19
    );
    let make = |embeds| {
        let built = gguf::build(&admitted_group, options(embeds)).unwrap();
        assert_eq!(built.max_sequence_length, 6);
        assert_eq!(built.graph.opset_imports().get(""), Some(&29));
        assert_eq!(
            built.decoder.kv_layout,
            Some(onnx_genai_metadata::KvCacheLayout::Named(
                onnx_genai_metadata::KvNamedLayout::HeadMajorBnsh
            ))
        );
        assert_eq!(
            built.decoder.aliasing,
            Some(onnx_genai_metadata::StateAliasing::Forbidden)
        );
        let actual_sources = built
            .graph
            .initializers()
            .iter()
            .filter(|(_, weight)| matches!(weight, onnx_runtime_ir::WeightRef::Unresolved { .. }))
            .map(|(id, _)| built.graph.value(*id).name.clone().unwrap())
            .collect::<std::collections::BTreeSet<_>>();
        let mut expected_sources = index
            .tensors
            .keys()
            .cloned()
            .collect::<std::collections::BTreeSet<_>>();
        if embeds && !authored.tied {
            assert!(expected_sources.remove("token_embd.weight"));
        }
        assert_eq!(
            actual_sources, expected_sources,
            "only genuinely inactive token lookup may be omitted; tied head remains active"
        );
        assert_eq!(built.source_bindings.len(), index.tensors.len());
        assert_eq!(
            built
                .source_bindings
                .iter()
                .map(|binding| binding.name.as_str())
                .collect::<std::collections::BTreeSet<_>>(),
            index
                .tensors
                .keys()
                .map(String::as_str)
                .collect::<std::collections::BTreeSet<_>>()
        );
        let expected_inputs = (0..layers)
            .flat_map(|l| {
                [
                    format!("past_key_values.{l}.key"),
                    format!("past_key_values.{l}.value"),
                ]
            })
            .collect::<Vec<_>>();
        let expected_outputs = (0..layers)
            .flat_map(|l| [format!("present.{l}.key"), format!("present.{l}.value")])
            .collect::<Vec<_>>();
        assert_eq!(built.decoder.kv_inputs.as_ref(), Some(&expected_inputs));
        assert_eq!(built.decoder.kv_outputs.as_ref(), Some(&expected_outputs));
        InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(admission.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap()
    };
    let ids = [1i64, 3, 2, 5, 4, 2];
    let positions = [0i64, 2, 4, 6, 8, 10];
    let mut suites = vec![];
    for (chunks, embeds) in [
        (vec![6], false),
        (vec![5, 1], false),
        (vec![2, 1, 2, 1], false),
        (vec![1, 1, 1, 1, 1, 1], false),
        (vec![2, 1, 2, 1], true),
    ] {
        let mut session = make(embeds);
        for name in index.tensors.keys() {
            // InputsEmbeds intentionally bypasses the table lookup; every
            // actual graph-owned source parameter still retains its mmap owner.
            if embeds && !authored.tied && name == "token_embd.weight" {
                assert!(
                    session
                        .initializer_store()
                        .named_initializer(name)
                        .is_none(),
                    "InputsEmbeds must not emit an unused original token table"
                );
                continue;
            }
            let store = session.initializer_store();
            let value = store.named_initializer(name).unwrap();
            assert_eq!(
                store.external_mmap_provenance(value.weight()).unwrap(),
                (
                    source.mapping().identity(),
                    index.tensors[name].storage.offset,
                    index.tensors[name].storage.bytes
                ),
                "original source {name}"
            );
        }
        let mut carry = BTreeMap::new();
        for l in 0..layers {
            for kind in ["key", "value"] {
                carry.insert(
                    format!("past_key_values.{l}.{kind}"),
                    Tensor::zeros(DataType::Float32, vec![1, kv, 0, d]).unwrap(),
                );
            }
        }
        let mut end = 0;
        let mut steps = vec![];
        for &count in &chunks {
            let start = end;
            end += count;
            let token = Tensor::from_i64(&[1, count], &ids[start..end]).unwrap();
            let pos = Tensor::from_i64(&[1, count], &positions[start..end]).unwrap();
            let raw = ids[start..end]
                .iter()
                .flat_map(|&id| {
                    f.weights["token_embd.weight"][id as usize * h..(id as usize + 1) * h].to_vec()
                })
                .collect::<Vec<_>>();
            let embedding = Tensor::from_f32(&[1, count, h], &raw).unwrap();
            let mut inputs = vec![
                (
                    if embeds { "inputs_embeds" } else { "input_ids" },
                    if embeds { &embedding } else { &token },
                ),
                ("position_ids", &pos),
            ];
            for (name, tensor) in &carry {
                inputs.push((name.as_str(), tensor));
            }
            let names = session
                .outputs()
                .iter()
                .map(|port| port.name.clone())
                .collect::<Vec<_>>();
            let context = format!(
                "cohort={} chunks={chunks:?} inputs_embeds={embeds} start={start} count={count}",
                authored.label
            );
            let actual = names
                .into_iter()
                .zip(session.run(&inputs).unwrap_or_else(|error| {
                    panic!("{context}: actual Native execution failed: {error:#}")
                }))
                .collect::<BTreeMap<_, _>>();
            let history = ids[..end].iter().map(|&id| id as usize).collect::<Vec<_>>();
            let expected = f.reference_positions(&history, &positions[..end], 1., 1);
            assert_eq!(actual.len(), expected.len());
            let mut observed = BTreeMap::new();
            for (name, value) in &actual {
                assert_eq!(value.dtype, DataType::Float32);
                let target = &expected[name];
                let target = if name == "logits" {
                    &target[start * f.vocab..]
                } else if name == "last_hidden_state" {
                    &target[start * h..]
                } else {
                    target
                };
                let shape = if name == "logits" {
                    vec![1, count, f.vocab]
                } else if name == "last_hidden_state" {
                    vec![1, count, h]
                } else {
                    vec![1, kv, end, d]
                };
                assert_eq!(value.shape, shape, "{context} output={name}");
                let values = value.to_vec_f32();
                near(&values, target, &format!("{context} output={name}"));
                observed.insert(
                    name.clone(),
                    serde_json::json!({"shape":value.shape,"dtype":1,"values":values}),
                );
            }
            carry = actual
                .into_iter()
                .filter(|(name, _)| name.starts_with("present."))
                .map(|(name, value)| (name.replacen("present.", "past_key_values.", 1), value))
                .collect();
            steps.push(observed);
        }
        assert_eq!(end, 6);
        suites.push(serde_json::json!({"chunks":chunks,"inputs_embeds":embeds,"steps":steps}));
    }
    let history = ids.map(|id| id as usize);
    let correct = f.reference_positions(&history, &positions, 1., 1);
    let mut controls = vec![];
    if f.embedding_gain != 1. {
        let mut wrong = f.clone();
        wrong.embedding_gain = 1.;
        controls.push(("missing_embedding_gain", wrong));
    }
    if f.residual_gain != 1. {
        let mut wrong = f.clone();
        wrong.residual_gain = 1.;
        controls.push(("missing_residual_gain", wrong));
    }
    let mut wrong = f.clone();
    wrong.logits_gain = authored.raw_logit_divisor;
    controls.push(("divisor_not_reciprocal", wrong));
    if authored.tied {
        let mut wrong = f.clone();
        for value in wrong.weights.get_mut("output.weight").unwrap() {
            *value *= f.embedding_gain;
        }
        controls.push(("scaled_tied_head_coefficients", wrong));
    }
    for (name, wrong) in controls {
        let wrong = wrong.reference_positions(&history, &positions, 1., 1);
        assert!(
            wrong.values().flatten().all(|v| v.is_finite()),
            "{name}: nonfinite is not sensitivity"
        );
        assert!(
            wrong["logits"]
                .iter()
                .zip(&correct["logits"])
                .any(|(a, e)| (a - e).abs() > 0.00015 * (1. + e.abs())),
            "fixture must distinguish {name} at unchanged tolerance"
        );
    }
    if !label.is_empty()
        && let Some(directory) = std::env::var_os("NXRT_SCALED_DENSE_ORACLE_DIR")
    {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join(format!("{label}.gguf")), source.bytes()).unwrap();
        let observed = serde_json::json!({"source_sha256":source.digest().iter().map(|v|format!("{v:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"ids":ids,"positions":positions,"suites":suites,"profile":authored.architecture,"effective_gains":{"embedding":f.embedding_gain,"residual":f.residual_gain,"logits":f.logits_gain},"HF_scope":"N/A: no verified strict same-source HF scalar/default mapping; no actual HF claim"});
        std::fs::write(
            directory.join(format!("{label}-native.json")),
            serde_json::to_vec_pretty(&observed).unwrap(),
        )
        .unwrap();
    }
    assert_eq!(std::fs::read(path).unwrap(), bytes);
}
#[test]
fn granite_minicpm_original_scaling_full_arrays_cache_embeddings_and_source_owners() {
    let cohorts = ScaledDenseSource::cohorts();
    let ids = [1_usize, 3, 2, 5, 4, 2];
    let positions = [0_i64, 2, 4, 6, 8, 10];
    assert_eq!(
        cohorts[0].canonical.weights, cohorts[1].canonical.weights,
        "zero sentinels preserve exact same authored coefficients"
    );
    assert_eq!(
        cohorts[0]
            .canonical
            .reference_positions(&ids, &positions, 1., 1),
        cohorts[1]
            .canonical
            .reference_positions(&ids, &positions, 1., 1),
        "missing and explicit Float32 signed-zero sentinels have the same scalar semantics"
    );
    for source in cohorts {
        check(source, true);
    }
}
#[test]
fn granite_minicpm_original_scaling_facts_roles_and_nonfinite_refuse_then_mapped_retry() {
    use onnx_runtime_loader::GgufMetadataValue as M;
    let source = ScaledDenseSource::cohorts().remove(0);
    let bytes = source.bytes();
    let mut index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    for (field, value, diagnostic) in [
        ("granite.embedding_scale", M::Bool(true), "numeric scalar"),
        ("granite.embedding_scale", M::Float64(f64::MAX), "Float32"),
        ("granite.residual_scale", M::Float32(f32::NAN), "finite"),
        ("granite.logit_scale", M::Float32(0.), "reciprocal"),
        ("granite.logit_scale", M::Float32(-0.), "reciprocal"),
        ("granite.logit_scale", M::Float64(1e-300), "reciprocal"),
        (
            "granite.logit_scale",
            M::Float32(f32::from_bits(1)),
            "reciprocal",
        ),
        (
            "granite.rope.scaling.finetuned",
            M::Bool(false),
            "distinct positional",
        ),
        ("granite.deepstack_mapping", M::Uint32(0), "deepstack"),
        ("granite.expert_count", M::Uint32(2), "experts"),
        ("granite.attention.causal", M::Bool(false), "actual"),
        (
            "granite.attention.sliding_window",
            M::Uint32(3),
            "no semantic consumer",
        ),
    ] {
        let old = index.metadata.insert(field, value);
        let error = gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(diagnostic), "{field}: {error}");
        index.metadata.remove(field);
        if let Some(old) = old {
            index.metadata.insert(field, old);
        }
        assert!(gguf::inspect_headers(&index, options(false), None).is_ok());
    }
    let divisor = index.metadata.remove("granite.logit_scale").unwrap();
    let error = gguf::inspect_headers(&index, options(false), None)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("required original scalar"),
        "{error}"
    );
    index.metadata.insert("granite.logit_scale", divisor);
    for field in ["granite.embedding_scale", "granite.residual_scale"] {
        index.metadata.insert(field, M::Float64(-1e-300));
        assert!(
            gguf::inspect_headers(&index, options(false), None).is_ok(),
            "Float32 underflow signedzero is primary identity sentinel"
        );
        index.metadata.remove(field);
    }
    let mut trimmed = ScaledDenseSource::cohorts().remove(0);
    let head = trimmed
        .canonical
        .wire
        .iter_mut()
        .find(|t| t.0 == "output.weight")
        .unwrap();
    head.2 = vec![6, 24];
    head.3.truncate(6 * 24 * 4);
    let bytes = trimmed.bytes();
    let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    let error = gguf::inspect_headers(&index, options(false), None)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("complete matching vocabulary"),
        "{error}"
    );
    check(ScaledDenseSource::cohorts().remove(0), false);
}
