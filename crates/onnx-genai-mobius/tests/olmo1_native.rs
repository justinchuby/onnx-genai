//! Original OLMo1 GGUF, independent RMS scalar and actual Native arrays.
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
        "/tests/support/olmo1_source.rs"
    ));
}
use oracle::Olmo1Source;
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
fn check(authored: Olmo1Source, fused: bool, factor: f32, label: &str) {
    let f = &authored.canonical;
    let h = f.hidden;
    let kv = f.kv_heads;
    let d = f.head_dims[0];
    assert!(f.head_dims.iter().all(|width| *width == d));
    let bytes = authored.bytes(fused, factor);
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
        assert!(
            built
                .source_bindings
                .iter()
                .all(|b| !b.name.contains("norm")),
            "non-affine normalization must not fabricate original norm bindings"
        );
        assert_eq!(
            built
                .graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "Clip")
                .count(),
            if authored.canonical.qkv_clip.is_some() {
                6
            } else {
                0
            }
        );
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
        let expected_inputs = (0..2)
            .flat_map(|l| {
                [
                    format!("past_key_values.{l}.key"),
                    format!("past_key_values.{l}.value"),
                ]
            })
            .collect::<Vec<_>>();
        let expected_outputs = (0..2)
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
        for l in 0..2 {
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
            let actual = names
                .into_iter()
                .zip(session.run(&inputs).unwrap())
                .collect::<BTreeMap<_, _>>();
            let history = ids[..end].iter().map(|&id| id as usize).collect::<Vec<_>>();
            let expected = f.reference_positions(&history, &positions[..end], factor, 1);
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
                assert_eq!(value.shape, shape);
                let values = value.to_vec_f32();
                near(&values, target, name);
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
    let correct = f.reference_positions(&history, &positions, factor, 1);
    for (control, wrong) in authored.controls() {
        let wrong = wrong.reference_positions(&history, &positions, factor, 1);
        assert!(
            wrong.values().flatten().all(|v| v.is_finite()),
            "{label}: {control} nonfinite"
        );
        assert!(
            wrong["logits"]
                .iter()
                .zip(&correct["logits"])
                .any(|(a, e)| (a - e).abs() > 0.00015 * (1. + e.abs())),
            "{label}: fixture does not distinguish {control} at fixed tolerance"
        );
    }
    if !label.is_empty()
        && let Some(directory) = std::env::var_os("NXRT_OLMO1_ORACLE_DIR")
    {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join(format!("{label}.gguf")), source.bytes()).unwrap();
        std::fs::write(directory.join(format!("{label}-native.json")),serde_json::to_vec_pretty(&serde_json::json!({"source_sha256":source.digest().iter().map(|v|format!("{v:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"ids":ids,"positions":positions,"suites":suites,"HF_scope":"N/A: actual OLMo1 HF/custom compatibility is unverified; original canonical GGUF mathematics only"})).unwrap()).unwrap();
    }
    assert_eq!(std::fs::read(path).unwrap(), bytes);
}
#[test]
fn olmo1_original_nonaffine_layernorm_qkv_clip_full_arrays_cache_embeddings_and_owners() {
    for (source, fused, factor, label) in Olmo1Source::cohorts() {
        check(source, fused, factor, label);
    }
}
#[test]
fn olmo1_original_normless_roles_geometry_clamp_and_unknown_facts_refuse_then_mapped_retry() {
    use onnx_runtime_loader::GgufMetadataValue as M;
    let source = Olmo1Source::new(24, 2, 41, true, true, Some(0.), false);
    let raw = source.bytes(false, 1.);
    let mut index = onnx_runtime_loader::gguf_index(&raw, raw.len() as u64).unwrap();
    for (key, value, diagnostic) in [
        ("olmo.rope.dimension_count", M::Uint32(4), "full even"),
        ("olmo.attention.key_length", M::Uint32(8), "head width"),
        ("olmo.feed_forward_length", M::Uint32(82), "feed-forward"),
        ("olmo.attention.head_count_kv", M::Uint32(3), "query"),
        ("olmo.rope.scaling.type", M::String("dynamic"), "scaling"),
        (
            "olmo.attention.sliding_window",
            M::Uint32(8),
            "sliding_window",
        ),
        (
            "olmo.attention.layer_norm_epsilon",
            M::Float32(0.),
            "epsilon",
        ),
        ("olmo.attention.clamp_kqv", M::Bool(true), "clamp_kqv"),
        (
            "olmo.attention.clamp_kqv",
            M::Float64(f64::MAX),
            "clamp_kqv",
        ),
        (
            "olmo.attention.clamp_kqv",
            M::Float64(f64::NAN),
            "clamp_kqv",
        ),
        (
            "olmo.attention.clamp_kqv",
            M::Float32(f32::INFINITY),
            "clamp_kqv",
        ),
    ] {
        let old = index.metadata.insert(key, value);
        let error = gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(diagnostic), "{key}: {error}");
        index.metadata.remove(key);
        if let Some(old) = old {
            index.metadata.insert(key, old);
        }
        assert!(gguf::inspect_headers(&index, options(false), None).is_ok());
    }
    // These source facts are finite CPP disable sentinels after Float32 conversion.
    for value in [M::Float32(-1.), M::Float32(-0.), M::Float64(1e-300)] {
        index.metadata.insert("olmo.attention.clamp_kqv", value);
        let inspected = gguf::inspect_headers(&index, options(false), None).unwrap();
        assert_eq!(
            inspected
                .graph()
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "Clip")
                .count(),
            0
        );
    }
    for name in [
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.1.ffn_norm.bias",
        "blk.0.attn_output.bias",
        "blk.0.ffn_gate.bias",
    ] {
        let mut wrong = Olmo1Source::new(24, 2, 41, true, true, Some(0.), false);
        wrong
            .canonical
            .wire
            .push((name.into(), 0, vec![24], vec![0; 24 * 4]));
        let bytes = wrong.bytes(false, 1.);
        let i = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
        let error = gguf::inspect_headers(&i, options(false), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(name), "{error}");
    }
    let mut trimmed = Olmo1Source::new(24, 4, 37, false, false, None, true);
    let head = trimmed
        .canonical
        .wire
        .iter_mut()
        .find(|t| t.0 == "output.weight")
        .unwrap();
    head.2 = vec![6, 24];
    head.3.truncate(6 * 24 * 4);
    let bytes = trimmed.bytes(false, 1.);
    let i = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    let error = gguf::inspect_headers(&i, options(false), None)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("complete original vocabulary"),
        "{error}"
    );
    // Every unsupported mutation above is restored before the real mapped retry.
    check(
        Olmo1Source::new(24, 2, 41, true, true, Some(0.), false),
        false,
        1.,
        "",
    );
}
