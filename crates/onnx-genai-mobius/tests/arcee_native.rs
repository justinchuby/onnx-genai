//! Original Arcee GGUF, independent RMS scalar and actual Native arrays.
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
        "/tests/support/arcee_source.rs"
    ));
}
use oracle::{ArceeSource, PlainActivation};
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
fn check(authored: ArceeSource, fused: bool, factor: f32, label: &str) {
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
    // Independent scalar controls alter mathematics, never production source bytes.
    let history = ids.map(|id| id as usize);
    let correct = f.reference_positions(&history, &positions, factor, 1);
    for (label, wrong) in [
        (
            "relu_not_squared",
            authored.wrong_activation(PlainActivation::Relu),
        ),
        (
            "silu_not_relu_squared",
            authored.wrong_activation(PlainActivation::Silu),
        ),
        ("wrong_split_halves", authored.wrong_split_halves()),
        ("layer_not_rms", authored.layer_not_rms()),
    ] {
        let wrong = wrong.reference_positions(&history, &positions, factor, 1);
        assert!(
            wrong.values().flatten().all(|v| v.is_finite()),
            "{label}: nonfinite is not semantic differentiation"
        );
        assert!(
            wrong["logits"]
                .iter()
                .zip(&correct["logits"])
                .any(|(a, e)| (a - e).abs() > 0.00015 * (1. + e.abs())),
            "fixture does not distinguish {label} at existing tolerance"
        );
    }
    if f.rotary_frequency_factors.is_some() {
        let wrong = authored
            .ignore_factors()
            .reference_positions(&history, &positions, factor, 1);
        assert!(wrong.values().flatten().all(|v| v.is_finite()));
        assert!(
            wrong["logits"]
                .iter()
                .zip(&correct["logits"])
                .any(|(a, e)| (a - e).abs() > 0.00015 * (1. + e.abs())),
            "fixture must distinguish ignored_static_factors at existing tolerance"
        );
    }
    if !label.is_empty()
        && let Some(directory) = std::env::var_os("NXRT_ARCEE_ORACLE_DIR")
    {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join(format!("{label}.gguf")), source.bytes()).unwrap();
        std::fs::write(directory.join(format!("{label}-native.json")),serde_json::to_vec_pretty(&serde_json::json!({"source_sha256":source.digest().iter().map(|v|format!("{v:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"ids":ids,"positions":positions,"suites":suites,"HF_scope":if authored.bias {"N/A: original QKV-only bias has no strict HF attention_bias mapping"} else if f.rotary_frequency_factors.is_some() {"N/A: original static factors have no verified strict HF config mapping"} else {"planned builtin Arcee strict mapping; not an actual HF result"}})).unwrap()).unwrap();
    }
    assert_eq!(std::fs::read(path).unwrap(), bytes);
}
#[test]
fn arcee_original_relu_squared_plain_mlp_gqa_mha_full_arrays_and_owners() {
    for (authored, fused, factor, label) in ArceeSource::cohorts() {
        check(authored, fused, factor, label);
    }
}
#[test]
fn arcee_original_shapes_roles_and_cold_factors_refuse_then_mapped_retry() {
    use onnx_runtime_loader::GgufMetadataValue as M;
    let authored = ArceeSource::new(24, 2, 6, 41, false, false, None);
    let bytes = authored.bytes(false, 1.);
    let mut index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    for (key, value, diagnostic) in [
        (
            "arcee.rope.dimension_count",
            M::Uint32(4),
            "full even rotary",
        ),
        ("arcee.attention.key_length", M::Uint32(8), "equal widths"),
        ("arcee.attention.head_count", M::Uint32(0), "query heads"),
        ("arcee.attention.head_count_kv", M::Uint32(3), "KV"),
        ("arcee.feed_forward_length", M::Uint32(82), "feed-forward"),
        (
            "arcee.attention.layer_norm_rms_epsilon",
            M::Bool(true),
            "epsilon",
        ),
        ("arcee.attention.scale", M::Float32(0.5), "attention.scale"),
        ("arcee.rope.scaling.type", M::String("yarn"), "scaling"),
        (
            "arcee.attention.sliding_window",
            M::Uint32(3),
            "sliding_window",
        ),
    ] {
        let old = index.metadata.insert(key, value);
        let error = gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(diagnostic), "{error}");
        index.metadata.remove(key);
        if let Some(old) = old {
            index.metadata.insert(key, old);
        }
        assert!(gguf::inspect_headers(&index, options(false), None).is_ok());
    }
    for name in [
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.1.ffn_norm.weight",
    ] {
        let original = index.tensors.remove(name).unwrap();
        let error = gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(name), "{error}");
        index.tensors.insert(name.into(), original);
    }
    let mut trimmed = ArceeSource::new(24, 2, 6, 41, false, false, None);
    let head = trimmed
        .canonical
        .wire
        .iter_mut()
        .find(|t| t.0 == "output.weight")
        .unwrap();
    head.2 = vec![6, 24];
    head.3.truncate(6 * 24 * 4);
    let bytes = trimmed.bytes(false, 1.);
    let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    let error = gguf::inspect_headers(&index, options(false), None)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("complete matching vocabulary"),
        "{error}"
    );
    for (name, shape) in [
        ("blk.0.ffn_gate.weight", vec![41, 24]),
        ("blk.0.ffn_up.bias", vec![41]),
        ("blk.0.attn_output.bias", vec![24]),
    ] {
        let mut wrong = ArceeSource::new(24, 2, 6, 41, false, false, None);
        wrong.canonical.wire.push((
            name.into(),
            0,
            shape.clone(),
            vec![0; shape.iter().product::<u64>() as usize * 4],
        ));
        let bytes = wrong.bytes(false, 1.);
        let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
        let error = gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(name), "{error}");
    }
    // Primary permits a complete separate-bias triple after a fused weight;
    // partial triples are an explicit current shared-helper limitation.
    let mut wrong = ArceeSource::new(25, 2, 6, 41, true, false, None);
    wrong
        .canonical
        .wire
        .retain(|tensor| tensor.0 != "blk.0.attn_k.bias");
    let bytes = wrong.bytes(true, 1.);
    let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    let error = gguf::inspect_headers(&index, options(false), None)
        .err()
        .unwrap();
    assert!(error.to_string().contains("partial"), "{error}");
    for bad in [0f32, -1., f32::NAN, f32::INFINITY] {
        let wrong = ArceeSource::new(24, 2, 8, 43, false, false, Some(vec![1.1, bad, 2.2, 2.8]));
        let bytes = wrong.bytes(false, 1.);
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("original.gguf"), &bytes).unwrap();
        let mapped =
            OpenedWeightSource::open_confined(root.path(), "original.gguf", "original.gguf")
                .unwrap()
                .admit_and_map(Arc::new(Mapping), || Ok(()))
                .unwrap();
        let sources = [mapped];
        let group =
            onnx_runtime_loader::AdmittedGgufGroup::from_sources(&sources, 1, 65536, || Ok(()))
                .unwrap();
        let inspection = gguf::inspect_headers(&group.index().index, options(false), None).unwrap();
        assert_eq!(inspection.unvalidated_source_values().len(), 1);
        let error = gguf::resolve(&group, options(false), None).err().unwrap();
        assert!(error.to_string().contains("rope_freqs.weight"), "{error}");
    }
    check(
        ArceeSource::new(24, 2, 8, 43, false, false, Some(vec![1.1, 1.5, 2.2, 2.8])),
        false,
        1.,
        "",
    );
}
