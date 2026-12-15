//! Original OLMoE banks/full QK RMS; actual Native versus independent scalar.
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{KeyedWeightFile, OpenedWeightSource};
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{collections::BTreeMap, path::Path, sync::Arc};
mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/olmoe_fixture.rs"
    ));
}
use fixture::{D, E, Fixture, H, KV, L, V, Wrong};
#[derive(Debug)]
struct Mapping;
impl ExternalMappingAdmission for Mapping {
    fn reserve(
        &self,
        _path: &Path,
        _bytes: u64,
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
fn near(actual: &[f32], expected: &[f32], name: &str) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && e.is_finite() && (a - e).abs() <= 0.00015 * (1. + e.abs()),
            "{name}[{i}] {a} versus scalar {e}"
        );
    }
}
fn check(fused_qkv: bool, bias: bool) {
    let fixture = Fixture::new(fused_qkv, bias);
    let bytes = fixture.bytes();
    let wrapped = fixture.bytes_with_tokenizer();
    let original_index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    let wrapped_index = onnx_runtime_loader::gguf_index(&wrapped, wrapped.len() as u64).unwrap();
    assert_eq!(original_index.tensors.len(), wrapped_index.tensors.len());
    assert!(
        !original_index
            .metadata
            .contains_key("tokenizer.huggingface.json")
    );
    assert!(
        wrapped_index
            .metadata
            .contains_key("tokenizer.huggingface.json")
    );
    for (name, original) in &original_index.tensors {
        let other = &wrapped_index.tensors[name];
        assert_eq!(original.storage.shape, other.storage.shape);
        assert_eq!(original.storage.dtype, other.storage.dtype);
        assert_eq!(original.storage.bytes, other.storage.bytes);
        assert_eq!(original.packed_format, other.packed_format);
        assert_eq!(original.decoded_shape, other.decoded_shape);
        assert_eq!(
            &bytes[original.storage.offset..original.storage.offset + original.storage.bytes],
            &wrapped[other.storage.offset..other.storage.offset + other.storage.bytes],
            "tokenizer wrapper must retain original {name} coefficients"
        );
    }
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("original.gguf"), &bytes).unwrap();
    let admission = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "original.gguf", "original.gguf")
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
    let make = |embeds| {
        let opts = options(embeds);
        let module = gguf::resolve(&admitted_group, opts, None).unwrap();
        assert_eq!(module.source_context(), 19);
        let built = module
            .build(
                opts.sequence_source,
                onnx_genai_mobius::builder::Limits {
                    max_nodes: opts.max_nodes,
                    max_inline_bytes: opts.max_inline_bytes,
                },
            )
            .unwrap();
        let full_source = index
            .tensors
            .keys()
            .cloned()
            .collect::<std::collections::BTreeSet<_>>();
        let logical_source = built
            .source_bindings
            .iter()
            .map(|binding| binding.name.clone())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            logical_source.len(),
            built.source_bindings.len(),
            "logical source bindings must be unique"
        );
        assert_eq!(
            logical_source, full_source,
            "original source inventory remains complete for either sequence input"
        );
        // Only unresolved keyed parameters need the original mmap owner.
        // Inline rotary/shape constants are real graph initializers as well.
        let actual_source_parameters = built
            .graph
            .initializers()
            .iter()
            .filter(|(_, weight)| matches!(weight, onnx_runtime_ir::WeightRef::Unresolved { .. }))
            .map(|(id, _)| {
                built
                    .graph
                    .value(*id)
                    .name
                    .clone()
                    .expect("original emitted parameter has its source name")
            })
            .collect::<std::collections::BTreeSet<_>>();
        let mut expected_parameters = full_source;
        if embeds {
            assert!(expected_parameters.remove("token_embd.weight"));
        }
        assert_eq!(
            actual_source_parameters, expected_parameters,
            "TokenIds emits all source parameters; InputsEmbeds omits only unused token embedding"
        );
        assert_eq!(built.max_sequence_length, 6);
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
        let expected_inputs = (0..L)
            .flat_map(|layer| {
                [
                    format!("past_key_values.{layer}.key"),
                    format!("past_key_values.{layer}.value"),
                ]
            })
            .collect::<Vec<_>>();
        let expected_outputs = (0..L)
            .flat_map(|layer| {
                [
                    format!("present.{layer}.key"),
                    format!("present.{layer}.value"),
                ]
            })
            .collect::<Vec<_>>();
        assert_eq!(built.decoder.kv_inputs.as_ref(), Some(&expected_inputs));
        assert_eq!(built.decoder.kv_outputs.as_ref(), Some(&expected_outputs));
        let graph_cache_inputs = built
            .graph
            .inputs()
            .iter()
            .filter_map(|id| built.graph.value(*id).name.as_ref())
            .filter(|name| name.starts_with("past_key_values."))
            .cloned()
            .collect::<Vec<_>>();
        let graph_cache_outputs = built
            .graph
            .outputs()
            .iter()
            .filter_map(|id| built.graph.value(*id).name.as_ref())
            .filter(|name| name.starts_with("present."))
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(graph_cache_inputs, expected_inputs);
        assert_eq!(graph_cache_outputs, expected_outputs);
        let session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(admission.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        if embeds {
            assert!(
                session
                    .initializer_store()
                    .named_initializer("token_embd.weight")
                    .is_none(),
                "InputsEmbeds must not synthesize an unused embedding initializer for an ownership test"
            );
        }
        for name in &actual_source_parameters {
            let weight = session.initializer_store().named_initializer(name).unwrap();
            assert_eq!(
                session
                    .initializer_store()
                    .external_mmap_provenance(weight.weight())
                    .unwrap()
                    .0,
                source.mapping().identity(),
                "original source owner for {name}"
            );
        }
        session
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
        if !embeds {
            for name in index.tensors.keys() {
                let store = session.initializer_store();
                let value = store.named_initializer(name).unwrap();
                assert_eq!(
                    store.external_mmap_provenance(value.weight()).unwrap().0,
                    source.mapping().identity(),
                    "original source {name}"
                );
            }
        }
        let mut carry = BTreeMap::<String, Tensor>::new();
        for layer in 0..L {
            for kind in ["key", "value"] {
                carry.insert(
                    format!("past_key_values.{layer}.{kind}"),
                    Tensor::zeros(DataType::Float32, vec![1, KV, 0, D]).unwrap(),
                );
            }
        }
        let mut end = 0;
        let mut steps = vec![];
        for &count in &chunks {
            let start = end;
            end += count;
            let tokens = Tensor::from_i64(&[1, count], &ids[start..end]).unwrap();
            let pos = Tensor::from_i64(&[1, count], &positions[start..end]).unwrap();
            let raw = ids[start..end]
                .iter()
                .flat_map(|&id| {
                    fixture.weights["token_embd.weight"][id as usize * H..(id as usize + 1) * H]
                        .to_vec()
                })
                .collect::<Vec<_>>();
            let embedding = Tensor::from_f32(&[1, count, H], &raw).unwrap();
            let mut inputs = vec![
                (
                    if embeds { "inputs_embeds" } else { "input_ids" },
                    if embeds { &embedding } else { &tokens },
                ),
                ("position_ids", &pos),
            ];
            for (name, value) in &carry {
                inputs.push((name.as_str(), value));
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
            let expected = fixture.expected(&ids[..end], &positions[..end], Wrong::default());
            assert_eq!(actual.len(), expected.len());
            for (name, value) in &actual {
                assert_eq!(value.dtype, DataType::Float32);
                let target = &expected[name];
                let target = if name == "logits" {
                    &target[start * V..]
                } else if name == "last_hidden_state" {
                    &target[start * H..]
                } else {
                    target
                };
                let shape = if name == "logits" {
                    vec![1, count, V]
                } else if name == "last_hidden_state" {
                    vec![1, count, H]
                } else {
                    vec![1, KV, end, D]
                };
                assert_eq!(value.shape, shape);
                near(&value.to_vec_f32(), target, name);
            }
            steps.push(actual.iter().map(|(name,value)|(name.clone(),serde_json::json!({"shape":value.shape,"dtype":value.dtype.to_onnx(),"values":value.to_vec_f32()}))).collect::<BTreeMap<_,_>>());
            carry = actual
                .into_iter()
                .filter(|(name, _)| name.starts_with("present."))
                .map(|(name, value)| (name.replacen("present.", "past_key_values.", 1), value))
                .collect();
        }
        suites.push(serde_json::json!({"chunks":chunks,"inputs_embeds":embeds,"steps":steps}));
    }
    if let Some(path) = std::env::var_os("NXRT_OLMOE_ORACLE_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path).unwrap();
        let label = format!("olmoe-qkv{}-bias{}", u8::from(fused_qkv), u8::from(bias));
        std::fs::write(path.join(format!("{label}.gguf")), source.bytes()).unwrap();
        std::fs::write(path.join(format!("{label}-native.json")),serde_json::to_vec_pretty(&serde_json::json!({"source_sha256":source.digest().iter().map(|byte|format!("{byte:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"ids":ids,"positions":positions,"suites":suites})).unwrap()).unwrap();
    }
    let correct = fixture.expected(&ids, &positions, Wrong::default());
    for wrong in [
        Wrong {
            renormalize: true,
            ..Default::default()
        },
        Wrong {
            qk_norm: true,
            ..Default::default()
        },
    ] {
        let other = fixture.expected(&ids, &positions, wrong);
        assert!(
            other.values().flatten().all(|value| value.is_finite()),
            "nonfinite wrong math is not finite semantic differentiation"
        );
        assert!(
            correct["logits"]
                .iter()
                .zip(&other["logits"])
                .any(|(a, b)| (a - b).abs() > 0.00015 * (1. + a.abs())),
            "original source must distinguish selected renormalization and per-head instead of full QK RMS"
        );
    }
    let config =
        gguf::CompanionModelConfig::parse(br#"{"model_type":"olmoe"}"#, "original.json", 4096)
            .unwrap();
    assert!(
        gguf::inspect_headers(&index, options(false), Some(&config))
            .err()
            .unwrap()
            .to_string()
            .contains("not consumed")
    );
    // Invalid source inventory must fail before an execution session is built.
    // Counterfactual fixtures use a fresh plain index; the admitted source stays immutable.
    let mut index =
        onnx_runtime_loader::gguf_index(source.bytes(), source.bytes().len() as u64).unwrap();
    let missing = if fused_qkv {
        "blk.0.attn_qkv.weight"
    } else {
        "blk.0.attn_k.weight"
    };
    let original = index.tensors.remove(missing).unwrap();
    assert!(
        gguf::inspect_headers(&index, options(false), None).is_err(),
        "incomplete original QKV cannot be synthesized"
    );
    index.tensors.insert(missing.to_owned(), original);
    let expert_name = "blk.0.ffn_up_exps.weight";
    let original = index.tensors.remove(expert_name).unwrap();
    assert!(
        gguf::inspect_headers(&index, options(false), None).is_err(),
        "missing expert bank cannot be zero-filled"
    );
    index.tensors.insert(expert_name.to_owned(), original);
    let original = index.tensors.remove("blk.0.attn_k_norm.weight").unwrap();
    assert!(
        gguf::inspect_headers(&index, options(false), None).is_err(),
        "full K normalization is required original source, not synthesized"
    );
    index
        .tensors
        .insert("blk.0.attn_k_norm.weight".to_owned(), original);
    assert!(
        gguf::inspect_headers(&index, options(false), None).is_ok(),
        "healthy source retries after role rejection"
    );
    let old = index
        .metadata
        .insert(
            "olmoe.expert_count",
            onnx_runtime_loader::GgufMetadataValue::Uint32(0),
        )
        .unwrap();
    assert!(gguf::inspect_headers(&index, options(false), None).is_err());
    index.metadata.insert("olmoe.expert_count", old);
    let ordinary = index
        .metadata
        .insert(
            "olmoe.feed_forward_length",
            onnx_runtime_loader::GgufMetadataValue::String("12"),
        )
        .unwrap();
    assert!(gguf::inspect_headers(&index, options(false), None).is_err());
    index.metadata.insert("olmoe.feed_forward_length", ordinary);
    let used = index
        .metadata
        .insert(
            "olmoe.expert_used_count",
            onnx_runtime_loader::GgufMetadataValue::Uint32((E + 1) as u32),
        )
        .unwrap();
    assert!(gguf::inspect_headers(&index, options(false), None).is_err());
    index.metadata.insert("olmoe.expert_used_count", used);
    assert!(gguf::inspect_headers(&index, options(false), None).is_ok());
    // Every original axis remains authoritative: no divided-FFN fallback,
    // per-head QK norm reinterpretation, or unsupported config extensions.
    for (field, value) in [
        (
            "olmoe.feed_forward_length",
            (fixture::I * fixture::TOP) as u32,
        ),
        ("olmoe.attention.head_count_kv", 2),
        ("olmoe.rope.dimension_count", (D - 2) as u32),
    ] {
        let previous = index
            .metadata
            .insert(field, onnx_runtime_loader::GgufMetadataValue::Uint32(value))
            .unwrap();
        assert!(
            gguf::inspect_headers(&index, options(false), None).is_err(),
            "unsupported original fact {field}"
        );
        index.metadata.insert(field, previous);
        assert!(
            gguf::inspect_headers(&index, options(false), None).is_ok(),
            "healthy retry after {field}"
        );
    }
    for field in [
        "olmoe.norm_topk_prob",
        "olmoe.clip_qkv",
        "olmoe.expert_shared_feed_forward_length",
    ] {
        assert!(
            index
                .metadata
                .insert(field, onnx_runtime_loader::GgufMetadataValue::Bool(true))
                .is_none()
        );
        assert!(
            gguf::inspect_headers(&index, options(false), None).is_err(),
            "unconsumed semantic fact {field} must not be ignored"
        );
        index.metadata.remove(field);
    }
    let original_shape = std::mem::replace(
        &mut index
            .tensors
            .get_mut("blk.0.attn_k_norm.weight")
            .unwrap()
            .storage
            .shape,
        vec![D],
    );
    assert!(
        gguf::inspect_headers(&index, options(false), None).is_err(),
        "per-head scale is not full-projection normalization"
    );
    index
        .tensors
        .get_mut("blk.0.attn_k_norm.weight")
        .unwrap()
        .storage
        .shape = original_shape;
    assert!(
        gguf::inspect_headers(&index, options(false), None).is_ok(),
        "healthy original source after all rejected counterfactuals"
    );
    // This is a complete fresh authored GGUF with a physically valid [E]
    // router bias payload, not a malformed shape masking the semantic guard.
    let mut with_router_bias = Fixture::new(fused_qkv, bias);
    with_router_bias.wire.push((
        "blk.0.ffn_gate_inp.bias".to_owned(),
        0,
        vec![E as u64],
        vec![0; E * 4],
    ));
    let counterfactual_bytes = with_router_bias.bytes();
    let mut counterfactual =
        onnx_runtime_loader::gguf_index(&counterfactual_bytes, counterfactual_bytes.len() as u64)
            .unwrap();
    let error = gguf::inspect_headers(&counterfactual, options(false), None)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("blk.0.ffn_gate_inp.bias")
            && error.contains("no affine bias outside optional QKV"),
        "{error}"
    );
    counterfactual
        .tensors
        .remove("blk.0.ffn_gate_inp.bias")
        .unwrap();
    assert!(
        gguf::inspect_headers(&counterfactual, options(false), None).is_ok(),
        "healthy after rejected original router bias role"
    );
    // A physically valid smaller head is accepted by generic Dense for other
    // contracts, but not by this primary family's single-vocabulary source.
    let mut trimmed_head = Fixture::new(fused_qkv, bias);
    let head = trimmed_head
        .wire
        .iter_mut()
        .find(|tensor| tensor.0 == "output.weight")
        .unwrap();
    head.2 = vec![(V - 1) as u64, H as u64];
    head.3.truncate((V - 1) * H * 4);
    let trimmed_bytes = trimmed_head.bytes();
    let trimmed_index =
        onnx_runtime_loader::gguf_index(&trimmed_bytes, trimmed_bytes.len() as u64).unwrap();
    assert_eq!(
        trimmed_index.tensors["output.weight"].storage.shape,
        vec![V - 1, H]
    );
    let error = gguf::inspect_headers(&trimmed_index, options(false), None)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("output.weight") && error.contains("same vocabulary"),
        "{error}"
    );
    assert!(
        gguf::inspect_headers(&index, options(false), None).is_ok(),
        "matching original source remains healthy after valid trimmed-head refusal"
    );
    source.verify_unchanged().unwrap();
}
#[test]
fn olmoe_original_separate_projection_and_experts_preserve_complete_cached_arrays() {
    check(false, false);
}
#[test]
fn olmoe_original_fused_qkv_is_an_activation_view() {
    check(true, false);
}
#[test]
fn olmoe_original_separate_qkv_bias_executes_against_scalar() {
    check(false, true);
}
#[test]
fn olmoe_original_fused_qkv_bias_executes_against_scalar() {
    check(true, true);
}
