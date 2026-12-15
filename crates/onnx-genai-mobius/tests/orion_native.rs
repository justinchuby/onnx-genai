//! Original Orion GGUF, independent affine LayerNorm scalar and actual Native arrays.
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
        "/tests/support/orion_source.rs"
    ));
}
use oracle::OrionSource;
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
fn check(label: &str, kv: usize, ff: usize, fused: bool, bias: bool, defaults: bool, factor: f32) {
    let authored = OrionSource::new(kv, ff, bias, defaults);
    let f = &authored.canonical;
    let h = f.hidden;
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
            if embeds && name == "token_embd.weight" {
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
                store.external_mmap_provenance(value.weight()).unwrap().0,
                source.mapping().identity(),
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
    // Full original matrices, not group-layout aliases, determine all controls.
    let history = ids.map(|id| id as usize);
    let correct = f.reference_positions(&history, &positions, factor, 1);
    for (label, wrong) in [
        ("rms_not_layer", authored.rms_not_layer()),
        ("drop_norm_bias", authored.drop_norm_bias()),
        ("wrong_adjacent", authored.wrong_adjacent()),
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
    if !label.is_empty()
        && let Some(directory) = std::env::var_os("NXRT_ORION_ORACLE_DIR")
    {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join(format!("{label}.gguf")), source.bytes()).unwrap();
        std::fs::write(directory.join(format!("{label}-native.json")),serde_json::to_vec_pretty(&serde_json::json!({"source_sha256":source.digest().iter().map(|v|format!("{v:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"ids":ids,"positions":positions,"suites":suites,"HF_scope":"unverified custom source; no actualHF claim"})).unwrap()).unwrap();
    }
    assert_eq!(std::fs::read(path).unwrap(), bytes);
}
#[test]
fn orion_original_mha_gqa_affine_layernorm_native_arrays_and_source_owners() {
    for (label, kv, ff, fused, bias, defaults, factor) in [
        (
            "orion-mha-separate-bias0-defaults",
            4,
            40,
            false,
            false,
            true,
            1.,
        ),
        ("orion-mha-fused-bias1", 4, 40, true, true, false, 1.),
        ("orion-gqa-separate-bias1", 2, 37, false, true, false, 1.),
        (
            "orion-gqa-fused-bias0-linear2",
            2,
            37,
            true,
            false,
            false,
            2.,
        ),
    ] {
        check(label, kv, ff, fused, bias, defaults, factor);
    }
}
#[test]
fn orion_unsupported_semantics_and_roles_refuse_then_valid_source_retries() {
    use onnx_runtime_loader::GgufMetadataValue as M;
    let f = OrionSource::new(2, 37, false, false);
    let bytes = f.bytes(false, 1.);
    let mut index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    for (key, value, diagnostic) in [
        ("orion.rope.dimension_count", M::Uint32(4), "dimensions"),
        ("orion.attention.head_count_kv", M::Uint32(3), "head_count"),
        ("orion.attention.key_length", M::Uint32(8), "dimensions"),
        ("orion.attention.causal", M::Bool(false), "causal"),
        ("orion.rope.scaling.type", M::String("dynamic"), "scaling"),
        (
            "orion.attention.qkv_layout",
            M::String("raw-hf-grouped"),
            "qkv_layout",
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
    let epsilon = index
        .metadata
        .remove("orion.attention.layer_norm_epsilon")
        .unwrap();
    assert!(
        gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap()
            .to_string()
            .contains("required metadata")
    );
    index
        .metadata
        .insert("orion.attention.layer_norm_epsilon", epsilon);
    let head = index.tensors.remove("output.weight").unwrap();
    let error = gguf::inspect_headers(&index, options(false), None)
        .err()
        .unwrap();
    assert!(error.to_string().contains("output.weight"), "{error}");
    index.tensors.insert("output.weight".into(), head);
    let mut trimmed = OrionSource::new(2, 37, false, false);
    let output = trimmed
        .canonical
        .wire
        .iter_mut()
        .find(|tensor| tensor.0 == "output.weight")
        .unwrap();
    output.2 = vec![6, 24];
    output.3.truncate(6 * 24 * 4);
    let raw = trimmed.bytes(false, 1.);
    let bad = onnx_runtime_loader::gguf_index(&raw, raw.len() as u64).unwrap();
    let error = gguf::inspect_headers(&bad, options(false), None)
        .err()
        .unwrap();
    assert!(error.to_string().contains("complete vocabulary"), "{error}");
    for role in ["blk.0.attn_output.bias", "blk.0.attn_q_norm.weight"] {
        let mut wrong = OrionSource::new(2, 37, false, false);
        wrong
            .canonical
            .wire
            .push((role.into(), 0, vec![24], vec![0; 24 * 4]));
        let raw = wrong.bytes(false, 1.);
        let bad = onnx_runtime_loader::gguf_index(&raw, raw.len() as u64).unwrap();
        let error = gguf::inspect_headers(&bad, options(false), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(role), "{error}");
    }
    let mut wrong = OrionSource::new(2, 37, false, false);
    let key = wrong
        .canonical
        .wire
        .iter_mut()
        .find(|tensor| tensor.0 == "blk.0.attn_k.weight")
        .unwrap();
    key.2 = vec![6, 24];
    key.3.truncate(6 * 24 * 4);
    let raw = wrong.bytes(false, 1.);
    let bad = onnx_runtime_loader::gguf_index(&raw, raw.len() as u64).unwrap();
    let error = gguf::inspect_headers(&bad, options(false), None)
        .err()
        .unwrap();
    assert!(error.to_string().contains("head width"), "{error}");
    let mut wrong = OrionSource::new(2, 37, false, false);
    let values = ["q", "k", "v"]
        .iter()
        .flat_map(|kind| wrong.canonical.weights[&format!("blk.0.attn_{kind}.weight")].clone())
        .collect::<Vec<_>>();
    wrong.canonical.wire.push((
        "blk.0.attn_qkv.weight".into(),
        0,
        vec![48, 24],
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    ));
    let raw = wrong.bytes(false, 1.);
    let bad = onnx_runtime_loader::gguf_index(&raw, raw.len() as u64).unwrap();
    let error = gguf::inspect_headers(&bad, options(false), None)
        .err()
        .unwrap();
    assert!(error.to_string().contains("coexist"), "{error}");
    for role in [
        "output_norm.bias",
        "blk.0.attn_norm.bias",
        "blk.1.ffn_norm.bias",
    ] {
        let original = index.tensors.remove(role).unwrap();
        let error = gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(role), "{error}");
        index.tensors.insert(role.into(), original);
        assert!(gguf::inspect_headers(&index, options(false), None).is_ok());
    }
    let mut mixed = OrionSource::new(2, 37, false, false);
    mixed
        .canonical
        .wire
        .push(("blk.0.attn_q.bias".into(), 0, vec![24], vec![0; 24 * 4]));
    let raw = mixed.bytes(true, 1.);
    let mixed_index = onnx_runtime_loader::gguf_index(&raw, raw.len() as u64).unwrap();
    let error = gguf::inspect_headers(&mixed_index, options(false), None)
        .err()
        .unwrap();
    assert!(
        error
            .to_string()
            .contains("fused QKV coefficients with separate biases"),
        "{error}"
    );
    let mut limited = options(false);
    limited.max_tensors = 0;
    assert!(
        gguf::inspect_headers(&index, limited, None)
            .err()
            .unwrap()
            .to_string()
            .contains("max_tensors")
    );
    assert!(gguf::inspect_headers(&index, options(false), None).is_ok());
    check("", 2, 37, false, false, false, 1.);
}
