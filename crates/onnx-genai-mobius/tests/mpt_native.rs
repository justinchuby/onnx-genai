//! Original MPT sources and independent scalar arrays, including exact I32 history.
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::{Attribute, DataType};
use onnx_runtime_loader::{AdmittedGgufGroup, AdmittedWeightSource, OpenedWeightSource};
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};
#[allow(dead_code)]
mod authored {
    mod wire {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/build_gguf_lora.rs"
        ));
    }
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/mpt_source.rs"
    ));
}
use authored::MptSource;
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
        max_layers: 8,
        max_tensors: 1024,
        max_nodes: 10000,
        max_inline_bytes: 65536,
    }
}
fn opened(bytes: &[u8]) -> (tempfile::TempDir, AdmittedWeightSource, Arc<Mapping>) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("original.gguf"), bytes).unwrap();
    let admission = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "original.gguf", "original MPT")
        .unwrap()
        .admit_and_map(admission.clone(), || Ok(()))
        .unwrap();
    (dir, source, admission)
}
fn near(a: &[f32], e: &[f32], label: &str) {
    assert_eq!(a.len(), e.len(), "{label}");
    for (i, (&a, &e)) in a.iter().zip(e).enumerate() {
        assert!(
            a.is_finite() && e.is_finite() && (a - e).abs() <= 0.00015 * (1. + e.abs()),
            "{label}[{i}] Native={a}, scalar={e}"
        );
    }
}
fn int32(shape: Vec<usize>, values: &[i32]) -> Tensor {
    Tensor::from_raw(
        DataType::Int32,
        shape,
        &values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap()
}
fn values_i32(t: &Tensor) -> Vec<i32> {
    assert_eq!(t.dtype, DataType::Int32);
    assert!(t.as_bytes().len().is_multiple_of(4));
    t.as_bytes()
        .chunks_exact(4)
        .map(|v| i32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
fn cold(source: &AdmittedWeightSource, authored: &MptSource, embeds: bool) -> gguf::BuiltModel {
    let group = AdmittedGgufGroup::from_sources(
        std::slice::from_ref(source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    assert_eq!(
        gguf::resolve(&group, options(embeds), None)
            .unwrap()
            .source_context(),
        19
    );
    let index = source.gguf_index().unwrap();
    let built = gguf::build(&group, options(embeds))
        .unwrap_or_else(|e| panic!("{} embeds={embeds} cold build: {e}", authored.label));
    assert_eq!(built.max_sequence_length, 6);
    let original = index.tensors.keys().cloned().collect::<BTreeSet<_>>();
    assert_eq!(
        built
            .source_bindings
            .iter()
            .map(|b| b.name.clone())
            .collect::<BTreeSet<_>>(),
        original
    );
    let mut active = original.clone();
    if embeds && !authored.spec.tied {
        active.remove("token_embd.weight");
    }
    assert_eq!(
        built
            .graph
            .initializers()
            .iter()
            .filter(|(_, w)| matches!(w, onnx_runtime_ir::WeightRef::Unresolved { .. }))
            .map(|(id, _)| built.graph.value(*id).name.clone().unwrap())
            .collect::<BTreeSet<_>>(),
        active,
        "all active original parameters, including tied token table for Embeds"
    );
    for name in ["position_ids", "past_position_history"] {
        let id = built
            .graph
            .inputs()
            .iter()
            .find(|id| built.graph.value(**id).name.as_deref() == Some(name))
            .unwrap();
        assert_eq!(
            built.graph.value(*id).dtype(),
            DataType::Int32,
            "{} {name}",
            authored.label
        );
    }
    let history = built
        .graph
        .outputs()
        .iter()
        .find(|id| built.graph.value(**id).name.as_deref() == Some("present_position_history"))
        .unwrap();
    assert_eq!(built.graph.value(*history).dtype(), DataType::Int32);
    for layer in 0..2 {
        for (kind, role) in [
            ("key", onnx_genai_metadata::StatePortRole::Key),
            ("value", onnx_genai_metadata::StatePortRole::Value),
        ] {
            let input = format!("past_key_values.{layer}.{kind}");
            let port = built
                .decoder
                .state_groups
                .iter()
                .flat_map(|g| &g.ports)
                .find(|p| p.input == input)
                .unwrap();
            assert_eq!(port.layer, Some(layer));
            assert_eq!(port.role, Some(role));
            assert_eq!(port.output, format!("present.{layer}.{kind}"));
        }
    }
    let history_group = built
        .decoder
        .state_groups
        .iter()
        .find(|g| g.ports.iter().any(|p| p.input == "past_position_history"))
        .unwrap();
    assert_eq!(
        history_group.ports.len(),
        1,
        "one global history owner, not per-layer state"
    );
    assert_eq!(
        built
            .decoder
            .state_groups
            .iter()
            .flat_map(|g| &g.ports)
            .filter(|p| p.input == "past_position_history")
            .count(),
        1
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
    assert_eq!(
        built.decoder.kv_inputs.as_ref(),
        Some(&expected_inputs),
        "global history must not masquerade as KV"
    );
    assert_eq!(built.decoder.kv_outputs.as_ref(), Some(&expected_outputs));
    assert!(matches!(
        history_group.kind,
        onnx_genai_metadata::StateKind::Recurrent
    ));
    assert!(matches!(
        history_group.update,
        Some(onnx_genai_metadata::StateUpdate::Replace)
    ));
    assert!(history_group.sequence_axis.is_none());
    assert!(!history_group.reuse.prefix_reusable);
    let port = history_group
        .ports
        .iter()
        .find(|p| p.input == "past_position_history")
        .unwrap();
    assert_eq!(port.output, "present_position_history");
    assert!(port.layer.is_none() && port.role.is_none());
    assert_eq!(port.maximum_extent, Some(6));
    assert!(matches!(
        port.recurrence,
        onnx_genai_metadata::ShapeRecurrence::Bounded { axis: 1, .. }
    ));
    assert!(port.initializer.is_some());
    assert_eq!(
        built
            .decoder
            .state_groups
            .iter()
            .flat_map(|g| &g.ports)
            .filter_map(|p| p.layer)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([0, 1])
    );
    let attention = built
        .graph
        .nodes()
        .iter()
        .filter(|(_, n)| n.op_type == "Attention")
        .map(|(_, n)| n)
        .collect::<Vec<_>>();
    assert_eq!(attention.len(), 2);
    for n in attention {
        assert!(
            matches!(n.attributes.get("is_causal"), Some(Attribute::Int(0))),
            "position-order explicitmask must replace append-order causality"
        );
        assert!(n.inputs().get(3).is_some_and(Option::is_some));
    }
    let gelu = built
        .graph
        .nodes()
        .iter()
        .filter(|(_, n)| n.op_type == "Gelu")
        .map(|(_, n)| n)
        .collect::<Vec<_>>();
    assert_eq!(gelu.len(), 2);
    for n in gelu {
        assert!(matches!(n.attributes.get("approximate"),Some(Attribute::String(v)) if v==b"tanh"));
    }
    assert_eq!(
        built
            .graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "Clip")
            .count(),
        if authored.spec.clamp.is_some_and(|x| x > 0.) {
            2 * 3
        } else {
            0
        }
    );
    built
}
fn check(authored: MptSource, export: bool) {
    let bytes = authored.bytes();
    let (_dir, source, admission) = opened(&bytes);
    let index = source.gguf_index().unwrap();
    let label = authored.label;
    let s = authored.spec;
    let d = s.hidden / s.heads;
    let ids = [1i64, 3, 2, 5, 4, 2];
    let positions = [0i32, 2, 4, 6, 8, 10];
    let mut suites = Vec::new();
    let mut observed_ordinals = Vec::new();
    for (chunks, embeds) in [
        (vec![6], false),
        (vec![5, 1], false),
        (vec![2, 1, 2, 1], false),
        (vec![1, 1, 1, 1, 1, 1], false),
        (vec![2, 1, 2, 1], true),
    ] {
        let built = cold(&source, &authored, embeds);
        observed_ordinals = built
            .decoder
            .state_groups
            .iter()
            .flat_map(|g| &g.ports)
            .filter_map(|p| p.layer)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.graph,
                vec![onnx_runtime_loader::KeyedWeightFile::gguf_source(
                    source.clone(),
                )],
            )
            .external_weight_mapping_admission(admission.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        for name in index.tensors.keys() {
            let store = session.initializer_store();
            if embeds && !s.tied && name == "token_embd.weight" {
                assert!(
                    store.named_initializer(name).is_none(),
                    "only untied token lookup may be inactive for Embeds"
                );
                continue;
            }
            let weight = store.named_initializer(name).unwrap();
            let range = &index.tensors[name].storage;
            assert_eq!(
                store.external_mmap_provenance(weight.weight()).unwrap(),
                (source.mapping().identity(), range.offset, range.bytes),
                "{label} {name} original owner/range"
            );
        }
        let mut carry = BTreeMap::new();
        for layer in 0..2 {
            for kind in ["key", "value"] {
                carry.insert(
                    format!("past_key_values.{layer}.{kind}"),
                    Tensor::zeros(DataType::Float32, vec![1, s.kv, 0, d]).unwrap(),
                );
            }
        }
        carry.insert("past_position_history".into(), int32(vec![1, 0], &[]));
        let mut end = 0;
        let mut steps = Vec::new();
        for &count in &chunks {
            let start = end;
            end += count;
            let token = Tensor::from_i64(&[1, count], &ids[start..end]).unwrap();
            let pos = int32(vec![1, count], &positions[start..end]);
            let values = ids[start..end]
                .iter()
                .flat_map(|&id| {
                    authored.weights["token_embd.weight"]
                        [id as usize * s.hidden..(id as usize + 1) * s.hidden]
                        .iter()
                        .copied()
                })
                .collect::<Vec<_>>();
            let embedding = Tensor::from_f32(&[1, count, s.hidden], &values).unwrap();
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
            let output_names = session
                .outputs()
                .iter()
                .map(|p| p.name.clone())
                .collect::<Vec<_>>();
            let actual = output_names
                .into_iter()
                .zip(session.run(&inputs).unwrap_or_else(|e| {
                    panic!(
                        "{label} chunks={chunks:?} embeds={embeds} start={start} count={count}: {e}"
                    )
                }))
                .collect::<BTreeMap<_, _>>();
            let expected = authored.reference_positions(&ids[..end], &positions[..end], None);
            assert_eq!(actual.len(), 7);
            assert_eq!(expected.floats.len(), 6);
            let mut observed = BTreeMap::new();
            for (name, value) in &actual {
                if name == "present_position_history" {
                    assert_eq!(value.shape, [1, end]);
                    let values = values_i32(value);
                    assert_eq!(values, expected.history, "{label} actual I32 history exact");
                    observed.insert(
                        name.clone(),
                        serde_json::json!({"shape":value.shape,"dtype":6,"values":values}),
                    );
                } else {
                    assert_eq!(value.dtype, DataType::Float32);
                    let target = &expected.floats[name];
                    let (shape, target) = if name == "last_hidden_state" {
                        (vec![1, count, s.hidden], &target[start * s.hidden..])
                    } else if name == "logits" {
                        (vec![1, count, 7], &target[start * 7..])
                    } else {
                        (vec![1, s.kv, end, d], target.as_slice())
                    };
                    assert_eq!(value.shape, shape, "{label} {name}");
                    let values = value.to_vec_f32();
                    near(
                        &values,
                        target,
                        &format!(
                            "{label} chunks={chunks:?} embeds={embeds} start={start} count={count} {name}"
                        ),
                    );
                    observed.insert(
                        name.clone(),
                        serde_json::json!({"shape":shape,"dtype":1,"values":values}),
                    );
                }
            }
            for layer in 0..2 {
                for kind in ["key", "value"] {
                    carry.insert(
                        format!("past_key_values.{layer}.{kind}"),
                        actual[&format!("present.{layer}.{kind}")].clone(),
                    );
                }
            }
            carry.insert(
                "past_position_history".into(),
                actual["present_position_history"].clone(),
            );
            steps.push(observed);
        }
        assert_eq!(end, 6);
        suites.push(serde_json::json!({"chunks":chunks,"inputs_embeds":embeds,"steps":steps}));
    }
    let correct = authored.reference_positions(&ids, &positions, None);
    for control in authored.controls() {
        let wrong = authored.reference_positions(&ids, &positions, Some(control));
        assert_eq!(
            wrong.history, correct.history,
            "{label} {control} must not change source coordinates"
        );
        assert!(wrong.floats.values().flatten().all(|v| v.is_finite()));
        assert!(
            wrong.floats["logits"]
                .iter()
                .zip(&correct.floats["logits"])
                .any(|(a, e)| (a - e).abs() > 0.00015 * (1. + e.abs())),
            "{label} source fixture does not distinguish {control} at fixed tolerance"
        );
    }
    if export && let Some(path) = std::env::var_os("NXRT_MPT_ORACLE_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join(format!("{label}.gguf")), source.bytes()).unwrap();
        std::fs::write(path.join(format!("{label}-native.json")),serde_json::to_vec_pretty(&serde_json::json!({"source_sha256":source.digest().iter().map(|b|format!("{b:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"cache_source_ordinals":observed_ordinals,"ids":ids,"positions":positions,"suites":suites,"HF_scope":"N/A: actual MPT HF/custom compatibility is unverified; original canonical GGUF mathematics only"})).unwrap()).unwrap();
    }
}
#[test]
fn mpt_original_position_order_alibi_history_full_arrays_cache_embeddings_and_owners() {
    for source in MptSource::cohorts() {
        check(source, true);
    }
}

#[test]
fn mpt_original_sources_roundtrip_roles_and_position_history_proof() {
    let mut artifacts = Vec::new();
    let mut records = Vec::new();
    for authored in MptSource::cohorts() {
        let bytes = authored.bytes();
        let (_dir, source, _admission) = opened(&bytes);
        assert_eq!(source.bytes(), bytes);
        let index = source.gguf_index().unwrap();
        assert_eq!(index.tensors.len(), authored.wire.len());
        for (name, kind, shape, payload) in &authored.wire {
            let tensor = &index.tensors[name].storage;
            assert_eq!(*kind, 0);
            assert_eq!(tensor.dtype, DataType::Float32);
            assert_eq!(
                tensor.shape,
                shape.iter().map(|x| *x as usize).collect::<Vec<_>>()
            );
            assert_eq!(
                &source.bytes()[tensor.offset..tensor.offset + tensor.bytes],
                payload
            );
            assert_eq!(
                authored.weights[name]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
                *payload,
                "source scalar coefficients equal original wire {name}"
            );
        }
        let mut ordinals = Vec::new();
        for embeds in [false, true] {
            let built = cold(&source, &authored, embeds);
            ordinals = built
                .decoder
                .state_groups
                .iter()
                .flat_map(|g| &g.ports)
                .filter_map(|p| p.layer)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
        }
        let label = authored.label;
        records.push(serde_json::json!({"label":label,"source_sha256":source.digest().iter().map(|b|format!("{b:02x}")).collect::<String>(),"source_bytes":bytes.len(),"path":format!("{label}.gguf"),"cache_source_ordinals":ordinals,"history_input":"past_position_history","history_output":"present_position_history","history_dtype":6,"status":"source-only mapped original payload roundtrip and cold builds; no session/forward"}));
        artifacts.push((format!("{label}.gguf"), bytes));
    }
    assert_eq!(records.len(), 3);
    if let Some(path) = std::env::var_os("NXRT_MPT_SOURCE_EXPORT_DIR") {
        use std::io::Write;
        let path = std::path::PathBuf::from(path);
        assert!(
            path.is_absolute() && path.parent() == Some(Path::new("/private/tmp")),
            "NXRT_MPT_SOURCE_EXPORT_DIR must be a fresh direct child of /private/tmp, actual {}",
            path.display()
        );
        std::fs::create_dir(&path).unwrap();
        artifacts.push(("source-proof.json".into(),serde_json::to_vec_pretty(&serde_json::json!({"status":"source generation and cold proof only; independent all-suite NumPy selfchecks required before Native","cohorts":records})).unwrap()));
        for (name, bytes) in artifacts {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path.join(name))
                .unwrap();
            file.write_all(&bytes).unwrap();
        }
    }
}

#[test]
fn mpt_original_roles_geometry_position_history_and_extensions_refuse_then_mapped_retry() {
    use onnx_runtime_loader::GgufMetadataValue as M;
    let authored = MptSource::cohorts().remove(0);
    let raw = authored.bytes();
    let mut index = onnx_runtime_loader::gguf_index(&raw, raw.len() as u64).unwrap();
    let baseline = gguf::inspect_headers(&index, options(false), None)
        .unwrap()
        .graph()
        .num_nodes();
    for (key, value, diagnostic) in [
        ("mpt.attention.head_count", M::Uint32(0), "head_count"),
        ("mpt.attention.head_count_kv", M::Uint32(3), "head_count"),
        ("mpt.attention.key_length", M::Uint32(5), "key_length"),
        ("mpt.feed_forward_length", M::Uint32(74), "feed-forward"),
        (
            "mpt.attention.layer_norm_epsilon",
            M::Float32(0.),
            "epsilon",
        ),
        (
            "mpt.attention.max_alibi_bias",
            M::Bool(true),
            "max_alibi_bias",
        ),
        (
            "mpt.attention.max_alibi_bias",
            M::Float64(f64::MAX),
            "max_alibi_bias",
        ),
        ("mpt.attention.clamp_kqv", M::Float64(f64::NAN), "clamp_kqv"),
        ("mpt.attention.causal", M::Bool(false), "causal"),
        (
            "mpt.attention.sliding_window",
            M::Uint32(4),
            "sliding_window",
        ),
    ] {
        let previous = index.metadata.insert(key, value);
        let error = gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(diagnostic), "{key}: {error}");
        index.metadata.remove(key);
        if let Some(previous) = previous {
            index.metadata.insert(key, previous);
        }
        assert!(gguf::inspect_headers(&index, options(false), None).is_ok());
    }
    // Source Float32 predicates, including signed integer and underflow sentinels.
    for key in ["mpt.attention.max_alibi_bias", "mpt.attention.clamp_kqv"] {
        let previous = index.metadata.get(key).copied();
        for value in [M::Float32(-0.), M::Int32(-2), M::Float64(1e-300)] {
            index.metadata.insert(key, value);
            let inspected = gguf::inspect_headers(&index, options(false), None).unwrap();
            assert_eq!(
                inspected.graph().num_nodes(),
                baseline,
                "{key} nonpositive converted source scalar must be disabled"
            );
        }
        index.metadata.remove(key);
        if let Some(previous) = previous {
            index.metadata.insert(key, previous);
        }
    }
    for role in [
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
    ] {
        let original = index.tensors.remove(role).unwrap();
        let error = gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(role), "{error}");
        index.tensors.insert(role.into(), original);
    }
    let extra = |name: &str, shape: Vec<u64>, values: Vec<f32>| {
        let mut bad = authored.clone();
        bad.wire.push((
            name.into(),
            0,
            shape,
            values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ));
        let raw = bad.bytes();
        let index = onnx_runtime_loader::gguf_index(&raw, raw.len() as u64).unwrap();
        let error = gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(name), "{error}");
    };
    extra("blk.0.attn_q_norm.weight", vec![24], vec![1.; 24]);
    extra("blk.0.ffn_act.scales", vec![37], vec![1.; 37]);
    extra(
        "blk.0.attn_q.weight",
        vec![24, 24],
        authored.weights["blk.0.attn_qkv.weight"][..24 * 24].to_vec(),
    );
    let mut malformed = MptSource::cohorts().remove(1);
    let tensor = malformed
        .wire
        .iter_mut()
        .find(|t| t.0 == "blk.0.attn_qkv.weight")
        .unwrap();
    tensor.2 = vec![24, 40];
    let raw = malformed.bytes();
    let index = onnx_runtime_loader::gguf_index(&raw, raw.len() as u64).unwrap();
    let error = gguf::inspect_headers(&index, options(false), None)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("attn_qkv.weight"),
        "same-payload malformed fullQKV axes: {error}"
    );
    let mut learned = MptSource::cohorts().remove(2);
    let tensor = learned
        .wire
        .iter_mut()
        .find(|t| t.0 == "position_embd.weight")
        .unwrap();
    tensor.2 = vec![18, 32];
    tensor.3.truncate(18 * 32 * 4);
    let raw = learned.bytes();
    let index = onnx_runtime_loader::gguf_index(&raw, raw.len() as u64).unwrap();
    let error = gguf::inspect_headers(&index, options(false), None)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("position_embd.weight"),
        "{error}"
    );
    // Real mapped Native refusal for missing/mismatched history, then healthy retry.
    let raw = authored.bytes();
    let (_dir, source, admission) = opened(&raw);
    let built = cold(&source, &authored, false);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            built.graph,
            vec![onnx_runtime_loader::KeyedWeightFile::gguf_source(source)],
        )
        .external_weight_mapping_admission(admission)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let token = Tensor::from_i64(&[1, 1], &[1]).unwrap();
    let position = int32(vec![1, 1], &[0]);
    let mut carry = BTreeMap::new();
    for layer in 0..2 {
        for kind in ["key", "value"] {
            carry.insert(
                format!("past_key_values.{layer}.{kind}"),
                Tensor::zeros(DataType::Float32, vec![1, 4, 0, 6]).unwrap(),
            );
        }
    }
    let run = |session: &mut InferenceSession, history: Option<&Tensor>| {
        let mut inputs = vec![("input_ids", &token), ("position_ids", &position)];
        for (name, tensor) in &carry {
            inputs.push((name.as_str(), tensor));
        }
        if let Some(history) = history {
            inputs.push(("past_position_history", history));
        }
        session.run(&inputs).map_err(Box::new)
    };
    let missing = run(&mut session, None).err().unwrap();
    assert!(
        missing.to_string().contains("past_position_history"),
        "{missing}"
    );
    let wrong_length = int32(vec![1, 1], &[0]);
    let error = run(&mut session, Some(&wrong_length)).err().unwrap();
    assert!(
        error.to_string().contains("symbol") || error.to_string().contains("past_position_history"),
        "actual history/KV past extent mismatch: {error}"
    );
    let wrong_dtype = Tensor::from_i64(&[1, 0], &[]).unwrap();
    let error = run(&mut session, Some(&wrong_dtype)).err().unwrap();
    assert!(
        error.to_string().contains("past_position_history"),
        "actual I64 history may not be silently narrowed: {error}"
    );
    let empty = int32(vec![1, 0], &[]);
    let output_names = session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect::<Vec<_>>();
    let actual = output_names
        .into_iter()
        .zip(run(&mut session, Some(&empty)).unwrap())
        .collect::<BTreeMap<_, _>>();
    assert_eq!(actual.len(), 7);
    assert_eq!(values_i32(&actual["present_position_history"]), [0]);
    let expected = authored.reference_positions(&[1], &[0], None);
    near(
        &actual["logits"].to_vec_f32(),
        &expected.floats["logits"],
        "healthy mapped retry after history refusals",
    );
    // Actual dynamic batch uses the same source/graph, not another NP cohort.
    let batch_tokens = Tensor::from_i64(&[2, 1], &[1, 3]).unwrap();
    let batch_positions = int32(vec![2, 1], &[0, 2]);
    let mut batch_carry = BTreeMap::new();
    for layer in 0..2 {
        for kind in ["key", "value"] {
            batch_carry.insert(
                format!("past_key_values.{layer}.{kind}"),
                Tensor::zeros(DataType::Float32, vec![2, 4, 0, 6]).unwrap(),
            );
        }
    }
    let batch_run = |session: &mut InferenceSession, history: &Tensor| {
        let mut inputs = vec![
            ("input_ids", &batch_tokens),
            ("position_ids", &batch_positions),
            ("past_position_history", history),
        ];
        for (name, value) in &batch_carry {
            inputs.push((name.as_str(), value));
        }
        session.run(&inputs).map_err(Box::new)
    };
    let error = batch_run(&mut session, &empty).err().unwrap();
    assert!(
        error.to_string().contains("symbol") || error.to_string().contains("past_position_history"),
        "actual history/KV batch mismatch: {error}"
    );
    let batch_empty = int32(vec![2, 0], &[]);
    let output_names = session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect::<Vec<_>>();
    let actual = output_names
        .into_iter()
        .zip(batch_run(&mut session, &batch_empty).unwrap())
        .collect::<BTreeMap<_, _>>();
    let first = authored.reference_positions(&[1], &[0], None);
    let second = authored.reference_positions(&[3], &[2], None);
    assert_eq!(actual.len(), 7);
    assert_eq!(actual["present_position_history"].shape, [2, 1]);
    assert_eq!(values_i32(&actual["present_position_history"]), [0, 2]);
    for (name, first) in &first.floats {
        let mut expected = first.clone();
        expected.extend_from_slice(&second.floats[name]);
        let shape = if name == "logits" {
            vec![2, 1, 7]
        } else if name == "last_hidden_state" {
            vec![2, 1, 24]
        } else {
            vec![2, 4, 1, 6]
        };
        assert_eq!(actual[name].dtype, DataType::Float32);
        assert_eq!(actual[name].shape, shape);
        near(
            &actual[name].to_vec_f32(),
            &expected,
            &format!("batch2 actual {name} after history batch refusal"),
        );
    }
}
