//! Original canonical Phi3 GGUF with cold factor admission and Native/scalar arrays.
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{AdmittedGgufGroup, OpenedWeightSource};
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
        "/tests/support/phi3_source.rs"
    ));
}
use oracle::{Phi3Source, Phi3Wrong};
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
fn options(embeds: bool, cap: usize) -> BuildOptions {
    BuildOptions {
        sequence_source: if embeds {
            onnx_genai_metadata::SequenceInputKind::InputsEmbeds
        } else {
            onnx_genai_metadata::SequenceInputKind::TokenIds
        },
        cache_dtype: DataType::Float32,
        context_limit: std::num::NonZeroUsize::new(cap),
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
fn check(authored: Phi3Source, cap: usize, positions: [i64; 6], label: &str, source_label: &str) {
    let f = &authored.scalar;
    let h = f.hidden;
    let kv = authored.kv;
    let d = 6;
    let bytes = authored.bytes();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("original.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let admission = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(root.path(), "original.gguf", "original.gguf")
        .unwrap()
        .admit_and_map(admission.clone(), || Ok(()))
        .unwrap();
    let sources = [source.clone()];
    let group = AdmittedGgufGroup::from_sources(&sources, 1, 65536, || Ok(())).unwrap();
    let index = &group.index().index;
    assert_eq!(
        gguf::resolve(&group, options(false, cap), None)
            .unwrap()
            .source_context(),
        19
    );
    let make = |embeds| {
        let built = gguf::build(&group, options(embeds, cap)).unwrap();
        assert_eq!(built.max_sequence_length, cap.min(19));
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
        let inactive = authored.inactive_sources(cap, embeds);
        let emitted = built
            .graph
            .initializers()
            .iter()
            .filter(|(_, weight)| matches!(weight, onnx_runtime_ir::WeightRef::Unresolved { .. }))
            .map(|(id, _)| built.graph.value(*id).name.clone().unwrap())
            .collect::<std::collections::BTreeSet<_>>();
        let expected = index
            .tensors
            .keys()
            .filter(|name| !inactive.contains(name))
            .cloned()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            emitted, expected,
            "{label}: actual source reads differ from original logical inventory minus inactive roles"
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
            .model_graph_with_keyed_weights(built.graph, group.keyed_files())
            .external_weight_mapping_admission(admission.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap()
    };
    let ids = [1i64, 3, 2, 5, 4, 2];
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
            if authored.inactive_sources(cap, embeds).contains(name) {
                assert!(
                    session
                        .initializer_store()
                        .named_initializer(name)
                        .is_none(),
                    "{label}: inactive original role {name} must not be emitted"
                );
                continue;
            }
            let store = session.initializer_store();
            let value = store.named_initializer(name).unwrap();
            let actual = store.external_mmap_provenance(value.weight()).unwrap();
            let expected = &index.tensors[name].storage;
            assert_eq!(
                actual,
                (source.mapping().identity(), expected.offset, expected.bytes),
                "{label}: exact original source owner/span {name}"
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
                    f.weights["token_embd.weight"][id as usize * h..(id as usize + 1) * h]
                        .iter()
                        .copied()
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
            let expected = authored.expected(&history, &positions[..end], cap, Phi3Wrong::None);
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
    let correct = authored.expected(&history, &positions, cap, Phi3Wrong::None);
    let mut controls = vec![
        ("swap_gate_up", Phi3Wrong::SwapGateUp),
        ("wrong_adjacent_pairs", Phi3Wrong::AdjacentPairs),
    ];
    if authored.factors.is_some() {
        controls.push(("wrong_bank", Phi3Wrong::OtherBank));
        controls.push(("omit_amplitude", Phi3Wrong::OmitAmplitude));
        if (cap > 8 && positions[5] < 8) || (cap <= 8 && positions[5] >= 8) {
            controls.push(("whole_prefill_position_clock", Phi3Wrong::PositionClock));
        }
    }
    for (control, wrong) in controls {
        let wrong = authored.expected(&history, &positions, cap, wrong);
        assert!(
            wrong.values().flatten().all(|v| v.is_finite()),
            "{control}: nonfinite cannot count as differentiation"
        );
        assert!(
            wrong["logits"]
                .iter()
                .zip(&correct["logits"])
                .any(|(a, e)| (a - e).abs() > 0.00015 * (1. + e.abs())),
            "{label}: authored fixture does not distinguish {control} at unchanged tolerance"
        );
    }
    if let Some(directory) = std::env::var_os("NXRT_PHI3_ORACLE_DIR") {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        let source_path = directory.join(format!("{source_label}.gguf"));
        if source_path.exists() {
            assert_eq!(
                std::fs::read(&source_path).unwrap(),
                source.bytes(),
                "same original source label cannot change between loaded policies"
            );
        } else {
            std::fs::write(&source_path, source.bytes()).unwrap();
        }
        std::fs::write(directory.join(format!("{label}-native.json")),serde_json::to_vec_pretty(&serde_json::json!({
            "source_sha256":source.digest().iter().map(|v|format!("{v:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"source_file":format!("{source_label}.gguf"),"ids":ids,"positions":positions,
            "policy":{"source_context":19,"effective_context":cap.min(19),"original_context":8,"rotary_width":authored.rotary,"selected_bank":authored.selected_bank(cap).unwrap_or("none"),"cos_sin_scale":authored.amplitude,"tied_head":authored.tied},
            "suites":suites,"HF_scope":"N/A: installed HF selects factors by position clock, not this configured load-capacity contract"
        })).unwrap()).unwrap();
    }
    assert_eq!(std::fs::read(path).unwrap(), bytes);
}

#[test]
fn phi3_original_context_selected_and_ordinary_sources_native_complete_arrays_and_owners() {
    for (cap, positions, label) in [
        (6, [0, 2, 4, 6, 8, 10], "partial-gqa-below-high"),
        (8, [0, 1, 2, 3, 4, 5], "partial-gqa-equal-low"),
        (12, [0, 1, 2, 3, 4, 5], "partial-gqa-above-low"),
    ] {
        check(Phi3Source::partial(), cap, positions, label, "S0");
    }
    check(
        Phi3Source::full(),
        12,
        [0, 2, 4, 6, 8, 10],
        "full-mha-above-high",
        "S1",
    );
    check(
        Phi3Source::ordinary(),
        6,
        [0, 2, 4, 6, 8, 10],
        "ordinary-partial-gqa-tied",
        "S2",
    );
}

fn cold_error(bytes: &[u8], cap: usize) -> String {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("original.gguf"), bytes).unwrap();
    let source = OpenedWeightSource::open_confined(root.path(), "original.gguf", "original.gguf")
        .unwrap()
        .admit_and_map(Arc::new(Mapping), || Ok(()))
        .unwrap();
    let sources = [source];
    let group = AdmittedGgufGroup::from_sources(&sources, 1, 65536, || Ok(())).unwrap();
    // No graph/session is constructed unless original semantic admission succeeds.
    let error = gguf::resolve(&group, options(false, cap), None)
        .err()
        .unwrap();
    assert_eq!(
        std::fs::read(root.path().join("original.gguf")).unwrap(),
        bytes
    );
    error.to_string()
}
fn raw_phi3(facts: &[oracle::Phi3Fact], tensors: &[oracle::Phi3Tensor]) -> Vec<u8> {
    oracle::phi3_container(facts, tensors)
}
#[test]
fn phi3_both_original_banks_and_semantic_failures_refuse_before_build_then_valid_source_retries() {
    // Same actual source group, distinct header-only inspection vs admitted resolve.
    for (cap, bad_long, selected) in [(6, true, "short"), (12, false, "long")] {
        let mut source = Phi3Source::partial();
        let (short, long) = source.factors.as_mut().unwrap();
        if bad_long {
            long[0] = f32::NAN;
        } else {
            short[0] = f32::NAN;
        }
        let bytes = source.bytes();
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("unselected-nan.gguf"), &bytes).unwrap();
        let admitted = OpenedWeightSource::open_confined(
            root.path(),
            "unselected-nan.gguf",
            "unselected-nan.gguf",
        )
        .unwrap()
        .admit_and_map(Arc::new(Mapping), || Ok(()))
        .unwrap();
        let sources = [admitted];
        let group = AdmittedGgufGroup::from_sources(&sources, 1, 65536, || Ok(())).unwrap();
        let inspection: gguf::HeaderInspection =
            gguf::inspect_headers(&group.index().index, options(false, cap), None).unwrap();
        assert_eq!(inspection.unvalidated_source_values().len(), 2);
        let logical = inspection
            .source_bindings()
            .iter()
            .map(|binding| binding.name.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        assert!(
            logical.contains("rope_factors_short.weight")
                && logical.contains("rope_factors_long.weight")
        );
        let pending = inspection
            .unvalidated_source_values()
            .iter()
            .map(|requirement| (requirement.original_key.as_str(), requirement.elements))
            .collect::<BTreeMap<_, _>>();
        assert_eq!(
            pending,
            BTreeMap::from([
                ("rope_factors_short.weight", 2usize),
                ("rope_factors_long.weight", 2)
            ])
        );
        assert_eq!(inspection.source_context(), 19);
        assert_eq!(inspection.max_sequence_length(), cap);
        let graph = inspection.graph();
        let emitted = graph
            .initializers()
            .iter()
            .filter(|(_, weight)| matches!(weight, onnx_runtime_ir::WeightRef::Unresolved { .. }))
            .filter_map(|(id, _)| graph.value(*id).name.as_deref())
            .filter(|name| name.starts_with("rope_factors_"))
            .collect::<std::collections::BTreeSet<_>>();
        let selected_key = format!("rope_factors_{selected}.weight");
        assert_eq!(
            emitted,
            std::collections::BTreeSet::from([selected_key.as_str()])
        );
        let error = gguf::resolve(&group, options(false, cap), None)
            .err()
            .unwrap()
            .to_string();
        let bad_key = if bad_long {
            "rope_factors_long.weight"
        } else {
            "rope_factors_short.weight"
        };
        assert!(
            error.contains(bad_key) && error.contains("finite and strictly positive"),
            "{error}"
        );
        assert_eq!(
            std::fs::read(root.path().join("unselected-nan.gguf")).unwrap(),
            bytes
        );
    }
    for cap in [6, 12] {
        for long in [false, true] {
            for value in [0., -1., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut source = Phi3Source::partial();
                let (short, long_values) = source.factors.as_mut().unwrap();
                if long {
                    long_values[0] = value;
                } else {
                    short[0] = value;
                }
                let error = cold_error(&source.bytes(), cap);
                let role = if long {
                    "rope_factors_long.weight"
                } else {
                    "rope_factors_short.weight"
                };
                assert!(
                    error.contains(role) && error.contains("finite and strictly positive"),
                    "{error}"
                );
            }
        }
    }
    let source = Phi3Source::partial();
    let original_facts = source.facts();
    let original_tensors = source.tensors();
    for (field, kind, value, reason) in [
        (
            "phi3.rope.dimension_count",
            4,
            5u32.to_le_bytes().to_vec(),
            "rotating prefix",
        ),
        (
            "phi3.rope.scaling.original_context_length",
            4,
            0u32.to_le_bytes().to_vec(),
            "training context",
        ),
        (
            "phi3.rope.scaling.original_context_length",
            4,
            20u32.to_le_bytes().to_vec(),
            "original_context=20 exceeds source_context=19",
        ),
        (
            "phi3.rope.scaling.attn_factor",
            6,
            0f32.to_le_bytes().to_vec(),
            "amplitude",
        ),
        (
            "phi3.rope.scaling.attn_factor",
            12,
            f64::MAX.to_le_bytes().to_vec(),
            "Float32 conversion",
        ),
        (
            "phi3.rope.scaling.type",
            8,
            oracle::phi3_string("su"),
            "SU is not a GGUF alias",
        ),
        (
            "phi3.attention.sliding_window",
            4,
            3u32.to_le_bytes().to_vec(),
            "cannot be silently disabled",
        ),
        (
            "phi3.attention.key_length",
            4,
            8u32.to_le_bytes().to_vec(),
            "actual key/value head width",
        ),
    ] {
        let mut facts = original_facts.clone();
        facts.retain(|fact| fact.0 != field);
        facts.push((field.into(), kind, value));
        let error = cold_error(&raw_phi3(&facts, &original_tensors), 6);
        assert!(error.contains(reason), "{field}: {error}");
    }
    let mut facts = original_facts.clone();
    facts.retain(|fact| fact.0 != "phi3.rope.scaling.original_context_length");
    assert!(
        cold_error(&raw_phi3(&facts, &original_tensors), 6)
            .contains("required metadata is missing")
    );
    for role in ["rope_factors_short.weight", "rope_factors_long.weight"] {
        let mut tensors = original_tensors.clone();
        tensors.retain(|tensor| tensor.0 != role);
        assert!(
            cold_error(&raw_phi3(&original_facts, &tensors), 6)
                .contains("both original factor banks")
        );
        let mut tensors = original_tensors.clone();
        let factor = tensors.iter_mut().find(|tensor| tensor.0 == role).unwrap();
        factor.2 = vec![1];
        factor.3.truncate(4);
        assert!(
            cold_error(&raw_phi3(&original_facts, &tensors), 6)
                .contains("one value per consuming pair")
        );
        let mut tensors = original_tensors.clone();
        let factor = tensors.iter_mut().find(|tensor| tensor.0 == role).unwrap();
        factor.1 = 1;
        factor.3 = [1f32, 2.]
            .into_iter()
            .flat_map(|v| half::f16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let error = cold_error(&raw_phi3(&original_facts, &tensors), 6);
        assert!(
            error.contains(role) && error.contains("plain F32"),
            "{error}"
        );
    }
    for (role, rows, reason) in [
        ("output.weight", 6, "complete vocabulary"),
        ("blk.0.ffn_up.weight", 79, "complete gate|up"),
    ] {
        let mut tensors = original_tensors.clone();
        let tensor = tensors.iter_mut().find(|tensor| tensor.0 == role).unwrap();
        tensor.2 = vec![rows, 24];
        tensor.3.truncate(rows as usize * 24 * 4);
        assert!(cold_error(&raw_phi3(&original_facts, &tensors), 6).contains(reason));
    }
    let mut tensors = original_tensors.clone();
    tensors.push((
        "blk.0.attn_q.weight".into(),
        0,
        vec![24, 24],
        vec![0; 24 * 24 * 4],
    ));
    assert!(cold_error(&raw_phi3(&original_facts, &tensors), 6).contains("coexist"));
    let mut separate = original_tensors.clone();
    separate.retain(|tensor| !tensor.0.contains(".attn_qkv.weight"));
    for layer in 0..2 {
        for (role, rows) in [("q", 24usize), ("k", 12), ("v", 12)] {
            let name = format!("blk.{layer}.attn_{role}.weight");
            separate.push((
                name.clone(),
                0,
                vec![rows as u64, 24],
                source.scalar.weights[&name]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ));
        }
    }
    assert!(
        cold_error(&raw_phi3(&original_facts, &separate), 6)
            .contains("requires original contiguous fused")
    );
    let ordinary = Phi3Source::ordinary();
    let mut invalid_original = ordinary.facts();
    invalid_original.retain(|fact| fact.0 != "phi3.rope.scaling.original_context_length");
    invalid_original.push((
        "phi3.rope.scaling.original_context_length".into(),
        4,
        20u32.to_le_bytes().to_vec(),
    ));
    assert!(
        cold_error(&raw_phi3(&invalid_original, &ordinary.tensors()), 6)
            .contains("original_context=20 exceeds source_context=19")
    );
    // Real Native healthy retry also checks canonical absent-amplitude default1.
    let source = Phi3Source::ordinary();
    let mut facts = source.facts();
    facts.retain(|fact| fact.0 != "phi3.rope.scaling.attn_factor");
    let bytes = raw_phi3(&facts, &source.tensors());
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("valid.gguf"), &bytes).unwrap();
    let admission = Arc::new(Mapping);
    let admitted = OpenedWeightSource::open_confined(root.path(), "valid.gguf", "valid.gguf")
        .unwrap()
        .admit_and_map(admission.clone(), || Ok(()))
        .unwrap();
    let sources = [admitted];
    let group = AdmittedGgufGroup::from_sources(&sources, 1, 65536, || Ok(())).unwrap();
    let built = gguf::build(&group, options(false, 6)).unwrap();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(built.graph, group.keyed_files())
        .external_weight_mapping_admission(admission)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let token = Tensor::from_i64(&[1, 1], &[1]).unwrap();
    let pos = Tensor::from_i64(&[1, 1], &[0]).unwrap();
    let empty = Tensor::zeros(DataType::Float32, vec![1, 2, 0, 6]).unwrap();
    let actual = session
        .run(&[
            ("input_ids", &token),
            ("position_ids", &pos),
            ("past_key_values.0.key", &empty),
            ("past_key_values.0.value", &empty),
            ("past_key_values.1.key", &empty),
            ("past_key_values.1.value", &empty),
        ])
        .unwrap();
    let expected = source.expected(&[1], &[0], 6, Phi3Wrong::None);
    assert_eq!(actual.len(), expected.len());
    assert_eq!(session.outputs().len(), expected.len());
    for (port, value) in session.outputs().iter().zip(actual) {
        near(&value.to_vec_f32(), &expected[&port.name], &port.name);
    }
    assert_eq!(
        std::fs::read(root.path().join("valid.gguf")).unwrap(),
        bytes
    );
}

#[test]
fn phi3_nonbinding_window_matches_full_causal_source_capacity_not_load_cap() {
    let authored = Phi3Source::full();
    let original = authored.bytes();
    let ids = (0..19)
        .map(|i| [1usize, 3, 2, 5, 4, 2][i % 6])
        .collect::<Vec<_>>();
    let positions = (0..19).map(|v| v as i64).collect::<Vec<_>>();
    let expected = authored.expected(&ids, &positions, 19, Phi3Wrong::None);
    let run = |bytes: &[u8]| {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("original.gguf");
        std::fs::write(&path, bytes).unwrap();
        let admission = Arc::new(Mapping);
        let source =
            OpenedWeightSource::open_confined(root.path(), "original.gguf", "original.gguf")
                .unwrap()
                .admit_and_map(admission.clone(), || Ok(()))
                .unwrap();
        let sources = [source.clone()];
        let group = AdmittedGgufGroup::from_sources(&sources, 1, 65536, || Ok(())).unwrap();
        let built = gguf::build(&group, options(false, 19)).unwrap();
        assert_eq!(built.max_sequence_length, 19);
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(built.graph, group.keyed_files())
            .external_weight_mapping_admission(admission.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let inactive = authored.inactive_sources(19, false);
        for (name, tensor) in &group.index().index.tensors {
            if inactive.contains(name) {
                assert!(
                    session
                        .initializer_store()
                        .named_initializer(name)
                        .is_none()
                );
            } else {
                let store = session.initializer_store();
                let value = store.named_initializer(name).unwrap();
                assert_eq!(
                    store.external_mmap_provenance(value.weight()).unwrap(),
                    (
                        source.mapping().identity(),
                        tensor.storage.offset,
                        tensor.storage.bytes
                    )
                );
            }
        }
        let token =
            Tensor::from_i64(&[1, 19], &ids.iter().map(|v| *v as i64).collect::<Vec<_>>()).unwrap();
        let pos = Tensor::from_i64(&[1, 19], &positions).unwrap();
        let mut past = BTreeMap::new();
        for l in 0..authored.scalar.head_dims.len() {
            for kind in ["key", "value"] {
                past.insert(
                    format!("past_key_values.{l}.{kind}"),
                    Tensor::zeros(
                        DataType::Float32,
                        vec![1, authored.kv, 0, authored.scalar.head_dims[l]],
                    )
                    .unwrap(),
                );
            }
        }
        let mut inputs = vec![("input_ids", &token), ("position_ids", &pos)];
        inputs.extend(past.iter().map(|(name, value)| (name.as_str(), value)));
        let names = session
            .outputs()
            .iter()
            .map(|p| p.name.clone())
            .collect::<Vec<_>>();
        let actual = names
            .into_iter()
            .zip(session.run(&inputs).unwrap())
            .collect::<BTreeMap<_, _>>();
        assert_eq!(actual.len(), 6);
        assert_eq!(
            actual.keys().collect::<Vec<_>>(),
            expected.keys().collect::<Vec<_>>()
        );
        let observed = actual
            .into_iter()
            .map(|(name, value)| {
                assert_eq!(value.dtype, DataType::Float32);
                let shape = if name == "logits" {
                    vec![1, 19, authored.scalar.vocab]
                } else if name == "last_hidden_state" {
                    vec![1, 19, authored.scalar.hidden]
                } else {
                    vec![1, authored.kv, 19, authored.scalar.head_dims[0]]
                };
                assert_eq!(value.shape, shape);
                let values = value.to_vec_f32();
                near(&values, &expected[&name], &name);
                (name, values)
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(std::fs::read(path).unwrap(), bytes);
        observed
    };
    let baseline = run(&original);
    for window in [0u32, 19, 38] {
        let mut facts = authored.facts();
        facts.push((
            "phi3.attention.sliding_window".into(),
            4,
            window.to_le_bytes().to_vec(),
        ));
        let bytes = oracle::phi3_container(&facts, &authored.tensors());
        let actual = run(&bytes);
        for (name, values) in actual {
            near(
                &values,
                &baseline[&name],
                &format!("window{window} original full causal {name}"),
            );
        }
    }
    for window in [1u32, 18] {
        let mut facts = authored.facts();
        facts.push((
            "phi3.attention.sliding_window".into(),
            4,
            window.to_le_bytes().to_vec(),
        ));
        let bytes = oracle::phi3_container(&facts, &authored.tensors());
        let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
        for cap in [6, 19] {
            let error = gguf::inspect_headers(&index, options(false, cap), None)
                .err()
                .unwrap();
            let text = error.to_string();
            assert!(
                text.contains(&format!("window={window}")) && text.contains("source_context=19"),
                "{text}"
            );
        }
    }
    // Source-intrinsic refusal cannot poison a later complete mapped load.
    let healthy = run(&original);
    for (name, values) in healthy {
        near(&values, &baseline[&name], &name);
    }
}
