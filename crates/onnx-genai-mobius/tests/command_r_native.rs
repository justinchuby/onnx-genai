//! Original command-r GGUF, independent centered LayerNorm scalar and actual Native arrays.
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
        "/tests/support/command_r_conditioning.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/command_r_source.rs"
    ));
}
use oracle::{CommandRSource, CommandRSpec};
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
        max_layers: 128,
        max_tensors: 4096,
        max_nodes: 100000,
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
fn check(authored: CommandRSource, fused: bool, factor: f32, label: &str) {
    let f = &authored.canonical;
    let h = f.hidden;
    let kv = f.kv_heads;
    let d = f.head_dims[0];
    let layers = f.head_dims.len();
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
        let built = gguf::build(&admitted_group, options(embeds))
            .unwrap_or_else(|error| panic!("{label} embeds={embeds} build: {error}"));
        assert_eq!(built.max_sequence_length, 6);
        assert_eq!(built.graph.opset_imports().get(""), Some(&29));
        let actual_sources = built
            .graph
            .initializers()
            .iter()
            .filter(|(_, weight)| matches!(weight, onnx_runtime_ir::WeightRef::Unresolved { .. }))
            .map(|(id, _)| built.graph.value(*id).name.clone().unwrap())
            .collect::<std::collections::BTreeSet<_>>();
        let expected_sources = index
            .tensors
            .keys()
            .cloned()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            actual_sources, expected_sources,
            "all original parameters including the tied token/output table remain active"
        );
        assert_eq!(built.source_bindings.len(), index.tensors.len());
        assert!(
            built
                .source_bindings
                .iter()
                .all(|binding| !binding.name.contains("ffn_norm")),
            "shared input norm has no separate original FFN gamma"
        );
        assert_eq!(
            built
                .graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "Clip")
                .count(),
            0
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
        let actual_cache_ordinals = built
            .decoder
            .state_groups
            .iter()
            .flat_map(|g| &g.ports)
            .map(|p| p.layer.expect("actual typed source ordinal"))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        assert_eq!(actual_cache_ordinals, (0..layers).collect::<Vec<_>>());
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
        (session, actual_cache_ordinals)
    };
    let ids = [1i64, 3, 2, 5, 4, 2];
    let positions = [0i64, 2, 4, 6, 8, 10];
    let mut suites = vec![];
    let mut observed_cache_ordinals = None;
    for (chunks, embeds) in [
        (vec![6], false),
        (vec![5, 1], false),
        (vec![2, 1, 2, 1], false),
        (vec![1, 1, 1, 1, 1, 1], false),
        (vec![2, 1, 2, 1], true),
    ] {
        let (mut session, ordinals) = make(embeds);
        if let Some(prior) = &observed_cache_ordinals {
            assert_eq!(prior, &ordinals);
        } else {
            observed_cache_ordinals = Some(ordinals);
        }
        for name in index.tensors.keys() {
            // The original tied table remains active even for InputsEmbeds.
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
            let actual = names
                .into_iter()
                .zip(session.run(&inputs).unwrap_or_else(|error|panic!("{label} chunks={chunks:?} embeds={embeds} start={start} count={count} Native: {error}")))
                .collect::<BTreeMap<_, _>>();
            let history = ids[..end].iter().map(|&id| id as usize).collect::<Vec<_>>();
            let expected = f.reference_positions(&history, &positions[..end], factor, 1);
            assert_eq!(actual.len(), expected.len());
            let mut observed = BTreeMap::new();
            for (name, value) in &actual {
                assert_eq!(
                    value.dtype,
                    DataType::Float32,
                    "{label} chunks={chunks:?} embeds={embeds} {name}"
                );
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
                assert_eq!(
                    value.shape, shape,
                    "{label} chunks={chunks:?} embeds={embeds} {name}"
                );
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
    for (control, wrong, wrong_factor) in authored.controls(factor) {
        let wrong = wrong.reference_positions(&history, &positions, wrong_factor, 1);
        assert!(
            wrong.values().flatten().all(|v| v.is_finite()),
            "{label}: {control} nonfinite"
        );
        let output_names = if matches!(
            control,
            "flattened_qk_norm" | "shared_head_gamma" | "drop_qk_gamma"
        ) {
            (0..layers)
                .map(|l| format!("present.{l}.key"))
                .collect::<Vec<_>>()
        } else {
            vec!["logits".into()]
        };
        assert!(
            output_names.iter().any(|name| wrong[name]
                .iter()
                .zip(&correct[name])
                .any(|(a, e)| (a - e).abs() > 0.00015 * (1. + e.abs()))),
            "{label}: fixture does not distinguish {control} at fixed tolerance on {output_names:?}"
        );
        if matches!(control, "zero_scale_not_identity" | "ignore_logit_scale") {
            for (name, values) in &correct {
                if name != "logits" {
                    assert_eq!(
                        &wrong[name], values,
                        "logit gain must not scale hidden/KV: {control} {name}"
                    );
                }
            }
        }
    }
    if !label.is_empty()
        && let Some(directory) = std::env::var_os("NXRT_COMMAND_R_ORACLE_DIR")
    {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join(format!("{label}.gguf")), source.bytes()).unwrap();
        std::fs::write(directory.join(format!("{label}-native.json")),serde_json::to_vec_pretty(&serde_json::json!({"source_sha256":source.digest().iter().map(|v|format!("{v:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"cache_source_ordinals":observed_cache_ordinals,"ids":ids,"positions":positions,"suites":suites,"HF_scope":"N/A: actual command-r HF/custom compatibility is unverified; original canonical GGUF mathematics only"})).unwrap()).unwrap();
    }
    assert_eq!(std::fs::read(path).unwrap(), bytes);
}
#[test]
fn command_r_original_shared_layernorm_logit_gain_qknorm64_full_arrays_cache_embeddings_and_owners()
{
    for (source, fused, factor, label) in CommandRSource::cohorts() {
        check(source, fused, factor, label);
    }
}
#[test]
fn command_r_original_shared_norm_qk_pairs_geometry_gain_and_unknown_facts_refuse_then_mapped_retry()
 {
    use onnx_runtime_loader::GgufMetadataValue as M;
    let source = CommandRSource::new(CommandRSpec {
        hidden: 24,
        kv: 4,
        ff: 37,
        layers: 2,
        rotary: 6,
        bias: false,
        qk_norm: false,
        defaults: true,
        logit_scale: Some(0.),
    });
    let raw = source.bytes(false, 1.);
    let mut index = onnx_runtime_loader::gguf_index(&raw, raw.len() as u64).unwrap();
    // Absent and signed/underflow zero are the same source sentinel, never generic zero gain.
    fn logit_operator(inspection: &gguf::HeaderInspection) -> &str {
        let g = inspection.graph();
        let id = g
            .outputs()
            .iter()
            .find(|id| g.value(**id).name.as_deref() == Some("logits"))
            .unwrap();
        g.node(g.value(*id).producer().unwrap()).op_type.as_str()
    }
    let baseline = gguf::inspect_headers(&index, options(false), None).unwrap();
    assert_eq!(
        logit_operator(&baseline),
        "Gemm",
        "source zero preserves the unscaled projection"
    );
    let old = index.metadata.remove("command-r.logit_scale").unwrap();
    let absent = gguf::inspect_headers(&index, options(false), None).unwrap();
    assert_eq!(baseline.graph().num_nodes(), absent.graph().num_nodes());
    assert_eq!(logit_operator(&absent), "Gemm");
    index.metadata.insert("command-r.logit_scale", old);
    for (key, value, diagnostic) in [
        ("command-r.rope.dimension_count", M::Uint32(3), "rotary"),
        ("command-r.rope.dimension_count", M::Uint32(0), "rotary"),
        ("command-r.rope.dimension_count", M::Uint32(8), "rotary"),
        ("command-r.attention.key_length", M::Uint32(8), "head width"),
        (
            "command-r.feed_forward_length",
            M::Uint32(74),
            "feed-forward",
        ),
        ("command-r.attention.head_count_kv", M::Uint32(3), "query"),
        (
            "command-r.rope.scaling.type",
            M::String("dynamic"),
            "scaling",
        ),
        (
            "command-r.attention.sliding_window",
            M::Uint32(8),
            "sliding_window",
        ),
        (
            "command-r.attention.layer_norm_epsilon",
            M::Bool(true),
            "epsilon",
        ),
        (
            "command-r.attention.layer_norm_epsilon",
            M::Float32(0.),
            "epsilon",
        ),
        (
            "command-r.attention.layer_norm_epsilon",
            M::Float64(f64::MAX),
            "epsilon",
        ),
        ("command-r.logit_scale", M::Bool(true), "logit_scale"),
        ("command-r.logit_scale", M::Float64(f64::MAX), "logit_scale"),
        ("command-r.logit_scale", M::Float64(f64::NAN), "logit_scale"),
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
    for value in [M::Float32(-0.), M::Float64(1e-300)] {
        index.metadata.insert("command-r.logit_scale", value);
        let inspected = gguf::inspect_headers(&index, options(false), None).unwrap();
        assert_eq!(inspected.graph().num_nodes(), baseline.graph().num_nodes());
        assert_eq!(logit_operator(&inspected), "Gemm");
    }
    for value in [M::Int32(-2), M::Uint32(2), M::Float64(-0.625)] {
        index.metadata.insert("command-r.logit_scale", value);
        let inspected = gguf::inspect_headers(&index, options(false), None).unwrap();
        assert_eq!(
            logit_operator(&inspected),
            "Mul",
            "nonzero signed/numeric source scale must remain a real multiplier"
        );
    }
    for name in ["output_norm.weight", "blk.0.attn_norm.weight"] {
        let original = index.tensors.remove(name).unwrap();
        let error = gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(name), "{error}");
        index.tensors.insert(name.into(), original);
    }
    for name in [
        "output.weight",
        "output_norm.bias",
        "blk.0.attn_norm.bias",
        "blk.1.ffn_norm.weight",
        "blk.0.ffn_down.bias",
    ] {
        let mut wrong = CommandRSource::new(CommandRSpec {
            hidden: 24,
            kv: 4,
            ff: 37,
            layers: 2,
            rotary: 6,
            bias: false,
            qk_norm: false,
            defaults: true,
            logit_scale: Some(0.),
        });
        let (shape, data) = if name == "output.weight" {
            (
                vec![7, 24],
                wrong.canonical.weights["token_embd.weight"]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            )
        } else {
            (vec![24], vec![0; 24 * 4])
        };
        wrong.canonical.wire.push((name.into(), 0, shape, data));
        let bytes = wrong.bytes(false, 1.);
        let i = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
        let error = gguf::inspect_headers(&i, options(false), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(name), "{error}");
    }
    let mixed = CommandRSource::new(CommandRSpec {
        hidden: 32,
        kv: 2,
        ff: 43,
        layers: 2,
        rotary: 4,
        bias: true,
        qk_norm: false,
        defaults: false,
        logit_scale: Some(-0.625),
    });
    let bytes = mixed.bytes_with_extra_tensor_for_refusal(
        true,
        2.,
        (
            "blk.0.attn_q.bias".into(),
            0,
            vec![32],
            mixed.canonical.weights["blk.0.attn_q.bias"]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
    );
    let malformed = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    let error = gguf::inspect_headers(&malformed, options(false), None)
        .err()
        .unwrap();
    assert!(
        error
            .to_string()
            .contains("partial or overlapping fused/separate QKV biases"),
        "{error}"
    );
    let paired = CommandRSource::new(CommandRSpec {
        hidden: 8,
        kv: 2,
        ff: 17,
        layers: 64,
        rotary: 2,
        bias: true,
        qk_norm: true,
        defaults: false,
        logit_scale: Some(1.5),
    });
    let raw = paired.bytes(false, 1.);
    let mut i = onnx_runtime_loader::gguf_index(&raw, raw.len() as u64).unwrap();
    let key = i.tensors.remove("blk.1.attn_k_norm.weight").unwrap();
    let error = gguf::inspect_headers(&i, options(false), None)
        .err()
        .unwrap();
    assert!(error.to_string().contains("incomplete Q/K"), "{error}");
    i.tensors.insert("blk.1.attn_k_norm.weight".into(), key);
    let q = i.tensors.remove("blk.1.attn_q_norm.weight").unwrap();
    let k = i.tensors.remove("blk.1.attn_k_norm.weight").unwrap();
    let error = gguf::inspect_headers(&i, options(false), None)
        .err()
        .unwrap();
    assert!(error.to_string().contains("mixed Q/K"), "{error}");
    i.tensors.insert("blk.1.attn_q_norm.weight".into(), q);
    i.tensors.insert("blk.1.attn_k_norm.weight".into(), k);
    let mut wrong = CommandRSource::new(CommandRSpec {
        hidden: 8,
        kv: 2,
        ff: 17,
        layers: 64,
        rotary: 2,
        bias: true,
        qk_norm: true,
        defaults: false,
        logit_scale: Some(1.5),
    });
    wrong
        .canonical
        .wire
        .iter_mut()
        .find(|t| t.0 == "blk.0.attn_q_norm.weight")
        .unwrap()
        .2 = vec![2, 4];
    let malformed = wrong.bytes(false, 1.);
    let malformed = onnx_runtime_loader::gguf_index(&malformed, malformed.len() as u64).unwrap();
    let error = gguf::inspect_headers(&malformed, options(false), None)
        .err()
        .unwrap();
    assert!(error.to_string().contains("per-head axes"), "{error}");
    assert!(gguf::inspect_headers(&i, options(false), None).is_ok());
    check(
        CommandRSource::new(CommandRSpec {
            hidden: 24,
            kv: 4,
            ff: 37,
            layers: 2,
            rotary: 6,
            bias: false,
            qk_norm: false,
            defaults: true,
            logit_scale: Some(0.),
        }),
        false,
        1.,
        "",
    );
}

// This test builds original source artifacts and proves their authored conditioning;
// it never creates an inference session or observes a Native forward.
#[test]
fn command_r_original_sources_roundtrip_and_qk_conditioning_proof() {
    fn roundtrip(
        authored: &CommandRSource,
        fused: bool,
        factor: f32,
        label: &str,
    ) -> (Vec<u8>, serde_json::Value) {
        let bytes = authored.bytes(fused, factor);
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("original.gguf"), &bytes).unwrap();
        let source = OpenedWeightSource::open_confined(root.path(), "original.gguf", label)
            .unwrap()
            .admit_and_map(Arc::new(Mapping), || Ok(()))
            .unwrap();
        assert_eq!(source.bytes(), bytes, "{label} mapped original bytes");
        let index = source.gguf_index().unwrap();
        let mut expected_wire = authored.canonical.wire.clone();
        if fused {
            let f = &authored.canonical;
            for layer in 0..f.head_dims.len() {
                for suffix in ["weight", "bias"] {
                    if suffix == "bias" && !authored.bias {
                        continue;
                    }
                    let mut payload = Vec::new();
                    for role in ["q", "k", "v"] {
                        let name = format!("blk.{layer}.attn_{role}.{suffix}");
                        for value in &f.weights[&name] {
                            payload.extend_from_slice(&value.to_le_bytes());
                        }
                        expected_wire.retain(|tensor| tensor.0 != name);
                    }
                    let rows = (f.query_heads.unwrap() + 2 * f.kv_heads) * f.head_dims[layer];
                    let shape = if suffix == "weight" {
                        vec![rows as u64, f.hidden as u64]
                    } else {
                        vec![rows as u64]
                    };
                    expected_wire.push((
                        format!("blk.{layer}.attn_qkv.{suffix}"),
                        0,
                        shape,
                        payload,
                    ));
                }
            }
        }
        let names = expected_wire
            .iter()
            .map(|t| t.0.clone())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            index
                .tensors
                .keys()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            names,
            "{label} original tensor inventory"
        );
        let mut inventory = Vec::new();
        for (name, kind, shape, payload) in &expected_wire {
            assert_eq!(*kind, 0, "{label} {name} original F32 wire");
            let tensor = &index.tensors[name].storage;
            assert_eq!(tensor.dtype, DataType::Float32, "{label} {name} dtype");
            assert_eq!(
                tensor.shape,
                shape.iter().map(|v| *v as usize).collect::<Vec<_>>(),
                "{label} {name} logical shape"
            );
            assert_eq!(
                &source.bytes()[tensor.offset..tensor.offset + tensor.bytes],
                payload,
                "{label} {name} exact payload"
            );
            inventory.push(serde_json::json!({"name":name,"shape":tensor.shape,"dtype":1,"offset":tensor.offset,"bytes":tensor.bytes}));
        }
        let group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
            std::slice::from_ref(&source),
            1,
            bytes.len(),
            || Ok(()),
        )
        .unwrap();
        assert_eq!(
            gguf::resolve(&group, options(false), None)
                .unwrap()
                .source_context(),
            19
        );
        let mut cache_ordinals = Vec::new();
        for embeds in [false, true] {
            let built = gguf::build(&group, options(embeds))
                .unwrap_or_else(|e| panic!("{label} source-only build embeds={embeds}: {e}"));
            let unresolved = built
                .graph
                .initializers()
                .iter()
                .filter(|(_, w)| matches!(w, onnx_runtime_ir::WeightRef::Unresolved { .. }))
                .map(|(id, _)| built.graph.value(*id).name.clone().unwrap())
                .collect::<std::collections::BTreeSet<_>>();
            assert_eq!(
                unresolved, names,
                "{label} original unresolved source roles embeds={embeds}"
            );
            assert_eq!(
                built
                    .source_bindings
                    .iter()
                    .map(|b| b.name.clone())
                    .collect::<std::collections::BTreeSet<_>>(),
                names,
                "{label} complete source bindings"
            );
            cache_ordinals = built
                .decoder
                .state_groups
                .iter()
                .flat_map(|g| &g.ports)
                .map(|p| p.layer.expect("actual source cache ordinal"))
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            assert_eq!(
                cache_ordinals,
                (0..authored.canonical.head_dims.len()).collect::<Vec<_>>(),
                "{label} actual cache ports"
            );
        }
        let report = serde_json::json!({"label":label,"source_sha256":source.digest().iter().map(|b|format!("{b:02x}")).collect::<String>(),
            "source_bytes":bytes.len(),"cache_source_ordinals":cache_ordinals,"tensor_inventory":inventory,
            "status":"source-only mapped payload roundtrip and cold builds; no session or forward"});
        (bytes, report)
    }
    fn write_new(path: &Path, bytes: &[u8]) {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .unwrap_or_else(|e| {
                panic!("create fresh source-proof artifact {}: {e}", path.display())
            });
        file.write_all(bytes)
            .unwrap_or_else(|e| panic!("write source-proof artifact {}: {e}", path.display()));
    }
    let mut invalid = CommandRSource::original_cohorts()
        .pop()
        .unwrap()
        .0
        .canonical;
    invalid.weights.remove("blk.63.attn_k.bias");
    let before_wire = invalid.wire.clone();
    let before_weights = invalid.weights.clone();
    let error = oracle::condition_two_feature_qk_biases(&mut invalid)
        .err()
        .expect("missing original bias must refuse before mutation");
    assert!(
        error.contains("blk.63.attn_k.bias"),
        "actual missing original source role: {error}"
    );
    assert_eq!(
        invalid.wire, before_wire,
        "failed source proof must preserve every original wire payload"
    );
    assert_eq!(
        invalid.weights, before_weights,
        "failed source proof must preserve every scalar source value"
    );
    let mut records = Vec::new();
    let mut artifacts = Vec::new();
    for (mut source, fused, factor, old_label) in CommandRSource::original_cohorts() {
        let original_wire = source.canonical.wire.clone();
        let original_weights = source.canonical.weights.clone();
        let (old_bytes, old_report) = roundtrip(&source, fused, factor, old_label);
        let original_sha = match old_label {
            "command-r-mha-shared-zero-scale" => {
                "cacee223c9321162ffc6554b276b5596fadd2394bcca0e65cc410217942ef47a"
            }
            "command-r-gqa-fused-biased-signed-scale" => {
                "307e9959004442de1164df3c0ef3ca42546b3e7df6ba2a03ecf883bdf751ecc3"
            }
            "command-r-qknorm64-tied-positive-scale" => {
                "38766eabd201591baafa8485906483e3fa8f371e028fd8506189d0bd3603e635"
            }
            _ => panic!("unrecognized authored source label {old_label}"),
        };
        assert_eq!(
            old_report["source_sha256"].as_str(),
            Some(original_sha),
            "{old_label} immutable original-source hash"
        );

        let conditioning = if source.canonical.qk_layer_norm.is_some() {
            Some(
                oracle::condition_two_feature_qk_biases(&mut source.canonical)
                    .unwrap_or_else(|e| panic!("{old_label} analytic conditioning: {e}"))
                    .json(),
            )
        } else {
            None
        };
        let label = if conditioning.is_some() {
            "command-r-qknorm64-conditioned-tied-positive-scale"
        } else {
            old_label
        };
        assert_eq!(source.canonical.wire.len(), original_wire.len());
        let mut changed = std::collections::BTreeSet::new();
        for (before, after) in original_wire.iter().zip(&source.canonical.wire) {
            assert_eq!(
                (&before.0, before.1, &before.2),
                (&after.0, after.1, &after.2),
                "{label} original role/dtype/shape unchanged"
            );
            if before.3 != after.3 {
                assert!(
                    conditioning.is_some()
                        && (before.0.ends_with(".attn_q.bias")
                            || before.0.ends_with(".attn_k.bias")),
                    "{label} unexpected changed role {}",
                    before.0
                );
                changed.insert(before.0.clone());
            } else {
                assert_eq!(
                    source.canonical.weights[&before.0], original_weights[&before.0],
                    "{label} unchanged scalar role {}",
                    before.0
                );
            }
        }
        if conditioning.is_some() {
            let expected = (0..source.canonical.head_dims.len())
                .flat_map(|l| {
                    [
                        format!("blk.{l}.attn_q.bias"),
                        format!("blk.{l}.attn_k.bias"),
                    ]
                })
                .collect::<std::collections::BTreeSet<_>>();
            assert_eq!(
                changed, expected,
                "every original Q/K bias alone is conditioned"
            );
        } else {
            assert!(changed.is_empty());
        }
        let (new_bytes, new_report) = roundtrip(&source, fused, factor, label);
        assert_eq!(
            old_bytes.len(),
            new_bytes.len(),
            "{label} original container extent"
        );
        let allowed_ranges = old_report["tensor_inventory"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| changed.contains(row["name"].as_str().unwrap()))
            .map(|row| {
                let start = row["offset"].as_u64().unwrap() as usize;
                start..start + row["bytes"].as_u64().unwrap() as usize
            })
            .collect::<Vec<_>>();
        for (offset, (before, after)) in old_bytes.iter().zip(&new_bytes).enumerate() {
            assert!(
                before == after || allowed_ranges.iter().any(|range| range.contains(&offset)),
                "{label} unexpected header/metadata/non-QK-payload byte change at {offset}"
            );
        }
        if conditioning.is_none() {
            assert_eq!(old_bytes, new_bytes, "{label} A/B original bytes unchanged");
        }
        let active = CommandRSource::cohorts()
            .into_iter()
            .find(|c| c.3 == label)
            .expect("active cohort label");
        assert_eq!(
            active.0.bytes(active.1, active.2),
            new_bytes,
            "{label} exported candidate equals active numerical-test source"
        );
        records.push(serde_json::json!({"original":old_report,"candidate":new_report,"conditioning":conditioning,"changed_roles":changed,
            "original_path":format!("original/{old_label}.gguf"),"candidate_path":format!("candidate/{label}.gguf"),"proof_path":format!("candidate/{label}.proof.json")}));
        artifacts.push((format!("original/{old_label}.gguf"), old_bytes));
        artifacts.push((format!("candidate/{label}.gguf"), new_bytes));
        artifacts.push((
            format!("candidate/{label}.proof.json"),
            serde_json::to_vec_pretty(records.last().unwrap()).unwrap(),
        ));
    }
    assert_eq!(records.len(), 3, "all three source cohorts always proved");
    if let Some(directory) = std::env::var_os("NXRT_COMMAND_R_SOURCE_PROOF_DIR") {
        let path = std::path::PathBuf::from(directory);
        assert!(
            path.is_absolute() && path.parent() == Some(Path::new("/private/tmp")),
            "NXRT_COMMAND_R_SOURCE_PROOF_DIR={} must be a fresh direct child of /private/tmp",
            path.display()
        );
        std::fs::create_dir(&path).unwrap_or_else(|e| {
            panic!(
                "create fresh source-proof directory {} (never reuse old observations): {e}",
                path.display()
            )
        });
        std::fs::create_dir(path.join("original")).unwrap();
        std::fs::create_dir(path.join("candidate")).unwrap();
        for (name, bytes) in artifacts {
            write_new(&path.join(name), &bytes);
        }
        write_new(&path.join("source-proof.json"),&serde_json::to_vec_pretty(&serde_json::json!({"status":"source generation and analytic proof only; independent payload verification and NP selfchecks required before Native","cohorts":records})).unwrap());
    }
}
