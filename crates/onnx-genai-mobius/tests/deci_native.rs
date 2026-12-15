//! Original DECI sparse schedules, independent branch-table scalar and actual Native arrays.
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
        "/tests/support/deci_source.rs"
    ));
}
use oracle::DeciSource;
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
// Propagate the unchanged F32 arithmetic error interval through the actual
// RNE storage quantizer. No independent expected value comes from Native.
fn storage_interval_matches(actual: f32, precast_reference: f32, dtype: DataType) -> bool {
    if !actual.is_finite() || !precast_reference.is_finite() {
        return false;
    }
    let cast = |v: f32| match dtype {
        DataType::Float16 => half::f16::from_f32(v).to_f32(),
        DataType::BFloat16 => half::bf16::from_f32(v).to_f32(),
        _ => f32::NAN,
    };
    let epsilon = 0.00015 * (1. + precast_reference.abs());
    let lower_input = precast_reference - epsilon;
    let upper_input = precast_reference + epsilon;
    let lower = cast(lower_input);
    let upper = cast(upper_input);
    // A wholly positive interval can produce +0, never -0, and conversely.
    let zero_sign_allowed = actual != 0.
        || if actual.is_sign_negative() {
            lower_input.is_sign_negative()
        } else {
            !upper_input.is_sign_negative()
        };
    zero_sign_allowed
        && actual.to_bits() == cast(actual).to_bits()
        && actual >= lower
        && actual <= upper
}
fn check_storage_interval_guards() {
    assert!(storage_interval_matches(
        half::f16::from_f32(0.37402344).to_f32(),
        0.3741456,
        DataType::Float16
    ));
    assert!(!storage_interval_matches(
        half::f16::from_f32(0.376).to_f32(),
        0.3741456,
        DataType::Float16
    ));
    assert!(storage_interval_matches(
        1.,
        1. + 2f32.powi(-8) + f32::EPSILON,
        DataType::BFloat16
    ));
    assert!(!storage_interval_matches(
        1.03125,
        1. + 2f32.powi(-8),
        DataType::BFloat16
    ));
    for dtype in [DataType::Float16, DataType::BFloat16] {
        assert!(storage_interval_matches(0., 0., dtype));
        assert!(storage_interval_matches(-0., 0., dtype));
        assert!(!storage_interval_matches(0.01, 0., dtype));
        assert!(!storage_interval_matches(f32::NAN, 0., dtype));
        assert!(!storage_interval_matches(0., f32::NAN, dtype));
        assert!(!storage_interval_matches(f32::INFINITY, 0., dtype));
    }
    assert!(storage_interval_matches(0., 0.000150025, DataType::Float16));
    assert!(!storage_interval_matches(
        -0.,
        0.000150025,
        DataType::Float16
    ));
    assert!(storage_interval_matches(
        -0.,
        -0.000150025,
        DataType::Float16
    ));
    assert!(!storage_interval_matches(
        0.,
        -0.000150025,
        DataType::Float16
    ));
    assert!(storage_interval_matches(
        half::f16::MAX.to_f32(),
        half::f16::MAX.to_f32(),
        DataType::Float16
    ));
    assert!(!storage_interval_matches(
        half::f16::MAX.to_f32(),
        65540.,
        DataType::Float16
    ));
    assert!(storage_interval_matches(
        half::bf16::MAX.to_f32(),
        half::bf16::MAX.to_f32(),
        DataType::BFloat16
    ));
    assert_eq!(half::f16::from_f32(1. + 2f32.powi(-11)).to_f32(), 1.);
    assert_eq!(
        half::f16::from_f32(1. + 3. * 2f32.powi(-11)).to_f32(),
        1. + 2f32.powi(-9)
    );
    assert_eq!(half::bf16::from_f32(1. + 2f32.powi(-8)).to_f32(), 1.);
}
fn check(authored: DeciSource) {
    let label = authored.label;
    let f = &authored;
    let h = f.hidden;
    let d = f.width;
    let cache_layers = f.cache_ordinals();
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
        for name in authored.inactive_sources() {
            assert!(expected_sources.remove(&name));
        }
        assert_eq!(
            actual_sources, expected_sources,
            "actual emitted parameters reflect selected semantic stages"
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
        let expected_inputs = cache_layers
            .iter()
            .flat_map(|l| {
                [
                    format!("past_key_values.{l}.key"),
                    format!("past_key_values.{l}.value"),
                ]
            })
            .collect::<Vec<_>>();
        let expected_outputs = cache_layers
            .iter()
            .flat_map(|l| [format!("present.{l}.key"), format!("present.{l}.value")])
            .collect::<Vec<_>>();
        assert_eq!(built.decoder.kv_inputs.as_ref(), Some(&expected_inputs));
        assert_eq!(built.decoder.kv_outputs.as_ref(), Some(&expected_outputs));
        let actual_layers = built
            .decoder
            .state_groups
            .iter()
            .flat_map(|g| &g.ports)
            .map(|p| p.layer.expect("typed original ordinal"))
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(actual_layers, cache_layers.iter().copied().collect());
        assert_eq!(
            built.decoder.kv_inputs.as_ref().unwrap().len(),
            2 * cache_layers.len()
        );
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
            let Some(value) = store.named_initializer(name) else {
                let dead = cache_layers.iter().any(|&l| {
                    f.ff[l] == 0
                        && (name == &format!("blk.{l}.attn_output.weight")
                            || name == &format!("blk.{l}.attn_output.bias"))
                }) || (0..f.heads.len()).any(|l| {
                    f.heads[l] > 0
                        && f.kv[l] == 0
                        && f.ff[l] == 0
                        && (name == &format!("blk.{l}.attn_norm.weight")
                            || name == &format!("blk.{l}.attn_output.weight"))
                });
                assert!(dead, "unexpected inactive original parameter {name}");
                continue;
            };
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
        for &l in &cache_layers {
            for kind in ["key", "value"] {
                carry.insert(
                    format!("past_key_values.{l}.{kind}"),
                    Tensor::zeros(DataType::Float32, vec![1, f.kv[l], 0, d]).unwrap(),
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
            let expected = f.reference_positions(&history, &positions[..end], 1);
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
                    vec![
                        1,
                        f.kv[name.split('.').nth(1).unwrap().parse::<usize>().unwrap()],
                        end,
                        d,
                    ]
                };
                assert_eq!(value.shape, shape);
                let values = value.to_vec_f32();
                near(
                    &values,
                    target,
                    &format!(
                        "{label}: chunks {chunks:?}, inputs_embeds {embeds}, offset {start}, output {name}"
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
    let history = ids.map(|v| v as usize);
    let correct = f.reference_positions(&history, &positions, 1);
    let mut controls = vec!["wrong_split_half"];
    if f.ff
        .iter()
        .enumerate()
        .any(|(l, &ff)| ff == 0 && f.kv[l] > 0)
    {
        controls.extend(["wrong_ff0_attention_residual", "wrong_cache_only_values"]);
    }
    if f.heads.iter().zip(&f.ff).any(|(&q, &ff)| q == 0 && ff > 0) {
        controls.push("wrong_missing_ffn_residual");
    }
    for control in controls {
        let wrong = f.reference_control(&history, &positions, 1, Some(control));
        assert!(wrong.values().flatten().all(|v| v.is_finite()));
        let selected = if control == "wrong_cache_only_values" {
            f.cache_ordinals()
                .into_iter()
                .filter(|&l| f.ff[l] == 0)
                .flat_map(|l| [format!("present.{l}.key"), format!("present.{l}.value")])
                .collect::<Vec<_>>()
        } else {
            vec!["logits".into()]
        };
        assert!(
            selected.iter().any(|n| wrong[n]
                .iter()
                .zip(&correct[n])
                .any(|(a, e)| (a - e).abs() > 0.00015 * (1. + e.abs()))),
            "{label}: weak finite control {control}"
        );
    }
    if let Some(directory) = std::env::var_os("NXRT_DECI_ORACLE_DIR") {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join(format!("{label}.gguf")), source.bytes()).unwrap();
        std::fs::write(directory.join(format!("{label}-native.json")),serde_json::to_vec_pretty(&serde_json::json!({"source_sha256":source.digest().iter().map(|v|format!("{v:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"cache_ordinals":cache_layers,"ids":ids,"positions":positions,"suites":suites,"HF_scope":"N/A: strict same-source DECI custom implementation and sparse cache compatibility unverified"})).unwrap()).unwrap();
    }
    assert_eq!(std::fs::read(path).unwrap(), bytes);
}
fn check_dynamic_batch_cache_dtype(authored: &DeciSource, dtype: DataType) {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("original.gguf");
    let bytes = authored.bytes();
    std::fs::write(&path, &bytes).unwrap();
    let admission = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(root.path(), "original.gguf", "original.gguf")
        .unwrap()
        .admit_and_map(admission.clone(), || Ok(()))
        .unwrap();
    let group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let mut opts = options(false);
    opts.cache_dtype = dtype;
    let built = gguf::build(&group, opts).unwrap();
    let layers = authored.cache_ordinals();
    for port in built.decoder.state_groups.iter().flat_map(|g| &g.ports) {
        assert_eq!(port.layer.map(|l| layers.contains(&l)), Some(true));
        assert_eq!(port.batch_axis, Some(0));
    }
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            built.graph,
            vec![KeyedWeightFile::gguf_source(source.clone())],
        )
        .external_weight_mapping_admission(admission)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let rows = [vec![1usize, 3, 2], vec![5usize, 4, 2]];
    let positions = [0i64, 2, 4];
    let ids = Tensor::from_i64(
        &[2, 3],
        &rows.iter().flatten().map(|v| *v as i64).collect::<Vec<_>>(),
    )
    .unwrap();
    let pos = Tensor::from_i64(&[2, 3], &positions.repeat(2)).unwrap();
    let mut caches = BTreeMap::new();
    for &l in &layers {
        for kind in ["key", "value"] {
            caches.insert(
                format!("past_key_values.{l}.{kind}"),
                Tensor::zeros(dtype, vec![2, authored.kv[l], 0, authored.width]).unwrap(),
            );
        }
    }
    let mut inputs = vec![("input_ids", &ids), ("position_ids", &pos)];
    for (n, t) in &caches {
        inputs.push((n.as_str(), t));
    }
    let names = session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect::<Vec<_>>();
    let actual = names
        .into_iter()
        .zip(session.run(&inputs).unwrap())
        .collect::<BTreeMap<_, _>>();
    let expected = rows
        .iter()
        .map(|row| authored.reference_positions(row, &positions, dtype as i32))
        .collect::<Vec<_>>();
    let precast = rows
        .iter()
        .map(|row| authored.reference_precast_cache(row, &positions, dtype as i32))
        .collect::<Vec<_>>();
    for (name, value) in actual {
        let target = expected
            .iter()
            .flat_map(|row| row[&name].clone())
            .collect::<Vec<_>>();
        let shape = if name == "logits" {
            vec![2, 3, authored.vocab]
        } else if name == "last_hidden_state" {
            vec![2, 3, authored.hidden]
        } else {
            let l = name.split('.').nth(1).unwrap().parse::<usize>().unwrap();
            vec![2, authored.kv[l], 3, authored.width]
        };
        assert_eq!(
            value.shape, shape,
            "dynamic batch {} {name}",
            authored.label
        );
        assert_eq!(
            value.dtype,
            if name.starts_with("present.") {
                dtype
            } else {
                DataType::Float32
            }
        );
        let actual_values = match value.dtype {
            DataType::Float32 => value.to_vec_f32(),
            DataType::Float16 => value
                .as_bytes()
                .chunks_exact(2)
                .map(|v| half::f16::from_bits(u16::from_le_bytes([v[0], v[1]])).to_f32())
                .collect(),
            DataType::BFloat16 => value
                .as_bytes()
                .chunks_exact(2)
                .map(|v| half::bf16::from_bits(u16::from_le_bytes([v[0], v[1]])).to_f32())
                .collect(),
            other => panic!("unexpected authored output dtype {other:?}"),
        };
        if value.dtype == DataType::Float32 {
            near(
                &actual_values,
                &target,
                &format!("dynamic batch {} {dtype:?} {name}", authored.label),
            );
        } else {
            let target_precast = precast
                .iter()
                .flat_map(|row| row[&name].clone())
                .collect::<Vec<_>>();
            assert_eq!(actual_values.len(), target_precast.len());
            for (i, (&actual, &reference)) in actual_values.iter().zip(&target_precast).enumerate()
            {
                assert!(
                    storage_interval_matches(actual, reference, dtype),
                    "dynamic batch {} {dtype:?} {name}[{i}] actual stored={actual} independent pre-cast={reference}; outside RNE image of fixed F32 error interval",
                    authored.label
                );
            }
        }
    }
}
#[test]
fn deci_original_heterogeneous_and_sparse_schedules_full_arrays_cache_embeddings_and_owners() {
    check_storage_interval_guards();
    for source in DeciSource::cohorts() {
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            check_dynamic_batch_cache_dtype(&source, dtype);
        }
        check(source);
    }
}
#[test]
fn deci_original_stage_geometry_roles_and_unsupported_factors_refuse_then_mapped_retry() {
    use onnx_runtime_loader::GgufMetadataValue as M;
    let source = DeciSource::cohorts().remove(1);
    let bytes = source.bytes();
    let mut index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    for (key, value, diagnostic) in [
        (
            "deci.attention.key_length",
            M::Uint32(8),
            "global attention/rotary",
        ),
        ("deci.rope.dimension_count", M::Uint32(4), "full even"),
        (
            "deci.attention.head_count",
            M::Uint32(0),
            "first query heads",
        ),
        ("deci.rope.scaling.type", M::String("longrope"), "rope"),
        ("deci.attention.causal", M::Bool(false), "causal"),
        ("deci.attention.sliding_window", M::Uint32(3), "consumer"),
    ] {
        let previous = index.metadata.insert(key, value);
        let error = gguf::inspect_headers(&index, options(false), None)
            .err()
            .expect("unsupported original source must refuse")
            .to_string();
        assert!(error.contains(diagnostic), "{key}: {error}");
        if let Some(v) = previous {
            index.metadata.insert(key, v);
        } else {
            index.metadata.remove(key);
        }
    }
    let mut inactive = DeciSource::cohorts().remove(1);
    inactive.set("blk.2.attn_output.bias".into(), &[24], vec![0.25; 24]);
    let bytes = inactive.bytes();
    let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    let error = gguf::inspect_headers(&index, options(false), None)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("inactive bias") && error.contains("blk.2.attn_output.bias"),
        "{error}"
    );
    let mut trimmed = DeciSource::cohorts().remove(0);
    trimmed.set("output.weight".into(), &[6, 24], vec![0.02; 144]);
    let bytes = trimmed.bytes();
    let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    assert!(gguf::inspect_headers(&index, options(false), None).is_err());
    check(DeciSource::cohorts().remove(1));
}
