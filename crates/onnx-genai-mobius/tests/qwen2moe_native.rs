//! Original Qwen2MoE banks and shared vector gate; actual Native versus scalar.
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{KeyedWeightFile, OpenedWeightSource};
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{collections::BTreeMap, path::Path, sync::Arc};
mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/qwen2moe_fixture.rs"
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
fn check(fused_qkv: bool, fused_experts: bool, bias: bool, zero_shared: bool) {
    let fixture = Fixture::new(fused_qkv, fused_experts, bias, zero_shared);
    let bytes = fixture.bytes();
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
        assert_eq!(built.max_sequence_length, 6);
        assert_eq!(built.decoder.state_groups.len(), L);
        assert!(built.decoder.state_groups.iter().all(|group| {
            group.kind == onnx_genai_metadata::StateKind::FullAttention
                && group
                    .ports
                    .iter()
                    .all(|port| port.maximum_extent == Some(6))
        }));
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
    if let Some(path) = std::env::var_os("NXRT_QWEN2MOE_ORACLE_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path).unwrap();
        let label = format!(
            "qwen2moe-qkv{}-experts{}-bias{}-zerogate{}",
            u8::from(fused_qkv),
            u8::from(fused_experts),
            u8::from(bias),
            u8::from(zero_shared)
        );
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
            ungated_shared: true,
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
            "original source must distinguish Qwen3 renormalization/QKnorm or missing real sigmoid shared gate"
        );
    }
    let config =
        gguf::CompanionModelConfig::parse(br#"{"model_type":"qwen2_moe"}"#, "original.json", 4096)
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
    let expert_name = if fused_experts {
        "blk.0.ffn_gate_up_exps.weight"
    } else {
        "blk.0.ffn_up_exps.weight"
    };
    let original = index.tensors.remove(expert_name).unwrap();
    assert!(
        gguf::inspect_headers(&index, options(false), None).is_err(),
        "missing expert bank cannot be zero-filled"
    );
    index.tensors.insert(expert_name.to_owned(), original);
    let original = index.tensors.remove("blk.0.ffn_norm.weight").unwrap();
    index
        .tensors
        .insert("blk.0.attn_q_norm.weight".to_owned(), original);
    assert!(
        gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap()
            .to_string()
            .contains("no Q/K normalization")
    );
    let original = index.tensors.remove("blk.0.attn_q_norm.weight").unwrap();
    index
        .tensors
        .insert("blk.0.ffn_norm.weight".to_owned(), original);
    let gate = index
        .tensors
        .get_mut("blk.0.ffn_gate_inp_shexp.weight")
        .unwrap();
    let original_shape = std::mem::replace(&mut gate.storage.shape, vec![1, H]);
    assert!(
        gguf::inspect_headers(&index, options(false), None).is_err(),
        "original scalar shared gate is a vector; no payload reshape may be invented"
    );
    index
        .tensors
        .get_mut("blk.0.ffn_gate_inp_shexp.weight")
        .unwrap()
        .storage
        .shape = original_shape;
    let mut half = options(false);
    half.cache_dtype = DataType::Float16;
    assert!(
        gguf::inspect_headers(&index, half, None)
            .err()
            .unwrap()
            .to_string()
            .contains("Float32")
    );
    assert!(
        gguf::inspect_headers(&index, options(false), None).is_ok(),
        "healthy source retries after every rejection"
    );
    let old = index
        .metadata
        .insert(
            "qwen2moe.expert_count",
            onnx_runtime_loader::GgufMetadataValue::Uint32(0),
        )
        .unwrap();
    assert!(gguf::inspect_headers(&index, options(false), None).is_err());
    index.metadata.insert("qwen2moe.expert_count", old);
    let ordinary = index
        .metadata
        .insert(
            "qwen2moe.feed_forward_length",
            onnx_runtime_loader::GgufMetadataValue::String("12"),
        )
        .unwrap();
    assert!(gguf::inspect_headers(&index, options(false), None).is_err());
    index
        .metadata
        .insert("qwen2moe.feed_forward_length", ordinary);
    let expert = index
        .metadata
        .remove("qwen2moe.expert_feed_forward_length")
        .unwrap();
    assert!(
        gguf::inspect_headers(&index, options(false), None).is_ok(),
        "primary ordinary12/selected2 fallback is actual bank6"
    );
    index
        .metadata
        .insert("qwen2moe.expert_feed_forward_length", expert);
    let shared = index
        .metadata
        .remove("qwen2moe.expert_shared_feed_forward_length")
        .unwrap();
    assert!(
        gguf::inspect_headers(&index, options(false), None).is_err(),
        "ordinary12 cannot pretend original shared10"
    );
    index
        .metadata
        .insert("qwen2moe.expert_shared_feed_forward_length", shared);
    let used = index
        .metadata
        .insert(
            "qwen2moe.expert_used_count",
            onnx_runtime_loader::GgufMetadataValue::Uint32((E + 1) as u32),
        )
        .unwrap();
    assert!(gguf::inspect_headers(&index, options(false), None).is_err());
    index.metadata.insert("qwen2moe.expert_used_count", used);
    assert!(gguf::inspect_headers(&index, options(false), None).is_ok());
    source.verify_unchanged().unwrap();
}
#[test]
fn qwen2moe_original_biased_qkv_and_separate_experts_preserve_complete_cached_arrays() {
    check(false, false, true, false);
}
#[test]
fn qwen2moe_original_fused_qkv_and_expert_banks_are_activation_views() {
    check(true, true, true, false);
}
#[test]
fn qwen2moe_original_bias_free_fused_projection_executes() {
    check(true, false, false, false);
}

#[test]
fn legacy_public_sequential_constructors_and_exhaustive_matches_remain_valid() {
    use onnx_genai_mobius::{
        builder::Limits,
        component::{LinearWeights, TensorBinding},
        models::{
            decoder::TaskOptions,
            dense::{QkvWeights, RotaryLayout},
            sequential_hybrid::{
                AttentionDefinition, AttentionProjection, Definition, ExpertProjection,
                FfnDefinition, HeadNormalization, LayerDefinition, MixerDefinition,
                RoutedDefinition, SequentialHybrid,
            },
        },
        nn::{Activation, Routing, SelectedNormalization},
    };
    let shapes: &[(&str, &[usize])] = &[
        ("tokens", &[3, 2]),
        ("norm", &[2]),
        ("q", &[2, 2]),
        ("k", &[2, 2]),
        ("v", &[2, 2]),
        ("out", &[2, 2]),
        ("route", &[2, 2]),
        ("gate_bank", &[2, 3, 2]),
        ("up_bank", &[2, 3, 2]),
        ("down_bank", &[2, 2, 3]),
        ("shared_gate", &[4, 2]),
        ("shared_up", &[4, 2]),
        ("shared_down", &[2, 4]),
        ("shared_selector", &[2]),
    ];
    let tensors = shapes
        .iter()
        .map(|&(name, shape)| {
            (
                name.to_owned(),
                TensorBinding {
                    name: name.into(),
                    storage_dtype: DataType::Float32,
                    storage_shape: shape.into(),
                    logical_shape: shape.into(),
                    packed_format: None,
                },
            )
        })
        .collect();
    let affine = |name: &str| LinearWeights {
        weight: name.into(),
        bias: None,
    };
    let definition = Definition {
        hidden: 2,
        context: 8,
        input_vocab: Some(3),
        epsilon: 1e-5,
        activation: Activation::Silu,
        embedding: "tokens".into(),
        output_norm: "norm".into(),
        output: affine("tokens"),
        layers: vec![LayerDefinition {
            mixer_norm: "norm".into(),
            ffn_norm: "norm".into(),
            mixer: MixerDefinition::Attention(AttentionDefinition {
                projection: AttentionProjection::Qkv(QkvWeights::Separate {
                    query: affine("q"),
                    key: affine("k"),
                    value: affine("v"),
                }),
                head_norm: HeadNormalization::None,
                output: affine("out"),
                query_heads: 1,
                kv_heads: 1,
                head_width: 2,
                rotary_width: 2,
                rotary_base: 10000.,
                rotary_scale: 1.,
                rotary_layout: RotaryLayout::SplitHalves,
            }),
            ffn: FfnDefinition::RoutedShared {
                routed: RoutedDefinition {
                    router: affine("route"),
                    gate_up: ExpertProjection::Separate {
                        gate: "gate_bank".into(),
                        up: "up_bank".into(),
                    },
                    down: "down_bank".into(),
                    experts: 2,
                    routing: Routing {
                        selected: 1,
                        normalization: SelectedNormalization::None,
                        output_scale: 1.,
                    },
                },
                shared_gate: affine("shared_gate"),
                shared_up: affine("shared_up"),
                shared_down: affine("shared_down"),
                gate: "shared_selector".into(),
            },
            declared_ffn: Some(3),
        }],
        tensors,
    };
    let layer = &definition.layers[0];
    let projection_kind = match &layer.mixer {
        MixerDefinition::Attention(attention) => match &attention.projection {
            AttentionProjection::Qkv(_) => "qkv",
            AttentionProjection::HeadwiseGate { .. } => "headwise gate",
        },
        MixerDefinition::GatedDelta { .. } => "delta",
    };
    let ffn_kind = match &layer.ffn {
        FfnDefinition::Dense(_) => "dense",
        FfnDefinition::RoutedShared { .. } => "routed shared",
    };
    assert_eq!((projection_kind, ffn_kind), ("qkv", "routed shared"));
    let model = SequentialHybrid::resolve(definition, 1, shapes.len(), 4096).unwrap();
    let built = model
        .build(
            TaskOptions {
                sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
                context_limit: None,
            },
            Limits {
                max_nodes: 512,
                max_inline_bytes: 4096,
            },
        )
        .unwrap();
    assert_eq!(built.source_bindings.len(), shapes.len());
    assert!(
        built
            .graph
            .initializers()
            .keys()
            .any(|&id| { built.graph.value(id).name.as_deref() == Some("shared_selector") }),
        "the legacy learned vector gate remains a graph input weight"
    );
}
#[test]
fn qwen2moe_zero_original_shared_vector_gate_is_half_not_undefined() {
    check(false, true, true, true);
}
