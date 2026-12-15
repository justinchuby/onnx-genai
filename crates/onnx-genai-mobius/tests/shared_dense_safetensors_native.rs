//! Actual format-independent dense topology consumption through public semantic
//! roles and SafeTensors. This is not a complete Hugging Face input frontend.
use onnx_genai_mobius::component::{LinearWeights, TensorBinding};
use onnx_genai_mobius::models::dense::{
    self, DenseDefinition, DenseLayerDefinition, DenseWeights, NormalizationWeights, QueryKeyNorm,
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{KeyedWeightFile, safetensors_index};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{collections::BTreeMap, path::Path};
// The canonical scalar fixture also carries reusable wire helpers. This test
// deliberately uses only its parameter arrays and independent scalar math.
#[allow(dead_code)]
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/gguf_decoder_oracle.rs"
    ));
}

fn write_source(
    fixture: &oracle::Fixture,
    path: &Path,
) -> (Vec<u8>, BTreeMap<String, String>, BTreeMap<String, String>) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut source_names = BTreeMap::new();
    let mut roles = BTreeMap::new();
    for (i, (original, _, shape, bytes)) in fixture.wire.iter().enumerate() {
        let source = format!("stored parameter {i}");
        let initializer = format!("initializer {i}");
        let start = payload.len();
        payload.extend_from_slice(bytes);
        header.insert(
            source.clone(),
            serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,payload.len()]}),
        );
        source_names.insert(initializer.clone(), source);
        roles.insert(original.clone(), initializer);
    }
    let mut encoded = serde_json::to_vec(&header).unwrap();
    encoded.resize(encoded.len().next_multiple_of(8), b' ');
    let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
    bytes.extend(encoded);
    bytes.extend(payload);
    std::fs::write(path, &bytes).unwrap();
    (bytes, source_names, roles)
}
fn projection(roles: &BTreeMap<String, String>, original: &str) -> LinearWeights {
    LinearWeights {
        weight: roles[original].clone(),
        bias: original
            .strip_suffix(".weight")
            .and_then(|stem| roles.get(&format!("{stem}.bias")))
            .cloned(),
    }
}
fn source_tensors(
    bytes: &[u8],
    sources: &BTreeMap<String, String>,
) -> BTreeMap<String, TensorBinding> {
    let header_len = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).unwrap();
    let header_end = 8usize.checked_add(header_len).unwrap();
    let index = safetensors_index(&bytes[..header_end], bytes.len() as u64).unwrap();
    sources
        .iter()
        .map(|(initializer, source)| {
            let tensor = &index[source];
            (
                initializer.clone(),
                TensorBinding {
                    name: initializer.clone(),
                    storage_dtype: tensor.dtype,
                    storage_shape: tensor.shape.clone(),
                    logical_shape: tensor.shape.clone(),
                    packed_format: None,
                },
            )
        })
        .collect()
}
fn definition(
    fixture: &oracle::Fixture,
    bytes: &[u8],
    sources: &BTreeMap<String, String>,
    roles: &BTreeMap<String, String>,
) -> DenseDefinition {
    // Actual stored dtype/shape comes from canonical SafeTensors parsing. The
    // explicit semantic model declaration supplies topology, not a GGUF index.
    let tensors = source_tensors(bytes, sources);
    let mut layers = vec![];
    for (i, &width) in fixture.head_dims.iter().enumerate() {
        let key = |role: &str| format!("blk.{i}.{role}.weight");
        layers.push(DenseLayerDefinition {
            residual: onnx_genai_mobius::models::dense::ResidualKind::Sequential,
            attention: dense::AttentionDefinition::Causal(Box::new(
                dense::CausalAttentionDefinition {
                    qkv_clip: None,
                    norm: Some(NormalizationWeights::Affine {
                        scale: roles[&key("attn_norm")].clone(),
                        bias: None,
                    }),
                    post_norm: fixture
                        .post_attention_norm
                        .then(|| NormalizationWeights::Affine {
                            scale: roles[&key("post_attention_norm")].clone(),
                            bias: None,
                        }),
                    qkv: onnx_genai_mobius::models::dense::QkvWeights::Separate {
                        query: projection(roles, &key("attn_q")),
                        key: projection(roles, &key("attn_k")),
                        value: projection(roles, &key("attn_v")),
                    },
                    output: projection(roles, &key("attn_output")),
                    query_key_norm: QueryKeyNorm::None,
                    mask: onnx_genai_mobius::models::dense::CausalMaskPolicy::AppendOrder {
                        window: None,
                    },
                    query_heads: fixture.hidden / width,
                    kv_heads: 1,
                    rotary_width: Some(width),
                    declared_key_width: Some(width),
                    declared_value_width: Some(width),
                },
            )),
            finish: dense::FinishDefinition::FeedForward {
                weights: Box::new(dense::FeedForwardWeights::Gated {
                    gate_up: onnx_genai_mobius::models::dense::GateUpWeights::Separate {
                        gate: projection(roles, &key("ffn_gate")),
                        up: projection(roles, &key("ffn_up")),
                    },
                    down: projection(roles, &key("ffn_down")),
                }),
                norm: Some(NormalizationWeights::Affine {
                    scale: roles[&key("ffn_norm")].clone(),
                    bias: None,
                }),
                post_norm: fixture.post_ffn_norm.then(|| NormalizationWeights::Affine {
                    scale: roles[&key("post_ffw_norm")].clone(),
                    bias: None,
                }),
                declared_width: Some(2 * fixture.hidden),
            },
        });
    }
    DenseDefinition {
        attention_softcap: None,
        final_softcap: None,
        normalization: onnx_genai_mobius::models::dense::NormalizationKind::Rms,
        embedding_gain: 1.,
        residual_gain: 1.,
        logits_gain: 1.,
        activation: onnx_genai_mobius::nn::Activation::Silu,
        hidden: fixture.hidden,
        max_sequence_length: 64,
        declared_input_vocab: Some(fixture.vocab),
        epsilon: 1e-5,
        position: onnx_genai_mobius::models::dense::PositionEncoding::Rotary {
            base: 10000.,
            scale: 1.,
            layout: dense::RotaryLayout::AdjacentPairs,
            factors: onnx_genai_mobius::models::dense::RotaryFactors::None,
            cos_sin_scale: 1.,
        },
        attention_scale: None,
        cache_dtype: DataType::Float32,
        weights: DenseWeights {
            embedding: roles["token_embd.weight"].clone(),
            output_norm: onnx_genai_mobius::models::dense::NormalizationWeights::Affine {
                scale: roles["output_norm.weight"].clone(),
                bias: None,
            },
            output: projection(
                roles,
                if roles.contains_key("output.weight") {
                    "output.weight"
                } else {
                    "token_embd.weight"
                },
            ),
        },
        layers,
        tensors,
    }
}
fn execute(
    session: &mut InferenceSession,
    ids: &[i64],
    offset: usize,
    cache: &BTreeMap<String, Tensor>,
    head_widths: &[usize],
    embeds: Option<&[f32]>,
) -> BTreeMap<String, Tensor> {
    let input = match embeds {
        None => Tensor::from_i64(&[1, ids.len()], ids).unwrap(),
        Some(values) => {
            Tensor::from_f32(&[1, ids.len(), values.len() / ids.len()], values).unwrap()
        }
    };
    let positions = Tensor::from_i64(
        &[1, ids.len()],
        &(offset..offset + ids.len())
            .map(|i| i as i64)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut cold = BTreeMap::new();
    if offset == 0 {
        for (i, &width) in head_widths.iter().enumerate() {
            for kind in ["key", "value"] {
                cold.insert(
                    format!("past_key_values.{i}.{kind}"),
                    Tensor::zeros(DataType::Float32, vec![1, 1, 0, width]).unwrap(),
                );
            }
        }
    }
    let name = if embeds.is_some() {
        "inputs_embeds"
    } else {
        "input_ids"
    };
    let mut inputs = vec![(name, &input), ("position_ids", &positions)];
    inputs.extend(cold.iter().map(|(name, value)| (name.as_str(), value)));
    inputs.extend(cache.iter().map(|(name, value)| (name.as_str(), value)));
    let names = session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect::<Vec<_>>();
    names
        .into_iter()
        .zip(session.run(&inputs).unwrap())
        .collect()
}
fn assert_outputs(
    actual: &BTreeMap<String, Tensor>,
    expected: &BTreeMap<String, Vec<f32>>,
    fixture: &oracle::Fixture,
    current: usize,
    total: usize,
) {
    assert_eq!(actual.len(), expected.len());
    for (name, values) in expected {
        let output = &actual[name];
        assert_eq!(output.dtype, DataType::Float32);
        let expected = if name.starts_with("present.") {
            let layer = name.split('.').nth(1).unwrap().parse::<usize>().unwrap();
            assert_eq!(output.shape, vec![1, 1, total, fixture.head_dims[layer]]);
            values.as_slice()
        } else {
            let width = if name == "logits" {
                fixture.vocab
            } else {
                fixture.hidden
            };
            assert_eq!(output.shape, vec![1, current, width]);
            &values[values.len() - current * width..]
        };
        let actual = output.to_vec_f32();
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                a.is_finite() && e.is_finite() && (a - e).abs() <= 0.00015 * (1. + e.abs()),
                "{name}[{i}] Native={a} scalar={e}"
            );
        }
    }
}
#[test]
fn shared_dense_safetensors_public_roles_match_scalar_prefill_decode_and_complete_kv() {
    let fixture = oracle::Fixture::new(24, vec![2, 4, 6]);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("parameters.safetensors");
    let (bytes, sources, roles) = write_source(&fixture, &path);
    let spec = dense::resolve(definition(&fixture, &bytes, &sources, &roles), 8, 256).unwrap();
    let module = dense::DenseDecoder::new(spec, 65536).unwrap();
    let model = dense::CausalLMTask::default()
        .build(
            &module,
            onnx_genai_mobius::builder::Limits {
                max_nodes: 2000,
                max_inline_bytes: 65536,
            },
        )
        .unwrap();
    assert!(
        model
            .source_bindings
            .iter()
            .all(|t| t.name.starts_with("initializer "))
    );
    let mut file = KeyedWeightFile::safetensors(&path);
    for (initializer, source) in &sources {
        file = file.rename(source, initializer);
    }
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(model.graph, vec![file])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    // Every executable source is the one actual SafeTensors map. No GGUF source
    // or architecture resolver was passed to this builder/session.
    let mut map = None;
    for initializer in sources.keys() {
        let weight = session
            .initializer_store()
            .named_initializer(initializer)
            .unwrap();
        let current = session
            .initializer_store()
            .external_mmap_provenance(weight.weight())
            .unwrap()
            .0;
        if let Some(expected) = map {
            assert_eq!(current, expected);
        } else {
            map = Some(current);
        }
    }
    let mut cache = BTreeMap::new();
    let mut history = vec![];
    for chunk in [&[1i64, 3][..], &[2i64][..], &[5i64][..]] {
        let offset = history.len();
        history.extend(chunk.iter().map(|&v| v as usize));
        let expected = fixture.reference(&history, 1., 1);
        let outputs = execute(
            &mut session,
            chunk,
            offset,
            &cache,
            &fixture.head_dims,
            None,
        );
        assert_outputs(&outputs, &expected, &fixture, chunk.len(), history.len());
        cache = outputs
            .into_iter()
            .filter_map(|(name, value)| {
                name.strip_prefix("present.")
                    .map(|tail| (format!("past_key_values.{tail}"), value))
            })
            .collect();
    }
    let full = execute(
        &mut session,
        &[1, 3, 2, 5],
        0,
        &BTreeMap::new(),
        &fixture.head_dims,
        None,
    );
    assert_outputs(
        &full,
        &fixture.reference(&[1, 3, 2, 5], 1., 1),
        &fixture,
        4,
        4,
    );
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        1,
        "only actual SafeTensors input, no ONNX/GGUF runtime artifact"
    );
}

#[test]
fn raw_inputs_embeds_matches_scalar_all_outputs_gain_once_and_raw_tied_head() {
    for (gain, tied, residual_gain, logits_gain, biased, attention_scale) in [
        (1.0f32, false, 1., 1., false, None),
        (2.25, false, 1., 1., false, None),
        (1.0, true, 1., 1., false, None),
        (2.25, true, 1., 1., false, None),
        (0., false, -0.75, -0.5, true, None),
        (-1.25, false, -0.75, -0.5, true, None),
        (1., false, 0., 0., true, None),
        (1., false, 1., 1., true, Some(0.)),
        (1., false, 1., 1., true, Some(-0.2)),
    ] {
        let mut fixture = oracle::Fixture::new(24, vec![2, 4, 6]);
        fixture.embedding_gain = gain;
        fixture.residual_gain = residual_gain;
        fixture.logits_gain = logits_gain;
        fixture.attention_scale = attention_scale;
        if biased {
            fixture.post_attention_norm = true;
            fixture.post_ffn_norm = true;
            fixture.final_softcap = Some(0.7);
            let mut add = |name: String, values: Vec<f32>| {
                fixture.wire.push((
                    name.clone(),
                    0,
                    vec![values.len() as u64],
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ));
                assert!(fixture.weights.insert(name, values).is_none());
            };
            for layer in 0..3 {
                for (role, base) in [("attn_output.bias", 0.13), ("ffn_down.bias", -0.21)] {
                    add(
                        format!("blk.{layer}.{role}"),
                        (0..24).map(|i| base + (i + layer) as f32 * 0.003).collect(),
                    );
                }
                for role in ["post_attention_norm.weight", "post_ffw_norm.weight"] {
                    add(
                        format!("blk.{layer}.{role}"),
                        (0..24).map(|i| 0.9 + i as f32 * 0.002).collect(),
                    );
                }
            }
            add(
                "output.bias".into(),
                (0..7).map(|i| 0.17 - i as f32 * 0.04).collect(),
            );
        }
        if tied {
            fixture.weights.remove("output.weight");
            fixture.wire.retain(|tensor| tensor.0 != "output.weight");
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("parameters.safetensors");
        let (bytes, sources, roles) = write_source(&fixture, &path);
        let mut def = definition(&fixture, &bytes, &sources, &roles);
        def.embedding_gain = gain;
        def.residual_gain = residual_gain;
        def.logits_gain = logits_gain;
        def.attention_scale = attention_scale;
        def.final_softcap = fixture.final_softcap;
        let spec = dense::resolve(def, 8, 256).unwrap();
        let module = dense::DenseDecoder::new(spec, 65536).unwrap();
        let model = dense::CausalLMTask {
            options: onnx_genai_mobius::models::decoder::TaskOptions {
                sequence_source: onnx_genai_metadata::SequenceInputKind::InputsEmbeds,
                ..Default::default()
            },
        }
        .build(
            &module,
            onnx_genai_mobius::builder::Limits {
                max_nodes: 2000,
                max_inline_bytes: 65536,
            },
        )
        .unwrap();
        assert_eq!(
            model
                .source_bindings
                .iter()
                .filter(|binding| binding.name == roles["token_embd.weight"])
                .count(),
            1
        );
        let abi = model.decoder_abi();
        assert_eq!(
            abi.sequence_source,
            Some(onnx_genai_metadata::SequenceInputKind::InputsEmbeds)
        );
        assert_eq!(abi.inputs_embeds_input.as_deref(), Some("inputs_embeds"));
        assert!(abi.token_input.is_none());
        let mut file = KeyedWeightFile::safetensors(&path);
        for (initializer, source) in &sources {
            // InputsEmbeds with an untied head does not consume the token table.
            // Explicit remaps describe actual graph initializers, not the
            // complete semantic parameter inventory shared by both tasks.
            if model
                .graph
                .initializers()
                .keys()
                .any(|id| model.graph.value(*id).name.as_deref() == Some(initializer.as_str()))
            {
                file = file.rename(source, initializer);
            }
        }
        // The same resolved decoder modules are realized in a second graph,
        // with only the task selecting lookup versus raw embedding inputs.
        let token_model = dense::CausalLMTask::default()
            .build(
                &module,
                onnx_genai_mobius::builder::Limits {
                    max_nodes: 2000,
                    max_inline_bytes: 65536,
                },
            )
            .unwrap();
        let mut token_session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                token_model.graph,
                vec![{
                    let mut source = KeyedWeightFile::safetensors(&path);
                    for (initializer, original) in &sources {
                        source = source.rename(original, initializer);
                    }
                    source
                }],
            )
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let mut token_cache = BTreeMap::new();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(model.graph, vec![file])
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let mut cache = BTreeMap::new();
        let mut history = vec![];
        for chunk in [&[1i64, 3][..], &[2i64][..], &[5i64][..]] {
            let offset = history.len();
            history.extend(chunk.iter().map(|&v| v as usize));
            let raw = &fixture.weights["token_embd.weight"];
            let embeds = chunk
                .iter()
                .flat_map(|&id| {
                    raw[id as usize * fixture.hidden..(id as usize + 1) * fixture.hidden]
                        .iter()
                        .copied()
                })
                .collect::<Vec<_>>();
            let outputs = execute(
                &mut session,
                chunk,
                offset,
                &cache,
                &fixture.head_dims,
                Some(&embeds),
            );
            assert_outputs(
                &outputs,
                &fixture.reference(&history, 1., 1),
                &fixture,
                chunk.len(),
                history.len(),
            );
            let token_outputs = execute(
                &mut token_session,
                chunk,
                offset,
                &token_cache,
                &fixture.head_dims,
                None,
            );
            assert_outputs(
                &token_outputs,
                &fixture.reference(&history, 1., 1),
                &fixture,
                chunk.len(),
                history.len(),
            );
            // Both modes have independent KV ownership and execute all three
            // chunks. All logits, hidden vectors and every KV value are checked.
            token_cache = token_outputs
                .into_iter()
                .filter_map(|(name, value)| {
                    name.strip_prefix("present.")
                        .map(|tail| (format!("past_key_values.{tail}"), value))
                })
                .collect();
            cache = outputs
                .into_iter()
                .filter_map(|(name, value)| {
                    name.strip_prefix("present.")
                        .map(|tail| (format!("past_key_values.{tail}"), value))
                })
                .collect();
        }
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}

mod typed_optional_stages {
    use super::*;
    include!("support/typed_dense_optional_native.rs");
}

mod normalization_clip {
    use super::*;
    include!("support/normalization_clip_native.rs");
}
