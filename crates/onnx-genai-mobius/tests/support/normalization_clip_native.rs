// Original SafeTensor parameters, independent scalar arrays, and actual Native
// execution. Affine clipping is source-layout independent and before QK/RoPE.
fn put(f: &mut oracle::Fixture, name: &str, shape: &[usize], values: Vec<f32>) {
    assert_eq!(values.len(), shape.iter().product::<usize>());
    f.weights.insert(name.into(), values.clone());
    f.wire.retain(|t| t.0 != name);
    f.wire.push((
        name.into(),
        0,
        shape.iter().map(|v| *v as u64).collect(),
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    ));
}
fn source(fused: bool, qknorm: bool) -> oracle::Fixture {
    let mut f = oracle::Fixture::new(4, vec![2]);
    f.layer_norm = true;
    f.non_affine_norm = true;
    f.qk_layer_norm = qknorm.then_some(oracle::QkLayerNorm::PerHead);
    for name in [
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
    ] {
        f.weights.remove(name);
        f.wire.retain(|t| t.0 != name);
    }
    for (name, shape, values) in [
        (
            "blk.0.attn_q.weight",
            vec![4, 4],
            vec![
                1.2, 0., 0., 0., 0., 1.1, 0., 0., 0., 0., -0.8, 0., 0., 0., 0., 1.3,
            ],
        ),
        (
            "blk.0.attn_k.weight",
            vec![2, 4],
            vec![1.25, 0., 0., 0., 0., 1.5, 0., 0.],
        ),
        (
            "blk.0.attn_v.weight",
            vec![2, 4],
            vec![0., 0., 0.75, 0., 0., 0., 0., -1.25],
        ),
        ("blk.0.attn_q.bias", vec![4], vec![0.2, -0.1, 0.3, -0.4]),
        ("blk.0.attn_k.bias", vec![2], vec![0.15, -0.25]),
        ("blk.0.attn_v.bias", vec![2], vec![-0.2, 0.1]),
    ] {
        put(&mut f, name, &shape, values);
    }
    if qknorm {
        put(
            &mut f,
            "blk.0.attn_q_norm.weight",
            &[2, 2],
            vec![0.5, 1.5, 1.25, -0.75],
        );
        put(&mut f, "blk.0.attn_k_norm.weight", &[1, 2], vec![1.2, 0.7]);
    }
    if fused {
        for suffix in ["weight", "bias"] {
            let values = ["q", "k", "v"]
                .into_iter()
                .flat_map(|kind| f.weights[&format!("blk.0.attn_{kind}.{suffix}")].clone())
                .collect::<Vec<_>>();
            for kind in ["q", "k", "v"] {
                let name = format!("blk.0.attn_{kind}.{suffix}");
                f.wire.retain(|t| t.0 != name);
            }
            let shape = if suffix == "weight" {
                vec![8, 4]
            } else {
                vec![8]
            };
            put(&mut f, &format!("blk.0.attn_qkv.{suffix}"), &shape, values);
        }
    }
    f
}
fn config(
    f: &oracle::Fixture,
    bytes: &[u8],
    sources: &BTreeMap<String, String>,
    roles: &BTreeMap<String, String>,
    fused: bool,
) -> DenseDefinition {
    let qkv = if fused {
        dense::QkvWeights::Fused {
            projection: projection(roles, "blk.0.attn_qkv.weight"),
            widths: [4, 2, 2],
            output_biases: None,
        }
    } else {
        dense::QkvWeights::Separate {
            query: projection(roles, "blk.0.attn_q.weight"),
            key: projection(roles, "blk.0.attn_k.weight"),
            value: projection(roles, "blk.0.attn_v.weight"),
        }
    };
    let norm = || (!f.identity_pre_norm).then_some(NormalizationWeights::NonAffine);
    DenseDefinition {
        normalization: dense::NormalizationKind::Layer,
        embedding_gain: 1.,
        residual_gain: 1.,
        logits_gain: 1.,
        attention_softcap: None,
        final_softcap: None,
        hidden: 4,
        max_sequence_length: 6,
        declared_input_vocab: Some(f.vocab),
        epsilon: 1e-5,
        activation: onnx_genai_mobius::nn::Activation::Silu,
        cache_dtype: DataType::Float32,
        attention_scale: None,
        position: dense::PositionEncoding::Rotary {
            base: 10000.,
            scale: 1.,
            layout: dense::RotaryLayout::AdjacentPairs,
            factors: dense::RotaryFactors::None,
            cos_sin_scale: 1.,
        },
        weights: DenseWeights {
            embedding: roles["token_embd.weight"].clone(),
            output_norm: NormalizationWeights::NonAffine,
            output: projection(roles, "output.weight"),
        },
        tensors: source_tensors(bytes, sources),
        layers: vec![DenseLayerDefinition {
            residual: dense::ResidualKind::Sequential,
            attention: dense::AttentionDefinition::Causal(Box::new(
                dense::CausalAttentionDefinition {
                    qkv_clip: f.qkv_clip,
                    norm: norm(),
                    post_norm: None,
                    qkv,
                    output: projection(roles, "blk.0.attn_output.weight"),
                    query_key_norm: if f.qk_layer_norm.is_some() {
                        QueryKeyNorm::PerHeadLayer {
                            query: Some(roles["blk.0.attn_q_norm.weight"].clone()),
                            key: Some(roles["blk.0.attn_k_norm.weight"].clone()),
                            epsilon: 1e-5,
                        }
                    } else {
                        QueryKeyNorm::None
                    },
                    mask: onnx_genai_mobius::models::dense::CausalMaskPolicy::AppendOrder {
                        window: None,
                    },
                    query_heads: 2,
                    kv_heads: 1,
                    rotary_width: Some(2),
                    declared_key_width: Some(2),
                    declared_value_width: Some(2),
                },
            )),
            finish: dense::FinishDefinition::FeedForward {
                weights: Box::new(dense::FeedForwardWeights::Gated {
                    gate_up: dense::GateUpWeights::Separate {
                        gate: projection(roles, "blk.0.ffn_gate.weight"),
                        up: projection(roles, "blk.0.ffn_up.weight"),
                    },
                    down: projection(roles, "blk.0.ffn_down.weight"),
                }),
                norm: norm(),
                post_norm: None,
                declared_width: Some(8),
            },
        }],
    }
}
#[test]
fn non_affine_dense_qkv_clip_matches_original_full_arrays_and_cold_guards() {
    for fused in [false, true] {
        for (clip, qknorm, skip) in [
            (None, false, true),
            (None, false, false),
            (Some(0.), false, false),
            (Some(0.3), true, false),
        ] {
            let mut f = source(fused, qknorm);
            f.qkv_clip = clip;
            f.identity_pre_norm = skip;
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("original.safetensors");
            let (bytes, sources, roles) = write_source(&f, &path);
            assert!(
                f.wire.iter().all(|t| !matches!(
                    t.0.as_str(),
                    "output_norm.weight" | "blk.0.attn_norm.weight" | "blk.0.ffn_norm.weight"
                )),
                "no fictitious original norm scales"
            );
            for invalid in [f32::NAN, f32::INFINITY, -1.] {
                let mut def = config(&f, &bytes, &sources, &roles, fused);
                let dense::AttentionDefinition::Causal(attention) = &mut def.layers[0].attention
                else {
                    unreachable!()
                };
                attention.qkv_clip = Some(invalid);
                let error = dense::resolve(def, 8, 256).err().unwrap();
                assert!(
                    error.to_string().contains("QKV clip") && error.to_string().contains("layer 0"),
                    "{error}"
                );
            }
            let mut bad = config(&f, &bytes, &sources, &roles, fused);
            bad.normalization = dense::NormalizationKind::Rms;
            let error = dense::resolve(bad, 8, 256).err().unwrap();
            assert!(
                error.to_string().contains("non-affine") && error.to_string().contains("Rms"),
                "{error}"
            );
            let ids = [1usize, 3, 2];
            let positions = [0i64, 2, 4];
            let expected = f.reference_positions(&ids, &positions, 1., 1);
            if clip == Some(0.3) {
                for wrong in [false, true] {
                    let mut control = f.clone();
                    if wrong {
                        control.qkv_clip_after_rotary_control = true;
                    } else {
                        control.qkv_clip = None;
                    }
                    let values = control.reference_positions(&ids, &positions, 1., 1);
                    assert!(values.values().flatten().all(|v| v.is_finite()));
                    assert!(
                        ["present.0.key", "present.0.value", "logits"]
                            .iter()
                            .any(|name| values[*name]
                                .iter()
                                .zip(&expected[*name])
                                .any(|(a, e)| (a - e).abs() > 0.00015 * (1. + e.abs()))),
                        "fused={fused} clip control postrotary={wrong} is weak at fixed tolerance"
                    );
                }
            }
            if clip.is_none() && !skip {
                let mut control = f.clone();
                control.identity_pre_norm = true;
                let values = control.reference_positions(&ids, &positions, 1., 1);
                assert!(
                    values["present.0.key"]
                        .iter()
                        .zip(&expected["present.0.key"])
                        .any(|(a, e)| (a - e).abs() > 0.00015 * (1. + e.abs())),
                    "None stage must remain identity, distinct from NonAffine"
                );
            }
            for embeds in [false, true] {
                for chunks in [vec![3usize], vec![2usize, 1]] {
                    let spec = dense::resolve(config(&f, &bytes, &sources, &roles, fused), 8, 256)
                        .unwrap();
                    let module = dense::DenseDecoder::new(spec, 65536).unwrap();
                    let built = dense::CausalLMTask {
                        options: onnx_genai_mobius::models::decoder::TaskOptions {
                            sequence_source: if embeds {
                                onnx_genai_metadata::SequenceInputKind::InputsEmbeds
                            } else {
                                onnx_genai_metadata::SequenceInputKind::TokenIds
                            },
                            ..Default::default()
                        },
                    }
                    .build(
                        &module,
                        onnx_genai_mobius::builder::Limits {
                            max_nodes: 3000,
                            max_inline_bytes: 65536,
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        built
                            .graph
                            .nodes
                            .iter()
                            .filter(|(_, n)| n.op_type == "Clip")
                            .count(),
                        if clip.is_some() { 3 } else { 0 }
                    );
                    let actual = built
                        .graph
                        .initializers
                        .iter()
                        .filter(|(_, w)| matches!(w, onnx_runtime_ir::WeightRef::Unresolved { .. }))
                        .map(|(id, _)| built.graph.value(*id).name.clone().unwrap())
                        .collect::<std::collections::BTreeSet<_>>();
                    let expected_sources = roles
                        .iter()
                        .filter(|(name, _)| !embeds || name.as_str() != "token_embd.weight")
                        .map(|(_, name)| name.clone())
                        .collect::<std::collections::BTreeSet<_>>();
                    assert_eq!(actual, expected_sources);
                    let mut file = KeyedWeightFile::safetensors(&path);
                    for (name, source) in &sources {
                        if actual.contains(name) {
                            file = file.rename(source, name);
                        }
                    }
                    let mut session = InferenceSession::builder()
                        .model_graph_with_keyed_weights(built.graph, vec![file])
                        .device(DevicePreference::Cpu)
                        .option("optimization", "none")
                        .build()
                        .unwrap();
                    let mut owner = None;
                    for name in actual {
                        let store = session.initializer_store();
                        let p = store.named_initializer(&name).unwrap();
                        let mapping = store.external_mmap_provenance(p.weight()).unwrap().0;
                        if let Some(prior) = owner {
                            assert_eq!(prior, mapping);
                        } else {
                            owner = Some(mapping);
                        }
                    }
                    let mut cache = BTreeMap::from([
                        (
                            "past_key_values.0.key".to_string(),
                            Tensor::zeros(DataType::Float32, vec![1, 1, 0, 2]).unwrap(),
                        ),
                        (
                            "past_key_values.0.value".to_string(),
                            Tensor::zeros(DataType::Float32, vec![1, 1, 0, 2]).unwrap(),
                        ),
                    ]);
                    let mut end = 0;
                    for count in &chunks {
                        let start = end;
                        end += count;
                        let input = if embeds {
                            let raw = ids[start..end]
                                .iter()
                                .flat_map(|id| {
                                    f.weights["token_embd.weight"][id * 4..id * 4 + 4].to_vec()
                                })
                                .collect::<Vec<_>>();
                            Tensor::from_f32(&[1, *count, 4], &raw).unwrap()
                        } else {
                            Tensor::from_i64(
                                &[1, *count],
                                &ids[start..end]
                                    .iter()
                                    .map(|id| *id as i64)
                                    .collect::<Vec<_>>(),
                            )
                            .unwrap()
                        };
                        let position =
                            Tensor::from_i64(&[1, *count], &positions[start..end]).unwrap();
                        let mut inputs = vec![
                            (if embeds { "inputs_embeds" } else { "input_ids" }, &input),
                            ("position_ids", &position),
                        ];
                        inputs.extend(cache.iter().map(|(n, v)| (n.as_str(), v)));
                        let names = session
                            .outputs()
                            .iter()
                            .map(|p| p.name.clone())
                            .collect::<Vec<_>>();
                        let values = names
                            .into_iter()
                            .zip(session.run(&inputs).unwrap())
                            .collect::<BTreeMap<_, _>>();
                        let reference =
                            f.reference_positions(&ids[..end], &positions[..end], 1., 1);
                        assert_eq!(values.len(), 4);
                        for (name, value) in &values {
                            assert_eq!(value.dtype, DataType::Float32);
                            let width = if name == "logits" { f.vocab } else { 4 };
                            let target = if name == "logits" || name == "last_hidden_state" {
                                assert_eq!(value.shape, vec![1, *count, width]);
                                &reference[name][start * width..]
                            } else {
                                assert_eq!(value.shape, vec![1, 1, end, 2]);
                                reference[name].as_slice()
                            };
                            for (i, (&a, &e)) in value.to_vec_f32().iter().zip(target).enumerate() {
                                assert!(
                                    a.is_finite()
                                        && e.is_finite()
                                        && (a - e).abs() <= 0.00015 * (1. + e.abs()),
                                    "fused={fused} clip={clip:?} skip={skip} qknorm={qknorm} embeds={embeds} chunks={chunks:?} {name}[{i}] actual={a} expected={e}"
                                );
                            }
                        }
                        cache = values
                            .into_iter()
                            .filter(|(name, _)| name.starts_with("present."))
                            .map(|(name, v)| (name.replacen("present.", "past_key_values.", 1), v))
                            .collect();
                    }
                    assert_eq!(end, 3);
                }
            }
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
    }
}
