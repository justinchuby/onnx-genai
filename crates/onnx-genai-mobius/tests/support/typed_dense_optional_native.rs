// Authored finite matrices make the optional-stage residual formula independent
// and explicit. This tests stage/ABI semantics, not a replacement attention oracle.
fn set(f: &mut oracle::Fixture, name: String, shape: &[usize], values: Vec<f32>) {
    assert_eq!(shape.iter().product::<usize>(), values.len(), "{name}");
    f.wire.push((
        name.clone(),
        0,
        shape.iter().map(|n| *n as u64).collect(),
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    ));
    assert!(f.weights.insert(name, values).is_none());
}
fn authored() -> oracle::Fixture {
    let mut f = oracle::Fixture::new(4, vec![2; 4]);
    f.vocab = 4;
    f.wire.clear();
    f.weights.clear();
    set(
        &mut f,
        "token_embd.weight".into(),
        &[4, 4],
        (0..16)
            .map(|i| 0.05 * (1 + i / 4) as f32 + 0.015 * (i % 4) as f32)
            .collect(),
    );
    set(&mut f, "output_norm.weight".into(), &[4], vec![1.; 4]);
    set(
        &mut f,
        "output.weight".into(),
        &[4, 4],
        (0..16)
            .map(|i| if i / 4 == i % 4 { 1. } else { 0. })
            .collect(),
    );
    set(&mut f, "output.bias".into(), &[4], vec![0.125; 4]);
    for layer in 0..4 {
        let stem = format!("blk.{layer}");
        if [0, 3].contains(&layer) {
            set(
                &mut f,
                format!("{stem}.attn_q.weight"),
                &[4, 4],
                vec![0.; 16],
            );
            for (kind, shift) in [("k", 0), ("v", 2)] {
                set(
                    &mut f,
                    format!("{stem}.attn_{kind}.weight"),
                    &[2, 4],
                    (0..8)
                        .map(|i| if i % 4 == i / 4 + shift { 1. } else { 0. })
                        .collect(),
                );
            }
        }
        if layer != 1 {
            set(
                &mut f,
                format!("{stem}.attn_output.weight"),
                &[4, 4],
                (0..16)
                    .map(|i| if layer == 2 && i / 4 == i % 4 { 2. } else { 0. })
                    .collect(),
            );
            set(
                &mut f,
                format!("{stem}.attn_output.bias"),
                &[4],
                match layer {
                    0 => vec![1., 2., 3., 4.],
                    2 => vec![0.25; 4],
                    _ => vec![8., 9., 10., 11.],
                },
            );
        }
        if layer != 3 {
            set(
                &mut f,
                format!("{stem}.ffn_up.weight"),
                &[8, 4],
                vec![0.; 32],
            );
            set(&mut f, format!("{stem}.ffn_up.bias"), &[8], vec![1.; 8]);
            set(
                &mut f,
                format!("{stem}.ffn_down.weight"),
                &[4, 8],
                vec![0.; 32],
            );
            set(
                &mut f,
                format!("{stem}.ffn_down.bias"),
                &[4],
                vec![if layer == 1 { 1. } else { 0.5 }; 4],
            );
        }
    }
    f
}
fn causal(layer: usize, roles: &BTreeMap<String, String>) -> dense::AttentionDefinition {
    let role = |name: &str| format!("blk.{layer}.{name}.weight");
    dense::AttentionDefinition::Causal(Box::new(dense::CausalAttentionDefinition {
        qkv_clip: None,
        norm: None,
        post_norm: None,
        query_key_norm: QueryKeyNorm::None,
        qkv: dense::QkvWeights::Separate {
            query: projection(roles, &role("attn_q")),
            key: projection(roles, &role("attn_k")),
            value: projection(roles, &role("attn_v")),
        },
        output: projection(roles, &role("attn_output")),
        mask: onnx_genai_mobius::models::dense::CausalMaskPolicy::AppendOrder { window: None },
        query_heads: 2,
        kv_heads: 1,
        rotary_width: Some(2),
        declared_key_width: Some(2),
        declared_value_width: Some(2),
    }))
}
fn finish(layer: usize, roles: &BTreeMap<String, String>) -> dense::FinishDefinition {
    dense::FinishDefinition::FeedForward {
        weights: Box::new(dense::FeedForwardWeights::Plain {
            up: projection(roles, &format!("blk.{layer}.ffn_up.weight")),
            down: projection(roles, &format!("blk.{layer}.ffn_down.weight")),
        }),
        norm: None,
        post_norm: None,
        declared_width: Some(8),
    }
}
fn config(
    f: &oracle::Fixture,
    bytes: &[u8],
    sources: &BTreeMap<String, String>,
    roles: &BTreeMap<String, String>,
    dtype: DataType,
) -> DenseDefinition {
    let layers = vec![
        DenseLayerDefinition {
            residual: dense::ResidualKind::Sequential,
            attention: causal(0, roles),
            finish: finish(0, roles),
        },
        DenseLayerDefinition {
            residual: dense::ResidualKind::Sequential,
            attention: dense::AttentionDefinition::Absent,
            finish: finish(1, roles),
        },
        DenseLayerDefinition {
            residual: dense::ResidualKind::Sequential,
            attention: dense::AttentionDefinition::Projection {
                norm: None,
                projection: projection(roles, "blk.2.attn_output.weight"),
                post_norm: None,
            },
            finish: finish(2, roles),
        },
        DenseLayerDefinition {
            residual: dense::ResidualKind::Sequential,
            attention: causal(3, roles),
            finish: dense::FinishDefinition::PreserveInput,
        },
    ];
    DenseDefinition {
        normalization: dense::NormalizationKind::Rms,
        embedding_gain: 1.,
        residual_gain: 1.,
        logits_gain: 1.,
        attention_softcap: None,
        final_softcap: None,
        activation: onnx_genai_mobius::nn::Activation::ReluSquared,
        hidden: f.hidden,
        max_sequence_length: 6,
        declared_input_vocab: Some(f.vocab),
        epsilon: 1e-5,
        position: dense::PositionEncoding::Rotary {
            base: 10000.,
            scale: 1.,
            layout: dense::RotaryLayout::AdjacentPairs,
            factors: dense::RotaryFactors::None,
            cos_sin_scale: 1.,
        },
        attention_scale: None,
        cache_dtype: dtype,
        weights: DenseWeights {
            embedding: roles["token_embd.weight"].clone(),
            output_norm: onnx_genai_mobius::models::dense::NormalizationWeights::Affine {
                scale: roles["output_norm.weight"].clone(),
                bias: None,
            },
            output: projection(roles, "output.weight"),
        },
        tensors: source_tensors(bytes, sources),
        layers,
    }
}
fn round(v: f32, dtype: DataType) -> f32 {
    match dtype {
        DataType::Float32 => v,
        DataType::Float16 => half::f16::from_f32(v).to_f32(),
        DataType::BFloat16 => half::bf16::from_f32(v).to_f32(),
        other => panic!("unexpected {other:?}"),
    }
}
fn values(t: &Tensor) -> Vec<f32> {
    match t.dtype {
        DataType::Float32 => t.to_vec_f32(),
        DataType::Float16 => t
            .as_bytes()
            .chunks_exact(2)
            .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        DataType::BFloat16 => t
            .as_bytes()
            .chunks_exact(2)
            .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        other => panic!("unexpected {other:?}"),
    }
}
fn reference(f: &oracle::Fixture, ids: &[usize], dtype: DataType) -> BTreeMap<String, Vec<f32>> {
    let mut out: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for (t, id) in ids.iter().enumerate() {
        let x = &f.weights["token_embd.weight"][id * 4..id * 4 + 4];
        // Causal+FFN: x+[1,2,3,4]+.5; FFN-only: +1;
        // Projection+FFN: residual+2*residual+.25+.5;
        // final causal cache stage preserves this actual hidden exactly.
        let before_final = (0..4)
            .map(|j| 3. * (x[j] + (j + 1) as f32 + 1.5) + 0.75)
            .collect::<Vec<_>>();
        for (layer, row) in [(0, x), (3, before_final.as_slice())] {
            let (sin, cos) = (2. * t as f32).sin_cos();
            out.entry(format!("present.{layer}.key"))
                .or_default()
                .extend([
                    round(row[0] * cos - row[1] * sin, dtype),
                    round(row[1] * cos + row[0] * sin, dtype),
                ]);
            out.entry(format!("present.{layer}.value"))
                .or_default()
                .extend([round(row[2], dtype), round(row[3], dtype)]);
        }
        let rms = (before_final.iter().map(|v| v * v).sum::<f32>() / 4. + 1e-5).sqrt();
        let hidden = before_final.iter().map(|v| v / rms).collect::<Vec<_>>();
        out.entry("last_hidden_state".into())
            .or_default()
            .extend(&hidden);
        out.entry("logits".into())
            .or_default()
            .extend(hidden.iter().map(|v| v + 0.125));
    }
    out
}
fn canonical_seed_contracts(
    built: &onnx_genai_mobius::models::decoder::BuiltModel,
    abi: &onnx_genai_metadata::DecoderAbi,
) {
    let graph = onnx_genai_mobius::io::model_graph_info(&built.graph).unwrap();
    let facts=serde_json::json!({"schema_version":onnx_genai_metadata::SUPPORTED_SCHEMA_VERSION.to_string(),"model":{"max_sequence_length":6}}).as_object().unwrap().clone();
    let tokens = onnx_genai_metadata::TokenFacts {
        eos_token_id: vec![3],
        ..Default::default()
    };
    let make = |abi| {
        onnx_genai_mobius::metadata::decoder_metadata(
            abi,
            0,
            &graph,
            onnx_genai_metadata::ComponentImplementation::Graph,
            facts.clone(),
            &tokens,
        )
        .unwrap()
        .into_metadata()
        .pipeline
        .unwrap()
        .workflow
    };
    let typed = make(abi.clone());
    let mut legacy = abi.clone();
    legacy.state_groups.clear();
    let old = make(legacy);
    let typed = onnx_genai_metadata::decoder_abi(&typed, "decoder").unwrap();
    let old = onnx_genai_metadata::decoder_abi(&old, "decoder").unwrap();
    assert_eq!(typed.kv_inputs, old.kv_inputs);
    assert_eq!(typed.kv_outputs, old.kv_outputs);
    let actual = &typed.state_groups[0];
    let previous = &old.state_groups[0];
    assert_eq!(actual.kind, previous.kind);
    assert_eq!(actual.sequence_axis, previous.sequence_axis);
    assert_eq!(actual.layout, previous.layout);
    assert_eq!(actual.aliasing, previous.aliasing);
    assert_eq!(actual.update, previous.update);
    assert_eq!(actual.reuse, previous.reuse);
    assert_eq!(actual.capabilities, previous.capabilities);
    assert_eq!(
        actual.ports.iter().map(|p| p.layer).collect::<Vec<_>>(),
        vec![Some(0), Some(0), Some(3), Some(3)]
    );
    // The old fallback assigned compact metadata ordinals despite sparse names.
    assert_eq!(
        previous.ports.iter().map(|p| p.layer).collect::<Vec<_>>(),
        vec![Some(0), Some(0), Some(1), Some(1)]
    );
    for (a, b) in actual.ports.iter().zip(&previous.ports) {
        assert_eq!(a.batch_axis, b.batch_axis);
        assert_eq!(a.recurrence, b.recurrence);
        assert_eq!(a.maximum_extent, b.maximum_extent);
        let (a, b) = (
            a.initializer.as_ref().unwrap(),
            b.initializer.as_ref().unwrap(),
        );
        assert_eq!(
            a.origin,
            onnx_genai_metadata::DecoderStateInitializerOrigin::Literal
        );
        assert_eq!(a.origin, b.origin);
        assert_eq!(a.value, b.value);
        assert_eq!(a.contract.dtype, b.contract.dtype);
        assert_eq!(a.contract.shape.len(), b.contract.shape.len());
        for axis in [1, 3] {
            assert_eq!(a.contract.shape[axis], b.contract.shape[axis]);
        }
        // No new literal tensor or batch=1 promise was introduced. Symbolic
        // batch/append axes retain the existing canonical default seed path.
        assert!(!matches!(
            a.contract.shape[0],
            onnx_genai_metadata::TensorDimension::Fixed(_)
        ));
        assert!(
            !matches!(a.contract.shape[2],onnx_genai_metadata::TensorDimension::Fixed(n) if n>0)
        );
    }
}
#[test]
fn optional_dense_stages_keep_sparse_original_cache_ids_and_match_full_native_arrays() {
    let f = authored();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("parameters.safetensors");
    let (bytes, sources, roles) = write_source(&f, &path);
    for which in [
        "absent-parallel",
        "projection-parallel",
        "preserved-parallel",
        "projection-shape",
        "ffn-width",
    ] {
        let mut bad = config(&f, &bytes, &sources, &roles, DataType::Float32);
        match which {
            "absent-parallel" => bad.layers[1].residual = dense::ResidualKind::ParallelSharedNorm,
            "projection-parallel" => bad.layers[2].residual = dense::ResidualKind::ParallelDualNorm,
            "preserved-parallel" => bad.layers[3].residual = dense::ResidualKind::ParallelDualNorm,
            "projection-shape" => {
                // Re-author a physically complete affine: its three output
                // rows and bias agree, but cannot update hidden width four.
                let mut wrong = f.clone();
                for (name, shape) in [
                    ("blk.2.attn_output.weight", vec![3, 4]),
                    ("blk.2.attn_output.bias", vec![3]),
                ] {
                    let elements = shape.iter().product::<u64>() as usize;
                    let tensor = wrong.wire.iter_mut().find(|t| t.0 == name).unwrap();
                    tensor.2 = shape;
                    tensor.3.truncate(elements * 4);
                    wrong.weights.get_mut(name).unwrap().truncate(elements);
                }
                let (bad_bytes, bad_sources, bad_roles) =
                    write_source(&wrong, &root.path().join("bad-projection.safetensors"));
                bad = config(
                    &wrong,
                    &bad_bytes,
                    &bad_sources,
                    &bad_roles,
                    DataType::Float32,
                );
            }
            "ffn-width" => {
                let dense::FinishDefinition::FeedForward { declared_width, .. } =
                    &mut bad.layers[2].finish
                else {
                    unreachable!()
                };
                *declared_width = Some(7);
            }
            _ => unreachable!(),
        }
        let error = dense::resolve(bad, 8, 256).unwrap_err().to_string();
        assert!(
            error.contains("layer") || error.contains("blk."),
            "{which}: {error}"
        );
        if which == "projection-shape" {
            assert!(
                error.contains("layer 2")
                    && error.contains("actual projection [3,4]")
                    && error.contains("hidden width 4"),
                "{which}: expected the coherent affine's actual hidden-width refusal: {error}"
            );
        }
        // The actual healthy graph below uses fresh immutable source bindings.
        assert!(
            dense::resolve(
                config(&f, &bytes, &sources, &roles, DataType::Float32),
                8,
                256
            )
            .is_ok()
        );
    }
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        for embeds in [false, true] {
            for rows in [
                vec![vec![1usize, 3, 2]],
                vec![vec![1usize, 3, 2], vec![2, 0, 1]],
            ] {
                for chunks in [vec![3usize], vec![2usize, 1]] {
                    let spec = dense::resolve(config(&f, &bytes, &sources, &roles, dtype), 8, 256)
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
                    let abi = built.decoder_abi();
                    if !embeds {
                        canonical_seed_contracts(&built, &abi);
                    }
                    let ports = &abi.state_groups[0].ports;
                    assert_eq!(
                        ports.iter().map(|p| p.layer).collect::<Vec<_>>(),
                        vec![Some(0), Some(0), Some(3), Some(3)]
                    );
                    assert_eq!(
                        abi.kv_inputs.as_ref().unwrap(),
                        &[
                            "past_key_values.0.key",
                            "past_key_values.0.value",
                            "past_key_values.3.key",
                            "past_key_values.3.value"
                        ]
                    );
                    assert!(ports.iter().all(|p| p.initializer.is_none()
                        && p.recurrence == onnx_genai_metadata::ShapeRecurrence::Invariant));
                    assert!(
                        abi.state_groups[0].reuse.prefix_reusable
                            && abi.state_groups[0].reuse.evictable_prefix
                    );
                    let emitted = built
                        .graph
                        .initializers()
                        .iter()
                        .filter(|(_, weight)| {
                            matches!(weight, onnx_runtime_ir::WeightRef::Unresolved { .. })
                        })
                        .map(|(id, _)| built.graph.value(*id).name.clone().unwrap())
                        .collect::<std::collections::BTreeSet<_>>();
                    assert!(!emitted.contains(&roles["blk.3.attn_output.weight"]));
                    assert!(!emitted.contains(&roles["blk.3.attn_output.bias"]));
                    let mut file = KeyedWeightFile::safetensors(&path);
                    for (initializer, source) in &sources {
                        if emitted.contains(initializer) {
                            file = file.rename(source, initializer);
                        }
                    }
                    let mut session = InferenceSession::builder()
                        .model_graph_with_keyed_weights(built.graph, vec![file])
                        .device(DevicePreference::Cpu)
                        .option("optimization", "none")
                        .build()
                        .unwrap();
                    let mut cache = BTreeMap::new();
                    for layer in [0, 3] {
                        for kind in ["key", "value"] {
                            cache.insert(
                                format!("past_key_values.{layer}.{kind}"),
                                Tensor::zeros(dtype, vec![rows.len(), 1, 0, 2]).unwrap(),
                            );
                        }
                    }
                    let mut end = 0;
                    for &count in &chunks {
                        let start = end;
                        end += count;
                        let ids = rows
                            .iter()
                            .flat_map(|r| r[start..end].iter().map(|id| *id as i64))
                            .collect::<Vec<_>>();
                        let positions = (0..rows.len())
                            .flat_map(|_| (start..end).map(|t| 2 * t as i64))
                            .collect::<Vec<_>>();
                        let input = if embeds {
                            let raw = ids
                                .iter()
                                .flat_map(|id| {
                                    f.weights["token_embd.weight"]
                                        [*id as usize * 4..*id as usize * 4 + 4]
                                        .iter()
                                        .copied()
                                })
                                .collect::<Vec<_>>();
                            Tensor::from_f32(&[rows.len(), count, 4], &raw).unwrap()
                        } else {
                            Tensor::from_i64(&[rows.len(), count], &ids).unwrap()
                        };
                        let pos = Tensor::from_i64(&[rows.len(), count], &positions).unwrap();
                        let mut inputs = vec![
                            (if embeds { "inputs_embeds" } else { "input_ids" }, &input),
                            ("position_ids", &pos),
                        ];
                        inputs.extend(cache.iter().map(|(n, v)| (n.as_str(), v)));
                        let names = session
                            .outputs()
                            .iter()
                            .map(|p| p.name.clone())
                            .collect::<Vec<_>>();
                        let actual = names
                            .into_iter()
                            .zip(session.run(&inputs).unwrap())
                            .collect::<BTreeMap<_, _>>();
                        let mut expected: BTreeMap<String, Vec<f32>> = BTreeMap::new();
                        for row in &rows {
                            for (name, value) in reference(&f, &row[..end], dtype) {
                                let value = if name.starts_with("present.") {
                                    value
                                } else {
                                    value[start * 4..].to_vec()
                                };
                                expected.entry(name).or_default().extend(value);
                            }
                        }
                        assert_eq!(actual.len(), 6);
                        for (name, reference) in expected {
                            let t = &actual[&name];
                            let is_cache = name.starts_with("present.");
                            assert_eq!(t.dtype, if is_cache { dtype } else { DataType::Float32 });
                            assert_eq!(
                                t.shape,
                                if is_cache {
                                    vec![rows.len(), 1, end, 2]
                                } else {
                                    vec![rows.len(), count, 4]
                                }
                            );
                            let actual = values(t);
                            assert_eq!(actual.len(), reference.len());
                            for (i, (a, e)) in actual.iter().zip(reference).enumerate() {
                                assert!(
                                    a.is_finite()
                                        && e.is_finite()
                                        && (*a - e).abs() <= 0.00015 * (1. + e.abs()),
                                    "{dtype:?}/embeds{embeds}/batch{}/chunks{chunks:?}/start{start}/{name}[{i}] Native{a} expected{e}",
                                    rows.len()
                                );
                            }
                        }
                        cache = actual
                            .into_iter()
                            .filter_map(|(name, value)| {
                                name.strip_prefix("present.")
                                    .map(|tail| (format!("past_key_values.{tail}"), value))
                            })
                            .collect();
                    }
                    assert_eq!(end, 3);
                }
            }
        }
    }
    assert_eq!(std::fs::read(path).unwrap(), bytes);
}
