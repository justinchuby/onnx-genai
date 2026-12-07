// Real standard-op masks: explicit coordinates, not append ordinals.
fn coordinate_tensor(batch: usize, tokens: usize, values: &[i32]) -> Tensor {
    Tensor::from_raw(
        DataType::Int32,
        vec![batch, tokens],
        &values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap()
}
#[test]
fn position_distance_native_signed_slopes_exact_i32_history_and_typed_window_masks() {
    use onnx_genai_mobius::nn::{LinearDistanceBias, PositionBiasInputs, PositionCausalMask};
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 100,
        max_inline_bytes: 256,
    });
    let batch = graph.symbol("batch").unwrap();
    let queries = graph.symbol("queries").unwrap();
    let keys = graph.symbol("keys").unwrap();
    let q = graph
        .input("q", DataType::Int32, vec![batch, queries])
        .unwrap();
    let k = graph
        .input("k", DataType::Int32, vec![batch, keys])
        .unwrap();
    let keep = graph
        .input("keep", DataType::Bool, vec![batch, 1.into(), queries, keys])
        .unwrap();
    let inputs = || PositionBiasInputs {
        query_positions: q.clone(),
        key_positions: k.clone(),
    };
    let slopes = vec![0f32, 0.5, -0.25];
    let bias = LinearDistanceBias::new(slopes.clone())
        .unwrap()
        .forward(&mut graph.ops(), inputs())
        .unwrap();
    let boolean = PositionCausalMask::new(None)
        .unwrap()
        .forward(&mut graph.ops(), inputs())
        .unwrap()
        .intersect(&mut graph.ops(), keep.clone())
        .unwrap()
        .into_value();
    let additive = PositionCausalMask::new(Some(slopes.clone()))
        .unwrap()
        .forward(&mut graph.ops(), inputs())
        .unwrap()
        .intersect(&mut graph.ops(), keep)
        .unwrap()
        .into_value();
    let attention_q = graph
        .input(
            "attention_q",
            DataType::Float32,
            vec![batch, queries, 6.into()],
        )
        .unwrap();
    let attention_k = graph
        .input(
            "attention_k",
            DataType::Float32,
            vec![batch, keys, 6.into()],
        )
        .unwrap();
    let attention_v = graph
        .input(
            "attention_v",
            DataType::Float32,
            vec![batch, keys, 6.into()],
        )
        .unwrap();
    let context = graph
        .ops()
        .onnx(
            "Attention",
            &[
                (&attention_q).into(),
                (&attention_k).into(),
                (&attention_v).into(),
                (&additive).into(),
            ],
            &[
                ("is_causal", onnx_runtime_ir::Attribute::Int(0)),
                ("q_num_heads", onnx_runtime_ir::Attribute::Int(3)),
                ("kv_num_heads", onnx_runtime_ir::Attribute::Int(3)),
                ("scale", onnx_runtime_ir::Attribute::Float(1.)),
            ],
        )
        .unwrap();
    graph.output("bias", &bias).unwrap();
    graph.output("boolean", &boolean).unwrap();
    graph.output("additive", &additive).unwrap();
    graph.output("context", &context).unwrap();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph.finish().unwrap(), Vec::<KeyedWeightFile>::new())
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let cases = [
        (vec![9, 5, 9, 2, 8, 4], vec![9, 3, 8, 5, 4, 2, 8, 1]),
        (
            vec![i32::MAX, i32::MAX - 1, i32::MIN, i32::MIN + 1, 0, -1],
            vec![
                i32::MAX - 1,
                i32::MAX,
                i32::MIN,
                0,
                i32::MIN,
                i32::MAX,
                0,
                -1,
            ],
        ),
    ];
    let mut append_order_diff = false;
    let mut cast_before_sub_diff = false;
    let mut append_order_context_diff = false;
    for (query, key) in cases {
        let keep_bytes = (0..24).map(|i| u8::from(i % 4 != 3)).collect::<Vec<_>>();
        let q = coordinate_tensor(2, 3, &query);
        let k = coordinate_tensor(2, 4, &key);
        let keep = Tensor::from_raw(DataType::Bool, vec![2, 1, 3, 4], &keep_bytes).unwrap();
        let aq = Tensor::zeros(DataType::Float32, vec![2, 3, 6]).unwrap();
        let ak = Tensor::zeros(DataType::Float32, vec![2, 4, 6]).unwrap();
        let values = (0..2)
            .flat_map(|b| {
                (0..4).flat_map(move |j| {
                    (0..3).flat_map(move |h| {
                        (0..2).map(move |f| {
                            b as f32 * 30. + j as f32 * 3. + h as f32 * 0.2 + f as f32 * 0.1
                        })
                    })
                })
            })
            .collect::<Vec<_>>();
        let av = Tensor::from_f32(&[2, 4, 6], &values).unwrap();
        let output = session
            .run(&[
                ("q", &q),
                ("k", &k),
                ("keep", &keep),
                ("attention_q", &aq),
                ("attention_k", &ak),
                ("attention_v", &av),
            ])
            .unwrap();
        assert_eq!(output[0].shape, vec![2, 3, 3, 4]);
        assert_eq!(output[1].dtype, DataType::Bool);
        assert_eq!(output[1].shape, vec![2, 1, 3, 4]);
        assert_eq!(output[2].shape, vec![2, 3, 3, 4]);
        let raw = output[0].to_vec_f32();
        let boolean = output[1].as_bytes();
        let additive = output[2].to_vec_f32();
        assert_eq!(output[3].shape, vec![2, 3, 6]);
        let actual_context = output[3].to_vec_f32();
        // Independent scalar softmax over the real key coordinates. An extra
        // append-order mask is a counterfactual, not the expected computation.
        for b in 0..2 {
            for i in 0..3 {
                for (h, slope) in slopes.iter().enumerate() {
                    let reference = |extra_append: bool| {
                        let scored = (0..4)
                            .filter(|&j| {
                                keep_bytes[(b * 3 + i) * 4 + j] != 0
                                    && key[b * 4 + j] <= query[b * 3 + i]
                                    && (!extra_append || j <= 1 + i)
                            })
                            .map(|j| {
                                let distance = (i64::from(key[b * 4 + j])
                                    - i64::from(query[b * 3 + i]))
                                .abs() as f32;
                                (j, -distance * slope)
                            })
                            .collect::<Vec<_>>();
                        if scored.is_empty() {
                            return None;
                        }
                        let max = scored
                            .iter()
                            .map(|(_, v)| *v)
                            .fold(f32::NEG_INFINITY, f32::max);
                        let sum = scored.iter().map(|(_, v)| (*v - max).exp()).sum::<f32>();
                        Some(
                            (0..2)
                                .map(|f| {
                                    scored
                                        .iter()
                                        .map(|(j, v)| {
                                            (*v - max).exp() / sum
                                                * values[((b * 4 + j) * 3 + h) * 2 + f]
                                        })
                                        .sum::<f32>()
                                })
                                .collect::<Vec<_>>(),
                        )
                    };
                    let expected =
                        reference(false).expect("each actual position has a kept causal key");
                    for (f, &expected) in expected.iter().enumerate() {
                        let a = actual_context[(b * 3 + i) * 6 + h * 2 + f];
                        assert!(
                            a.is_finite()
                                && (a - expected).abs() <= 0.00015 * (1. + expected.abs()),
                            "Attention context b={b} q={i} h={h} feature={f} actual={a} expected={expected}"
                        );
                    }
                    if let Some(wrong) = reference(true) {
                        append_order_context_diff |= wrong
                            .iter()
                            .zip(&expected)
                            .any(|(w, e)| (w - e).abs() > 0.00015 * (1. + e.abs()));
                    }
                }
            }
        }

        for b in 0..2 {
            for i in 0..3 {
                for j in 0..4 {
                    let keep = keep_bytes[(b * 3 + i) * 4 + j] != 0;
                    let causal = key[b * 4 + j] <= query[b * 3 + i];
                    assert_eq!(
                        boolean[(b * 3 + i) * 4 + j] != 0,
                        keep && causal,
                        "b={b} q={i} k={j}"
                    );
                    append_order_diff |= keep && (causal != (j <= 1 + i));
                    let distance =
                        (i64::from(key[b * 4 + j]) - i64::from(query[b * 3 + i])).abs() as f32;
                    cast_before_sub_diff |=
                        (distance - (key[b * 4 + j] as f32 - query[b * 3 + i] as f32).abs()).abs()
                            > 0.5;
                    for (h, slope) in slopes.iter().enumerate() {
                        let index = ((b * 3 + h) * 3 + i) * 4 + j;
                        let expected = -distance * slope;
                        assert!(
                            raw[index].is_finite()
                                && (raw[index] - expected).abs() <= 0.00015 * (1. + expected.abs()),
                            "distance b={b} h={h} q={i} k={j} actual={} expected={expected}",
                            raw[index]
                        );
                        if keep && causal {
                            assert!(
                                (additive[index] - expected).abs()
                                    <= 0.00015 * (1. + expected.abs()),
                                "valid mask b={b} h={h} q={i} k={j}"
                            );
                        } else {
                            assert_eq!(
                                additive[index],
                                f32::NEG_INFINITY,
                                "masked b={b} h={h} q={i} k={j}"
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(
        append_order_context_diff,
        "actual Attention context must distinguish forbidden extra append-order masking"
    );
    assert!(
        append_order_diff,
        "authored nonmonotonic positions must distinguish append-only causality"
    );
    assert!(
        cast_before_sub_diff,
        "authored near-I32-limit coordinates must distinguish cast-before-subtraction"
    );
}
#[test]
fn position_distance_rejects_wrong_coordinate_contract_before_emission_then_native_retry() {
    use onnx_genai_mobius::nn::{LinearDistanceBias, PositionBiasInputs, PositionCausalMask};
    for slopes in [vec![], vec![f32::NAN], vec![f32::INFINITY]] {
        assert!(LinearDistanceBias::new(slopes).is_err());
    }
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 32,
        max_inline_bytes: 128,
    });
    let q = graph
        .input("q", DataType::Int32, vec![1.into(), 2.into()])
        .unwrap();
    let k = graph
        .input("k", DataType::Int32, vec![1.into(), 2.into()])
        .unwrap();
    let wrong_dtype = graph
        .input("wide", DataType::Int64, vec![1.into(), 2.into()])
        .unwrap();
    let wrong_rank = graph
        .input("flat", DataType::Int32, vec![2.into()])
        .unwrap();
    let wrong_batch = graph
        .input("batch", DataType::Int32, vec![2.into(), 2.into()])
        .unwrap();
    let mut foreign = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 4,
    });
    let foreign = foreign
        .input("foreign", DataType::Int32, vec![1.into(), 2.into()])
        .unwrap();
    let mask = PositionCausalMask::new(Some(vec![0.5])).unwrap();
    for (key, expected) in [
        (wrong_dtype, "Int32"),
        (wrong_rank, "rank"),
        (wrong_batch, "batch"),
        (foreign, "different graph"),
    ] {
        let error = mask
            .forward(
                &mut graph.ops(),
                PositionBiasInputs {
                    query_positions: q.clone(),
                    key_positions: key,
                },
            )
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains(expected) || expected == "rank" && error.contains("[batch,tokens]"),
            "{expected}: {error}"
        );
    }
    let y = mask
        .forward(
            &mut graph.ops(),
            PositionBiasInputs {
                query_positions: q,
                key_positions: k,
            },
        )
        .unwrap()
        .into_value();
    graph.output("y", &y).unwrap();
    let graph = graph.finish().unwrap();
    // Failed preflight must not emit any cast/axes/bias operations.
    assert_eq!(graph.num_nodes(), 11);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph, Vec::<KeyedWeightFile>::new())
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let q = coordinate_tensor(1, 2, &[i32::MAX - 1, i32::MAX]);
    let k = coordinate_tensor(1, 2, &[i32::MAX - 1, i32::MAX]);
    let wide = Tensor::from_i64(&[1, 2], &[0, 1]).unwrap();
    let flat = Tensor::from_raw(
        DataType::Int32,
        vec![2],
        &[0i32, 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let batch = coordinate_tensor(2, 2, &[0, 1, 0, 1]);
    let y = session
        .run(&[
            ("q", &q),
            ("k", &k),
            ("wide", &wide),
            ("flat", &flat),
            ("batch", &batch),
        ])
        .unwrap()
        .remove(0)
        .to_vec_f32();
    assert_eq!(y, vec![-0., f32::NEG_INFINITY, -0.5, -0.]);
}
