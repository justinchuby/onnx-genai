// Metadata and cold graph preflight; real numerical/transaction tests are
// separately discovered in existing Native integration/Engine modules.
#[test]
fn prefix_window_dense_export_executes_attention_with_discontinuous_history() -> Result<()> {
    use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};

    let mut def = position_definition(None, None);
    causal(&mut def.layers[0]).mask = CausalMaskPolicy::PrefixWindow {
        prefix: 2,
        window: 3,
    };
    let exported = lower(&resolve(def, 4, 64)?, 1024, 4096)?;
    assert_eq!(
        exported.decoder.kv_ownership,
        Some(onnx_genai_metadata::KvOwnership::Owned)
    );
    assert_eq!(
        exported.decoder.state_groups[0].kind,
        onnx_genai_metadata::StateKind::SlidingAttention
    );
    assert_eq!(
        exported.decoder.state_groups[0].update,
        Some(onnx_genai_metadata::StateUpdate::Append)
    );
    let attention = exported
        .graph
        .nodes()
        .values()
        .find(|node| node.op_type == "Attention")
        .unwrap();
    assert_eq!(
        attention.attr("is_causal").and_then(Attribute::as_int),
        Some(0)
    );
    let producer = |value| {
        exported
            .graph
            .nodes()
            .values()
            .find(|node| node.outputs().contains(&Some(value)))
            .unwrap()
    };
    let mask = producer(attention.inputs()[3].unwrap());
    assert_eq!(mask.op_type, "And");
    let union = producer(mask.inputs()[0].unwrap());
    assert_eq!(union.op_type, "Or");
    assert_eq!(producer(union.inputs()[0].unwrap()).op_type, "Less");
    assert_eq!(producer(union.inputs()[1].unwrap()).op_type, "Greater");
    let causal = producer(mask.inputs()[1].unwrap());
    assert_eq!(causal.op_type, "LessOrEqual");
    let history_layout = producer(causal.inputs()[0].unwrap());
    assert_eq!(history_layout.op_type, "Unsqueeze");
    let history_cast = producer(history_layout.inputs()[0].unwrap());
    assert_eq!(history_cast.op_type, "Cast");
    let history = producer(history_cast.inputs()[0].unwrap());
    assert_eq!(history.op_type, "Concat");
    assert_eq!(
        exported
            .graph
            .value(history.inputs()[0].unwrap())
            .name
            .as_deref(),
        Some("past_position_history")
    );
    assert_eq!(
        exported
            .graph
            .value(history.inputs()[1].unwrap())
            .name
            .as_deref(),
        Some("position_ids")
    );
    assert!(
        exported
            .decoder
            .state_pairs
            .as_ref()
            .unwrap()
            .iter()
            .any(|pair| pair.input == "past_position_history")
    );

    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 100,
        max_inline_bytes: 4096,
    });
    let past = graph.symbol("past")?;
    let query = graph.input("q", DataType::Float32, vec![1.into(), 2.into(), 1.into()])?;
    let key = graph.input("k", DataType::Float32, vec![1.into(), 2.into(), 1.into()])?;
    let value = graph.input("v", DataType::Float32, vec![1.into(), 2.into(), 1.into()])?;
    let pk = graph.input(
        "pk",
        DataType::Float32,
        vec![1.into(), 1.into(), past, 1.into()],
    )?;
    let pv = graph.input(
        "pv",
        DataType::Float32,
        vec![1.into(), 1.into(), past, 1.into()],
    )?;
    let positions = graph.input("positions", DataType::Int32, vec![1.into(), 2.into()])?;
    let history = graph.input("history", DataType::Int32, vec![1.into(), past])?;
    let history = graph.ops().onnx(
        "Concat",
        &[(&history).into(), (&positions).into()],
        &[("axis", Attribute::Int(1))],
    )?;
    let mask = nn::PrefixWindowMask::new(2, 3)?;
    let (context, cache) = causal_attention(
        &mut graph.ops(),
        query,
        key,
        value,
        KvValues { key: pk, value: pv },
        CausalAttentionOptions {
            query_heads: 1,
            kv_heads: 1,
            cache_dtype: DataType::Float32,
            scale: None,
            softcap: None,
            sinks: None,
            mask: CausalAttentionMask::PrefixWindow {
                mask: &mask,
                positions: &positions,
                history: &history,
            },
        },
    )?;
    graph.output("context", &context)?;
    graph.output("present_key", &cache.key)?;
    graph.output("present_value", &cache.value)?;
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph.finish()?, vec![])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let run = |session: &mut InferenceSession, coordinates: &[i32], retained: &[f32]| {
        let rows = retained.len();
        let qk = Tensor::from_f32(&[1, 2, 1], &[0.; 2]).unwrap();
        let v = Tensor::from_f32(&[1, 2, 1], &[7., 8.]).unwrap();
        let pk = Tensor::zeros(DataType::Float32, vec![1, 1, rows, 1]).unwrap();
        let pv = Tensor::from_f32(&[1, 1, rows, 1], retained).unwrap();
        let coords = |values: &[i32]| {
            Tensor::from_raw(
                DataType::Int32,
                vec![1, values.len()],
                &values
                    .iter()
                    .flat_map(|x| x.to_ne_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let outputs = session
            .run(&[
                ("q", &qk),
                ("k", &qk),
                ("v", &v),
                ("pk", &pk),
                ("pv", &pv),
                ("positions", &coords(&[7, 8])),
                ("history", &coords(coordinates)),
            ])
            .unwrap();
        assert_eq!(outputs[2].shape, [1, 1, rows + 2, 1]);
        outputs[0].try_as_slice_f32().unwrap().to_vec()
    };
    let dense = run(
        &mut session,
        &[0, 1, 2, 3, 4, 5, 6],
        &[10., 20., 100., 200., 300., 5., 6.],
    );
    let retained = run(&mut session, &[0, 1, 5, 6], &[10., 20., 5., 6.]);
    assert_eq!(dense.len(), 2);
    for ((dense, retained), expected) in dense.into_iter().zip(retained).zip([9.6, 10.2]) {
        assert!((dense - retained).abs() < 1e-5);
        assert!((retained - expected).abs() < 1e-5);
    }
    Ok(())
}

fn position_definition(slopes: Option<Vec<f32>>, window: Option<usize>) -> DenseDefinition {
    let mut def = definition();
    def.position = PositionEncoding::None;
    causal(&mut def.layers[0]).mask = CausalMaskPolicy::PositionOrder { slopes, window };
    def
}
#[test]
fn position_order_task_declares_real_i32_bounded_history_without_fake_kv_or_sources() -> Result<()>
{
    use onnx_genai_metadata::{
        DecoderStateInitializerOrigin, LiteralValue, ShapeRecurrence, StateKind, StateUpdate,
    };
    for slopes in [None, Some(vec![0., 0.25, -0.5, 1.])] {
        let def = position_definition(slopes, None);
        let expected = def.tensors.keys().cloned().collect::<Vec<_>>();
        let resolved = resolve(def, 4, 64)?;
        let module = DenseDecoder::new(resolved, 4096)?;
        let built = CausalLMTask {
            options: crate::models::decoder::TaskOptions {
                context_limit: std::num::NonZeroUsize::new(5),
                ..Default::default()
            },
        }
        .build(
            &module,
            Limits {
                max_nodes: 1024,
                max_inline_bytes: 4096,
            },
        )?;
        assert_eq!(
            built
                .source_bindings
                .iter()
                .map(|b| b.name.clone())
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(built.decoder.kv_inputs.as_ref().unwrap().len(), 2);
        let raw = built
            .decoder
            .state_groups
            .iter()
            .find(|g| g.name == "position_history")
            .unwrap();
        assert_eq!(raw.kind, StateKind::Recurrent);
        assert_eq!(raw.update, Some(StateUpdate::Replace));
        assert_eq!(raw.sequence_axis, None);
        assert!(!raw.reuse.prefix_reusable && !raw.reuse.evictable_prefix);
        assert_eq!(raw.capabilities.rollback_positions, None);
        let port = &raw.ports[0];
        assert_eq!(port.input, "past_position_history");
        assert_eq!(port.output, "present_position_history");
        assert_eq!(port.layer, None);
        assert_eq!(port.role, None);
        assert_eq!(port.contract.dtype, "int32");
        assert_eq!(port.maximum_extent, Some(5));
        assert!(matches!(
            port.recurrence,
            ShapeRecurrence::Bounded { axis: 1, .. }
        ));
        let seed = port.initializer.as_ref().unwrap();
        assert_eq!(seed.origin, DecoderStateInitializerOrigin::Literal);
        assert_eq!(seed.value, LiteralValue::Elements(vec![]));
        assert_eq!(
            seed.contract.shape[1],
            onnx_genai_metadata::TensorDimension::Fixed(0)
        );
        let info = built.graph_info()?;
        let tokens = onnx_genai_metadata::TokenFacts {
            eos_token_id: vec![3],
            ..Default::default()
        };
        let facts = built.metadata_facts();
        let product = crate::metadata::decoder_metadata(
            built.decoder.clone(),
            0,
            &info,
            onnx_genai_metadata::ComponentImplementation::Graph,
            facts,
            &tokens,
        )?;
        let workflow = product.into_metadata().pipeline.unwrap().workflow;
        let canonical = onnx_genai_metadata::decoder_abi(&workflow, "decoder").unwrap();
        let declared = canonical
            .state_groups
            .iter()
            .find(|g| g.ports.iter().any(|p| p.input == "past_position_history"))
            .unwrap();
        assert_eq!(declared.ports[0].contract.dtype, "int32");
        assert_eq!(declared.ports[0].maximum_extent, Some(5));
        assert_eq!(declared.update, Some(StateUpdate::Replace));
        assert!(
            canonical
                .state_groups
                .iter()
                .all(|g| !g.reuse.prefix_reusable && !g.reuse.evictable_prefix)
        );
        let positions = info
            .inputs
            .iter()
            .find(|p| p.name == "position_ids")
            .unwrap();
        assert_eq!(positions.dtype, "int32");
        for (_, node) in built
            .graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "Attention")
        {
            assert!(matches!(
                node.attributes.get("is_causal"),
                Some(Attribute::Int(0))
            ));
        }
    }
    // The old append policy has neither coordinate-state IO nor mask literals.
    let old = lower(&resolve(definition(), 4, 64)?, 1024, 4096)?;
    assert!(old.decoder.state_pairs.is_none());
    assert!(
        old.decoder
            .state_groups
            .iter()
            .all(|g| g.name != "position_history" && g.reuse.prefix_reusable)
    );
    Ok(())
}
#[test]
fn position_history_requires_exact_coordinate_cache_contract_before_nodes_then_valid_retry()
-> Result<()> {
    let module = DenseDecoder::new(resolve(position_definition(None, None), 4, 64)?, 4096)?;
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 1024,
        max_inline_bytes: 4096,
    });
    let embeddings = graph.input(
        "embeddings",
        DataType::Float32,
        vec![2.into(), 2.into(), 16.into()],
    )?;
    let positions = graph.input("positions", DataType::Int32, vec![2.into(), 2.into()])?;
    let history = graph.input("history", DataType::Int32, vec![2.into(), 3.into()])?;
    let bad_history = graph.input("wide_history", DataType::Int64, vec![2.into(), 3.into()])?;
    assert!(PositionHistory::new(&graph.ops(), bad_history).is_err());
    let key = graph.input(
        "key",
        DataType::Float32,
        vec![2.into(), 2.into(), 3.into(), 4.into()],
    )?;
    let value = graph.input(
        "value",
        DataType::Float32,
        vec![2.into(), 2.into(), 3.into(), 4.into()],
    )?;
    let wrong_key = graph.input(
        "wrong_key",
        DataType::Float32,
        vec![2.into(), 2.into(), 4.into(), 4.into()],
    )?;
    let owned = PositionHistory::new(&graph.ops(), history)?;
    let lower = module.lower(std::num::NonZeroUsize::new(5).unwrap())?;
    for (history, key, expected) in [
        (None, key.clone(), "requires_history=true"),
        (
            Some(owned.clone()),
            wrong_key,
            "must share exact batch/past",
        ),
    ] {
        let error = lower
            .forward(
                &mut graph.ops(),
                DenseInputs {
                    embeddings: embeddings.clone(),
                    positions: positions.clone(),
                    caches: vec![KvValues {
                        key,
                        value: value.clone(),
                    }],
                    position_history: history,
                },
            )
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains(expected), "{error}");
    }
    let good = lower.forward(
        &mut graph.ops(),
        DenseInputs {
            embeddings,
            positions,
            caches: vec![KvValues { key, value }],
            position_history: Some(owned),
        },
    )?;
    graph.output(
        "history_output",
        good.position_history.as_ref().unwrap().value(),
    )?;
    let graph = graph.finish()?;
    let mut fresh = GraphBuilder::new(Limits {
        max_nodes: 1024,
        max_inline_bytes: 4096,
    });
    let embeddings = fresh.input(
        "embeddings",
        DataType::Float32,
        vec![2.into(), 2.into(), 16.into()],
    )?;
    let positions = fresh.input("positions", DataType::Int32, vec![2.into(), 2.into()])?;
    let history = fresh.input("history", DataType::Int32, vec![2.into(), 3.into()])?;
    let history = PositionHistory::new(&fresh.ops(), history)?;
    let key = fresh.input(
        "key",
        DataType::Float32,
        vec![2.into(), 2.into(), 3.into(), 4.into()],
    )?;
    let value = fresh.input(
        "value",
        DataType::Float32,
        vec![2.into(), 2.into(), 3.into(), 4.into()],
    )?;
    let output = lower.forward(
        &mut fresh.ops(),
        DenseInputs {
            embeddings,
            positions,
            caches: vec![KvValues { key, value }],
            position_history: Some(history),
        },
    )?;
    fresh.output(
        "history_output",
        output.position_history.as_ref().unwrap().value(),
    )?;
    let fresh = fresh.finish()?;
    assert_eq!(
        graph.num_nodes(),
        fresh.num_nodes(),
        "refused history contracts must not emit partial graph operations"
    );
    assert_eq!(
        graph.initializers().len(),
        fresh.initializers().len(),
        "refused history contracts must not emit parameters or literals"
    );
    assert!(graph.nodes().iter().any(|(_, n)| n.op_type == "Attention"));
    Ok(())
}

#[test]
fn rotary_phases_deduplicate_identical_configs_and_preserve_distinct_ones() -> Result<()> {
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 256,
        max_inline_bytes: 4096,
    });
    let positions = graph.input("position_ids", DataType::Int64, vec![1.into(), 4.into()])?;
    let r_a1 = Rotary::new(8, 10000., 1., RotaryLayout::AdjacentPairs, None, 1.)?;
    let r_a2 = Rotary::new(8, 10000., 1., RotaryLayout::AdjacentPairs, None, 1.)?;
    let r_scaled = Rotary::new(8, 10000., 2., RotaryLayout::AdjacentPairs, None, 1.)?;
    let r_theta = Rotary::new(8, 1000000., 1., RotaryLayout::AdjacentPairs, None, 1.)?;

    let (cos_a1, sin_a1) = r_a1.phases(&mut graph.ops(), &positions)?;
    let (cos_a2, sin_a2) = r_a2.phases(&mut graph.ops(), &positions)?;
    let (cos_s, sin_s) = r_scaled.phases(&mut graph.ops(), &positions)?;
    let (cos_t, sin_t) = r_theta.phases(&mut graph.ops(), &positions)?;

    assert_eq!(cos_a1, cos_a2, "identical rotary configs must reuse cos");
    assert_eq!(sin_a1, sin_a2, "identical rotary configs must reuse sin");
    assert_ne!(cos_a1, cos_s, "distinct scale must not alias cos");
    assert_ne!(cos_a1, cos_t, "distinct base must not alias cos");

    for (name, v) in [
        ("cos_a", cos_a1),
        ("sin_a", sin_a1),
        ("cos_s", cos_s),
        ("sin_s", sin_s),
        ("cos_t", cos_t),
        ("sin_t", sin_t),
    ] {
        graph.output(name, &v)?;
    }
    let built = graph.finish()?;
    let count = |op: &str| built.nodes().values().filter(|n| n.op_type == op).count();
    assert_eq!(count("Cos"), 3, "two identical configs share one Cos");
    assert_eq!(count("Sin"), 3, "two identical configs share one Sin");
    assert_eq!(
        count("Div"),
        1,
        "scale == 1.0 elides Div; only scale == 2.0 emits Div"
    );

    // Conflicting factor descriptors with the same name and logical shape must
    // still miss the memo cache and trigger OpBuilder's parameter conflict error.
    let mut conflict_graph = GraphBuilder::new(Limits {
        max_nodes: 256,
        max_inline_bytes: 4096,
    });
    let c_pos = conflict_graph.input("position_ids", DataType::Int64, vec![1.into(), 4.into()])?;
    let f32_factors = Parameter::new(TensorBinding {
        name: "rope_factors".into(),
        storage_dtype: DataType::Float32,
        storage_shape: vec![4],
        logical_shape: vec![4],
        packed_format: None,
    });
    let f16_factors = Parameter::new(TensorBinding {
        name: "rope_factors".into(),
        storage_dtype: DataType::Float16,
        storage_shape: vec![4],
        logical_shape: vec![4],
        packed_format: None,
    });
    let r_f32 = Rotary::new(
        8,
        10000.,
        1.,
        RotaryLayout::AdjacentPairs,
        Some(f32_factors),
        1.,
    )?;
    let r_f16 = Rotary::new(
        8,
        10000.,
        1.,
        RotaryLayout::AdjacentPairs,
        Some(f16_factors),
        1.,
    )?;
    let _ = r_f32.phases(&mut conflict_graph.ops(), &c_pos)?;
    assert!(
        r_f16.phases(&mut conflict_graph.ops(), &c_pos).is_err(),
        "conflicting rotary factor storage_dtype must not silently hit memo cache"
    );
    Ok(())
}
