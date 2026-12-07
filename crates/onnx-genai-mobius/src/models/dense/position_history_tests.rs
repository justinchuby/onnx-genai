// Metadata and cold graph preflight; real numerical/transaction tests are
// separately discovered in existing Native integration/Engine modules.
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
            .nodes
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
        graph.initializers.len(),
        fresh.initializers.len(),
        "refused history contracts must not emit parameters or literals"
    );
    assert!(graph.nodes.iter().any(|(_, n)| n.op_type == "Attention"));
    Ok(())
}
