// Real original F32 GGUF base + original GGUF factors, not an ONNX stand-in.
mod bare_lora_wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/build_gguf_lora.rs"
    ));
}
fn gguf_q_lora_factors(target: &str, outputs: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let rank = 2usize;
    let a = (0..rank * 12)
        .map(|n| ((n * 7 % 17) as f32 - 8.) * 0.13)
        .collect::<Vec<_>>();
    let b = (0..outputs * rank)
        .map(|n| ((n * 11 % 19) as f32 - 9.) * 0.11)
        .collect::<Vec<_>>();
    let facts = vec![
        ("general.type".into(), 8, bare_lora_wire::string("adapter")),
        ("adapter.type".into(), 8, bare_lora_wire::string("lora")),
        ("adapter.lora.alpha".into(), 6, 2f32.to_le_bytes().to_vec()),
    ];
    let tensors = vec![
        (
            format!("{target}.lora_a"),
            0,
            vec![rank as u64, 12],
            a.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (
            format!("{target}.lora_b"),
            0,
            vec![outputs as u64, rank as u64],
            b.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    ];
    (bare_lora_wire::container(&facts, &tensors), a, b)
}
fn gguf_lora_config(path: &std::path::Path, without_apply: bool) -> EngineConfig {
    let mut config = config();
    config.startup_lora = vec![crate::StartupLoraAdapter {
        path: path.to_owned(),
        scale: 1.,
    }];
    config.startup_lora_init_without_apply = without_apply;
    config
}
fn gguf_q_lora_scalar(scale: f32, a: &[f32], b: &[f32]) -> oracle::Fixture {
    let mut model = oracle::Fixture::new(12, vec![2, 4, 6]);
    // Independent source coefficient delta, never runtime overlay/graph code.
    // The original GGUF bytes/wire remain unchanged; only this scalar oracle
    // applies alpha/r=2/2 and the requested signed scale to its numeric matrix.
    let weight = model.weights.get_mut("blk.0.attn_q.weight").unwrap();
    for output in 0..12 {
        for input in 0..12 {
            let delta = (0..2)
                .map(|r| b[output * 2 + r] * a[r * 12 + input])
                .sum::<f32>();
            weight[output * 12 + input] += scale * delta;
        }
    }
    model
}
fn gguf_lora_request(scale: Option<f32>) -> crate::GenerateRequest {
    let mut request = crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![1, 3, 2]));
    request.options.max_new_tokens = 2;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.top_logprobs = Some(7);
    request.options.logprob_source = crate::LogprobSource::Model;
    request.options.adapter_selection = Some(
        crate::AdapterSelection::default()
            .with_row(scale.map(|scale| crate::AdapterActivation::new("startup-lora-0", scale))),
    );
    request
}
fn gguf_q_lora_assert_actual(
    engine: &mut Engine,
    scale: f32,
    a: &[f32],
    b: &[f32],
    request: crate::GenerateRequest,
) {
    let scalar = gguf_q_lora_scalar(scale, a, b);
    let actual = engine.generate(request).unwrap();
    assert_eq!(actual.token_ids.len(), 2);
    let scores = actual.logprobs.as_ref().unwrap();
    assert_eq!(scores.len(), 2);
    let mut ids = vec![1usize, 3, 2];
    for step in 0..2 {
        let expected = scalar.reference(&ids, 1., 1);
        let row = &expected["logits"][(ids.len() - 1) * 7..ids.len() * 7];
        let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let normalizer = maximum
            + (row
                .iter()
                .map(|v| f64::from(*v - maximum).exp())
                .sum::<f64>())
            .ln() as f32;
        let top = scores.get(step).unwrap().top();
        assert_eq!(top.len(), 7, "all real sampled output IDs must be compared");
        for (id, &expected_logit) in row.iter().enumerate() {
            let got = top.iter().find(|(token, _)| *token == id as u32).unwrap().1;
            near(
                &[got],
                &[expected_logit - normalizer],
                "real GGUF q-LoRA complete model logprob vector",
            );
        }
        let mut selected = 0;
        for id in 1..7 {
            if row[id] > row[selected] {
                selected = id;
            }
        }
        assert_eq!(actual.token_ids[step], selected as u32);
        ids.push(selected);
    }
    // Two generated outputs require prefill3 then one real cached forward at4;
    // the second selected output has not itself been forwarded into the cache.
    assert_eq!(engine.native_decode_session_mut().unwrap().current_len(), 4);
    let expected = scalar.reference(&ids[..4], 1., 1);
    cache_oracle(engine, &expected);
}
#[test]
fn original_f32_gguf_q_lora_uses_real_sources_full_scores_cached_steps_and_retry() {
    let root = tempfile::tempdir().unwrap();
    let external = tempfile::tempdir().unwrap();
    let base = root.path().join("original.gguf");
    let original = oracle::Fixture::new(12, vec![2, 4, 6]).bare_container();
    std::fs::write(&base, &original).unwrap();
    let adapter = external.path().join("original-adapter.gguf");
    let (factor_bytes, a, b) = gguf_q_lora_factors("blk.0.attn_q.weight", 12);
    std::fs::write(&adapter, &factor_bytes).unwrap();
    // Query-only updates need a multi-token prefix; prove sensitivity before
    // reading actual runtime output rather than accepting a zero-effect fixture.
    let baseline = gguf_q_lora_scalar(0., &a, &b).reference(&[1, 3, 2], 1., 1);
    let changed = gguf_q_lora_scalar(1., &a, &b).reference(&[1, 3, 2], 1., 1);
    assert!(
        baseline["logits"]
            .iter()
            .zip(&changed["logits"])
            .any(|(a, b)| (a - b).abs() > 0.0001 * (1. + b.abs())),
        "original q-projection fixture must distinguish a real low-rank update"
    );
    let policy = gguf_lora_config(&adapter, true);
    let prepared =
        Engine::prepare_model_source(&base, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    assert!(
        prepared.inference_metadata().unwrap().adapters.is_none(),
        "an unregistered scoped declaration must not masquerade as valid artifact metadata"
    );
    assert!(prepared.import().unwrap().adapter_product.is_some());
    let mut engine = Engine::from_prepared(prepared, policy).unwrap();
    onnx_genai_metadata::validate_metadata(&engine.metadata).unwrap();
    assert!(
        engine.metadata.adapters.is_none(),
        "registered external startup files belong to the admitted runtime catalogue, never the portable package-relative metadata namespace"
    );
    assert!(
        engine
            .adapter_service()
            .unwrap()
            .artifacts
            .contains_key("startup-lora-0")
    );
    let actual_catalogue = engine.adapter_service().unwrap();
    assert_eq!(
        std::path::Path::new(&actual_catalogue.artifacts["startup-lora-0"].weights[0].location),
        adapter.canonicalize().unwrap().as_path(),
        "runtime service must retain the real external factor path rather than invent a package-relative adapter file"
    );
    for scale in [0., 1., -1., 0.5, 0.] {
        gguf_q_lora_assert_actual(&mut engine, scale, &a, &b, gguf_lora_request(Some(scale)));
    }
    let mut bad = gguf_lora_request(None);
    bad.options.adapter_selection = Some(
        crate::AdapterSelection::default()
            .with_row([crate::AdapterActivation::new("not-registered", 1.)]),
    );
    let message = format!("{:#}", engine.generate(bad).unwrap_err());
    assert!(message.contains("not-registered"), "{message}");
    gguf_q_lora_assert_actual(&mut engine, 0., &a, &b, gguf_lora_request(None));
    let mut active = Engine::from_dir(&base, gguf_lora_config(&adapter, false)).unwrap();
    let mut inherited = gguf_lora_request(Some(1.));
    inherited.options.adapter_selection = None;
    gguf_q_lora_assert_actual(&mut active, 1., &a, &b, inherited);
    assert_eq!(std::fs::read(&base).unwrap(), original);
    assert_eq!(std::fs::read(&adapter).unwrap(), factor_bytes);
}
#[test]
fn original_gguf_adapter_scope_rejects_unprepared_or_gather_target_without_partial_service() {
    let root = tempfile::tempdir().unwrap();
    let external = tempfile::tempdir().unwrap();
    let base = root.path().join("base.gguf");
    let mut fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    // A real tied original embedding is both Gather and output projection;
    // complete-source proof must refuse, rather than adapt only its head use.
    fixture.weights.remove("output.weight");
    fixture
        .wire
        .retain(|(name, _, _, _)| name != "output.weight");
    let original = fixture.bare_container();
    std::fs::write(&base, &original).unwrap();
    let adapter = external.path().join("embedding.gguf");
    let (bytes, _, _) = gguf_q_lora_factors("token_embd.weight", 7);
    std::fs::write(&adapter, &bytes).unwrap();
    let error = match Engine::from_dir(&base, gguf_lora_config(&adapter, false)) {
        Ok(_) => panic!("unsupported complete embedding source must not publish an Engine"),
        Err(error) => error,
    };
    let message = format!("{error:#}");
    assert!(
        message.contains("token_embd.weight") && message.contains("Gather"),
        "{message}"
    );
    for target in ["blk.0.attn_norm.weight", "not.original.weight"] {
        let invalid = external.path().join(format!("{target}.gguf"));
        let (factor_bytes, _, _) = gguf_q_lora_factors(target, 12);
        std::fs::write(&invalid, &factor_bytes).unwrap();
        let error = match Engine::from_dir(&base, gguf_lora_config(&invalid, false)) {
            Ok(_) => panic!(
                "an unsupported/unknown original target must never publish a partial service"
            ),
            Err(error) => error,
        };
        assert!(format!("{error:#}").contains(target), "{error:#}");
        assert_eq!(std::fs::read(&invalid).unwrap(), factor_bytes);
    }
    let mut healthy = Engine::from_dir(&base, config()).unwrap();
    let mut request = gguf_lora_request(None);
    request.options.adapter_selection = None;
    assert_eq!(healthy.generate(request).unwrap().token_ids.len(), 2);
    let prepared =
        Engine::prepare_model_source(&base, &config(), None, ModelLoadControl::uncancelled())
            .unwrap();
    let error = match Engine::from_prepared(prepared, gguf_lora_config(&adapter, false)) {
        Ok(_) => panic!("adding adapters must not escape an unscoped prepared product"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("prepare a fresh"),
        "{error:#}"
    );
    assert_eq!(std::fs::read(&base).unwrap(), original);
    assert_eq!(std::fs::read(&adapter).unwrap(), bytes);
}

#[test]
fn original_gguf_scope_refuses_existing_generated_linear_initializer_physical_fallback() {
    let root = tempfile::tempdir().unwrap();
    let base = root.path().join("original.gguf");
    let bytes = oracle::Fixture::new(12, vec![2, 4, 6]).bare_container();
    std::fs::write(&base, &bytes).unwrap();
    let adapter = root.path().join("original-adapter.gguf");
    let (factors, _, _) = gguf_q_lora_factors("blk.0.attn_q.weight", 12);
    std::fs::write(&adapter, &factors).unwrap();
    let prepared = Engine::prepare_model_source(
        &base,
        &gguf_lora_config(&adapter, true),
        None,
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    let imported = prepared.import().unwrap();
    let admitted_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
        &imported.sources,
        imported.sources.len(),
        bytes.len(),
        || Ok(()),
    )
    .unwrap();
    let mut built = onnx_genai_mobius::gguf::build(
        &admitted_group,
        onnx_genai_mobius::gguf::BuildOptions {
            sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
            context_limit: None,
            cache_dtype: DataType::Float32,
            max_layers: 16,
            max_tensors: 1000,
            max_nodes: 10000,
            max_inline_bytes: 65536,
        },
    )
    .unwrap();
    let name = "diagnostic.generated.linear.weight";
    assert!(
        built
            .source_bindings
            .iter()
            .all(|binding| binding.name != name)
    );
    // A real legal rank-two coefficient exists in the source-preserving graph,
    // but is deliberately not an original GGUF tensor binding. Complete linear
    // applicability must not grant the missing original-source authorization.
    let activation = built.graph.create_named_value(
        "diagnostic.activation",
        DataType::Float32,
        onnx_runtime_ir::static_shape([1, 2]),
    );
    built.graph.add_input(activation);
    let weight = built.graph.create_named_value(
        name,
        DataType::Float32,
        onnx_runtime_ir::static_shape([2, 2]),
    );
    built.graph.set_initializer(
        weight,
        onnx_runtime_ir::WeightRef::Inline(
            onnx_runtime_ir::TensorData::from_raw(
                DataType::Float32,
                vec![2, 2],
                [1f32, 2., 3., 4.]
                    .into_iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            )
            .into(),
        ),
    );
    let output = built.graph.create_named_value(
        "diagnostic.output",
        DataType::Float32,
        onnx_runtime_ir::static_shape([1, 2]),
    );
    built.graph.insert_node(onnx_runtime_ir::Node::new(
        onnx_runtime_ir::NodeId(0),
        "MatMul",
        vec![Some(activation), Some(weight)],
        vec![output],
    ));
    built.graph.add_output(output);
    built.graph.validate().unwrap();
    assert!(
        onnx_runtime_ir::parameter_overlay::plan_parameter_overlays(
            built.graph.clone(),
            &[name.into()]
        )
        .is_ok(),
        "the generated matrix is physically present and has a real proved linear use"
    );
    let scope = super::super::gguf_adapters::ImportedAdapterProduct::prepare(
        &mut built,
        prepared.inference_metadata().unwrap(),
        1,
    )
    .unwrap();
    let onnx_genai_metadata::AdapterTargetRequest::Discover {
        source_identity:
            onnx_genai_metadata::AdapterSourceParameterIdentity::OriginalParameterNames {
                metadata_property,
            },
        ..
    } = &scope.declaration().targets
    else {
        panic!("direct original source scope must declare exact original identities")
    };
    let source = onnx_runtime_ir::parameter_overlay::ParameterSource::OriginalName {
        property: std::sync::Arc::from(metadata_property.as_str()),
        name: name.into(),
    };
    assert_eq!(
        onnx_runtime_ir::parameter_overlay::resolve_parameter_sources(
            &built.graph,
            std::slice::from_ref(&source)
        )
        .unwrap(),
        vec![name.to_owned()],
        "ordinary ONNX physical-name fallback intentionally remains available in the generic resolver"
    );
    let error = scope.validate_requested(&[source]).unwrap_err();
    assert!(
        format!("{error:#}").contains("not an admitted original GGUF tensor binding"),
        "{error:#}"
    );
    let original = onnx_runtime_ir::parameter_overlay::ParameterSource::OriginalName {
        property: std::sync::Arc::from(metadata_property.as_str()),
        name: "blk.0.attn_q.weight".into(),
    };
    scope.validate_requested(&[original]).unwrap();
    assert_eq!(std::fs::read(&base).unwrap(), bytes);
    assert_eq!(std::fs::read(&adapter).unwrap(), factors);
}
