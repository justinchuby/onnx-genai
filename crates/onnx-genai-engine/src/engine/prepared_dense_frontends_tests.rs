// Authored tiny original GGUF Engine boundaries; scalar math stays in source fixtures.
#[allow(dead_code)]
mod dense_frontend_engine_source {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/mpt_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/command_r_conditioning.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/command_r_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/olmo1_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/starcoder_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/deci_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/gptneox_fixture.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/stablelm_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/olmo2_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/internlm2_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/phi3_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/orion_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/qwen_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/exaone_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/arcee_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/jais2_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/scaled_dense_source.rs"
    ));
}
#[allow(dead_code)]
mod routed_frontend_engine_source {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/qwen2moe_fixture.rs"
    ));
}
mod olmoe_frontend_engine_source {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/olmoe_fixture.rs"
    ));
}
struct DenseFrontendEngineCase<F> {
    label: &'static str,
    original: Vec<u8>,
    wrapped: Vec<u8>,
    source_context: usize,
    effective_context: usize,
    inactive_sources: Vec<String>,
    vocab: usize,
    destructive_recurrent: bool,
    tolerance: f32,
    expected_logits: F,
}
type FrontendStateObserver<'a> = dyn FnMut(&mut Engine, &'static str) -> anyhow::Result<()> + 'a;
fn check_prepared_native_frontend_source<F: Fn(&[u32]) -> Vec<f32>>(
    case: DenseFrontendEngineCase<F>,
) -> anyhow::Result<serde_json::Value> {
    check_prepared_native_frontend_source_with_state(case, None)
}
fn check_prepared_native_frontend_source_with_state<F: Fn(&[u32]) -> Vec<f32>>(
    case: DenseFrontendEngineCase<F>,
    mut observer: Option<&mut FrontendStateObserver<'_>>,
) -> anyhow::Result<serde_json::Value> {
    use sha2::{Digest, Sha256};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let original_before = case.original.clone();
    let original = onnx_runtime_loader::gguf_index(&case.original, case.original.len() as u64)?;
    let wrapped = onnx_runtime_loader::gguf_index(&case.wrapped, case.wrapped.len() as u64)?;
    assert_eq!(
        original.tensors.len(),
        wrapped.tensors.len(),
        "{} tokenizer adds no tensors",
        case.label
    );
    let embedding = &original.tensors["token_embd.weight"];
    assert_eq!(embedding.storage.shape[0], case.vocab);
    assert_eq!(case.vocab, 7, "explicit seven-token fixture contract");
    for (name, tensor) in &original.tensors {
        let other = &wrapped.tensors[name];
        assert_eq!(
            tensor.storage.dtype, other.storage.dtype,
            "{} {name}",
            case.label
        );
        assert_eq!(
            tensor.storage.shape, other.storage.shape,
            "{} {name}",
            case.label
        );
        assert_eq!(
            tensor.decoded_shape, other.decoded_shape,
            "{} {name}",
            case.label
        );
        assert_eq!(
            tensor.packed_format, other.packed_format,
            "{} {name}",
            case.label
        );
        assert_eq!(
            tensor.storage.bytes, other.storage.bytes,
            "{} {name}",
            case.label
        );
        let a = &case.original[tensor.storage.offset..tensor.storage.offset + tensor.storage.bytes];
        let b = &case.wrapped[other.storage.offset..other.storage.offset + other.storage.bytes];
        assert_eq!(
            a, b,
            "{} original {name} payload must not change",
            case.label
        );
    }
    for (name, value) in &original.metadata {
        let other = wrapped.metadata.get(name).unwrap();
        use onnx_runtime_loader::GgufMetadataValue as M;
        fn same_original_fact(a: M<'_>, b: M<'_>) -> bool {
            match (a, b) {
                (M::String(a), M::String(b)) => a == b,
                (M::Uint32(a), M::Uint32(b)) => a == b,
                (M::Float32(a), M::Float32(b)) => a.to_bits() == b.to_bits(),
                (M::Bool(a), M::Bool(b)) => a == b,
                (M::Array(a), M::Array(b)) => {
                    let mut a = a.iter();
                    let mut b = b.iter();
                    loop {
                        match (a.next(), b.next()) {
                            (None, None) => return true,
                            (Some(Ok(a)), Some(Ok(b))) if same_original_fact(a, b) => {}
                            _ => return false,
                        }
                    }
                }
                _ => false,
            }
        }
        let unchanged = same_original_fact(*value, *other);
        assert!(
            unchanged,
            "{} original scalar fact {name} must remain exact",
            case.label
        );
    }
    assert!(!original.metadata.contains_key("tokenizer.huggingface.json"));
    assert!(wrapped.metadata.contains_key("tokenizer.huggingface.json"));
    assert!(case.effective_context >= 6 && case.effective_context < case.source_context);
    let root = tempfile::tempdir()?;
    let path = root.path().join("original-tokenizer-opt-in.gguf");
    std::fs::write(&path, &case.wrapped)?;
    let mut policy = config();
    policy.context_limit = std::num::NonZeroUsize::new(case.effective_context);
    let prepared =
        Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())?;
    onnx_genai_metadata::validate(prepared.inference_metadata().unwrap()).map_err(|errors| {
        anyhow::anyhow!(
            "{} prepared inference metadata invalid: {}",
            case.label,
            errors.join("; ")
        )
    })?;
    let actual_workflow = &prepared
        .inference_metadata()
        .unwrap()
        .pipeline
        .as_ref()
        .unwrap()
        .workflow;
    let actual_abi = onnx_genai_metadata::decoder_abi(
        actual_workflow,
        onnx_genai_metadata::decoder_workflow::DECODER_COMPONENT,
    )
    .ok_or_else(|| {
        anyhow::anyhow!(
            "{} prepared canonical workflow has no decoder ABI",
            case.label
        )
    })?;
    let cache_source_ordinals = actual_abi
        .state_groups
        .iter()
        .flat_map(|g| &g.ports)
        .filter_map(|p| p.layer)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let imported = prepared.import().unwrap();
    assert_eq!(imported.source_context, case.source_context);
    assert_eq!(imported.effective_context, case.effective_context);
    assert_eq!(imported.sources.len(), 1);
    assert_eq!(
        imported.sources[0].mapping().bytes(),
        case.wrapped.as_slice()
    );
    let prepared_identity = imported
        .identity
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let source_identity = imported.sources[0].mapping().identity();
    let source_pointer = imported.sources[0].mapping().bytes().as_ptr();
    let inactive = case
        .inactive_sources
        .iter()
        .map(String::as_str)
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        inactive.len(),
        case.inactive_sources.len(),
        "{} inactive keys are unique",
        case.label
    );
    assert!(
        inactive
            .iter()
            .all(|name| original.tensors.contains_key(*name)),
        "{} inactive keys are original source facts",
        case.label
    );
    let expected_active = original
        .tensors
        .keys()
        .filter(|name| !inactive.contains(name.as_str()))
        .cloned()
        .collect::<std::collections::BTreeSet<_>>();
    let actual_active = imported
        .graph
        .initializers()
        .iter()
        .filter(|(_, weight)| matches!(weight, onnx_runtime_ir::WeightRef::Unresolved { .. }))
        .map(|(id, _)| imported.graph.value(*id).name.clone().unwrap())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        actual_active, expected_active,
        "{} actual graph must emit exactly the expected active original parameters",
        case.label
    );
    let assert_original_owner = |engine: &mut Engine| {
        let store = engine
            .native_decode_session_mut()
            .unwrap()
            .inference_session()
            .initializer_store();
        let mappings = store.retained_external_mappings().collect::<Vec<_>>();
        assert_eq!(
            mappings.len(),
            1,
            "{} one original admitted source owner",
            case.label
        );
        assert_eq!(mappings[0].identity(), source_identity);
        assert_eq!(mappings[0].bytes().as_ptr(), source_pointer);
        for name in &expected_active {
            let weight = store.named_initializer(name).unwrap();
            let storage = &wrapped.tensors[name].storage;
            assert_eq!(
                store.external_mmap_provenance(weight.weight()).unwrap(),
                (source_identity, storage.offset, storage.bytes),
                "{} original {name} initializer retains its exact source owner and byte range",
                case.label
            );
        }
        for name in &inactive {
            assert!(
                store.named_initializer(name).is_none(),
                "{} inactive original {name} must not be emitted",
                case.label
            );
        }
    };
    let mut mismatch = policy.clone();
    mismatch.context_limit = std::num::NonZeroUsize::new(case.effective_context + 1);
    let error = match Engine::from_prepared(prepared.clone(), mismatch) {
        Ok(_) => anyhow::bail!("{} stale context capability accepted", case.label),
        Err(e) => e,
    };
    assert!(
        format!("{error:#}").contains("effective context"),
        "{error:#}"
    );
    let ids = [1u32, 3, 2, 5, 4, 2];
    let compare = |actual: &crate::LogitsBatch, end: usize, start: usize| {
        let expected = (case.expected_logits)(&ids[..end]);
        assert_eq!(expected.len(), end * case.vocab);
        assert_eq!(actual.len(), end - start);
        assert!(actual.iter().all(|row| row.len() == case.vocab));
        let actual = actual.iter().flatten().copied().collect::<Vec<_>>();
        let expected = &expected[start * case.vocab..];
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= case.tolerance * (1. + b.abs()),
                "{} full logits {i}: Native {a}, scalar {b}",
                case.label
            );
        }
    };
    let mut comparisons = 0;
    for chunks in [vec![6usize], vec![2, 1, 2, 1]] {
        let mut engine = Engine::from_prepared(prepared.clone(), policy.clone())?;
        assert_original_owner(&mut engine);
        let mut end = 0;
        for count in chunks {
            let start = end;
            end += count;
            let session = engine.native_decode_session_mut().unwrap();
            assert_eq!(
                session.has_recurrent_state_public(),
                case.destructive_recurrent
            );
            assert_eq!(session.current_len(), start);
            let actual = session.decode(&ids[start..end], start)?;
            assert_eq!(session.current_len(), end);
            compare(&actual, end, start);
            comparisons += (end - start) * case.vocab;
            if let Some(observe) = observer.as_deref_mut() {
                observe(&mut engine, "after_decode")?;
            }
        }
        engine.native_decode_session_mut().unwrap().reset()?;
        assert_eq!(engine.native_decode_session_mut().unwrap().current_len(), 0);
        if let Some(observe) = observer.as_deref_mut() {
            observe(&mut engine, "after_reset")?;
        }
        let session = engine.native_decode_session_mut().unwrap();
        let actual = session.decode(&ids, 0)?;
        assert_eq!(session.current_len(), 6);
        compare(&actual, 6, 0);
        comparisons += 6 * case.vocab;
        if let Some(observe) = observer.as_deref_mut() {
            observe(&mut engine, "after_reset_decode")?;
        }
    }
    // Logical generation admission is separate from prepared identity and raw decode.
    let mut engine = Engine::from_prepared(prepared.clone(), policy)?;
    assert_original_owner(&mut engine);
    let forwards = Arc::new(AtomicUsize::new(0));
    let request = |tokens: Vec<u32>| {
        let mut request = crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(tokens));
        request.options = crate::GenerateOptions {
            max_new_tokens: 1,
            max_context: Some(64),
            greedy: true,
            stop_on_eos: false,
            ..Default::default()
        };
        let seen = Arc::clone(&forwards);
        crate::PipelineGenerateRequest::new(request).with_generation_control(
            crate::GenerationControl::new().with_checkpoint(move |boundary| {
                if boundary == crate::GenerationBoundary::AfterDecoderForward {
                    seen.fetch_add(1, Ordering::SeqCst);
                }
                Ok(())
            }),
        )
    };
    let before = engine.native_decode_session_mut().unwrap().current_len();
    let error = engine
        .generate_with_pipeline_request(request(vec![1; case.effective_context + 1]))
        .unwrap_err();
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<crate::ContextLimitError>()),
        "{} {error:#}",
        case.label
    );
    assert_eq!(
        forwards.load(Ordering::SeqCst),
        0,
        "{} cap refuses before actual forward",
        case.label
    );
    assert_eq!(
        engine.native_decode_session_mut().unwrap().current_len(),
        before
    );
    if let Some(observe) = observer.as_deref_mut() {
        observe(&mut engine, "after_cap_refusal")?;
    }
    let retry = engine.generate_with_pipeline_request(request(vec![1, 3]))?;
    assert_eq!(retry.token_ids.len(), 1);
    assert!(
        forwards.load(Ordering::SeqCst) > 0,
        "{} retry executes",
        case.label
    );
    assert!(engine.native_decode_session_mut().unwrap().current_len() >= 2);
    if let Some(observe) = observer {
        observe(&mut engine, "after_healthy_retry")?;
    }
    drop(engine);
    drop(prepared);
    assert_eq!(std::fs::read(&path)?, case.wrapped);
    assert_eq!(case.original, original_before);
    Ok(
        serde_json::json!({"label":case.label,"prepared_identity":prepared_identity,"cache_source_ordinals":cache_source_ordinals,"original_sha256":format!("{:x}",Sha256::digest(&case.original)),"wrapped_sha256":format!("{:x}",Sha256::digest(&case.wrapped)),"original_bytes":case.original.len(),"wrapped_bytes":case.wrapped.len(),"source_context":case.source_context,"effective_context":case.effective_context,"vocab":case.vocab,"whole_cached_reset_logits_compared":comparisons,"fixed_tolerance":case.tolerance,"request_refusal_before_forward":true,"healthy_retry_forwards":forwards.load(Ordering::SeqCst),"scope":"authored tiny source plus explicit test tokenizer; actual Native whole/cache/reset and request admission; no pretrained tokenizer or full checkpoint claim"}),
    )
}
#[test]
fn original_dense_frontends_prepared_native_engine_eight_sources_whole_cache_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = Vec::new();
    for parallel in [false, true] {
        let fixture = dense_frontend_engine_source::Fixture::gptneox(parallel, 2, Some(4), 23);
        let original = fixture.gptneox_bytes();
        let wrapped = fixture.gptneox_bytes_with_tokenizer();
        let vocab = fixture.vocab;
        records.push(check_prepared_native_frontend_source(DenseFrontendEngineCase{label:if parallel{"neox-dual-parallel"}else{"neox-sequential"},original,wrapped,source_context:19, effective_context: 6, inactive_sources: Vec::new(),vocab,destructive_recurrent:false,tolerance:0.00015,expected_logits:move |ids:&[u32]|fixture.reference(&ids.iter().map(|v|*v as usize).collect::<Vec<_>>(),1.,1)["logits"].clone()})?);
    }
    for (parallel, qk, fused) in [(false, false, false), (true, true, true)] {
        let fixture = dense_frontend_engine_source::Fixture::stablelm(parallel, qk);
        let original = fixture.stablelm_bytes(fused);
        let wrapped = fixture.stablelm_bytes_with_tokenizer(fused);
        let vocab = fixture.vocab;
        records.push(check_prepared_native_frontend_source(DenseFrontendEngineCase{label:if parallel{"stablelm-parallel-head-layernorm-fused"}else{"stablelm-sequential-plain"},original,wrapped,source_context:64, effective_context: 6, inactive_sources: Vec::new(),vocab,destructive_recurrent:false,tolerance:0.00015,expected_logits:move |ids:&[u32]|fixture.reference(&ids.iter().map(|v|*v as usize).collect::<Vec<_>>(),1.,1)["logits"].clone()})?);
    }
    for fused in [false, true] {
        let fixture = routed_frontend_engine_source::Fixture::new(fused, fused, true, false);
        let original = fixture.bytes();
        let wrapped = fixture.bytes_with_tokenizer();
        records.push(check_prepared_native_frontend_source(
            DenseFrontendEngineCase {
                label: if fused {
                    "qwen2moe-fused-qkv-experts"
                } else {
                    "qwen2moe-separate-qkv-experts"
                },
                original,
                wrapped,
                source_context: 19,
                effective_context: 6,
                inactive_sources: Vec::new(),
                vocab: routed_frontend_engine_source::V,
                destructive_recurrent: false,
                tolerance: 0.00015,
                expected_logits: move |ids: &[u32]| {
                    fixture.expected(
                        &ids.iter().map(|v| i64::from(*v)).collect::<Vec<_>>(),
                        &(0..ids.len()).map(|v| v as i64).collect::<Vec<_>>(),
                        routed_frontend_engine_source::Wrong::default(),
                    )["logits"]
                        .clone()
                },
            },
        )?);
    }
    for fused in [false, true] {
        let fixture = dense_frontend_engine_source::Fixture::olmo2();
        let vocab = fixture.vocab;
        let original = fixture.olmo2_bytes(fused);
        let wrapped = fixture.olmo2_bytes_with_tokenizer(fused);
        records.push(check_prepared_native_frontend_source(DenseFrontendEngineCase{label:if fused{"olmo2-post-only-full-qk-fused"}else{"olmo2-post-only-full-qk-separate"},original,wrapped,source_context:64, effective_context: 6, inactive_sources: Vec::new(),vocab,destructive_recurrent:false,tolerance:0.00015,expected_logits:move |ids:&[u32]|fixture.reference(&ids.iter().map(|v|*v as usize).collect::<Vec<_>>(),1.,1)["logits"].clone()})?);
    }
    assert_eq!(records.len(), 8);
    if let Some(path) = std::env::var_os("NXRT_DENSE_FRONTENDS_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"scope":"eight authored GGUF Native Engine boundary cases","cases":records}),
            )?,
        )?;
    }
    Ok(())
}

#[test]
fn olmoe_original_prepared_native_engine_four_sources_whole_cache_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = Vec::new();
    for (fused, bias, label) in [
        (false, false, "olmoe-separate-bias0"),
        (true, false, "olmoe-fused-bias0"),
        (false, true, "olmoe-separate-bias1"),
        (true, true, "olmoe-fused-bias1"),
    ] {
        let fixture = olmoe_frontend_engine_source::Fixture::new(fused, bias);
        let original = fixture.bytes();
        let wrapped = fixture.bytes_with_tokenizer();
        records.push(check_prepared_native_frontend_source(
            DenseFrontendEngineCase {
                label,
                original,
                wrapped,
                source_context: 19,
                effective_context: 6,
                inactive_sources: Vec::new(),
                vocab: olmoe_frontend_engine_source::V,
                destructive_recurrent: false,
                tolerance: 0.00015,
                expected_logits: move |ids: &[u32]| {
                    fixture.expected(
                        &ids.iter().map(|v| i64::from(*v)).collect::<Vec<_>>(),
                        &(0..ids.len()).map(|v| v as i64).collect::<Vec<_>>(),
                        olmoe_frontend_engine_source::Wrong::default(),
                    )["logits"]
                        .clone()
                },
            },
        )?);
    }
    assert_eq!(records.len(), 4);
    if let Some(path) = std::env::var_os("NXRT_OLMOE_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"scope":"four authored OLMoE GGUF plus explicit test tokenizer Native Engine boundary cases, not a pretrained model", "cases":records}),
            )?,
        )?;
    }
    Ok(())
}

#[test]
fn internlm2_original_prepared_native_engine_nine_sources_whole_cache_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = Vec::new();
    for (geometry, fused, bias, factor, label) in [
        (
            (24, 4, 2, 6, 40),
            false,
            false,
            1.,
            "internlm2-gqa-separate-bias0",
        ),
        (
            (24, 4, 2, 6, 40),
            true,
            false,
            1.,
            "internlm2-gqa-fused-bias0",
        ),
        (
            (24, 4, 2, 6, 40),
            false,
            true,
            1.,
            "internlm2-gqa-separate-bias1",
        ),
        (
            (24, 4, 2, 6, 40),
            true,
            true,
            1.,
            "internlm2-gqa-fused-bias1",
        ),
        (
            (32, 4, 4, 8, 43),
            false,
            false,
            1.,
            "internlm2-mha-separate-bias0",
        ),
        (
            (32, 4, 4, 8, 43),
            true,
            false,
            1.,
            "internlm2-mha-fused-bias0",
        ),
        (
            (32, 4, 4, 8, 43),
            false,
            true,
            1.,
            "internlm2-mha-separate-bias1",
        ),
        (
            (32, 4, 4, 8, 43),
            true,
            true,
            1.,
            "internlm2-mha-fused-bias1",
        ),
        (
            (24, 4, 2, 6, 40),
            false,
            false,
            2.,
            "internlm2-gqa-separate-linear2",
        ),
    ] {
        let (h, q, kv, d, ff) = geometry;
        let source = dense_frontend_engine_source::Internlm2Source::new(h, q, kv, d, ff, bias);
        let original = source.bytes(fused, factor);
        let wrapped = source.bytes_with_tokenizer(fused, factor);
        let fixture = source.canonical;
        let vocab = fixture.vocab;
        records.push(check_prepared_native_frontend_source(
            DenseFrontendEngineCase {
                label,
                original,
                wrapped,
                source_context: 19,
                effective_context: 6,
                inactive_sources: Vec::new(),
                vocab,
                destructive_recurrent: false,
                tolerance: 0.00015,
                expected_logits: move |ids: &[u32]| {
                    fixture.reference(
                        &ids.iter().map(|v| *v as usize).collect::<Vec<_>>(),
                        factor,
                        1,
                    )["logits"]
                        .clone()
                },
            },
        )?);
    }
    assert_eq!(records.len(), 9);
    if let Some(path) = std::env::var_os("NXRT_INTERNLM2_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "scope":"nine authored canonical InternLM2 GGUF sources with explicit test tokenizer Native Engine boundary; not a pretrained checkpoint or tokenizer",
                "cases":records
            }))?,
        )?;
    }
    Ok(())
}

#[test]
fn phi3_original_prepared_native_engine_five_loaded_contexts_whole_cache_reset_cap_retry()
-> anyhow::Result<()> {
    use dense_frontend_engine_source::{Phi3Source, Phi3Wrong};
    let mut records = Vec::new();
    for (source, cap, label) in [
        (Phi3Source::partial(), 6, "phi3-partial-gqa-cap6"),
        (Phi3Source::partial(), 8, "phi3-partial-gqa-cap8"),
        (Phi3Source::partial(), 12, "phi3-partial-gqa-cap12"),
        (Phi3Source::full(), 12, "phi3-full-mha-cap12"),
        (Phi3Source::ordinary(), 6, "phi3-ordinary-tied-cap6"),
    ] {
        let original = source.bytes();
        let wrapped = source.bytes_with_tokenizer();
        let inactive_sources = source.inactive_sources(cap, false);
        let selected = source.selected_bank(cap).map(String::from);
        let mut record = check_prepared_native_frontend_source(DenseFrontendEngineCase {
            label,
            original,
            wrapped,
            source_context: 19,
            effective_context: cap,
            inactive_sources,
            vocab: 7,
            destructive_recurrent: false,
            tolerance: 0.00015,
            expected_logits: move |ids: &[u32]| {
                let ids = ids.iter().map(|&id| id as usize).collect::<Vec<_>>();
                let positions = (0..ids.len())
                    .map(|position| position as i64)
                    .collect::<Vec<_>>();
                source.expected(&ids, &positions, cap, Phi3Wrong::None)["logits"].clone()
            },
        })?;
        record
            .as_object_mut()
            .unwrap()
            .insert("expected_selected_bank".into(), serde_json::json!(selected));
        record.as_object_mut().unwrap().insert("position_scope".into(),serde_json::json!("actual Engine TokenIds uses its contiguous position clock; explicit high/nonconsecutive positions and InputsEmbeds are covered by the separate Native suite"));
        records.push(record);
    }
    assert_eq!(records.len(), 5);
    assert!(
        records[..3]
            .iter()
            .all(|value| value["original_sha256"] == records[0]["original_sha256"]),
        "all three capacities consume exactly the same original partial source"
    );
    assert!(
        records[..3]
            .iter()
            .all(|record| record["wrapped_sha256"] == records[0]["wrapped_sha256"]),
        "capacity variants retain the same exact tokenizer-wrapped original source"
    );
    assert_eq!(
        records[..3]
            .iter()
            .map(|record| record["prepared_identity"].as_str().unwrap())
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        3,
        "distinct effective capacities must retain distinct prepared import identities for the same source"
    );
    if let Some(path) = std::env::var_os("NXRT_PHI3_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"scope":"five loaded Phi3 authored original GGUF Engine sources; explicit test tokenizer, not a pretrained checkpoint","cases":records}),
            )?,
        )?;
    }
    Ok(())
}

#[test]
fn orion_original_prepared_native_engine_four_sources_whole_cache_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = Vec::new();
    for (label, kv, ff, fused, bias, defaults, factor) in [
        (
            "orion-mha-separate-bias0-defaults",
            4,
            40,
            false,
            false,
            true,
            1.,
        ),
        ("orion-mha-fused-bias1", 4, 40, true, true, false, 1.),
        ("orion-gqa-separate-bias1", 2, 37, false, true, false, 1.),
        (
            "orion-gqa-fused-bias0-linear2",
            2,
            37,
            true,
            false,
            false,
            2.,
        ),
    ] {
        let source = dense_frontend_engine_source::OrionSource::new(kv, ff, bias, defaults);
        let original = source.bytes(fused, factor);
        let wrapped = source.bytes_with_tokenizer(fused, factor);
        let fixture = source.canonical;
        records.push(check_prepared_native_frontend_source(
            DenseFrontendEngineCase {
                label,
                original,
                wrapped,
                source_context: 19,
                effective_context: 6,
                inactive_sources: Vec::new(),
                vocab: fixture.vocab,
                destructive_recurrent: false,
                tolerance: 0.00015,
                expected_logits: move |ids: &[u32]| {
                    fixture.reference(
                        &ids.iter().map(|v| *v as usize).collect::<Vec<_>>(),
                        factor,
                        1,
                    )["logits"]
                        .clone()
                },
            },
        )?);
    }
    assert_eq!(records.len(), 4);
    if let Some(path) = std::env::var_os("NXRT_ORION_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"scope":"four authored original Orion GGUF sources with explicit test tokenizer Native Engine boundary; not a pretrained checkpoint or tokenizer","cases":records}),
            )?,
        )?;
    }
    Ok(())
}

#[test]
fn qwen_original_prepared_native_engine_three_sources_whole_cache_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = Vec::new();
    for (label, hidden, ff, rotary, defaults, legacy, factor) in [
        (
            "qwen-full-defaults-legacy-epsilon",
            24,
            37,
            6,
            true,
            true,
            1.,
        ),
        (
            "qwen-partial-explicit-rms-epsilon",
            32,
            43,
            4,
            false,
            false,
            1.,
        ),
        ("qwen-full-explicit-linear2", 24, 37, 6, false, false, 2.),
    ] {
        let source =
            dense_frontend_engine_source::QwenSource::new(hidden, ff, rotary, defaults, legacy);
        let original = source.bytes(factor);
        let wrapped = source.bytes_with_tokenizer(factor);
        let fixture = source.canonical;
        records.push(check_prepared_native_frontend_source(
            DenseFrontendEngineCase {
                label,
                original,
                wrapped,
                source_context: 19,
                effective_context: 6,
                inactive_sources: Vec::new(),
                vocab: fixture.vocab,
                destructive_recurrent: false,
                tolerance: 0.00015,
                expected_logits: move |ids: &[u32]| {
                    fixture.reference(
                        &ids.iter().map(|v| *v as usize).collect::<Vec<_>>(),
                        factor,
                        1,
                    )["logits"]
                        .clone()
                },
            },
        )?);
    }
    assert_eq!(records.len(), 3);
    if let Some(path) = std::env::var_os("NXRT_QWEN_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"scope":"three authored canonical Qwen-v1 GGUF sources with explicit test tokenizer Native Engine boundary; no pretrained tokenizer, dynamic NTK/logn or actualHF claim","cases":records}),
            )?,
        )?;
    }
    Ok(())
}

#[test]
fn exaone_original_prepared_native_engine_three_sources_whole_cache_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = Vec::new();
    for (label, source, fused, factor) in [
        (
            "exaone-gqa-separate-untied-legacy-defaults",
            dense_frontend_engine_source::ExaoneSource::new(24, 2, 37, false, false, None, true),
            false,
            1.,
        ),
        (
            "exaone-mha-fused-bias-linear2",
            dense_frontend_engine_source::ExaoneSource::new(32, 4, 43, true, false, None, false),
            true,
            2.,
        ),
        (
            "exaone-gqa-tied-static-factors",
            dense_frontend_engine_source::ExaoneSource::new(
                24,
                2,
                37,
                false,
                true,
                Some(vec![1.1, 1.5, 2.2]),
                false,
            ),
            false,
            1.,
        ),
    ] {
        let original = source.bytes(fused, factor);
        let wrapped = source.bytes_with_tokenizer(fused, factor);
        let fixture = source.canonical;
        records.push(check_prepared_native_frontend_source(
            DenseFrontendEngineCase {
                label,
                original,
                wrapped,
                source_context: 19,
                effective_context: 6,
                inactive_sources: Vec::new(),
                vocab: fixture.vocab,
                destructive_recurrent: false,
                tolerance: 0.00015,
                expected_logits: move |ids: &[u32]| {
                    fixture.reference(
                        &ids.iter().map(|v| *v as usize).collect::<Vec<_>>(),
                        factor,
                        1,
                    )["logits"]
                        .clone()
                },
            },
        )?);
    }
    assert_eq!(records.len(), 3);
    if let Some(path) = std::env::var_os("NXRT_EXAONE_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"scope":"three authored canonical EXAONE GGUF sources with explicit test tokenizer Native Engine boundary; no pretrained model/tokenizer/HF claim","cases":records}),
            )?,
        )?;
    }
    Ok(())
}

#[test]
fn arcee_original_prepared_native_engine_four_sources_whole_cache_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = Vec::new();
    for (source, fused, factor, label) in dense_frontend_engine_source::ArceeSource::cohorts() {
        let original = source.bytes(fused, factor);
        let wrapped = source.bytes_with_tokenizer(fused, factor);
        let fixture = source.canonical;
        records.push(check_prepared_native_frontend_source(
            DenseFrontendEngineCase {
                label,
                original,
                wrapped,
                source_context: 19,
                effective_context: 6,
                inactive_sources: Vec::new(),
                vocab: fixture.vocab,
                destructive_recurrent: false,
                tolerance: 0.00015,
                expected_logits: move |ids: &[u32]| {
                    fixture.reference(
                        &ids.iter().map(|v| *v as usize).collect::<Vec<_>>(),
                        factor,
                        1,
                    )["logits"]
                        .clone()
                },
            },
        )?);
    }
    assert_eq!(records.len(), 4);
    if let Some(path) = std::env::var_os("NXRT_ARCEE_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"scope":"four authored original Arcee GGUF sources with explicit test tokenizer Native Engine boundary; no pretrained model/tokenizer or executed HF claim","cases":records}),
            )?,
        )?;
    }
    Ok(())
}

#[test]
fn granite_minicpm_original_prepared_native_engine_five_sources_whole_cache_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = Vec::new();
    for source in dense_frontend_engine_source::ScaledDenseSource::cohorts() {
        let original = source.bytes();
        let wrapped = source.bytes_with_tokenizer();
        let label = source.label;
        let fixture = source.canonical;
        records.push(check_prepared_native_frontend_source(DenseFrontendEngineCase {
            label,original,wrapped,source_context:19,effective_context:6,inactive_sources:Vec::new(),vocab:fixture.vocab,
            destructive_recurrent:false,tolerance:0.00015,
            expected_logits:move |ids:&[u32]|fixture.reference(&ids.iter().map(|v|*v as usize).collect::<Vec<_>>(),1.,1)["logits"].clone(),
        })?);
    }
    assert_eq!(records.len(), 5);
    if let Some(path) = std::env::var_os("NXRT_SCALED_DENSE_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"scope":"five authored original Granite/MiniCPM GGUF sources and opt-in test tokenizer; Native Engine whole/cache/reset/context refusal/source owner boundary, no pretrained checkpoint or HF claim","cases":records}),
            )?,
        )?;
    }
    Ok(())
}

#[test]
fn jais2_original_prepared_native_engine_three_sources_whole_cache_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = Vec::new();
    for (source, fused, factor, label) in dense_frontend_engine_source::Jais2Source::cohorts() {
        let original = source.bytes(fused, factor);
        let wrapped = source.bytes_with_tokenizer(fused, factor);
        let fixture = source.canonical;
        records.push(check_prepared_native_frontend_source(
            DenseFrontendEngineCase {
                label,
                original,
                wrapped,
                source_context: 19,
                effective_context: 6,
                inactive_sources: Vec::new(),
                vocab: fixture.vocab,
                destructive_recurrent: false,
                tolerance: 0.00015,
                expected_logits: move |ids: &[u32]| {
                    fixture.reference(
                        &ids.iter().map(|v| *v as usize).collect::<Vec<_>>(),
                        factor,
                        1,
                    )["logits"]
                        .clone()
                },
            },
        )?);
    }
    assert_eq!(records.len(), 3);
    if let Some(path) = std::env::var_os("NXRT_JAIS2_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"scope":"three authored original JAIS-2 GGUF sources with explicit test tokenizer Native Engine boundary; no pretrained model/tokenizer or executed HF claim","cases":records}),
            )?,
        )?;
    }
    Ok(())
}

#[test]
fn deci_original_prepared_native_engine_three_schedules_sparse_cache_whole_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = vec![];
    for source in dense_frontend_engine_source::DeciSource::cohorts() {
        let expected_ordinals = source.cache_ordinals();
        let inactive_sources = source.inactive_sources();
        let original = source.bytes();
        let wrapped = source.bytes_with_tokenizer();
        let label = source.label;
        let vocab = source.vocab;
        let record = check_prepared_native_frontend_source(DenseFrontendEngineCase {
            label,
            original,
            wrapped,
            source_context: 19,
            effective_context: 6,
            inactive_sources,
            vocab,
            destructive_recurrent: false,
            tolerance: 0.00015,
            expected_logits: move |ids: &[u32]| {
                source.reference_positions(
                    &ids.iter().map(|v| *v as usize).collect::<Vec<_>>(),
                    &(0..ids.len()).map(|v| v as i64).collect::<Vec<_>>(),
                    1,
                )["logits"]
                    .clone()
            },
        })?;
        assert_eq!(
            record["cache_source_ordinals"],
            serde_json::json!(expected_ordinals),
            "canonical prepared ABI preserves original sparse source ordinals"
        );
        records.push(record);
    }
    assert_eq!(records.len(), 3);
    if let Some(path) = std::env::var_os("NXRT_DECI_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"scope":"three authored original DECI schedules and explicit test tokenizer; actual Native sparse state Engine boundary, not pretrained/HF proof","cases":records}),
            )?,
        )?;
    }
    Ok(())
}

#[test]
fn starcoder_original_prepared_native_engine_three_sources_whole_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = vec![];
    for source in dense_frontend_engine_source::StarcoderSource::cohorts() {
        let original = source.bytes();
        let wrapped = source.bytes_with_tokenizer();
        let label = source.label;
        let vocab = source.canonical.vocab;
        records.push(check_prepared_native_frontend_source(
            DenseFrontendEngineCase {
                label,
                original,
                wrapped,
                source_context: 19,
                effective_context: 6,
                inactive_sources: Vec::new(),
                vocab,
                destructive_recurrent: false,
                tolerance: 0.00015,
                expected_logits: move |ids: &[u32]| {
                    source.expected(
                        &ids.iter().map(|v| *v as usize).collect::<Vec<_>>(),
                        &(0..ids.len()).map(|v| v as i64).collect::<Vec<_>>(),
                        "",
                    )["logits"]
                        .clone()
                },
            },
        )?);
    }
    assert_eq!(records.len(), 3);
    if let Some(path) = std::env::var_os("NXRT_STARCODER_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"scope":"three authored original learned-position StarCoder sources and explicit test tokenizer; no pretrained/HF proof","cases":records}),
            )?,
        )?;
    }
    Ok(())
}

#[test]
fn olmo1_original_prepared_native_engine_three_sources_whole_cache_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = Vec::new();
    for (source, fused, factor, label) in dense_frontend_engine_source::Olmo1Source::cohorts() {
        let original = source.bytes(fused, factor);
        let wrapped = source.bytes_with_tokenizer(fused, factor);
        let fixture = source.canonical;
        records.push(check_prepared_native_frontend_source(
            DenseFrontendEngineCase {
                label,
                original,
                wrapped,
                source_context: 19,
                effective_context: 6,
                inactive_sources: Vec::new(),
                vocab: fixture.vocab,
                destructive_recurrent: false,
                tolerance: 0.00015,
                expected_logits: move |ids: &[u32]| {
                    fixture.reference(
                        &ids.iter().map(|v| *v as usize).collect::<Vec<_>>(),
                        factor,
                        1,
                    )["logits"]
                        .clone()
                },
            },
        )?);
    }
    assert_eq!(records.len(), 3);
    if let Some(path) = std::env::var_os("NXRT_OLMO1_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"scope":"three authored original OLMo GGUF sources with explicit test tokenizer; actual Native boundary only, no pretrained/HF claim","cases":records}),
            )?,
        )?;
    }
    Ok(())
}

#[test]
fn command_r_original_prepared_native_engine_three_sources_whole_cache_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = Vec::new();
    for (source, fused, factor, label) in dense_frontend_engine_source::CommandRSource::cohorts() {
        let original = source.bytes(fused, factor);
        let wrapped = source.bytes_with_tokenizer(fused, factor);
        let fixture = source.canonical;
        let layers = fixture.head_dims.len();
        let record = check_prepared_native_frontend_source(DenseFrontendEngineCase {
            label,
            original,
            wrapped,
            source_context: 19,
            effective_context: 6,
            inactive_sources: Vec::new(),
            vocab: fixture.vocab,
            destructive_recurrent: false,
            tolerance: 0.00015,
            expected_logits: move |ids: &[u32]| {
                fixture.reference(
                    &ids.iter().map(|v| *v as usize).collect::<Vec<_>>(),
                    factor,
                    1,
                )["logits"]
                    .clone()
            },
        })?;
        assert_eq!(
            record["cache_source_ordinals"],
            serde_json::json!((0..layers).collect::<Vec<_>>())
        );
        records.push(record);
    }
    assert_eq!(records.len(), 3);
    if let Some(path) = std::env::var_os("NXRT_COMMAND_R_ENGINE_EXPORT_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(
            path.join("receipt.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"scope":"three authored original command-r GGUF sources including real64layerQK-norm branch; explicit test tokenizer and actual Native boundary only, no pretrained/HF claim","cases":records}),
            )?,
        )?;
    }
    Ok(())
}

fn observe_original_position_history(
    engine: &mut Engine,
    label: &str,
    stage: &'static str,
) -> anyhow::Result<serde_json::Value> {
    use anyhow::Context;
    let session = engine
        .native_decode_session_mut()
        .context("MPT history observer requires an actual Native session")?;
    let len = session.current_len();
    let snapshot = session
        .snapshot_past()
        .with_context(|| format!("{label} {stage}: capture complete actual Native state"))?;
    let layout = snapshot.portable_layout(
        crate::native_decode::NativeStateFileLimits {
            max_bytes: 1024 * 1024,
            max_manifest_bytes: 1024 * 1024,
            max_tokens: 6,
        },
        engine.governor.memory(),
    )?;
    let description = serde_json::to_value(&layout)?;
    assert_eq!(description["len"].as_u64(), Some(len as u64));
    assert!(
        description["cpu"].is_null(),
        "position replacement state must disable pure-KV inplace state"
    );
    let mut payload = Vec::new();
    let written = snapshot.write_portable_payload(&layout, &mut payload)?;
    assert_eq!(written, payload.len() as u64);
    let mut offset = 0usize;
    let mut history = None;
    for tensor in description["past"]
        .as_array()
        .context("actual Native portable layout has no past descriptors")?
    {
        let size = usize::try_from(
            tensor["bytes"]
                .as_u64()
                .context("state descriptor has no byte extent")?,
        )?;
        let end = offset
            .checked_add(size)
            .context("state payload offset overflow")?;
        let bytes = payload
            .get(offset..end)
            .context("actual state descriptor exceeds serialized owned payload")?;
        if tensor["name"] == "past_position_history" {
            assert!(history.is_none(), "one actual global history owner");
            assert_eq!(tensor["dtype"].as_u64(), Some(6));
            assert_eq!(tensor["shape"], serde_json::json!([1, len]));
            assert_eq!(size, 4 * len);
            let values = bytes
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>();
            let expected = (0..len).map(i32::try_from).collect::<Result<Vec<_>, _>>()?;
            assert_eq!(
                values, expected,
                "{label} {stage}: actual I32 history follows physically executed generated coordinates"
            );
            history = Some(
                serde_json::json!({"dtype":6,"shape":[1,len],"values":values,"bytes_le":bytes}),
            );
        }
        offset = end;
    }
    assert!(
        history.is_some() || len == 0,
        "{label} {stage}: missing actual materialized history"
    );
    Ok(
        serde_json::json!({"stage":stage,"materialized_tokens":len,"history":history,"scope":"actual complete Native snapshot/portable payload; reset may leave the declared empty state unmaterialized"}),
    )
}
#[test]
fn mpt_original_prepared_native_engine_three_sources_history_whole_cache_reset_cap_retry()
-> anyhow::Result<()> {
    let mut records = Vec::new();
    for source in dense_frontend_engine_source::MptSource::cohorts() {
        let label = source.label;
        let original = source.bytes();
        let wrapped = source.bytes_with_tokenizer();
        let mut history = Vec::new();
        let mut record = {
            let mut observer = |engine: &mut Engine, stage: &'static str| -> anyhow::Result<()> {
                history.push(observe_original_position_history(engine, label, stage)?);
                Ok(())
            };
            check_prepared_native_frontend_source_with_state(
                DenseFrontendEngineCase {
                    label,
                    original,
                    wrapped,
                    source_context: 19,
                    effective_context: 6,
                    inactive_sources: Vec::new(),
                    vocab: 7,
                    destructive_recurrent: true,
                    tolerance: 0.00015,
                    expected_logits: move |ids: &[u32]| {
                        source
                            .reference_positions(
                                &ids.iter().map(|id| i64::from(*id)).collect::<Vec<_>>(),
                                &(0..ids.len())
                                    .map(|i| i32::try_from(i).unwrap())
                                    .collect::<Vec<_>>(),
                                None,
                            )
                            .floats["logits"]
                            .clone()
                    },
                },
                Some(&mut observer),
            )?
        };
        assert_eq!(
            history.len(),
            11,
            "whole/cache/reset plus caprefusal/retry actual history checkpoints"
        );
        record["position_history_checkpoints"] = serde_json::json!(history);
        record["position_history_dtype"] = serde_json::json!(6);
        assert_eq!(record["cache_source_ordinals"], serde_json::json!([0, 1]));
        records.push(record);
    }
    if let Some(directory) = std::env::var_os("NXRT_MPT_ENGINE_EXPORT_DIR") {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory)?;
        std::fs::write(
            directory.join("receipt.json"),
            serde_json::to_vec_pretty(&records)?,
        )?;
    }
    Ok(())
}
