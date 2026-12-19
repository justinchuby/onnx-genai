//! Public paired Native GGUF path, genuine encoded image and live generation.
#![cfg(feature = "native-backend")]
use nxrt_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GenerateOptions, ModelLoadControl,
    NativeDecodeDevice,
    pipeline::{GenerationBoundary, GenerationControl},
};
use nxrt_model_io::gguf_source::GgufSourceSelection;
use nxrt_scheduler::{ResourceLimit, ResourceLimits};
use std::sync::Arc;
// Shared source writer includes scalar helpers unused by this media test.
#[allow(dead_code)]
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));
}
#[cfg(unix)]
struct ReadOnlySources(Vec<(std::path::PathBuf, std::fs::Permissions)>);
#[cfg(unix)]
impl ReadOnlySources {
    fn new(root: &std::path::Path) -> anyhow::Result<Self> {
        use std::os::unix::fs::PermissionsExt;
        let mut guard = Self(Vec::new());
        for path in [
            root.join("decoder"),
            root.join("companion"),
            root.to_path_buf(),
        ] {
            guard
                .0
                .push((path.clone(), std::fs::metadata(&path)?.permissions()));
            std::fs::set_permissions(
                &path,
                std::fs::Permissions::from_mode(if path.is_dir() { 0o555 } else { 0o444 }),
            )?;
        }
        Ok(guard)
    }
}
#[cfg(unix)]
impl Drop for ReadOnlySources {
    fn drop(&mut self) {
        for (path, permissions) in self.0.iter().rev() {
            let _ = std::fs::set_permissions(path, permissions.clone());
        }
    }
}
fn options() -> GenerateOptions {
    GenerateOptions {
        max_new_tokens: 3,
        stop_on_eos: false,
        greedy: true,
        temperature: 0.,
        top_logprobs: Some(7),
        logprob_source: nxrt_engine::LogprobSource::Model,
        ..Default::default()
    }
}
fn probabilities(result: &nxrt_engine::GenerateResult) -> Vec<(u32, f32)> {
    result
        .logprobs
        .as_ref()
        .expect("actual Native probability output")
        .first()
        .unwrap()
        .top()
        .iter()
        .collect()
}
#[test]
fn paired_original_gguf_image_executes_full_chain_changes_scores_and_cancel_retries()
-> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let decoder = root.path().join("decoder");
    let projector = root.path().join("companion");
    let source = oracle::Fixture::new(4, vec![4, 4]).bare_container();
    let clip = include_bytes!("../../nxrt-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf");
    std::fs::write(&decoder, &source)?;
    std::fs::write(&projector, clip)?;
    let config = EngineConfig {
        mmproj: Some(GgufSourceSelection::Discover(projector.clone())),
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        limits: ResourceLimits {
            disk_spill_limit: Some(ResourceLimit::Bytes(0)),
            ..Default::default()
        },
        ..Default::default()
    };
    #[cfg(unix)]
    let _readonly = ReadOnlySources::new(root.path())?;
    let prepared =
        Engine::prepare_model_source(&decoder, &config, None, ModelLoadControl::uncancelled())?;
    let mut engine = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut base_config = config.clone();
    base_config.mmproj = None;
    let mut fresh_text = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut sibling = Engine::from_prepared(Arc::clone(&prepared), config)?;
    drop(prepared);
    let a = include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let b = include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/tall_odd.png");
    let first =
        engine.generate_with_pipeline_request(engine.image_request("a ", "b", a, options())?)?;
    assert_eq!(first.token_ids.len(), 3);
    assert_eq!(first.retained_cache_tokens, 0);
    assert_eq!(engine.component_invocations().get("vision"), Some(&1));
    assert_eq!(engine.component_invocations().get("embedding"), Some(&3));
    assert!(
        !engine.component_invocations().contains_key("decoder"),
        "the Native core owns the decoder; generic component counters must not invent its forward"
    );
    assert_eq!(
        engine
            .contract_executions()
            .get(nxrt_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT),
        Some(&3)
    );
    let other = sibling.generate_with_pipeline_request(sibling.image_request(
        "a ",
        "b",
        b,
        options(),
    )?)?;
    assert_ne!(
        probabilities(&first),
        probabilities(&other),
        "genuine different encoded images must change actual model logits/probabilities, not merely token counts"
    );
    let second =
        engine.generate_with_pipeline_request(engine.image_request("a ", "b", b, options())?)?;
    assert_eq!(second.retained_cache_tokens, 0);
    assert_eq!(second.token_ids, other.token_ids);
    assert_eq!(probabilities(&second), probabilities(&other));
    let control = GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let request = engine
        .image_request("a ", "b", a, options())?
        .with_generation_control(control);
    let mut callbacks = 0;
    assert!(
        engine
            .generate_with_pipeline_callbacks(
                request,
                None,
                Some(&mut |_| {
                    callbacks += 1;
                    Ok(())
                })
            )
            .is_err()
    );
    assert_eq!(
        callbacks, 0,
        "cancel before semantic commit cannot publish provisional tokens"
    );
    let plain = nxrt_engine::GenerateRequest {
        prompt: nxrt_engine::GeneratePrompt::TokenIds(vec![1, 2]),
        options: options(),
    };
    let after_failed_image = engine
        .generate_with_pipeline_request(nxrt_engine::PipelineGenerateRequest::new(plain.clone()))?;
    assert_eq!(after_failed_image.prefix_cache_hit_len, 0);
    let healthy =
        engine.generate_with_pipeline_request(engine.image_request("a ", "b", a, options())?)?;
    assert_eq!(healthy.token_ids, first.token_ids);
    assert_eq!(probabilities(&healthy), probabilities(&first));
    let mut bad = engine.image_request("a ", "b", a, options())?;
    bad.inputs.insert(
        "image.insert_at".into(),
        nxrt_model_io::Value::from_slice_i64(&[999], &[1])?,
    );
    assert!(engine.generate_with_pipeline_request(bad).is_err());
    let mut short = options();
    short.max_context = Some(6);
    let fallback_request = engine.image_request("a ", "b", a, short)?;
    let fallback_result = engine.generate_with_pipeline_request(fallback_request)?;
    assert_eq!(
        fallback_result.token_ids, first.token_ids,
        "request max_context is a fallback; the model's declared context remains authoritative"
    );
    assert_eq!(probabilities(&fallback_result), probabilities(&first));
    let final_result =
        engine.generate_with_pipeline_request(engine.image_request("a ", "b", a, options())?)?;
    assert_eq!(probabilities(&final_result), probabilities(&first));
    let text = engine
        .generate_with_pipeline_request(nxrt_engine::PipelineGenerateRequest::new(plain.clone()))?;
    let fresh = fresh_text
        .generate_with_pipeline_request(nxrt_engine::PipelineGenerateRequest::new(plain.clone()))?;
    assert_eq!(text.token_ids, fresh.token_ids);
    assert_eq!(after_failed_image.token_ids, fresh.token_ids);
    let mut base = Engine::from_dir(&decoder, base_config)?;
    let original = base.generate(plain)?;
    assert_eq!(text.token_ids, original.token_ids);
    for (result, reference) in [
        (&text, &original),
        (&text, &fresh),
        (&after_failed_image, &fresh),
    ] {
        let actual = probabilities(result);
        let expected = probabilities(reference);
        assert_eq!(actual.len(), expected.len());
        for ((actual_token, actual_score), (expected_token, expected_score)) in
            actual.iter().zip(&expected)
        {
            assert_eq!(
                actual_token, expected_token,
                "top-logprob ordering is preserved"
            );
            // Warm and fresh executors may select different CPU projection
            // tiles. Preserve token identity and a tight f32 score bound.
            assert!(
                actual_score.is_finite()
                    && expected_score.is_finite()
                    && (actual_score - expected_score).abs()
                        <= 4.0 * f32::EPSILON * expected_score.abs().max(1.0),
                "no-media score differs for token {actual_token}: {actual_score} vs {expected_score}"
            );
        }
    }
    assert_eq!(std::fs::read(&decoder)?, source);
    assert_eq!(std::fs::read(&projector)?, clip);
    assert_eq!(
        std::fs::read_dir(root.path())?.count(),
        2,
        "no ONNX/metadata/cache publication"
    );
    Ok(())
}

#[test]
fn paired_public_image_request_rejects_a_full_physical_context_before_forward() -> anyhow::Result<()>
{
    let root = tempfile::tempdir()?;
    let decoder = root.path().join("decoder");
    let projector = root.path().join("companion");
    std::fs::write(
        &decoder,
        oracle::Fixture::new(4, vec![4, 4]).bare_container_with_context(6),
    )?;
    std::fs::write(
        &projector,
        include_bytes!("../../nxrt-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf"),
    )?;
    let engine = Engine::from_dir(
        &decoder,
        EngineConfig {
            mmproj: Some(GgufSourceSelection::Discover(projector)),
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )?;
    let before = engine.component_invocations();
    let image = include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let Err(error) = engine.image_request("a ", "b", image, options()) else {
        anyhow::bail!(
            "a physical prompt filling the declared model context must refuse before forward"
        );
    };
    assert!(
        format!("{error:#}").contains("leaving no generation room"),
        "{error:#}"
    );
    assert_eq!(engine.component_invocations(), before);
    Ok(())
}
