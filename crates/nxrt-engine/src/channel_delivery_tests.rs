//! Actual transition-head inference: Native CPU and testing-only ORT share one
//! authored graph. No sampled token or GenerateResult is supplied by the test.
use crate::{Engine, EngineDecodeBackend, GenerateOptions, GeneratePrompt, GenerateRequest};
use anyhow::{Context, ensure};
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

mod transition_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_ngram_decoder.rs"
    ));
}
#[derive(Clone, Copy)]
enum Output {
    Scalar,
    Unicode,
    EmptyThenUnicode,
    Plain,
}
fn fixture(output: Output) -> anyhow::Result<tempfile::TempDir> {
    let root = tempfile::tempdir()?;
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    // The helper retains the real transformer/KV graph and installs an actual
    // Gather logits head: default -> 4, 4 -> 5, 5 -> 4. Two-token requests stop
    // by length; EOS 3 remains a real distinct token, never a synthetic result.
    assert_eq!(
        transition_fixture::build_cycle(root.path(), &fixtures, ["hello", "world"])?,
        [4, 5]
    );
    let path = root.path().join("tokenizer.json");
    let mut tokenizer: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let vocab = tokenizer["model"]["vocab"]
        .as_object_mut()
        .context("fixture vocabulary")?;
    assert_eq!(vocab.remove("hello"), Some(serde_json::json!(4)));
    assert_eq!(vocab.remove("world"), Some(serde_json::json!(5)));
    let (first, second) = match output {
        Output::Scalar => ("</c>", "<c>"),
        Output::Unicode | Output::Plain => ("é", "終"),
        Output::EmptyThenUnicode => ("", "é終"),
    };
    assert!(vocab.insert(first.into(), serde_json::json!(4)).is_none());
    assert!(vocab.insert(second.into(), serde_json::json!(5)).is_none());
    // Framing spellings are actual vocabulary entries, independently of the
    // selected IDs; no unknown-token encoding is used to bind the template.
    assert_eq!(vocab.remove("jumps"), Some(serde_json::json!(10)));
    assert_eq!(vocab.remove("over"), Some(serde_json::json!(11)));
    assert!(vocab.insert("[a]".into(), serde_json::json!(10)).is_none());
    assert!(
        vocab
            .insert("[end]".into(), serde_json::json!(11))
            .is_none()
    );
    tokenizer["pre_tokenizer"] = serde_json::json!({"type":"WhitespaceSplit"});
    tokenizer["decoder"] = serde_json::json!({"type":"Fuse"});
    tokenizer["post_processor"] = serde_json::Value::Null;
    std::fs::write(path, serde_json::to_vec(&tokenizer)?)?;
    Ok(root)
}
fn engine(root: &Path, backend: EngineDecodeBackend) -> anyhow::Result<Engine> {
    let mut config = crate::fixture_engine_config();
    config.decode_backend = backend;
    #[cfg(feature = "native-backend")]
    {
        config.native_device = Some(crate::NativeDecodeDevice::Cpu);
    }
    Engine::from_dir(root, config)
}
fn request(output: Output) -> anyhow::Result<GenerateRequest> {
    let response_projection = if matches!(output, Output::Plain) {
        None
    } else {
        let (spec, prefix) = if matches!(output, Output::Scalar) {
            (
                serde_json::json!({"start_anchor":"[a]","fields":{"content":{"open":"<c>","close":"</c>"}}}),
                "[a]<c>old",
            )
        } else {
            (
                serde_json::json!({"start_anchor":"[a]","fields":{"content":{"close":"[end]"}}}),
                "[a]",
            )
        };
        Some(crate::response_template::ResponseProjection::resolve(
            crate::response_template::ResponseTemplate::compile(&spec)?,
            prefix.into(),
            4096,
            None,
        )?)
    };
    Ok(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![7]),
        options: GenerateOptions {
            max_new_tokens: 2,
            eos_token_id: Some(3),
            greedy: true,
            response_projection,
            ..Default::default()
        },
    })
}
fn assert_result(result: &crate::GenerateResult, output: Output) -> anyhow::Result<()> {
    assert_eq!(
        result.token_ids,
        vec![4, 5],
        "the actual Gather head must select both transition rows"
    );
    let raw = if matches!(output, Output::Scalar) {
        "</c><c>"
    } else {
        "é終"
    };
    assert_eq!(result.text.as_str(), raw);
    if matches!(output, Output::Plain) {
        assert!(result.channels.is_none());
        assert!(result.channel_fragments.is_empty());
    } else {
        let expected = if matches!(output, Output::Scalar) {
            ""
        } else {
            "é終"
        };
        let channels = result
            .channels
            .as_ref()
            .context("declared actual output needs typed channels")?;
        assert_eq!(channels.content.as_str(), expected);
        assert!(channels.reasoning.is_empty());
        assert_eq!(result.channel_fragments.len(), 2);
        let content = result
            .channel_fragments
            .iter()
            .map(|row| row.content.as_str())
            .collect::<String>();
        assert_eq!(content, expected);
        assert!(
            result
                .channel_fragments
                .iter()
                .all(|row| row.reasoning.is_empty())
        );
        if matches!(output, Output::Scalar) {
            assert!(
                result
                    .channel_fragments
                    .iter()
                    .all(|row| row.content.is_empty())
            );
        }
        if matches!(output, Output::EmptyThenUnicode) {
            assert!(
                result
                    .channel_fragments
                    .first()
                    .context("first empty token row")?
                    .content
                    .is_empty()
            );
        }
    }
    Ok(())
}
fn atomic_cases(backend: EngineDecodeBackend) -> anyhow::Result<()> {
    for output in [
        Output::Scalar,
        Output::Unicode,
        Output::EmptyThenUnicode,
        Output::Plain,
    ] {
        let root = fixture(output)?;
        let mut engine = engine(root.path(), backend)?;
        let session = engine.create_session()?;
        let buffered = engine.generate_in_session(session, request(output)?)?;
        assert_result(&buffered, output)?;
        let mut events = Vec::new();
        let returned = engine.generate_in_session_with_callback(
            session,
            request(output)?,
            Some(&mut |event| {
                events.push(event);
                Ok(())
            }),
        )?;
        assert_result(&returned, output)?;
        assert_eq!(events.len(), 2);
        for (index, event) in events.iter().enumerate() {
            assert_eq!(event.token_id, [4, 5][index]);
            assert_eq!(
                event.channels.as_ref(),
                returned.channel_fragments.get(index)
            );
        }
        assert_eq!(
            events
                .iter()
                .map(|event| event.text.as_str())
                .collect::<String>(),
            returned.text.as_str()
        );
        engine.close_session(session)?;
    }
    Ok(())
}
fn cancelled_then_retry(backend: EngineDecodeBackend) -> anyhow::Result<()> {
    let root = fixture(Output::Scalar)?;
    let mut engine = engine(root.path(), backend)?;
    let session = engine.create_session()?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&forwards);
    let control = crate::pipeline::GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == crate::pipeline::GenerationBoundary::AfterDecoderForward {
            observed.fetch_add(1, Ordering::SeqCst);
        }
        if boundary == crate::pipeline::GenerationBoundary::BeforeSemanticCommit {
            ensure!(
                observed.load(Ordering::SeqCst) > 0,
                "cancel must follow actual decoder work"
            );
            cancel.cancel();
        }
        Ok(())
    });
    let mut events = Vec::new();
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            request(Output::Scalar)?,
            control,
            None,
            Some(&mut |event| {
                events.push(event);
                Ok(())
            }),
        )
        .expect_err("precommit cancellation cannot publish an atomic result");
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<crate::pipeline::GenerationCancelled>()),
        "{error:#}"
    );
    assert!(forwards.load(Ordering::SeqCst) > 0);
    assert!(events.is_empty());
    let retry = engine.generate_in_session_with_callback(
        session,
        request(Output::Scalar)?,
        Some(&mut |event| {
            events.push(event);
            Ok(())
        }),
    )?;
    assert_result(&retry, Output::Scalar)?;
    assert_eq!(events.len(), 2);
    assert!(events.iter().all(|event| {
        event
            .channels
            .as_ref()
            .is_some_and(|row| row.content.is_empty() && row.reasoning.is_empty())
    }));
    engine.close_session(session)?;
    Ok(())
}
#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_atomic_channels_scalar_unicode_empty_and_plain_use_actual_transition_head()
-> anyhow::Result<()> {
    atomic_cases(EngineDecodeBackend::Ort)
}
#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_precommit_channel_cancel_has_no_callbacks_and_same_session_retries() -> anyhow::Result<()> {
    cancelled_then_retry(EngineDecodeBackend::Ort)
}
#[cfg(feature = "native-backend")]
#[test]
fn native_atomic_channels_scalar_unicode_empty_and_plain_use_actual_transition_head()
-> anyhow::Result<()> {
    atomic_cases(EngineDecodeBackend::Native)
}
#[cfg(feature = "native-backend")]
#[test]
fn native_precommit_channel_cancel_has_no_callbacks_and_same_session_retries() -> anyhow::Result<()>
{
    cancelled_then_retry(EngineDecodeBackend::Native)
}
#[cfg(feature = "native-backend")]
#[test]
fn native_live_quantum_keeps_published_prefix_and_refuses_scalar_retraction() -> anyhow::Result<()>
{
    let root = fixture(Output::Scalar)?;
    let mut engine = engine(root.path(), EngineDecodeBackend::Native)?;
    let mut events = Vec::new();
    let error = engine
        .generate_committed_stream_with_tool_policy_callbacks(
            None,
            request(Output::Scalar)?,
            crate::ToolCallPolicy::Disabled,
            crate::pipeline::StreamingGenerationControl::new(),
            None,
            Some(&mut |event| {
                events.push(event);
                Ok(())
            }),
        )
        .expect_err("a later live quantum cannot retract its committed prefix");
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<crate::response_template::NonMonotonicProjection>()),
        "{error:#}"
    );
    assert_eq!(
        events.len(),
        1,
        "the rejected reopening must not produce another event"
    );
    assert_eq!(events[0].token_id, 4);
    assert_eq!(
        events[0]
            .channels
            .as_ref()
            .context("actual live typed output")?
            .content
            .as_str(),
        "old"
    );
    // Whole-turn buffered delivery still admits the same scalar language.
    let retry = engine.generate(request(Output::Scalar)?)?;
    assert_result(&retry, Output::Scalar)
}
