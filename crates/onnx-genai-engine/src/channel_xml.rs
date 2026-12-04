//! Engine validation over the protocol's canonical transition snapshot.
use anyhow::Context;
use onnx_genai_metadata::tool_protocol::channel_xml::ChannelXmlCursor;
#[derive(Debug, thiserror::Error)]
#[error(
    "channel-xml@v1 {reason}; select an offered function and arguments admitted by its parameter schema"
)]
pub(crate) struct InvalidChannelArguments {
    reason: String,
}
pub(crate) fn validate_cursor(
    owner: Option<&crate::text_execution::PreparedTextExecution>,
    cursor: &ChannelXmlCursor,
) -> anyhow::Result<()> {
    let owner = owner.context("channel XML parsing needs the actual Engine-prepared request")?;
    let options = owner
        .channel_xml_options()
        .context("channel XML request plan was not prepared before generation")?;
    if !options.allow_tools {
        return Ok(());
    }
    let fragments = cursor.borrowed_fragments();
    let name = cursor.borrowed_tool_name_prefix();
    if fragments.is_empty() && name.is_none() {
        return Ok(());
    }
    let catalog = owner.prepared_tool_catalog()?;
    if let Some((prefix, complete)) = name
        && !catalog.permits_name_prefix(prefix, complete)
    {
        return Err(InvalidChannelArguments {
            reason: format!("function-name prefix {prefix:?} has no usable offered completion"),
        }
        .into());
    }
    for fragment in fragments {
        let valid = catalog.preview(&fragment.name, &fragment.arguments)?;
        if !matches!(valid, Some(crate::byte_grammar::GrammarCandidate::Viable { complete }) if !fragment.envelope_complete || complete)
        {
            return Err(InvalidChannelArguments {
                reason: format!(
                    "function {:?} argument prefix is not admitted",
                    fragment.name
                ),
            }
            .into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        GenerateOptions,
        response_template::{PrefixOutput, ResponseParser, ResponseProjection},
    };
    use onnx_genai_metadata::tool_protocol::channel_xml as wire;

    fn options() -> wire::ChannelXmlOptions {
        wire::ChannelXmlOptions {
            input: wire::ChannelXmlInput::SeededPrefill,
            max_bytes: 4096,
            extract_reasoning: true,
            include_prefill_output: false,
            structured_final: false,
            allow_tools: true,
            require_calls: false,
            max_calls: 2,
            specific_tool: None,
        }
    }
    #[test]
    fn actual_catalog_checks_channel_prefixes_and_rollback_before_publication() -> anyhow::Result<()>
    {
        let scope = crate::ProcessorAllocationScope::standalone(1024 * 1024);
        let mut projection = ResponseProjection::channel_xml(
            format!("{}{}", wire::ASSISTANT_OPEN, wire::ANALYSIS_OPEN),
            options(),
            None,
        )?
        .with_prefix_output(PrefixOutput::Exclude);
        let policy = crate::ToolCallPolicy::Auto.with_parameter_schemas(std::collections::BTreeMap::from([
            ("lookup".into(),serde_json::json!({"type":"object","properties":{"v":{"const":1}},"required":["v"],"additionalProperties":false}))
        ]));
        let request = GenerateOptions {
            response_projection: Some(projection.clone()),
            ..Default::default()
        };
        let owner = crate::text_execution::PreparedTextExecution::prepare(
            Some(projection.template().clone()),
            None,
            request.text_resources()?,
            &scope,
        )?;
        owner.prepare_tool_catalog(&request, &policy)?;
        projection.prepare_request(None, request.text_resources()?, owner.clone())?;
        let mut parser = ResponseParser::new(
            Some(owner),
            projection.template().clone(),
            projection.prefix(),
            PrefixOutput::Exclude,
            4096,
        )?;
        let bad = format!(
            "{}{}<toolcalls><call id=\"real\"><name>lookup</name><arguments>{{\"v\":2}}</arguments></call></toolcalls>{}",
            wire::CHANNEL_END,
            wire::TOOLS_OPEN,
            wire::CHANNEL_END
        );
        assert!(
            parser
                .commit_observed(bad.as_bytes(), true, |_| Ok(()))
                .is_err()
        );
        let good = bad.replace("\"v\":2", "\"v\":1");
        let result = parser.commit_observed(good.as_bytes(), true, |parser| {
            parser.snapshot_owned(true, &scope, 4096)
        })?;
        let snapshot = result.protocol.as_ref().unwrap();
        assert!(snapshot.terminal);
        assert_eq!(snapshot.calls[0].id, "real");
        assert_eq!(snapshot.calls[0].name, "lookup");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&snapshot.calls[0].arguments)?,
            serde_json::json!({"v":1})
        );
        assert!(result.content.is_empty());
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    mod native {
        use super::*;
        mod fixture {
            include!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../tests/fixtures/build_ngram_decoder.rs"
            ));
        }
        fn transition(
            first: &str,
            second: &str,
            framing: wire::ChannelXmlOptions,
            request_context_fallback: bool,
        ) -> anyhow::Result<(
            tempfile::TempDir,
            crate::Engine,
            crate::GenerateRequest,
            [u32; 2],
        )> {
            let root = tempfile::tempdir()?;
            let fixtures =
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
            let generated = fixture::build_cycle(root.path(), &fixtures, ["hello", "world"])?;
            let path = root.path().join("tokenizer.json");
            let mut tokenizer: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
            let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
            for (id, spelling) in generated.into_iter().zip([first, second]) {
                let previous = vocab
                    .iter()
                    .find_map(|(name, value)| {
                        (value.as_u64() == Some(u64::from(id))).then(|| name.clone())
                    })
                    .context("cycle fixture returned a declared vocabulary ID")?;
                vocab.remove(&previous);
                vocab.insert(spelling.into(), serde_json::json!(id));
            }
            let spellings = wire::MARKERS
                .iter()
                .copied()
                .chain([
                    wire::ASSISTANT_OPEN,
                    wire::ANALYSIS_OPEN,
                    wire::FINAL_OPEN,
                    wire::TOOLS_OPEN,
                ])
                .collect::<std::collections::BTreeSet<_>>();
            for (index, spelling) in spellings.into_iter().enumerate() {
                let id = (index + 8) as u32;
                if let Some(old) = vocab.iter().find_map(|(name, value)| {
                    (value.as_u64() == Some(u64::from(id))).then(|| name.clone())
                }) {
                    vocab.remove(&old);
                }
                vocab.insert(spelling.into(), serde_json::json!(id));
            }
            let prompt_id = vocab
                .values()
                .filter_map(serde_json::Value::as_u64)
                .map(u32::try_from)
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .find(|id| !generated.contains(id))
                .context("cycle fixture requires a valid nonperiod prompt ID")?;
            tokenizer["pre_tokenizer"] = serde_json::json!({"type":"WhitespaceSplit"});
            tokenizer["decoder"] = serde_json::json!({"type":"Fuse"});
            tokenizer["post_processor"] = serde_json::Value::Null;
            std::fs::write(path, serde_json::to_vec(&tokenizer)?)?;
            let metadata_path = root.path().join("inference_metadata.yaml");
            let mut metadata: serde_yaml::Value =
                serde_yaml::from_slice(&std::fs::read(&metadata_path)?)?;
            metadata["schema_version"] = serde_yaml::Value::String("v1.3".into());
            metadata["package"]["tool_protocol"] =
                serde_yaml::to_value(serde_json::json!({"identity":"channel-xml","version":"v1"}))?;
            // v1.3 makes the authored generation_eos loop use package token
            // facts. Read their actual IDs from the unchanged fixture roles,
            // rather than guessing IDs or changing the model's stop contract.
            let token_id = |spelling: &str| -> anyhow::Result<u32> {
                let raw = tokenizer["model"]["vocab"][spelling]
                    .as_u64()
                    .with_context(|| {
                        format!("channel fixture requires declared token {spelling:?}")
                    })?;
                Ok(u32::try_from(raw)?)
            };
            let eos = token_id("<eos>")?;
            let bos = token_id("<bos>")?;
            let pad = token_id("<pad>")?;
            anyhow::ensure!(
                !generated.contains(&eos) && !generated.contains(&bos) && !generated.contains(&pad),
                "channel cycle must preserve the fixture's actual EOS/BOS/PAD token roles"
            );
            metadata["package"]["tokenizer"]["special_tokens"] = serde_yaml::to_value(
                serde_json::json!({"eos_token_id":[eos],"bos_token_id":bos,"pad_token_id":pad}),
            )?;
            if request_context_fallback {
                // max_context is a fallback only when the package omits its
                // model bound. Preserve the real graph's positional table so
                // clearing the request cap permits a same-owner continuation.
                metadata["model"]
                    .as_mapping_mut()
                    .context("channel context fixture requires model metadata")?
                    .remove(serde_yaml::Value::String("max_sequence_length".into()));
            }
            std::fs::write(&metadata_path, serde_yaml::to_string(&metadata)?)?;
            // Validate the complete upgraded document before starting inference.
            onnx_genai_metadata::load_metadata(&metadata_path)?;
            let engine = crate::Engine::from_dir(
                root.path(),
                crate::EngineConfig {
                    decode_backend: crate::EngineDecodeBackend::Native,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            let mut request =
                crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![prompt_id]));
            request.options.max_new_tokens = 2;
            request.options.stop_on_eos = false;
            request.options.temperature = 0.;
            request.options.greedy = true;
            request.options.response_projection = Some(
                ResponseProjection::channel_xml(
                    format!("{}{}", wire::ASSISTANT_OPEN, wire::ANALYSIS_OPEN),
                    framing,
                    Some(
                        engine
                            .tokenizer
                            .as_deref()
                            .context("fixture tokenizer is available")?,
                    ),
                )?
                .with_prefix_output(PrefixOutput::Exclude),
            );
            Ok((root, engine, request, generated))
        }
        #[test]
        fn computed_native_channel_output_is_committed_as_typed_unicode() -> anyhow::Result<()> {
            let first = format!("{}{}é", wire::CHANNEL_END, wire::FINAL_OPEN);
            let second = format!("終{}", wire::CHANNEL_END);
            let mut framing = options();
            framing.allow_tools = false;
            let (_root, mut engine, request, generated) =
                transition(&first, &second, framing, false)?;
            let session = engine.create_session()?;
            let mut low = request.clone();
            // This hits ContentConstraint's outer raw buffer check before the
            // protocol cursor's own larger cap. Resource unknown must survive.
            low.options.max_constraint_bytes = 64;
            let error = engine
                .generate_in_session(session, low)
                .expect_err("small raw prefix capacity must be refused");
            assert!(
                crate::decoded_text_control::decoded_text_resource_limit(&error),
                "{error:#}"
            );
            assert_eq!(engine.session_token_count(session)?, 0);
            let forwards = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let observed = forwards.clone();
            let control = crate::pipeline::GenerationControl::new();
            let cancel = control.clone();
            let control = control.with_checkpoint(move |boundary| {
                if boundary == crate::pipeline::GenerationBoundary::AfterDecoderForward {
                    observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
                if boundary == crate::pipeline::GenerationBoundary::BeforeSemanticCommit {
                    anyhow::ensure!(
                        observed.load(std::sync::atomic::Ordering::SeqCst) > 0,
                        "channel cancellation must follow actual decoder work"
                    );
                    cancel.cancel();
                }
                Ok(())
            });
            let mut callbacks = 0;
            let cancelled = engine
                .generate_in_session_with_control_callbacks(
                    session,
                    request.clone(),
                    control,
                    None,
                    Some(&mut |_| {
                        callbacks += 1;
                        Ok(())
                    }),
                )
                .expect_err("cancelled channel result must remain unpublished");
            assert!(
                cancelled
                    .chain()
                    .any(|cause| cause.is::<crate::pipeline::GenerationCancelled>()),
                "{cancelled:#}"
            );
            assert_eq!(callbacks, 0);
            assert_eq!(engine.session_token_count(session)?, 0);
            let result = engine.generate_in_session(session, request)?;
            assert_eq!(result.token_ids.as_ref(), generated);
            assert_eq!(result.channels.as_ref().unwrap().content.as_str(), "é終");
            assert_eq!(result.channel_fragments.len(), 2);
            assert!(result.tool_calls.is_empty());
            Ok(())
        }
        fn required_policy() -> crate::ToolCallPolicy {
            crate::ToolCallPolicy::Required.with_parameter_schemas(std::collections::BTreeMap::from([
                ("lookup".into(),serde_json::json!({"type":"object","properties":{"v":{"const":1}},"required":["v"],"additionalProperties":false}))
            ]))
        }
        #[test]
        fn actual_native_generation_limits_keep_outer_incomplete_calls_provisional_and_closed_calls_committed()
        -> anyhow::Result<()> {
            let inner = format!(
                "{}{}<toolcalls><call id=\"real\"><name>lookup</name><arguments>{{\"v\":1}}</arguments></call>",
                wire::CHANNEL_END,
                wire::TOOLS_OPEN
            );
            let outer = format!("</toolcalls>{}", wire::CHANNEL_END);
            for (closed, context_limit) in
                [(false, true), (true, true), (false, false), (true, false)]
            {
                let first = if closed {
                    format!("{inner}{outer}")
                } else {
                    inner.clone()
                };
                let mut framing = options();
                framing.require_calls = true;
                let (_root, mut engine, mut request, ids) =
                    transition(&first, &outer, framing, context_limit)?;
                request.options.max_new_tokens = if context_limit { 8 } else { 1 };
                request.options.max_context = context_limit.then_some(2); // one input token plus one generated token
                if context_limit {
                    assert_eq!(engine.effective_max_context(&request.options), Some(2));
                }
                let session = engine.create_session()?;
                let mut events = Vec::new();
                let result = engine.generate_in_session_with_tool_policy_callbacks(
                    session,
                    request.clone(),
                    required_policy(),
                    None,
                    None,
                    Some(&mut |event| {
                        events.push(event);
                        Ok(())
                    }),
                ).with_context(|| format!("initial channel limit case closed={closed}, context_limit={context_limit}"))?;
                assert_eq!(result.token_ids.as_ref(), [ids[0]]);
                let expected = if context_limit {
                    crate::FinishReason::Length
                } else {
                    crate::FinishReason::MaxTokens
                };
                assert_eq!(result.finish_reason, expected);
                assert_eq!(result.tool_calls.len(), usize::from(closed));
                let protocol = result.channels.as_ref().unwrap().protocol.as_ref().unwrap();
                assert_eq!(protocol.terminal, closed);
                assert_eq!(protocol.fragments.len(), 1);
                assert_eq!(protocol.fragments[0].arguments, "{\"v\":1}");
                assert_eq!(events.len(), 1);
                // This buffered public API replays committed token events.
                // Its single-token final event carries the actual terminal
                // cause, including the final iteration budget.
                assert_eq!(events[0].finish_reason, Some(expected));
                if !closed {
                    // Same logical owner can append a new request with a fresh
                    // full channel plan after the accepted bounded prefix.
                    request.options.max_context = None;
                    request.options.max_new_tokens = 2;
                    let retry = engine.generate_in_session_with_tool_policy_callbacks(
                        session,
                        request,
                        required_policy(),
                        None,
                        None,
                        None,
                    ).with_context(|| format!("same-owner channel retry closed={closed}, context_limit={context_limit}"))?;
                    assert_eq!(retry.tool_calls.len(), 1);
                    assert_eq!(retry.tool_calls[0].id, "real");
                }
            }
            Ok(())
        }
        #[test]
        fn actual_native_cancel_after_inner_call_never_commits_call_and_healthy_retry_completes()
        -> anyhow::Result<()> {
            let inner = format!(
                "{}{}<toolcalls><call id=\"real\"><name>lookup</name><arguments>{{\"v\":1}}</arguments></call>",
                wire::CHANNEL_END,
                wire::TOOLS_OPEN
            );
            let outer = format!("</toolcalls>{}", wire::CHANNEL_END);
            let mut framing = options();
            framing.require_calls = true;
            let (_root, mut engine, request, _) = transition(&inner, &outer, framing, false)?;
            let session = engine.create_session()?;
            let forwards = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let observed = forwards.clone();
            let control = crate::pipeline::GenerationControl::new();
            let cancel = control.clone();
            let control = control.with_checkpoint(move |boundary| {
                if boundary == crate::pipeline::GenerationBoundary::AfterDecoderForward {
                    observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
                if boundary == crate::pipeline::GenerationBoundary::BeforeSemanticCommit {
                    anyhow::ensure!(
                        observed.load(std::sync::atomic::Ordering::SeqCst) == 1,
                        "cancel must follow exactly the actual inner-call token forward"
                    );
                    cancel.cancel();
                }
                Ok(())
            });
            let mut count = 0;
            let mut interrupted = request.clone();
            interrupted.options.max_new_tokens = 1;
            let error = engine
                .generate_in_session_with_tool_policy_callbacks(
                    session,
                    interrupted,
                    required_policy(),
                    Some(control),
                    None,
                    Some(&mut |_| {
                        count += 1;
                        Ok(())
                    }),
                )
                .unwrap_err();
            assert!(
                error
                    .chain()
                    .any(|error| error.is::<crate::pipeline::GenerationCancelled>()),
                "{error:#}"
            );
            assert_eq!(count, 0);
            assert_eq!(engine.session_token_count(session)?, 0);
            let retry = engine.generate_in_session_with_tool_policy_callbacks(
                session,
                request,
                required_policy(),
                None,
                None,
                None,
            )?;
            assert_eq!(retry.tool_calls.len(), 1);
            assert_eq!(retry.tool_calls[0].id, "real");
            Ok(())
        }
    }
}
