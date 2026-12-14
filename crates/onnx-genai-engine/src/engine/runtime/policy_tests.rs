use super::*;
#[cfg(feature = "native-cuda")]
use crate::engine::turn_lifecycle::CudaOwnerSwapUndo;

/// The legacy direct decode path cannot be selected.
///
/// There is no flag, mode, or constructor that reaches generation without a
/// declared workflow. That used to be a runtime guard on every decode entry
/// point; it is now a property of the type — [`Engine`] holds one
/// non-optional interpreter, and the loader refuses a package that declares no
/// workflow before an engine exists at all.
///
/// These cases pin the two halves that remain checkable: a package with no
/// workflow does not load, and every constructor presents the workflow the
/// package shipped.
#[cfg(test)]
mod canonical_refusal_tests {
    use crate::{Engine, EngineConfig};
    use std::path::PathBuf;

    fn decoder_package() -> PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm")
    }

    /// A package declaring no workflow is refused at load, naming the fix.
    ///
    /// This is what makes the missing-workflow state unreachable rather than
    /// merely guarded: nothing downstream has to check, because no engine with
    /// that state is ever constructed.
    #[test]
    fn a_package_without_a_workflow_does_not_load() -> anyhow::Result<()> {
        let staging = std::env::current_dir()?.join("target/no-workflow-package");
        let _ = std::fs::remove_dir_all(&staging);
        std::fs::create_dir_all(&staging)?;
        for name in ["model.onnx.textproto", "tokenizer.json"] {
            std::fs::copy(decoder_package().join(name), staging.join(name))?;
        }
        let Err(error) = Engine::from_dir(&staging, EngineConfig::default()) else {
            panic!("a package declaring no pipeline.workflow must not load");
        };
        let message = format!("{error:#}");
        assert!(
            message.contains("pipeline.workflow"),
            "the refusal must name the required workflow: {message}"
        );
        assert!(
            message.contains("inference_metadata.yaml")
                && message.contains("inference_metadata.json"),
            "the refusal must name the accepted metadata files: {message}"
        );
        std::fs::remove_dir_all(&staging)?;
        Ok(())
    }

    /// No public constructor skips the workflow.
    #[test]
    fn every_constructor_presents_the_declared_workflow() -> anyhow::Result<()> {
        for engine in [
            Engine::from_dir(&decoder_package(), crate::fixture_engine_config())?,
            Engine::from_dir_with_session_options(
                &decoder_package(),
                crate::fixture_engine_config(),
                onnx_genai_ort::SessionOptions::default(),
            )?,
        ] {
            let workflow = engine
                .package_workflow()
                .expect("a decoder package always presents its declared workflow");
            assert_eq!(
                onnx_genai_metadata::sole_decoder_component(workflow),
                Some(onnx_genai_metadata::decoder_workflow::DECODER_COMPONENT)
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod end_token_policy_tests {
    use super::*;
    #[test]
    fn preferred_end_of_turn_role_respects_request_eos_overrides() {
        let policy = EndTokenPolicy::new(vec![3, 4], Some(4)).unwrap();
        let mut defaults = GenerateOptions::default();
        apply_eos_policy(&mut defaults, &policy).unwrap();
        assert_eq!(defaults.eos_token_ids, [3, 4]);
        assert_eq!(defaults.eot_token_id, Some(4));
        let mut override_ = GenerateOptions {
            eos_token_id: Some(7),
            ..Default::default()
        };
        apply_eos_policy(&mut override_, &policy).unwrap();
        assert_eq!(override_.eos_token_ids, [7]);
        assert_eq!(override_.eot_token_id, None);
        override_.eot_token_id = Some(4);
        assert!(
            apply_eos_policy(&mut override_, &policy)
                .unwrap_err()
                .to_string()
                .contains("effective eos_token_id")
        );
        assert!(EndTokenPolicy::new(vec![3], Some(4)).is_err());
    }

    #[test]
    fn preserve_tool_protocol_markers_retains_single_token_special_markers_only() {
        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "<": 1,
                    "function=": 2,
                    ">": 3,
                    "<tool_call>": 10,
                    "</tool_call>": 11
                },
                "unk_token": "<unk>"
            },
            "pre_tokenizer": { "type": "Whitespace" },
            "added_tokens": [
                { "id": 10, "content": "<tool_call>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false },
                { "id": 11, "content": "</tool_call>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false }
            ]
        });
        let tokenizer = onnx_genai_model_io::Tokenizer::from_json_bytes(
            &serde_json::to_vec(&tokenizer_json).unwrap(),
            "test-tokenizer.json",
        )
        .unwrap();
        let mut preserved = std::collections::BTreeSet::new();
        preserve_tool_protocol_markers(
            &tokenizer,
            onnx_genai_metadata::ToolProtocol::TaggedFunctionXmlV1,
            &mut preserved,
        )
        .unwrap();
        assert!(
            preserved.contains(&10),
            "missing <tool_call>: {preserved:?}"
        );
        assert!(
            preserved.contains(&11),
            "missing </tool_call>: {preserved:?}"
        );
        assert!(
            !preserved.contains(&1) && !preserved.contains(&2),
            "multi-token markers must not pollute preserved_tokens: {preserved:?}"
        );
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod literal_rollback_tests {
    use super::*;
    mod fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_literal_decoder.rs"
        ));
    }
    #[test]
    fn native_literal_active_budget_failure_restores_kv_and_same_session_retry()
    -> anyhow::Result<()> {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        for (retained_run, short_source) in [(false, false), (false, true), (true, false)] {
            let root = tempfile::tempdir()?;
            let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
            if retained_run {
                fixture::invalid_group(root.path(), &fixtures, false);
            } else {
                fixture::build(root.path(), &fixtures, false);
            }
            let path = root.path().join("tokenizer.json");
            let mut tokenizer: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
            if short_source {
                // Ensure the active failure is expansion, not the raw-input bound.
                let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
                assert_eq!(vocab.remove("@source@"), Some(serde_json::json!(22)));
                vocab.insert("a".into(), serde_json::json!(22));
                tokenizer["decoder"]["decoders"][2]["pattern"] = serde_json::json!({"String":"a"});
            }
            tokenizer["decoder"]["decoders"][2]["content"] = serde_json::json!("12345678");
            std::fs::write(path, serde_json::to_vec(&tokenizer)?)?;
            let config = EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            };
            let mut engine = Engine::from_dir(root.path(), config.clone())?;
            let session = engine.create_session()?;
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1]));
            request.options.max_new_tokens = if retained_run { 3 } else { 1 };
            request.options.greedy = true;
            request.options.temperature = 0.;
            request.options.stop_on_eos = false;
            request.options.max_constraint_bytes = 4096;
            if !retained_run {
                request
                    .options
                    .logit_bias
                    .insert(22, crate::logits::LogitBias::Add(1000.));
            }
            assert_eq!(
                engine.generate_in_session(session, request.clone())?.text,
                "12345678"
            );
            let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
            let length = engine.native_session.as_ref().unwrap().current_len();
            let tokens = engine.native_sessions[&session].tokens.clone();
            assert!(
                !before.host_contents().is_empty() || before.cpu_kv_snapshot().is_some(),
                "oracle must contain actual materialized Native KV"
            );
            let forwards = Arc::new(AtomicUsize::new(0));
            let observed = forwards.clone();
            let control = crate::GenerationControl::new().with_checkpoint(move |boundary| {
                if boundary == crate::GenerationBoundary::AfterDecoderForward {
                    observed.fetch_add(1, Ordering::SeqCst);
                }
                Ok(())
            });
            let mut visible = String::new();
            let mut callback = |token: crate::GenerateToken| {
                visible.push_str(&token.text);
                Ok(())
            };
            let mut failing = request.clone();
            failing.options.max_constraint_bytes = 7;
            let error = engine
                .generate_in_session_with_control_callbacks(
                    session,
                    failing,
                    control,
                    None,
                    Some(&mut callback),
                )
                .expect_err("active decoder expansion/run must exceed its explicit buffer");
            if retained_run || short_source {
                assert!(format!("{error:#}").contains("budget"), "{error:#}");
            } else {
                assert!(
                    error.is::<crate::byte_stream::ByteStreamBufferExceeded>(),
                    "raw input delta must retain its typed budget error: {error:#}"
                );
            }
            assert!(
                forwards.load(Ordering::SeqCst) > 0,
                "failure must follow real Native execution/KV advance"
            );
            assert!(
                visible.is_empty(),
                "failed transform must not publish a partial response"
            );
            let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(after.host_contents(), before.host_contents());
            assert_eq!(after.cpu_kv_snapshot(), before.cpu_kv_snapshot());
            drop(after); // The diagnostic copy owns new descriptor/payload backing.

            assert_eq!(
                engine.native_session.as_ref().unwrap().current_len(),
                length
            );
            assert_eq!(
                &(engine.native_sessions[&session].tokens)[..],
                &(tokens)[..]
            );
            assert_eq!(engine.scheduler.running_count(), 0);
            // Failed turns may retain bounded reusable native backing. The
            // contract is restored logical state, no partial publication, and
            // a healthy retry on this same session, not exact ledger equality.
            let recovered = engine.generate_in_session(session, request.clone())?;
            let mut fresh = Engine::from_dir(root.path(), config)?;
            let fresh_session = fresh.create_session()?;
            let expected = fresh.generate_in_session(fresh_session, request)?;
            assert_eq!(recovered.token_ids, expected.token_ids);
            assert_eq!(recovered.text, expected.text);
            assert_eq!(recovered.text, "12345678");
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod native_owner_pressure_tests {
    use super::*;
    fn engine(fixture: &str) -> anyhow::Result<Engine> {
        Engine::from_dir(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures")
                .join(fixture),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
        )
    }
    fn request(tokens: impl AsRef<[TokenId]>, count: usize) -> GenerateRequest {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(tokens.as_ref().to_vec()));
        request.options.session_prompt_mode = crate::SessionPromptMode::Full;
        request.options.max_new_tokens = count;
        request.options.temperature = 0.0;
        request.options.stop_on_eos = false;
        request
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn owner_swap_undo_reinstalls_original_decoder() -> anyhow::Result<()> {
        let mut runtime = engine("tiny-native-engine")?;
        let previous = runtime.create_session()?;
        let target = runtime.create_session()?;
        runtime.generate_in_session(previous, request([1, 2], 1))?;
        let original = runtime
            .native_session
            .as_ref()
            .context("original decoder")?;
        let origin = original.physical_output_origin().clone();
        let length = original.current_len();
        let candidate = engine("tiny-native-engine")?
            .native_session
            .context("candidate decoder")?;
        let undo = CudaOwnerSwapUndo::publish(&mut runtime, previous, target, candidate);
        let mut turn = NativeDecoderTurnParticipant::admit(
            &mut runtime,
            NativeSessionTarget::Conversation(target),
            &[1],
        )?;
        assert!(!std::sync::Arc::ptr_eq(
            turn.output_authority.physical_origin(),
            &origin
        ));
        turn.cuda_owner_swap = Some(undo);
        turn.abort(
            &mut runtime,
            crate::pipeline::TurnAbortReason::ExecutionFailure,
        )?;
        let restored = runtime
            .native_session
            .as_ref()
            .context("restored decoder")?;
        assert!(std::sync::Arc::ptr_eq(
            restored.physical_output_origin(),
            &origin
        ));
        assert_eq!(restored.current_len(), length);
        assert_eq!(runtime.native_active_session, Some(previous));
        assert!(
            runtime.native_sessions[&previous]
                .parked_cuda_owner
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn ordinary_native_load_does_not_silently_select_replay_payload_policy() -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor;
        let engine = engine("tiny-native-engine")?;
        let target = engine
            .native_session
            .as_ref()
            .context("ordinary Native target")?;
        assert!(
            target
                .inference_session()
                .host_tensor_allocator()?
                .host_payload_funding()
                .is_none(),
            "ordinary existing allocation policy must not opt in merely because the backend is Native"
        );
        let memory = engine.governor.memory();
        let process = engine.governor.process_memory_manager();
        let before = (memory.used(Tier::Host), process.process_used(Tier::Host));
        let error = target.validate_historical_host_arena().expect_err("missing actual ordinary Host funding proof must refuse readiness, never mean unmanaged success");
        assert!(
            format!("{error:#}").contains("actual ordinary Host allocator funding proof"),
            "{error:#}"
        );
        assert_eq!(target.current_len(), 0);
        assert_eq!(
            (memory.used(Tier::Host), process.process_used(Tier::Host)),
            before
        );
        Ok(())
    }

    #[test]
    fn native_abort_restore_panic_attempts_proposer_undo_and_poisons_named_none()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor;
        for (poison_head, recovery_fault) in [
            (false, None),
            (true, None),
            (true, Some(false)),
            (true, Some(true)),
        ] {
            let (_fixture, mut engine) =
                crate::engine::native_proposer_state::seeded_native_mtp_test_engine()?;
            let id = engine.create_session()?;
            let mut plain = request([0, 1], 3);
            plain.options.speculative_mode = Some(crate::config::SpeculativeMode::None);
            engine.generate_in_session(id, plain)?;
            let tokens = engine.native_sessions[&id].tokens.clone();
            let generation = engine.native_sessions[&id].generation;
            let version = engine.native_sessions[&id].commit_version;
            let turn = NativeDecoderTurnParticipant::admit_reset(
                &mut engine,
                NativeSessionTarget::Conversation(id),
                &tokens,
            )?;
            assert!(
                matches!(&turn.baseline, NativeTurnBaseline::Complete { .. }),
                "failure must exercise actual owned complete target rollback after materialization"
            );
            let native = engine.native_session.as_mut().context("actual target")?;
            let cursor = native.current_len();
            drop(native.decode(&[0], cursor)?);
            native.panic_past_restores_for_test(2);
            match recovery_fault {
                None => {}
                Some(false) => native.fail_next_reset_for_test(),
                Some(true) => native.panic_next_reset_for_test(),
            }
            let model = engine
                .native_proposer
                .as_ref()
                .and_then(super::super::NativeProposerModel::as_mtp)
                .context("real separate MTP participant")?;
            let head = match &model.session {
                super::super::MtpHeadModel::Native(head) => head.clone(),
                _ => anyhow::bail!("cleanup regression needs actual Native head"),
            };
            if poison_head {
                head.poison_execution_state(
                    "intentional pre-existing proposer rollback refusal".into(),
                )?;
            }
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                turn.abort(
                    &mut engine,
                    crate::pipeline::TurnAbortReason::ExecutionFailure,
                )
            }));
            let error = match caught {
                Ok(Err(error)) => error,
                Ok(Ok(_)) => {
                    anyhow::bail!("actual owned target rollback panic was swallowed as success")
                }
                Err(_) => {
                    anyhow::bail!("target rollback panic bypassed other undo and logical poisoning")
                }
            };
            let detail = format!("{error:#}");
            assert!(
                detail.contains("injected native state restore panic after CPU KV writes"),
                "{detail}"
            );
            assert!(detail.contains("poisoned and detached"), "{detail}");
            if poison_head {
                assert!(
                    detail.contains("Native proposer rollback also failed"),
                    "persistent target panic must not skip the real separately failing proposer undo: {detail}"
                );
            }
            if let Some(panic) = recovery_fault {
                assert!(detail.contains("recovery also failed"), "{detail}");
                assert!(
                    detail.contains(if panic {
                        "injected native decoder reset panic"
                    } else {
                        "injected native decoder reset failure"
                    }),
                    "{detail}"
                );
            }
            drop(error);
            assert!(engine.native_sessions[&id].poison.is_some());
            assert_eq!(engine.native_active_session, None);
            assert_eq!(engine.native_sessions[&id].tokens, tokens);
            assert_eq!(engine.native_sessions[&id].generation, generation);
            assert_eq!(engine.native_sessions[&id].commit_version, version);
            let mut none = request(&tokens, 1);
            none.options.speculative_mode = Some(crate::config::SpeculativeMode::None);
            let rejected = engine.generate_in_session(id, none).unwrap_err();
            assert!(format!("{rejected:#}").contains("poison"), "{rejected:#}");
            drop(rejected);
            let memory = engine.governor.memory().clone();
            let process = engine.governor.process_memory_manager();
            drop((head, tokens, engine));
            assert_eq!(
                memory.used(Tier::Host),
                0,
                "irrecoverable cleanup must keep real owners until final drop, not fake-refund or globally trim them"
            );
            assert_eq!(process.process_used(Tier::Host), 0);
        }
        Ok(())
    }

    #[test]
    fn native_core_fork_advisory_kv_pressure_preserves_ordinary_switch_and_prepared_capsule()
    -> anyhow::Result<()> {
        for fixture in ["tiny-native-engine", "tiny-native-random-state"] {
            let mut engine = engine(fixture)?;
            let source = engine.create_session()?;
            let target = engine.create_session()?;
            engine.generate_in_session(source, request([0], 2))?;
            let tokens = engine.native_sessions[&source].tokens.clone();
            let position = SessionPosition::new(tokens.len());
            let plan = engine.prepare_session_fork(source, position)?;
            let version = engine.native_sessions[&source].commit_version;
            let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
            let required = engine
                .native_session
                .as_mut()
                .unwrap()
                .has_semantic_node_state()?;
            assert_eq!(required, fixture == "tiny-native-random-state");
            let memory = engine.governor.memory().clone();
            let pressure = super::super::native_session_snapshot::reserve(
                &memory,
                engine.governor.snapshot().host_ram.headroom,
            )?;
            let identity = crate::native_decode::NativeLogicalStateIdentity {
                session_id: target,
                generation: engine.native_sessions[&target].generation,
            };
            let switched = engine.retain_active_native_owner().and_then(|()| {
                engine.prepare_native_semantic_owner(
                    NativeSessionTarget::Conversation(target),
                    identity,
                )
            });
            if required {
                assert!(
                    format!("{:#}", switched.unwrap_err())
                        .contains("admit dormant Native owner state")
                );
                assert_eq!(engine.native_active_session, Some(source));
            } else {
                assert_eq!(switched?, Some(false));
                assert_eq!(engine.native_active_session, Some(target));
                assert!(engine.native_sessions[&source].retained_execution.is_none());
                assert!(
                    engine.prepare_session_fork(source, position).is_err(),
                    "an absent advisory capsule must not be replaced with replay during fork preparation"
                );
            }
            assert_eq!(engine.native_sessions[&source].commit_version, version);
            assert_eq!(
                engine.native_sessions[&source].tokens.as_slice(),
                tokens.as_slice()
            );
            drop(pressure);
            if required {
                let actual = engine.native_session.as_mut().unwrap().snapshot_past()?;
                assert_eq!(actual.host_contents(), baseline.host_contents());
                assert_eq!(actual.semantic_contents(), baseline.semantic_contents());
            }
            let child = engine.fork_session(plan)?;
            let expected = engine.generate_in_session(source, request(&tokens, 2))?;
            let actual = engine.generate_in_session(child, request(&tokens, 2))?;
            assert_eq!(actual.token_ids, expected.token_ids);
        }
        Ok(())
    }

    #[test]
    fn native_core_fork_required_owner_admission_failure_preserves_whole_request_boundary()
    -> anyhow::Result<()> {
        use crate::pipeline::StreamingGenerationControl;
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor;
        let original = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-random-state");
        let directory = tempfile::tempdir()?;
        for name in ["model.onnx.textproto", "tokenizer.json"] {
            std::fs::copy(original.join(name), directory.path().join(name))?;
        }
        let mut metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(
            original.join("inference_metadata.yaml"),
        )?)?;
        metadata["model"]["max_sequence_length"] = serde_yaml::Value::Number(1024.into());
        metadata["pipeline"]["workflow"]["inputs"]["package.sequence_capacity"]["default"] =
            serde_yaml::Value::Number(1024.into());
        std::fs::write(
            directory.path().join("inference_metadata.yaml"),
            serde_yaml::to_string(&metadata)?,
        )?;
        fn make_engine(path: &Path) -> anyhow::Result<Engine> {
            Engine::from_dir(
                path,
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    limits: ResourceLimits {
                        host_ram_limit: ResourceLimit::Bytes(1024 * 1024),
                        ..ResourceLimits::default()
                    },
                    ..EngineConfig::default()
                },
            )
        }
        for streaming in [false, true] {
            let mut engine = make_engine(directory.path())?;
            let mut reference = make_engine(directory.path())?;
            let source = engine.create_session()?;
            let target = engine.create_session()?;
            let reference_source = reference.create_session()?;
            let prompt = vec![0; 512];
            engine.generate_in_session(source, request(&prompt, 2))?;
            reference.generate_in_session(reference_source, request(&prompt, 2))?;
            let tokens = engine.native_sessions[&source].tokens.clone();
            let version = engine.native_sessions[&source].commit_version;
            let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
            let bytes = engine
                .native_session
                .as_mut()
                .unwrap()
                .snapshot_reservation_bytes()?;
            assert!(
                bytes > 1024,
                "fixture must make the dormant boundary larger than the next short request's undo"
            );
            let memory = engine.governor.memory().clone();
            let scope = engine.processor_allocation_scope()?;
            assert_eq!(
                scope.memory_governor().authority_id(Tier::Host),
                memory.authority_id(Tier::Host)
            );
            let host_before = engine.governor.snapshot().host_ram.used;
            let headroom = engine.governor.snapshot().host_ram.headroom;
            let blocker =
                super::super::native_session_snapshot::reserve(&memory, headroom - bytes / 2)?;
            let mut emissions = 0;
            let error = if streaming {
                engine
                    .generate_committed_stream_with_tool_policy_callbacks(
                        Some(target),
                        request([0], 1),
                        ToolCallPolicy::Disabled,
                        StreamingGenerationControl::new(),
                        None,
                        Some(&mut |_event| {
                            emissions += 1;
                            Ok(())
                        }),
                    )
                    .unwrap_err()
            } else {
                engine
                    .generate_in_session(target, request([0], 1))
                    .unwrap_err()
            };
            assert_eq!(
                emissions, 0,
                "denied owner admission must publish no tokens"
            );
            assert!(
                format!("{error:#}").contains("admit dormant Native owner state"),
                "reach the required dormant-owner admission, not an unrelated early quota: {error:#}"
            );
            drop(blocker);
            assert_eq!(
                engine.governor.snapshot().host_ram.used,
                host_before,
                "denied owner admission refunds its temporary Host ledger grants"
            );
            let actual = engine.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(
                actual.len(),
                baseline.len(),
                "a denied owner capture must not enter a cold abort that resets the previous source"
            );
            assert_eq!(actual.host_contents(), baseline.host_contents());
            assert_eq!(actual.semantic_contents(), baseline.semantic_contents());
            assert_eq!(engine.native_active_session, Some(source));
            assert_eq!(
                engine.native_sessions[&source].tokens.as_slice(),
                tokens.as_slice()
            );
            assert_eq!(engine.native_sessions[&source].commit_version, version);
            assert!(engine.native_sessions[&target].tokens.is_empty());
            let expected = reference.generate_in_session(reference_source, request(&tokens, 2))?;
            let actual = engine.generate_in_session(source, request(&tokens, 2))?;
            assert_eq!(actual.token_ids, expected.token_ids);
            engine.generate_in_session(target, request([0], 1))?;
            let continuation = engine.native_sessions[&source].tokens.clone();
            let expected =
                reference.generate_in_session(reference_source, request(&continuation, 2))?;
            let actual = engine.generate_in_session(source, request(&continuation, 2))?;
            assert_eq!(
                actual.token_ids, expected.token_ids,
                "owner admission retries with restored headroom and the source continues independently"
            );
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod channel_delivery_stager_tests {
    use super::*;
    fn text(
        scope: &crate::ProcessorAllocationScope,
        value: &str,
    ) -> anyhow::Result<crate::Utf8Text> {
        crate::Utf8Text::copy_from(scope.clone(), value, crate::ProcessorAllocationRole::Output)
    }
    fn result(scope: &crate::ProcessorAllocationScope) -> anyhow::Result<GenerateResult> {
        Ok(GenerateResult {
            channels: None,
            channel_fragments: Default::default(),
            timings: None,
            text: text(scope, "raw")?,
            preserved_tokens: Default::default(),
            token_ids: crate::TokenIds::copy_from(
                scope.clone(),
                &[4, 5],
                crate::ProcessorAllocationRole::Output,
            )?,
            text_fragments: Default::default(),
            finish_reason: crate::FinishReason::Length,
            tool_calls: Vec::new(),
            prefix_cache_hit_len: 0,
            retained_cache_tokens: 0,
            logprobs: None,
            budget_cap: None,
        })
    }
    #[test]
    fn channel_delivery_is_explicit_and_live_by_default() {
        let chain = crate::ProcessorChain::new(crate::ProcessorAllocationScope::standalone(4096));
        assert!(chain.channel_delivery() == crate::text_publication::ChannelDelivery::Live);
        let staged =
            chain.with_channel_delivery(crate::text_publication::ChannelDelivery::CommitOnly);
        assert!(staged.channel_delivery() == crate::text_publication::ChannelDelivery::CommitOnly);
    }
    fn stager() -> anyhow::Result<CommitOnlyTokenStager> {
        let mut staged = CommitOnlyTokenStager::new(2);
        for token_id in [4, 5] {
            staged.stage(crate::GenerateToken {
                channels: None,
                timings: None,
                logprob: None,
                token_id,
                text: Default::default(),
                finish_reason: None,
            })?;
        }
        Ok(staged)
    }
    #[test]
    fn commit_only_channel_rows_validate_atomically_and_flush_unicode_without_matching()
    -> anyhow::Result<()> {
        let scope = crate::ProcessorAllocationScope::standalone(4096);
        let mut result = result(&scope)?;
        let mut staged = stager()?;
        staged.prepare_channels(&result)?;
        assert!(staged.tokens.iter().all(|token| token.channels.is_none()));
        result.channels = Some(crate::ResponseChannels {
            content: text(&scope, "é新")?,
            reasoning: Default::default(),
            protocol: None,
        });
        result.channel_fragments =
            crate::ChannelTextFragments::produce(1, |_| Ok(crate::ResponseChannels::default()))?;
        assert!(staged.prepare_channels(&result).is_err());
        assert!(staged.tokens.iter().all(|token| token.channels.is_none()));
        result.channel_fragments = crate::ChannelTextFragments::produce(2, |i| {
            Ok(crate::ResponseChannels {
                content: text(&scope, if i == 0 { "" } else { "é新" })?,
                reasoning: Default::default(),
                protocol: None,
            })
        })?;
        staged.prepare_channels(&result)?;
        let mut seen = Vec::new();
        staged.flush(Some(&mut |token| {
            seen.push(token.channels.unwrap().content.as_str().to_owned());
            Ok(())
        }))?;
        assert_eq!(seen, ["", "é新"]);
        Ok(())
    }
    #[test]
    fn commit_only_channel_summary_error_does_not_replace_any_staged_rows() -> anyhow::Result<()> {
        let scope = crate::ProcessorAllocationScope::standalone(4096);
        let mut result = result(&scope)?;
        let mut staged = stager()?;
        result.channels = Some(crate::ResponseChannels::default());
        result.channel_fragments = crate::ChannelTextFragments::produce(2, |_| {
            Ok(crate::ResponseChannels {
                content: text(&scope, "unexpected")?,
                reasoning: Default::default(),
                protocol: None,
            })
        })?;
        assert!(staged.prepare_channels(&result).is_err());
        assert!(staged.tokens.iter().all(|token| token.channels.is_none()));
        result.channel_fragments =
            crate::ChannelTextFragments::produce(2, |_| Ok(Default::default()))?;
        staged.prepare_channels(&result)?;
        assert!(staged.tokens.iter().all(|token| {
            token
                .channels
                .as_ref()
                .is_some_and(|row| row.content.is_empty())
        }));
        Ok(())
    }
}

#[cfg(test)]
mod session_prompt_boundary_tests {
    use super::*;
    use crate::SessionPromptMode;

    #[test]
    fn append_never_guesses_from_a_matching_prefix() -> anyhow::Result<()> {
        assert_eq!(
            normalize_session_prompt(&[1, 2], vec![1, 2, 3], SessionPromptMode::Append)?,
            [1, 2, 1, 2, 3]
        );
        assert_eq!(
            normalize_session_prompt(&[1, 2], vec![3], SessionPromptMode::Append)?,
            [1, 2, 3]
        );
        assert_eq!(
            normalize_session_prompt(&[1, 2], vec![], SessionPromptMode::Append)?,
            [1, 2]
        );
        Ok(())
    }

    #[test]
    fn full_is_authoritative_even_for_a_divergent_shorter_prompt() -> anyhow::Result<()> {
        assert_eq!(
            normalize_session_prompt(&[1, 2, 3], vec![4], SessionPromptMode::Full)?,
            [4]
        );
        assert_eq!(
            normalize_session_prompt(&[1, 2], vec![1, 2], SessionPromptMode::Full)?,
            [1, 2]
        );
        assert_eq!(
            crate::GenerateOptions::default().session_prompt_mode,
            SessionPromptMode::Append
        );
        Ok(())
    }

    #[test]
    fn full_page_transfer_restores_sequence_metadata_before_retry() -> anyhow::Result<()> {
        let mut cache = PagedKvCache::new(4, 8);
        let original = cache.create_sequence();
        cache.append(original, 5)?;
        let backup = cache.fork(original, 5)?;
        assert_ne!(backup, original);
        let pages = cache.page_table.get_sequence(backup).unwrap().to_vec();
        cache.rewind_to(original, 2)?;
        restore_full_prompt_pages(&mut cache, original, backup)?;
        assert_eq!(cache.len(original)?, 5);
        assert_eq!(cache.page_table.sequence_start(original), Some(0));
        assert_eq!(cache.page_table.sequence_sink_len(original), Some(0));
        assert_eq!(cache.page_table.get_sequence(original).unwrap(), pages);
        assert!(cache.page_table.get_sequence(backup).is_none());
        cache.append(original, 1)?;
        assert_eq!(cache.len(original)?, 6);
        Ok(())
    }

    fn ort_kv_bytes(
        state: &DecodeState,
        cache: &PagedKvCache,
        seq: SessionId,
    ) -> anyhow::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        if state.has_runner() {
            let mut tensors = state.export_runner_kv()?;
            tensors.sort_by(|left, right| left.0.cmp(&right.0));
            anyhow::ensure!(
                !tensors.is_empty(),
                "ORT rollback fixture must expose actual runner KV"
            );
            for (name, tensor) in tensors {
                bytes.extend_from_slice(name.as_bytes());
                bytes.extend_from_slice(&tensor.to_raw_bytes()?);
            }
        } else {
            let materialized = cache.materialize_sequence(seq)?;
            anyhow::ensure!(
                !materialized.layers.is_empty(),
                "ORT rollback fixture must expose actual paged KV"
            );
            for layer in materialized.layers {
                for value in layer.key.into_iter().chain(layer.value) {
                    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                }
            }
        }
        anyhow::ensure!(!bytes.is_empty(), "ORT rollback fixture KV bytes are empty");
        Ok(bytes)
    }

    #[test]
    #[ignore = "explicit ORT reference test; requires ORT runtime"]
    fn ort_reference_full_replacement_restores_target_and_draft_kv_bytes() -> anyhow::Result<()> {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for with_draft in [false, true] {
            let mut engine = Engine::from_dir(
                &root,
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Ort,
                    draft_model: with_draft.then(|| root.clone()),
                    num_speculative_tokens: 2,
                    ..Default::default()
                },
            )?;
            let session = engine.create_session()?;
            let request = |tokens: &[TokenId], mode| {
                let mut request =
                    GenerateRequest::new(crate::GeneratePrompt::TokenIds(tokens.to_vec()));
                request.options.session_prompt_mode = mode;
                request.options.max_new_tokens = 4;
                request.options.greedy = true;
                request.options.temperature = 0.;
                request.options.stop_on_eos = false;
                request
            };
            engine
                .generate_in_session(session, request(&[2, 4, 5, 6], SessionPromptMode::Append))?;
            for (replacement, cancel_turn) in [(&[2, 4][..], false), (&[2, 7, 8][..], true)] {
                let state = &engine.sessions[&session];
                let old_tokens = state.tokens.clone();
                let old_count = state.kv_token_count;
                let old_bytes = ort_kv_bytes(&state.decode_state, &engine.kv_cache, session)?;
                let old_draft = if with_draft {
                    let draft = state
                        .draft
                        .as_ref()
                        .context("actual draft session missing")?;
                    anyhow::ensure!(
                        draft.kv_token_count > 0,
                        "actual draft did not forward before rollback test"
                    );
                    Some((
                        draft.tokens.clone(),
                        draft.kv_token_count,
                        ort_kv_bytes(
                            &draft.decode_state,
                            &engine.draft.as_ref().unwrap().kv_cache,
                            draft.seq,
                        )?,
                    ))
                } else {
                    None
                };
                let control = crate::pipeline::GenerationControl::new();
                let cancel = control.clone();
                let reached = Arc::new(AtomicBool::new(false));
                let witness = reached.clone();
                let control = control.with_checkpoint(move |boundary| {
                    if boundary == crate::pipeline::GenerationBoundary::BeforeSemanticCommit {
                        witness.store(true, Ordering::SeqCst);
                        if cancel_turn {
                            assert!(cancel.cancel());
                        } else {
                            anyhow::bail!("injected Full replacement refusal after actual forward");
                        }
                    }
                    Ok(())
                });
                engine
                    .generate_in_session_with_control_callbacks(
                        session,
                        request(replacement, SessionPromptMode::Full),
                        control,
                        None,
                        None,
                    )
                    .expect_err("replacement must fail after actual forward");
                assert!(
                    reached.load(Ordering::SeqCst),
                    "must reach real precommit after forward"
                );
                let state = &engine.sessions[&session];
                assert_eq!(state.tokens, old_tokens);
                assert_eq!(state.kv_token_count, old_count);
                assert_eq!(
                    ort_kv_bytes(&state.decode_state, &engine.kv_cache, session)?,
                    old_bytes
                );
                if let Some((tokens, count, bytes)) = old_draft {
                    let draft = state.draft.as_ref().unwrap();
                    assert_eq!(draft.tokens, tokens);
                    assert_eq!(draft.kv_token_count, count);
                    assert_eq!(
                        ort_kv_bytes(
                            &draft.decode_state,
                            &engine.draft.as_ref().unwrap().kv_cache,
                            draft.seq
                        )?,
                        bytes
                    );
                }
                let fresh = engine.create_session()?;
                let mut full = old_tokens;
                full.push(9);
                let expected =
                    engine.generate_in_session(fresh, request(&full, SessionPromptMode::Full))?;
                let actual = engine
                    .generate_in_session(session, request(&[9], SessionPromptMode::Append))?;
                assert_eq!(
                    actual.token_ids, expected.token_ids,
                    "healthy continuation after restoring actual KV"
                );
                engine.close_session(fresh)?;
            }
        }
        Ok(())
    }
}
