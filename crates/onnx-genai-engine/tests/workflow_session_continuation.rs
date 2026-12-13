//! A conversation a package declares, carried across its invocations.
//!
//! The property under test is the one a caller opening a session is asking for:
//! **turn N continues turns 1..N-1**. It is pinned the only way that cannot pass
//! by accident — against the same package answering the whole conversation as a
//! single request. If the third turn of a session and one stateless generation
//! over the concatenated context produce different tokens, the session did not
//! carry the conversation, whatever else it reported.
//!
//! Everything here runs against
//! `tests/fixtures/onnx_genai_workflows/decoder`, an interpreted package: eleven
//! ONNX components, no `binding` token policy and therefore no decode core. That
//! is the shape whose conversation lives in the workflow's `scope: session`
//! state rather than in a paged KV sequence, which is exactly what regressed.

use std::path::{Path, PathBuf};

use onnx_genai_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GenerateOptions, GeneratePrompt, GenerateRequest,
    SessionForkParticipantKind, SessionPosition,
};

#[test]
fn authored_sampler_refuses_dynamic_temperature_before_admission() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&decoder_package(), EngineConfig::default())?;
    let session = engine.create_session()?;
    let mut request = tokens(&[2, 4, 3], 2);
    request.options.greedy = false;
    request.options.temperature = 1.0;
    request.options.dynamic_temperature = Some(onnx_genai_engine::DynamicTemperatureConfig {
        range: 0.4,
        exponent: 1.0,
    });
    let mut admitted = false;
    let error = engine
        .generate_in_session_with_callbacks(
            session,
            request.clone(),
            Some(&mut || admitted = true),
            None,
        )
        .unwrap_err();
    assert_eq!(
        onnx_genai_engine::package_execution_error(&error),
        Some(
            onnx_genai_engine::PackageExecutionError::RuntimeSamplingUnavailable {
                field: "dynatemp_range".into(),
                reason: onnx_genai_engine::RuntimeSamplingUnavailableReason::GraphOwnedSampler,
            }
        )
    );
    let message = format!("{error:#}");
    assert!(message.contains("dynatemp_range"), "{message}");
    assert!(message.contains("runtime-owned token-policy"), "{message}");
    assert!(!admitted);
    assert_eq!(engine.session_token_count(session)?, 0);
    assert!(
        engine
            .component_invocations()
            .values()
            .all(|&count| count == 0)
    );
    // Greedy mode does not ask this graph for a stochastic warper.
    request.options.greedy = true;
    assert!(
        !engine
            .generate_in_session(session, request)?
            .token_ids
            .is_empty()
    );
    engine.close_session(session)?;
    Ok(())
}

#[test]
fn authored_workflow_refuses_prompt_only_prefill_without_skipping_steps() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&decoder_package(), EngineConfig::default())?;
    let mut admitted = false;
    let error = engine
        .prefill_with_callbacks(
            onnx_genai_engine::PrefillRequest {
                prompt: GeneratePrompt::TokenIds(vec![2, 4, 3]),
                max_context: None,
                cold_start: false,
            },
            None,
            Some(&mut || admitted = true),
        )
        .unwrap_err();
    assert!(matches!(
        onnx_genai_engine::package_execution_error(&error),
        Some(onnx_genai_engine::PackageExecutionError::PrefillUnavailable { .. })
    ));
    assert!(format!("{error:#}").contains("explicit prefill operation"));
    assert!(!admitted);
    assert!(
        engine
            .component_invocations()
            .values()
            .all(|&count| count == 0)
    );
    Ok(())
}

#[test]
fn authored_sampler_refuses_order_and_sigma_before_admission() -> anyhow::Result<()> {
    for field in ["samplers", "top_n_sigma"] {
        let mut engine = Engine::from_dir(&decoder_package(), EngineConfig::default())?;
        let mut request = tokens(&[2, 4, 3], 2);
        request.options.greedy = false;
        request.options.temperature = 1.0;
        if field == "samplers" {
            request.options.sampler_order =
                Some(onnx_genai_engine::SamplerSequence::new(vec![]).unwrap());
        } else {
            request.options.top_n_sigma = 1.0;
        }
        let mut admitted = false;
        let error = engine
            .generate_with_callbacks(request, Some(&mut || admitted = true), None)
            .unwrap_err();
        assert_eq!(
            onnx_genai_engine::package_execution_error(&error),
            Some(
                onnx_genai_engine::PackageExecutionError::RuntimeSamplingUnavailable {
                    field: field.into(),
                    reason: onnx_genai_engine::RuntimeSamplingUnavailableReason::GraphOwnedSampler,
                }
            )
        );
        assert!(!admitted);
        assert!(
            engine
                .component_invocations()
                .values()
                .all(|&count| count == 0)
        );
    }
    Ok(())
}

fn decoder_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/onnx_genai_workflows/decoder")
}

/// A package with no session-scoped state at all: the same fixture with its
/// declared conversation removed, which is what every migrated package looked
/// like before this.
fn package_without_conversation(root: &Path) -> anyhow::Result<()> {
    let metadata = root.join("inference_metadata.yaml");
    let mut document: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata)?)?;
    document["pipeline"]["workflow"]["state"]
        .as_mapping_mut()
        .expect("workflow declares state")
        .remove(serde_yaml::Value::String("conversation".into()))
        .expect("the fixture declares a conversation");
    std::fs::write(&metadata, serde_yaml::to_string(&document)?)?;
    Ok(())
}

fn copy_package(destination: &Path) -> anyhow::Result<()> {
    fn copy_tree(from: &Path, to: &Path) -> anyhow::Result<()> {
        std::fs::create_dir_all(to)?;
        for entry in std::fs::read_dir(from)? {
            let entry = entry?;
            let target = to.join(entry.file_name());
            if entry.file_type()?.is_dir() {
                copy_tree(&entry.path(), &target)?;
            } else {
                std::fs::copy(entry.path(), target)?;
            }
        }
        Ok(())
    }
    copy_tree(&decoder_package(), destination)
}

/// Narrow only the conversation's own bound.
///
/// Narrowing `package.max_context` would narrow the cache cells with it and
/// prove nothing about the conversation's bound.
fn narrow_the_conversation_bound(root: &Path, limit: i64) -> anyhow::Result<()> {
    let metadata = root.join("inference_metadata.yaml");
    let mut document: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata)?)?;
    let declared: serde_yaml::Value = serde_yaml::from_str(&format!(
        "contract: {{ dtype: int64, shape: [1] }}\nrole: {{ kind: opaque }}\nsource:          {{ kind: literal }}\nrequired: false\ndefault: {limit}\n"
    ))?;
    document["pipeline"]["workflow"]["inputs"]
        .as_mapping_mut()
        .expect("workflow declares inputs")
        .insert("package.conversation_limit".into(), declared);
    document["pipeline"]["workflow"]["state"]["conversation"]["recurrence"]["max"] =
        serde_yaml::Value::String("package.conversation_limit".into());
    std::fs::write(&metadata, serde_yaml::to_string(&document)?)?;
    Ok(())
}

fn tokens(ids: &[u32], max_new_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        prompt: GeneratePrompt::TokenIds(ids.to_vec()),
        options: GenerateOptions {
            max_new_tokens,
            greedy: true,
            temperature: 0.0,
            stop_on_eos: false,
            ..GenerateOptions::default()
        },
    }
}

/// The third turn of a session decodes what one request carrying the whole
/// conversation decodes.
///
/// The comparison is on token ids rather than text: re-tokenizing decoded text
/// can merge differently at a turn boundary, which would make a passing run
/// evidence about the tokenizer rather than about the session.
#[test]
fn third_turn_matches_the_single_shot_conversation() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&decoder_package(), EngineConfig::default())?;
    let turn_one = [2u32, 4, 6, 3];
    let turn_two = [5u32, 7];
    let turn_three = [9u32, 8, 11];

    let session = engine.create_session()?;
    assert_eq!(engine.session_token_count(session)?, 0);

    let first = engine.generate_in_session(session, tokens(&turn_one, 3))?;
    assert_eq!(
        engine.session_token_count(session)?,
        turn_one.len() + first.token_ids.len(),
        "a session's token count is the conversation, prompt and generation alike"
    );
    let second = engine.generate_in_session(session, tokens(&turn_two, 3))?;
    let third = engine.generate_in_session(session, tokens(&turn_three, 3))?;

    // The conversation as one request: every turn's prompt and every turn's
    // published tokens, in order.
    let mut conversation = turn_one.to_vec();
    conversation.extend(first.token_ids.iter().copied());
    conversation.extend(turn_two.iter().copied());
    conversation.extend(second.token_ids.iter().copied());
    conversation.extend(turn_three.iter().copied());
    let single_shot = engine.generate(tokens(&conversation, 3))?;

    assert_eq!(
        third.token_ids, single_shot.token_ids,
        "turn 3 must decode the conversation, not its own prompt"
    );
    assert_eq!(
        engine.session_token_count(session)?,
        conversation.len() + third.token_ids.len()
    );
    // The prompt turn 3 actually ran, read back from the lease: this is what
    // makes the equality above evidence about the session rather than about a
    // fixture whose synthetic weights decode a constant.
    let mut expected = conversation.clone();
    expected.extend(third.token_ids.iter().copied());
    assert_eq!(
        engine.session_conversation(session)?.as_deref(),
        Some(expected.as_slice()),
        "the session's conversation is every turn's prompt and generation, in order"
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn hosted_session_position_tracks_committed_history_without_promising_rewind() -> anyhow::Result<()>
{
    let mut engine = Engine::from_dir(
        &decoder_package(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            ..EngineConfig::default()
        },
    )?;
    let owner = engine.create_session()?;
    assert_eq!(engine.session_position(owner)?, SessionPosition::new(0));

    let prompt = [2, 4, 6, 3];
    let first = engine.generate_in_session(owner, tokens(&prompt, 2))?;
    let expected: Vec<_> = prompt.into_iter().chain(first.token_ids).collect();
    let saved = engine.session_position(owner)?;
    assert_eq!(saved.get(), expected.len());
    let workflow_id = owner.to_string();
    let checkpoint = engine.checkpoint_workflow_session(&workflow_id)?;

    engine.generate_in_session(owner, tokens(&[5, 7], 1))?;
    let before = engine.session_position(owner)?;
    assert!(before > saved);
    let history = engine.session_conversation(owner)?;
    let plan = engine.prepare_session_fork(owner, before)?;

    let future = SessionPosition::new(before.get() + 1);
    let error = engine.rewind_session_to(owner, future).unwrap_err();
    assert!(format!("{error:#}").contains("current length is"));

    let error = engine
        .rewind_session_by(
            owner,
            onnx_genai_engine::RewindTokenCount::new(before.get() - saved.get()),
        )
        .expect_err("ordinary hosted prompt continuation does not support token rewind");
    assert!(format!("{error:#}").contains("frozen encoder state"));
    assert_eq!(engine.session_position(owner)?, before);
    assert_eq!(engine.session_conversation(owner)?, history);
    // Both rejections must leave the committed invocation revision alone too.
    let child = engine.fork_session(plan)?;
    assert_eq!(engine.session_conversation(child)?, history);

    engine.restore_workflow_session_checkpoint(&workflow_id, &checkpoint)?;
    assert_eq!(engine.session_conversation(owner)?, Some(expected));
    assert_eq!(engine.session_position(owner)?, saved);
    assert_eq!(engine.session_token_count(owner)?, saved.get());

    engine.reset_session(owner)?;
    assert_eq!(engine.session_position(owner)?, SessionPosition::new(0));
    engine.close_session(owner)?;
    let error = engine.session_position(owner).unwrap_err();
    assert!(format!("{error:#}").contains("not found"));
    Ok(())
}

/// A second turn is decoded against a cache the first turn filled, and the
/// prompt it was decoded from says so.
///
/// This fixture's synthetic weights decode a constant token, so comparing token
/// values here would prove nothing about it. What it can prove — and what the
/// tokens of a real model follow from — is *what the decoder was asked to
/// decode*: the conversation the pass ran, read back from the lease the package
/// declared rather than from a count kept beside it.
#[test]
fn a_continued_turn_decodes_against_the_earlier_turns_context() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&decoder_package(), EngineConfig::default())?;
    let session = engine.create_session()?;
    let opening = [2u32, 4, 6, 3];
    let follow_up = [5u32, 7];

    let first = engine.generate_in_session(session, tokens(&opening, 4))?;
    let mut expected = opening.to_vec();
    expected.extend(first.token_ids.iter().copied());
    assert_eq!(
        engine.session_conversation(session)?.as_deref(),
        Some(expected.as_slice()),
        "the first turn leaves its prompt and its generation behind"
    );

    let second = engine.generate_in_session(session, tokens(&follow_up, 4))?;
    expected.extend(follow_up.iter().copied());
    expected.extend(second.token_ids.iter().copied());
    assert_eq!(
        engine.session_conversation(session)?.as_deref(),
        Some(expected.as_slice()),
        "the second turn extends the first turn's context instead of replacing it"
    );
    assert_eq!(engine.session_token_count(session)?, expected.len());

    // The same follow-up with no conversation behind it is decoded from its own
    // tokens alone — which is what the second turn must not have done.
    let cold_session = engine.create_session()?;
    engine.generate_in_session(cold_session, tokens(&follow_up, 4))?;
    let cold = engine
        .session_conversation(cold_session)?
        .expect("the package declares a conversation");
    assert_eq!(
        &cold[..follow_up.len()],
        follow_up.as_slice(),
        "a cold turn's context is its own prompt"
    );
    assert!(
        cold.len() < expected.len(),
        "a continued turn decoded more context than a cold one"
    );
    Ok(())
}

/// Two sessions are two conversations.
#[test]
fn independent_sessions_do_not_see_each_other() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&decoder_package(), EngineConfig::default())?;
    let first_session = engine.create_session()?;
    let second_session = engine.create_session()?;
    let probe = [9u32, 8, 11];

    engine.generate_in_session(first_session, tokens(&[2, 4, 6, 3], 4))?;
    let isolated = engine.generate_in_session(second_session, tokens(&probe, 3))?;
    let stateless = engine.generate(tokens(&probe, 3))?;

    assert_eq!(
        isolated.token_ids, stateless.token_ids,
        "a session that has heard nothing decodes what a stateless request decodes"
    );
    assert_eq!(
        engine.session_token_count(second_session)?,
        probe.len() + isolated.token_ids.len()
    );
    Ok(())
}

#[test]
fn semantic_fork_copies_continuation_and_output_baselines_then_diverges() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&decoder_package(), EngineConfig::default())?;
    let parent = engine.create_session()?;
    engine.generate_in_session(parent, tokens(&[2, 4, 6, 3], 3))?;
    let position = engine.session_token_count(parent)?;
    let baseline = engine
        .session_conversation(parent)?
        .expect("the fixture declares a continuation");

    let plan = engine.prepare_session_fork(parent, SessionPosition::new(position))?;
    assert!(plan.participants().iter().any(|participant| {
        participant.kind == SessionForkParticipantKind::ContinuationCursor
            && participant.name == "conversation"
    }));
    assert!(plan.participants().iter().any(|participant| {
        participant.kind == SessionForkParticipantKind::OutputPublication
            && participant.state_type.contains("lineage")
    }));
    let child = engine.fork_session(plan)?;
    assert_eq!(engine.session_conversation(child)?, Some(baseline.clone()));

    engine.generate_in_session(parent, tokens(&[5, 7], 2))?;
    engine.generate_in_session(child, tokens(&[9, 8], 2))?;
    let parent_after = engine
        .session_conversation(parent)?
        .expect("parent continuation");
    let child_after = engine
        .session_conversation(child)?
        .expect("child continuation");
    assert_eq!(&parent_after[..baseline.len()], baseline.as_slice());
    assert_eq!(&child_after[..baseline.len()], baseline.as_slice());
    assert_ne!(parent_after, child_after);

    engine.reset_session(parent)?;
    assert_eq!(engine.session_conversation(parent)?, Some(Vec::new()));
    assert_eq!(
        engine.session_conversation(child)?,
        Some(child_after),
        "resetting one fork must not release or mutate the other"
    );
    engine.close_session(parent)?;
    engine.close_session(child)?;
    Ok(())
}

#[test]
fn workflow_fork_plan_cannot_cross_engine_ownership_domains() -> anyhow::Result<()> {
    let mut engine_a = Engine::from_dir(&decoder_package(), EngineConfig::default())?;
    let mut engine_b = Engine::from_dir(&decoder_package(), EngineConfig::default())?;
    let source_a = engine_a.create_session()?;
    let source_b = engine_b.create_session()?;
    assert_eq!(
        source_a, source_b,
        "the regression requires colliding engine-local session ids"
    );

    let request = tokens(&[2, 4, 6, 3], 2);
    engine_a.generate_in_session(source_a, request.clone())?;
    engine_b.generate_in_session(source_b, request)?;
    let position = engine_a.session_token_count(source_a)?;
    assert_eq!(position, engine_b.session_token_count(source_b)?);
    let before = engine_b
        .session_conversation(source_b)?
        .expect("workflow declares continuation");

    let plan = engine_a.prepare_session_fork(source_a, SessionPosition::new(position))?;
    let error = engine_b
        .fork_session(plan)
        .expect_err("a prepared workflow snapshot cannot cross engine ownership domains");
    assert!(
        error
            .to_string()
            .contains("different runtime ownership domain"),
        "{error}"
    );
    assert_eq!(
        engine_b.session_conversation(source_b)?,
        Some(before),
        "foreign admission must not install or mutate workflow state"
    );
    let next = engine_b.create_session()?;
    assert_eq!(
        next,
        source_b + 1,
        "foreign admission must not mint or expose a child id"
    );
    engine_b.close_session(next)?;
    engine_b.close_session(source_b)?;
    engine_a.close_session(source_a)?;
    Ok(())
}

#[test]
fn fork_rejects_uncommitted_positions_and_stale_plans_before_child_publication()
-> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&decoder_package(), EngineConfig::default())?;
    let parent = engine.create_session()?;
    engine.generate_in_session(parent, tokens(&[2, 4, 6, 3], 2))?;
    let position = engine.session_token_count(parent)?;
    let sessions_before = engine.session_token_count(parent)?;

    let older = engine
        .prepare_session_fork(parent, SessionPosition::new(position - 1))
        .expect_err("output/continuation baselines exist only at committed boundaries");
    assert!(older.to_string().contains("output/continuation"), "{older}");
    assert_eq!(engine.session_token_count(parent)?, sessions_before);

    let stale = engine.prepare_session_fork(parent, SessionPosition::new(position))?;
    engine.generate_in_session(parent, tokens(&[5], 1))?;
    let error = engine
        .fork_session(stale)
        .expect_err("a plan cannot publish after its source advances");
    assert!(error.to_string().contains("stale"), "{error}");
    let next = engine.create_session()?;
    assert_eq!(
        next,
        parent + 1,
        "rejected admission must not mint or publish a child identity"
    );
    engine.close_session(next)?;
    engine.close_session(parent)?;
    Ok(())
}

/// Reset frees the conversation and keeps the id; close frees it and does not.
#[test]
fn reset_and_close_release_the_conversation() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&decoder_package(), EngineConfig::default())?;
    let session = engine.create_session()?;
    let probe = [9u32, 8, 11];

    engine.generate_in_session(session, tokens(&[2, 4, 6, 3], 4))?;
    assert!(engine.session_token_count(session)? > 0);

    engine.reset_session(session)?;
    assert_eq!(
        engine.session_token_count(session)?,
        0,
        "reset releases what the conversation held"
    );
    assert_eq!(
        engine.session_conversation(session)?,
        Some(Vec::new()),
        "a reset session has heard nothing"
    );

    let after_reset = engine.generate_in_session(session, tokens(&probe, 3))?;
    let stateless = engine.generate(tokens(&probe, 3))?;
    assert_eq!(
        after_reset.token_ids, stateless.token_ids,
        "a reset session starts the conversation again"
    );

    engine.close_session(session)?;
    assert!(
        engine.session_token_count(session).is_err(),
        "a closed session is gone, not emptied"
    );
    assert!(
        engine.session_conversation(session).is_err(),
        "a closed session has no conversation to report"
    );
    assert!(
        engine
            .generate_in_session(session, tokens(&probe, 3))
            .is_err(),
        "a closed session cannot be generated in"
    );
    Ok(())
}

/// Declaring a conversation costs the package nothing when nobody asks for one.
#[test]
fn stateless_generation_is_unchanged_by_a_declared_conversation() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&decoder_package(), EngineConfig::default())?;
    let probe = [2u32, 4, 6, 3];
    let first = engine.generate(tokens(&probe, 4))?;
    let repeat = engine.generate(tokens(&probe, 4))?;
    assert_eq!(
        first.token_ids, repeat.token_ids,
        "a stateless request leaves nothing behind for the next one"
    );

    // And a session's first turn is that same stateless generation.
    let session = engine.create_session()?;
    let opening = engine.generate_in_session(session, tokens(&probe, 4))?;
    assert_eq!(first.token_ids, opening.token_ids);
    Ok(())
}

/// A package that cannot continue a conversation refuses to open a session.
///
/// The alternative is what regressed: `create_session` succeeds, every turn
/// silently restarts, and the failure reaches the caller as a model that forgot
/// what it was told.
#[test]
fn a_package_with_no_declared_conversation_refuses_a_session() -> anyhow::Result<()> {
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("no_conversation_package");
    let _ = std::fs::remove_dir_all(&scratch);
    copy_package(&scratch)?;
    package_without_conversation(&scratch)?;

    let mut engine = Engine::from_dir(&scratch, EngineConfig::default())?;
    // It still generates: a package with no conversation is a package that
    // answers one question at a time, which is a fact about it rather than a
    // fault.
    let stateless = engine.generate(tokens(&[2, 4, 6, 3], 3))?;
    assert_eq!(stateless.token_ids.len(), 3);

    let refused = engine
        .create_session()
        .expect_err("a package that cannot continue a conversation must not hand out a session");
    let message = format!("{refused:#}");
    assert!(
        message.contains("scope: session"),
        "the refusal names what the package has to declare: {message}"
    );
    Ok(())
}

/// The bound the conversation declares is the bound it keeps.
///
/// A continuation is deliberately not loop-carried, so it never reaches the
/// carry path's recurrence check — this is the only place its declared `max` is
/// honoured. Without it the conversation would grow past the package's context
/// limit and the turn that crossed it would fail somewhere inside the decoder
/// graph, with a shape error nobody could attribute to a session.
#[test]
fn a_conversation_is_refused_past_the_bound_it_declares() -> anyhow::Result<()> {
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("short_context_package");
    let _ = std::fs::remove_dir_all(&scratch);
    copy_package(&scratch)?;
    let metadata = scratch.join("inference_metadata.yaml");
    let mut document: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata)?)?;
    let _ = &mut document;
    drop(document);
    narrow_the_conversation_bound(&scratch, 6)?;

    let mut engine = Engine::from_dir(&scratch, EngineConfig::default())?;
    let session = engine.create_session()?;
    // Four prompt tokens and two generated leaves the conversation exactly at
    // the bound, which is legal.
    engine.generate_in_session(session, tokens(&[2, 4, 6, 3], 2))?;
    assert_eq!(engine.session_token_count(session)?, 6);

    let refused = engine
        .generate_in_session(session, tokens(&[5, 7], 2))
        .expect_err("a turn past the declared bound must be refused");
    let capability =
        onnx_genai_engine::package_execution_error(&refused).expect("the refusal is typed");
    match capability {
        onnx_genai_engine::PackageExecutionError::ConversationOverBound {
            cell,
            requested,
            bound,
        } => {
            assert_eq!(cell, "conversation");
            assert_eq!(bound, 6);
            assert_eq!(requested, 10);
        }
        other => panic!("unexpected capability refusal: {other:?}"),
    }
    // The refusal left the conversation as it was, so the session is still
    // usable once it is reset.
    assert_eq!(engine.session_token_count(session)?, 6);
    engine.reset_session(session)?;
    engine.generate_in_session(session, tokens(&[5, 7], 2))?;
    assert_eq!(engine.session_token_count(session)?, 4);
    Ok(())
}

/// A lease nothing carries is refused before a caller can hold the package.
///
/// The runtime hands a lease back through a loop carry, a state service group
/// whose alias names the cell, or a declared continuation — and
/// `classify_session_state` is the one place that says which. A cell with none
/// of them is written back on every pass and read by nothing, so the document is
/// refused at load rather than at the third turn of a conversation.
#[test]
fn a_session_cell_nothing_carries_is_refused_at_load() -> anyhow::Result<()> {
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("unread_lease_package");
    let _ = std::fs::remove_dir_all(&scratch);
    copy_package(&scratch)?;
    let metadata = scratch.join("inference_metadata.yaml");
    let mut document: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata)?)?;
    // Keep the cell session-scoped and keep its initializer a value the steps
    // read — drop only the contract that says how the lease rejoins a turn.
    document["pipeline"]["workflow"]["state"]["conversation"]["session"]
        .as_mapping_mut()
        .expect("the conversation declares a lease")
        .remove(serde_yaml::Value::String("continuation".into()))
        .expect("the conversation declares a continuation");
    std::fs::write(&metadata, serde_yaml::to_string(&document)?)?;

    let refused = match Engine::from_dir(&scratch, EngineConfig::default()) {
        Ok(_) => panic!("a lease nothing carries cannot continue a conversation"),
        Err(error) => error,
    };
    let message = format!("{refused:#}");
    assert!(
        message.contains("nothing in this document says how the next invocation reaches"),
        "the refusal names what is missing: {message}"
    );
    Ok(())
}

/// The runtime and the validator agree about what carries a lease.
///
/// They used to disagree: the validator blessed a session-scoped cell held by a
/// state service group, and the runtime refused to open a session for the same
/// package because its own predicate only knew about loop carries. A caller
/// then held a package that validated and could not have a conversation. Both
/// now read `classify_session_state`, so this asserts the classification the
/// package declares and that a session opens on the strength of it.
#[test]
fn a_state_service_group_carries_a_lease_the_validator_blessed() -> anyhow::Result<()> {
    let metadata = onnx_genai_metadata::load_metadata_from_dir(&decoder_package())?
        .expect("the fixture ships metadata");
    let workflow = &metadata
        .pipeline
        .as_ref()
        .expect("the fixture declares a pipeline")
        .workflow;
    let facts = onnx_genai_metadata::classify_session_state(workflow);
    assert_eq!(
        facts.carrier("conversation"),
        Some(onnx_genai_metadata::SessionStateCarrier::PromptContinuation)
    );
    assert_eq!(facts.prompt_continuation(), Some("conversation"));
    assert_eq!(facts.uncarried().count(), 0);

    // The same fixture with its cache group declared session-scoped: the group
    // holds the storage, the alias names the ports, and that is a carrier.
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("group_carried_package");
    let _ = std::fs::remove_dir_all(&scratch);
    copy_package(&scratch)?;
    let path = scratch.join("inference_metadata.yaml");
    let mut document: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    let state = document["pipeline"]["workflow"]["state"]
        .as_mapping_mut()
        .expect("workflow declares state");
    state
        .remove(serde_yaml::Value::String("conversation".into()))
        .expect("the fixture declares a conversation");
    let cache = state
        .get_mut(serde_yaml::Value::String("cache_0".into()))
        .expect("the fixture declares a cache cell");
    cache["scope"] = serde_yaml::Value::String("session".into());
    cache["release_boundary"] = serde_yaml::Value::String("session".into());
    std::fs::write(&path, serde_yaml::to_string(&document)?)?;

    let metadata =
        onnx_genai_metadata::load_metadata_from_dir(&scratch)?.expect("the fixture ships metadata");
    onnx_genai_metadata::validate_metadata(&metadata)
        .map_err(|errors| anyhow::anyhow!("{errors:?}"))?;
    let workflow = &metadata.pipeline.as_ref().expect("pipeline").workflow;
    let facts = onnx_genai_metadata::classify_session_state(workflow);
    // The cache is both group-backed and loop-carried, and the loop carry is
    // the mechanism a pass actually reaches first.
    assert_eq!(
        facts.carrier("cache_0"),
        Some(onnx_genai_metadata::SessionStateCarrier::LoopCarry)
    );
    assert_eq!(facts.uncarried().count(), 0);

    // And a session opens, because something carries the lease.
    let mut engine = Engine::from_dir(&scratch, EngineConfig::default())?;
    let session = engine.create_session()?;
    assert_eq!(engine.session_token_count(session)?, 0);
    // This package declares no prompt continuation, so it holds no conversation
    // of tokens to report — and says so rather than inventing a number.
    assert_eq!(engine.session_conversation(session)?, None);
    engine.close_session(session)?;
    Ok(())
}

/// A group named but never aliased for the cell carries nothing, and the
/// document is refused before a caller can open a session against it.
#[test]
fn a_session_cell_whose_group_does_not_alias_it_is_refused_at_load() -> anyhow::Result<()> {
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("unaliased_group_package");
    let _ = std::fs::remove_dir_all(&scratch);
    copy_package(&scratch)?;
    let path = scratch.join("inference_metadata.yaml");
    let mut document: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    let conversation = document["pipeline"]["workflow"]["state"]["conversation"]
        .as_mapping_mut()
        .expect("the fixture declares a conversation");
    conversation.remove(serde_yaml::Value::String("session".into()));
    conversation.insert(
        serde_yaml::Value::String("service_group".into()),
        serde_yaml::Value::String("decoder_cache".into()),
    );
    std::fs::write(&path, serde_yaml::to_string(&document)?)?;

    let refused = match Engine::from_dir(&scratch, EngineConfig::default()) {
        Ok(_) => panic!("a lease bound to a group that never names it must not load"),
        Err(error) => error,
    };
    let message = format!("{refused:#}");
    assert!(
        message.contains("no component alias in that group names it"),
        "the refusal names the group that holds nothing: {message}"
    );
    Ok(())
}

/// A group-backed lease enters at the port its alias declares, not by
/// overwriting the value the cell's initializer names.
///
/// The distinction is the difference between working and silently restarting.
/// The canonical group cell's initializer is a value a *setup step produces*
/// (`decoder.setup.present.0.key` in this fixture), so writing the lease there
/// before the pass would be overwritten by that step and dropped with no error —
/// exactly the regression this change exists to fix. The lease is bound at the
/// alias's `input` port instead, and the validator refuses an alias no step
/// reaches so the binding always has a reader.
#[test]
fn a_group_lease_is_bound_at_its_port_and_must_have_a_reader() -> anyhow::Result<()> {
    let metadata = onnx_genai_metadata::load_metadata_from_dir(&decoder_package())?
        .expect("the fixture ships metadata");
    let workflow = &metadata.pipeline.as_ref().expect("pipeline").workflow;

    // The alias the lease would enter through, and the step that reads it.
    let aliases = onnx_genai_metadata::session_group_aliases(workflow, "cache_0");
    let (component, alias) = aliases.first().expect("the cache cell is aliased");
    assert_eq!(*component, "model");
    assert_eq!(alias.input, "past_key_values.0.key");
    assert_eq!(alias.output.as_deref(), Some("present.0.key"));

    // The cell's initializer is produced by a setup step, which is precisely why
    // the lease cannot be written there.
    let initializer = &workflow.state["cache_0"].initializer;
    assert_eq!(initializer, "decoder.setup.present.0.key");

    // A group-only lease is written to the value the step binds to the alias's
    // `input` port, before the pass. That is what every way of invoking a
    // component reads — generically, fused into an execution island, through a
    // host contract, or redirected by an override — so a document where a step
    // could then overwrite that value is refused rather than left to restart
    // the session quietly. This fixture is that document: `cache_0`'s port is
    // bound to a value the setup step produces.
    {
        let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("overwritten_lease_package");
        let _ = std::fs::remove_dir_all(&scratch);
        copy_package(&scratch)?;
        let path = scratch.join("inference_metadata.yaml");
        let mut document: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
        let state = document["pipeline"]["workflow"]["state"]
            .as_mapping_mut()
            .expect("workflow declares state");
        state
            .remove(serde_yaml::Value::String("conversation".into()))
            .expect("the fixture declares a conversation");
        let cache = state
            .get_mut(serde_yaml::Value::String("cache_0".into()))
            .expect("the fixture declares a cache cell");
        cache["scope"] = serde_yaml::Value::String("session".into());
        cache["release_boundary"] = serde_yaml::Value::String("session".into());
        let carried = document["pipeline"]["workflow"]["steps"][0]["carried"]
            .as_sequence_mut()
            .expect("the loop carries state");
        carried.retain(|carry| carry["cell"].as_str() != Some("cache_0"));
        std::fs::write(&path, serde_yaml::to_string(&document)?)?;

        let metadata =
            onnx_genai_metadata::load_metadata_from_dir(&scratch)?.expect("metadata was written");
        let reported = onnx_genai_metadata::validate_metadata(&metadata)
            .expect_err("a lease a step overwrites is not a carrier");
        assert!(
            reported
                .iter()
                .any(|error| error.contains("would overwrite the lease")),
            "expected the overwrite refusal, got {reported:?}"
        );
    }

    // A group whose alias names a port no step binds is refused: the lease would
    // have no reader.
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("unread_group_port_package");
    let _ = std::fs::remove_dir_all(&scratch);
    copy_package(&scratch)?;
    let path = scratch.join("inference_metadata.yaml");
    let mut document: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    let state = document["pipeline"]["workflow"]["state"]
        .as_mapping_mut()
        .expect("workflow declares state");
    state
        .remove(serde_yaml::Value::String("conversation".into()))
        .expect("the fixture declares a conversation");
    // Session-scope the cache and take it out of the loop's carries, so the
    // group is the only thing that could hold it.
    let cache = state
        .get_mut(serde_yaml::Value::String("cache_0".into()))
        .expect("the fixture declares a cache cell");
    cache["scope"] = serde_yaml::Value::String("session".into());
    cache["release_boundary"] = serde_yaml::Value::String("session".into());
    let carried = document["pipeline"]["workflow"]["steps"][0]["carried"]
        .as_sequence_mut()
        .expect("the loop carries state");
    carried.retain(|carry| carry["cell"].as_str() != Some("cache_0"));
    // And rename the port the alias reads to one no step binds.
    document["pipeline"]["workflow"]["serving"]["state_service"]["groups"]["decoder_cache"]["ports"]
        ["model"]["cache_0"]["input"] = serde_yaml::Value::String("past_key_values.absent".into());
    std::fs::write(&path, serde_yaml::to_string(&document)?)?;

    let metadata =
        onnx_genai_metadata::load_metadata_from_dir(&scratch)?.expect("metadata was written");
    let reported =
        onnx_genai_metadata::validate_metadata(&metadata).expect_err("the lease has no reader");
    assert!(
        reported
            .iter()
            .any(|error| error.contains("the lease would have no reader")),
        "expected the missing-reader refusal, got {reported:?}"
    );
    Ok(())
}

/// A turn that fails hands back everything it took, so the next one is not
/// refused for it.
///
/// Two things are released on the error path and neither has an observable of
/// its own: the session's exclusive lease, which a later turn would be refused
/// by name for, and the scheduler reservation #1900 added for the interpreted
/// path, which a later turn would be refused admission for. A refusal followed
/// by a success is falsified by leaking either, which is what makes this the
/// test for both.
#[test]
fn a_failed_turn_releases_its_lease_and_its_reservation() -> anyhow::Result<()> {
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("released_after_failure_package");
    let _ = std::fs::remove_dir_all(&scratch);
    copy_package(&scratch)?;
    narrow_the_conversation_bound(&scratch, 6)?;

    let mut engine = Engine::from_dir(&scratch, EngineConfig::default())?;
    let session = engine.create_session()?;
    // Four prompt tokens and two generated leaves the conversation at the bound.
    engine.generate_in_session(session, tokens(&[2, 4, 6, 3], 2))?;
    assert_eq!(engine.session_token_count(session)?, 6);

    // This turn is refused, after taking a lease and a reservation.
    let refused = engine
        .generate_in_session(session, tokens(&[5, 7], 2))
        .expect_err("a turn past the declared bound must be refused");
    let capability = onnx_genai_engine::package_execution_error(&refused)
        .expect("the refusal is typed, so a front end never reads its wording");
    assert!(
        matches!(
            capability,
            onnx_genai_engine::PackageExecutionError::ConversationOverBound { bound: 6, .. }
        ),
        "{capability:?}"
    );
    assert!(
        !capability.is_retryable(),
        "the same request against the same conversation will not start succeeding"
    );

    // The conversation is untouched, and the next turn runs — which it could not
    // if the failed turn had kept either the lease or the reservation.
    assert_eq!(engine.session_token_count(session)?, 6);
    engine.reset_session(session)?;
    let after = engine.generate_in_session(session, tokens(&[5, 7], 2))?;
    assert_eq!(after.token_ids.len(), 2);
    assert_eq!(engine.session_token_count(session)?, 4);
    Ok(())
}

/// A busy session is the other capability refusal, and it is retryable.
///
/// The lease is what makes `policy: exclusive` true rather than assumed. Its
/// variant is separated from the others because the answer a caller should get
/// is different: the same request succeeds once the turn in flight finishes.
#[test]
fn a_busy_session_is_a_retryable_capability_refusal() {
    let busy = onnx_genai_engine::PackageExecutionError::ExclusiveLeaseConflict {
        session: "shared".to_string(),
    };
    assert!(busy.is_retryable());
    assert!(busy.to_string().contains("already has a turn in flight"));

    let error: anyhow::Error = busy.into();
    assert!(matches!(
        onnx_genai_engine::package_execution_error(&error),
        Some(onnx_genai_engine::PackageExecutionError::ExclusiveLeaseConflict { .. })
    ));
}

#[test]
fn copy_on_write_session_mutation_is_refused_at_load() -> anyhow::Result<()> {
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("copy_on_write_lease_package");
    let _ = std::fs::remove_dir_all(&scratch);
    copy_package(&scratch)?;
    let path = scratch.join("inference_metadata.yaml");
    let mut document: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    document["pipeline"]["workflow"]["state"]["conversation"]["session"]["policy"] =
        serde_yaml::Value::String("copy_on_write".into());
    std::fs::write(&path, serde_yaml::to_string(&document)?)?;

    let refused = match Engine::from_dir(&scratch, EngineConfig::default()) {
        Ok(_) => panic!("an unsupported mutation policy must not load"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        refused.contains("workflow state 'conversation'"),
        "{refused}"
    );
    assert!(refused.contains("copy-on-write"), "{refused}");
    Ok(())
}

/// Carriers decide independently what is attended and what is recomputed.
#[test]
fn a_carrier_decides_what_is_attended_and_what_is_recomputed() -> anyhow::Result<()> {
    let mut interpreted = Engine::from_dir(&decoder_package(), EngineConfig::default())?;
    assert!(interpreted.prepends_session_conversation());
    let session = interpreted.create_session()?;
    assert_eq!(
        interpreted.session_prefill_carry(session)?,
        onnx_genai_engine::SessionPrefillCarry::default()
    );
    let opening = [2u32, 4, 6, 3];
    let first = interpreted.generate_in_session(session, tokens(&opening, 3))?;
    let conversation = opening.len() + first.token_ids.len();
    assert_eq!(
        interpreted.session_prefill_carry(session)?,
        onnx_genai_engine::SessionPrefillCarry {
            attended: conversation,
            reprefilled: conversation,
        }
    );
    assert_eq!(interpreted.session_token_count(session)?, conversation);

    // An ORT decode core attends its retained sequence from KV.
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut decode_core = Engine::from_dir(
        &tiny,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            ..EngineConfig::default()
        },
    )?;
    assert!(!decode_core.prepends_session_conversation());
    let session = decode_core.create_session()?;
    let first = decode_core.generate_in_session(session, tokens(&[2, 4, 3], 2))?;
    assert_eq!(
        decode_core.session_token_count(session)?,
        3 + first.token_ids.len()
    );
    assert_eq!(
        decode_core.session_prefill_carry(session)?,
        onnx_genai_engine::SessionPrefillCarry {
            attended: 3 + first.token_ids.len(),
            reprefilled: 0,
        },
        "the retained sequence is attended without being re-prefilled"
    );
    assert_eq!(decode_core.session_conversation(session)?, None);

    // An unknown session is reported as one rather than answered with a zero.
    decode_core.close_session(session)?;
    assert!(decode_core.session_prefill_carry(session).is_err());
    Ok(())
}

/// A lease the graph carries prepends nothing either.
#[test]
fn a_graph_carried_lease_does_not_prepend_a_conversation() -> anyhow::Result<()> {
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("graph_carried_gate_package");
    let _ = std::fs::remove_dir_all(&scratch);
    copy_package(&scratch)?;
    let path = scratch.join("inference_metadata.yaml");
    let mut document: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    let state = document["pipeline"]["workflow"]["state"]
        .as_mapping_mut()
        .expect("workflow declares state");
    state
        .remove(serde_yaml::Value::String("conversation".into()))
        .expect("the fixture declares a conversation");
    let cache = state
        .get_mut(serde_yaml::Value::String("cache_0".into()))
        .expect("the fixture declares a cache cell");
    cache["scope"] = serde_yaml::Value::String("session".into());
    cache["release_boundary"] = serde_yaml::Value::String("session".into());
    std::fs::write(&path, serde_yaml::to_string(&document)?)?;

    let mut engine = Engine::from_dir(&scratch, EngineConfig::default())?;
    assert!(
        !engine.prepends_session_conversation(),
        "a loop-carried lease lives in a cache the package bounds, not in front of a prompt"
    );
    let session = engine.create_session()?;
    assert_eq!(
        engine.session_prefill_carry(session)?,
        onnx_genai_engine::SessionPrefillCarry::default()
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
fn native_random_component_package() -> anyhow::Result<tempfile::TempDir> {
    let package = tempfile::tempdir()?;
    copy_package(package.path())?;
    // This graph has its own kernel stream, so it must not retain the original
    // sampler's seed/counter ABI declaration or claim that specialization.
    let metadata_path = package.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata_path)?)?;
    let component = metadata["pipeline"]["workflow"]["components"]["token_sampler"]
        .as_mapping_mut()
        .expect("fixture sampler component");
    component.remove(serde_yaml::Value::String("contract".into()));
    component.remove(serde_yaml::Value::String("application_overridable".into()));
    std::fs::write(metadata_path, serde_yaml::to_string(&metadata)?)?;
    let mut model = String::from(
        "ir_version: 8\nopset_import { domain: \"\" version: 18 }\ngraph {\nname: \"workflow_component_random_owner\"\n\
         node { input: \"temperature\" output: \"random\" name: \"semantic_random\" op_type: \"RandomUniformLike\"\n\
         attribute { name: \"seed\" type: FLOAT f: 7 }\n\
         attribute { name: \"low\" type: FLOAT f: 0 }\n\
         attribute { name: \"high\" type: FLOAT f: 2 } }\n\
         node { input: \"random\" output: \"token\" op_type: \"Cast\" attribute { name: \"to\" type: INT i: 7 } }\n\
         node { input: \"counter\" output: \"next_counter\" op_type: \"Identity\" }\n",
    );
    for (name, dtype) in [
        ("temperature", 1),
        ("top_k", 7),
        ("top_p", 1),
        ("min_p", 1),
        ("seed", 7),
        ("counter", 7),
        ("active", 9),
        ("done", 9),
    ] {
        model.push_str(&format!("input {{ name: \"{name}\" type {{ tensor_type {{ elem_type: {dtype} shape {{ dim {{ dim_param: \"batch\" }} }} }} }} }}\n"));
    }
    model.push_str("input { name: \"logits\" type { tensor_type { elem_type: 1 shape { dim { dim_param: \"batch\" } dim { dim_param: \"vocabulary\" } } } } }\n");
    for name in ["token", "next_counter"] {
        model.push_str(&format!("output {{ name: \"{name}\" type {{ tensor_type {{ elem_type: 7 shape {{ dim {{ dim_param: \"batch\" }} }} }} }} }}\n"));
    }
    model.push_str("}\n");
    std::fs::write(
        package.path().join("policies/token_sampler.onnx.textproto"),
        model,
    )?;
    Ok(package)
}

#[cfg(feature = "native-backend")]
fn native_random_component_engine(package: &Path) -> anyhow::Result<Engine> {
    Engine::from_dir(
        package,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )
}

#[cfg(feature = "native-backend")]
fn native_component_stream_reference(package: &Path) -> anyhow::Result<Vec<u32>> {
    let mut engine = native_random_component_engine(package)?;
    let owner = engine.create_session()?;
    let expected = (0..8)
        .map(|_| {
            let result = engine.generate_in_session(owner, tokens(&[2, 4, 3], 1))?;
            anyhow::ensure!(
                result.token_ids.len() == 1,
                "reference must forward and emit one token"
            );
            Ok(result.token_ids[0])
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(
        expected.windows(2).any(|x| x[0] != x[1]),
        "reference must expose real kernel progression"
    );
    Ok(expected)
}

/// Component-local semantic state is part of the conversation even when it is
/// not an authored workflow cell. This sampler deliberately ignores its input
/// RNG counter and uses an actual seeded ONNX kernel stream instead.
#[cfg(feature = "native-backend")]
#[test]
fn native_workflow_component_random_stream_is_owned_by_each_conversation() -> anyhow::Result<()> {
    let package = native_random_component_package()?;
    let load = || native_random_component_engine(package.path());
    let mut reference = load()?;
    let owner = reference.create_session()?;
    let mut expected = Vec::new();
    for _ in 0..8 {
        let result = reference.generate_in_session(owner, tokens(&[2, 4, 3], 1))?;
        assert_eq!(result.token_ids.len(), 1);
        expected.push(result.token_ids[0]);
    }
    assert!(
        expected.windows(2).any(|pair| pair[0] != pair[1]),
        "fixture must expose actual semantic kernel progression"
    );
    let mut engine = load()?;
    let a = engine.create_session()?;
    let b = engine.create_session()?;
    for (step, &token) in expected.iter().take(6).enumerate() {
        for (name, session) in [("A", a), ("B", b)] {
            let result = engine.generate_in_session(session, tokens(&[2, 4, 3], 1))?;
            assert_eq!(
                &*result.token_ids,
                &[token],
                "logical workflow owner {name} at step {step}"
            );
        }
    }
    engine.reset_session(a)?;
    assert_eq!(
        &*engine
            .generate_in_session(a, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[0]],
        "reset A must restore its declared initial kernel state"
    );
    assert_eq!(
        &*engine
            .generate_in_session(b, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[6]],
        "reset A must leave B's component stream untouched"
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_component_postforward_failure_and_cancel_restore_both_logical_owners()
-> anyhow::Result<()> {
    use onnx_genai_engine::{GenerationBoundary, GenerationCancelled, GenerationControl};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    let package = native_random_component_package()?;
    let expected = native_component_stream_reference(package.path())?;
    let warm_cursor = expected
        .windows(2)
        .enumerate()
        .skip(1)
        .find(|(_, pair)| pair[0] != pair[1])
        .expect("warm continuation distinguishes one consumed draw")
        .0;
    assert_ne!(
        expected[0], expected[1],
        "cold fixture must detect one lost draw"
    );
    for cursor in [0, warm_cursor] {
        let displaced_cursor = (1..expected.len())
            .find(|&index| expected[index] != expected[cursor + 1])
            .expect("displaced owner must distinguish missing physical rollback");
        for cancellation in [false, true] {
            for a_was_active in [false, true] {
                if cursor == 0 && a_was_active {
                    continue;
                }
                let mut engine = native_random_component_engine(package.path())?;
                let a = engine.create_session()?;
                let b = engine.create_session()?;
                let priming = if a_was_active {
                    [(b, displaced_cursor), (a, cursor)]
                } else {
                    [(a, cursor), (b, displaced_cursor)]
                };
                for (session, count) in priming {
                    for &token in expected.iter().take(count) {
                        assert_eq!(
                            &*engine
                                .generate_in_session(session, tokens(&[2, 4, 3], 1))?
                                .token_ids,
                            &[token]
                        );
                    }
                }
                let before_a = engine.session_token_count(a)?;
                let before_b = engine.session_token_count(b)?;
                let reached = Arc::new(AtomicBool::new(false));
                let witness = Arc::clone(&reached);
                let authority = GenerationControl::new();
                let cancel = authority.clone();
                let control = authority.with_checkpoint(move |boundary| {
                    if boundary == GenerationBoundary::BeforeSemanticCommit {
                        witness.store(true, Ordering::SeqCst);
                        if cancellation {
                            assert!(cancel.cancel());
                        } else {
                            anyhow::bail!("injected workflow postforward failure");
                        }
                    }
                    Ok(())
                });
                let error = engine
                    .generate_in_session_with_control_callbacks(
                        a,
                        tokens(&[2, 4, 3], 1),
                        control,
                        None,
                        None,
                    )
                    .expect_err("a completed forward must abort before semantic commit");
                assert!(
                    reached.load(Ordering::SeqCst),
                    "the real sampler must reach its postforward commit boundary"
                );
                if cancellation {
                    assert!(
                        error.downcast_ref::<GenerationCancelled>().is_some(),
                        "{error:#}"
                    );
                } else {
                    assert!(
                        format!("{error:#}").contains("injected workflow postforward failure"),
                        "{error:#}"
                    );
                }
                assert_eq!(engine.session_token_count(a)?, before_a);
                assert_eq!(engine.session_token_count(b)?, before_b);
                assert_eq!(
                    &*engine
                        .generate_in_session(b, tokens(&[2, 4, 3], 1))?
                        .token_ids,
                    &[expected[displaced_cursor]],
                    "aborting A must restore the physically displaced B"
                );
                for &token in &expected[cursor..cursor + 2] {
                    assert_eq!(
                        &*engine
                            .generate_in_session(a, tokens(&[2, 4, 3], 1))?
                            .token_ids,
                        &[token],
                        "aborted A must retry the same actual random continuation"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_component_active_and_inactive_reset_and_close_preserve_other_owners() -> anyhow::Result<()>
{
    let package = native_random_component_package()?;
    let expected = native_component_stream_reference(package.path())?;
    let mut engine = native_random_component_engine(package.path())?;
    let a = engine.create_session()?;
    let b = engine.create_session()?;
    for session in [a, b] {
        for &token in expected.iter().take(2) {
            assert_eq!(
                &*engine
                    .generate_in_session(session, tokens(&[2, 4, 3], 1))?
                    .token_ids,
                &[token]
            );
        }
    }
    engine.reset_session(a)?; // A is dormant; B remains the physical owner.
    assert_eq!(engine.session_token_count(a)?, 0);
    assert_eq!(
        &*engine
            .generate_in_session(b, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[2]]
    );
    assert_eq!(
        &*engine
            .generate_in_session(a, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[0]]
    );
    engine.reset_session(a)?; // A is now active; B's dormant capsule must survive.
    assert_eq!(engine.session_token_count(a)?, 0);
    assert_eq!(
        &*engine
            .generate_in_session(a, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[0]]
    );
    assert_eq!(
        &*engine
            .generate_in_session(b, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[3]]
    );
    engine.close_session(a)?; // Dormant close must release A without touching B.
    assert!(engine.session_token_count(a).is_err());
    assert_eq!(
        &*engine
            .generate_in_session(b, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[4]]
    );
    engine.close_session(b)?; // Active close resets physical kernel ownership.
    let fresh = engine.create_session()?;
    assert_eq!(
        &*engine
            .generate_in_session(fresh, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[0]]
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_component_close_allocation_failure_keeps_the_session_handle_and_continuation()
-> anyhow::Result<()> {
    use onnx_genai_engine::{
        DeviceCompatibilityDomain, DeviceMemoryAuthority, HostMemoryAuthority,
        MemoryAuthorityProvider, ResourceLimit,
    };
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::ProcessMemoryManager;
    use std::sync::{Arc, Mutex};
    // This uses the public serving-policy seam: both workflow components and
    // outer Engine must retain the same actual Host books and process manager.
    struct SharedComponentHostPolicy {
        manager: ProcessMemoryManager,
        host: Mutex<Option<HostMemoryAuthority>>,
    }
    impl MemoryAuthorityProvider for SharedComponentHostPolicy {
        fn process_memory_manager(&self) -> ProcessMemoryManager {
            self.manager.clone()
        }
        fn host_authority(
            &self,
            host_bytes: u64,
            disk_bytes: u64,
        ) -> anyhow::Result<HostMemoryAuthority> {
            let mut owner = self.host.lock().unwrap();
            let host =
                owner.get_or_insert_with(|| HostMemoryAuthority::new(host_bytes, disk_bytes));
            anyhow::ensure!(
                host.host_limit() == host_bytes && host.disk_limit() == disk_bytes,
                "the test serving policy must retain one canonical requested Host/Disk authority"
            );
            Ok(host.clone())
        }
        fn validate_limit(
            &self,
            _: &DeviceCompatibilityDomain,
            _: ResourceLimit,
        ) -> anyhow::Result<()> {
            Ok(())
        }
        fn authority(
            &self,
            domain: &DeviceCompatibilityDomain,
            bytes: u64,
        ) -> anyhow::Result<DeviceMemoryAuthority> {
            Ok(DeviceMemoryAuthority::new(domain.clone(), bytes))
        }
    }
    let package = native_random_component_package()?;
    let expected = native_component_stream_reference(package.path())?;
    let policy = Arc::new(SharedComponentHostPolicy {
        manager: ProcessMemoryManager::new()?,
        host: Mutex::new(None),
    });
    let mut engine = Engine::from_dir_with_memory_authority_provider(
        package.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
        policy.clone(),
    )?;
    assert!(
        engine
            .governor()
            .process_memory_manager()
            .is_same_instance(&policy.manager)
    );
    let owner = engine.create_session()?;
    assert_eq!(
        &*engine
            .generate_in_session(owner, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[0]]
    );
    let before = engine.session_token_count(owner)?;
    let manager = engine.governor().process_memory_manager();
    let old_limit = manager.process_limit(Tier::Host);
    let before_bytes = manager.process_used(Tier::Host);
    manager.set_process_limit(Tier::Host, before_bytes)?;
    // No fake failure hook: closing the active owner must actually allocate its
    // governed undo capsule, and this real process allowance has no headroom.
    let close = engine.close_session(owner);
    let retained_count = engine.session_token_count(owner);
    let after_bytes = manager.process_used(Tier::Host);
    manager.set_process_limit(Tier::Host, old_limit)?;
    assert_eq!(
        after_bytes, before_bytes,
        "failed undo admission must release every partially captured Host payload"
    );
    let error = close.expect_err("admission of the real Host undo payload must fail");
    assert!(
        format!("{error:#}").contains("snapshot metadata"),
        "{error:#}"
    );
    assert_eq!(
        retained_count?, before,
        "a failed close must keep its public session handle"
    );
    assert_eq!(
        &*engine
            .generate_in_session(owner, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[1]],
        "failed close must not consume kernel progression"
    );
    engine.close_session(owner)?;
    assert!(engine.session_token_count(owner).is_err());
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_component_postcommit_delivery_failure_keeps_the_advanced_stream() -> anyhow::Result<()> {
    let package = native_random_component_package()?;
    let expected = native_component_stream_reference(package.path())?;
    assert_ne!(
        expected[0], expected[1],
        "delivery test must distinguish an accidental rollback"
    );
    let mut engine = native_random_component_engine(package.path())?;
    let owner = engine.create_session()?;
    let mut delivered = Vec::new();
    let mut callback = |token: onnx_genai_engine::GenerateToken| -> anyhow::Result<()> {
        delivered.push(token.token_id);
        anyhow::bail!("injected component postcommit delivery failure")
    };
    let error = engine
        .generate_in_session_with_callbacks(owner, tokens(&[2, 4, 3], 1), None, Some(&mut callback))
        .expect_err("postcommit delivery failure must remain visible to the caller");
    assert_eq!(delivered, vec![expected[0]]);
    assert!(
        format!("{error:#}").contains("injected component postcommit delivery failure"),
        "{error:#}"
    );
    let committed_count = engine.session_token_count(owner)?;
    assert_eq!(
        &*engine
            .generate_in_session(owner, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[1]],
        "postcommit failure must not undo the actual component stream"
    );
    assert_eq!(
        committed_count, 4,
        "postcommit delivery must retain the actual three prompt tokens plus one committed output token"
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_component_fork_continues_the_parents_actual_kernel_stream() -> anyhow::Result<()> {
    let package = native_random_component_package()?;
    let expected = native_component_stream_reference(package.path())?;
    assert_eq!(
        &expected[..2],
        &[1, 0],
        "the real seeded control must distinguish initial and continued draws"
    );
    let mut engine = native_random_component_engine(package.path())?;
    let parent = engine.create_session()?;
    assert_eq!(
        &*engine
            .generate_in_session(parent, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[0]]
    );
    let position = SessionPosition::new(engine.session_token_count(parent)?);
    let plan = engine.prepare_session_fork(parent, position)?;
    let child = engine.fork_session(plan)?;
    assert_eq!(
        &*engine
            .generate_in_session(parent, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[1]],
        "fork must leave the parent actual kernel continuation unchanged"
    );
    assert_eq!(
        &*engine
            .generate_in_session(child, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[1]],
        "forked child must continue the captured parent kernel, not restart at its first draw"
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_component_only_workflow_fork_rejects_a_stale_turn_at_the_same_token_position()
-> anyhow::Result<()> {
    use onnx_genai_engine::{PipelineGenerateRequest, SessionForkError};
    fn values(output: &onnx_genai_engine::pipeline::PipelineOutputs) -> anyhow::Result<Vec<i64>> {
        if let Some(value) = output.aggregate("tokens") {
            return Ok(value.to_vec_i64()?);
        }
        let rows = output.rows("tokens");
        anyhow::ensure!(
            rows.len() == 1,
            "fixture must publish exactly one declared tensor row"
        );
        Ok(rows[0].1.to_vec_i64()?)
    }
    let package = native_random_component_package()?;
    package_without_conversation(package.path())?;
    // This is an ordinary tensor workflow. It has no authored session cell and
    // publishes no logical tokens, but its ONNX component has real kernel state
    // and every committed turn still advances effect/output facts.
    let metadata_path = package.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata_path)?)?;
    metadata["pipeline"]["workflow"]["outputs"]["tokens"]["role"] =
        serde_yaml::Value::String("tensor".into());
    std::fs::write(metadata_path, serde_yaml::to_string(&metadata)?)?;
    let mut engine = native_random_component_engine(package.path())?;
    let owner = engine.create_session()?;
    let request =
        || PipelineGenerateRequest::new(tokens(&[2, 4, 3], 1)).with_session_id(owner.to_string());
    let first = engine.run_pipeline_outputs(request())?;
    assert_eq!(values(&first)?, vec![1]);
    let position = engine.session_position(owner)?;
    assert_eq!(
        position,
        SessionPosition::new(0),
        "a tensor emission is not a committed logical token position"
    );
    let stale = engine.prepare_session_fork(owner, position)?;
    let second = engine.run_pipeline_outputs(request())?;
    assert_eq!(values(&second)?, vec![0]);
    assert_eq!(engine.session_position(owner)?, position);
    assert!(
        matches!(
            engine.fork_session(stale),
            Err(SessionForkError::StalePlan { .. })
        ),
        "a later committed tensor/kernel turn must invalidate the old fork even when token position stays zero"
    );
    // A current fork at zero remains valid; a turn counter cannot stand in for
    // the logical token cursor of this non-token package.
    let current = engine.prepare_session_fork(owner, position)?;
    let child = engine.fork_session(current)?;
    let child_output = engine.run_pipeline_outputs(
        PipelineGenerateRequest::new(tokens(&[2, 4, 3], 1)).with_session_id(child.to_string()),
    )?;
    assert_eq!(values(&child_output)?, vec![0]);
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn native_component_fork_rejects_a_plan_from_before_reset_at_the_same_position()
-> anyhow::Result<()> {
    use onnx_genai_engine::SessionForkError;
    let package = native_random_component_package()?;
    let mut engine = native_random_component_engine(package.path())?;
    let owner = engine.create_session()?;
    engine.generate_in_session(owner, tokens(&[2, 4, 3], 1))?;
    let before = engine
        .session_conversation(owner)?
        .expect("authored continuation");
    let position = engine.session_token_count(owner)?;
    let stale = engine.prepare_session_fork(owner, SessionPosition::new(position))?;
    engine.reset_session(owner)?;
    engine.generate_in_session(owner, tokens(&[5, 7, 3], 1))?;
    let after = engine
        .session_conversation(owner)?
        .expect("new authored continuation");
    assert_eq!(engine.session_token_count(owner)?, position);
    assert_ne!(
        before, after,
        "reset must replace the actual conversation, not merely its count"
    );
    assert!(
        matches!(
            engine.fork_session(stale),
            Err(SessionForkError::StalePlan { .. })
        ),
        "a plan from the prior session incarnation must remain stale after reset and equal-length regeneration"
    );
    let current = engine.prepare_session_fork(owner, SessionPosition::new(position))?;
    let child = engine.fork_session(current)?;
    assert_eq!(engine.session_conversation(child)?, Some(after));
    Ok(())
}

#[cfg(feature = "native-backend")]
fn portable_component_engine(package: &Path) -> anyhow::Result<Engine> {
    Engine::from_dir(
        package,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            native_state_files: onnx_genai_engine::NativeStateFilePolicy::Required,
            ..EngineConfig::default()
        },
    )
}

#[cfg(feature = "native-backend")]
fn workflow_file(engine: &Engine, owner: onnx_genai_engine::SessionId) -> anyhow::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let summary = engine.write_workflow_session_state(owner, &mut bytes, Default::default())?;
    assert_eq!(summary.bytes, bytes.len() as u64);
    assert_eq!(summary.logical_tokens, engine.session_token_count(owner)?);
    assert_eq!(
        summary.materialized_tokens, None,
        "turns/tokens must not invent a physical cursor"
    );
    Ok(bytes)
}

#[cfg(feature = "native-backend")]
#[test]
fn workflow_file_restores_real_component_stream_cells_effects_and_outputs_across_engines()
-> anyhow::Result<()> {
    let package = native_random_component_package()?;
    let expected = native_component_stream_reference(package.path())?;
    let mut source = portable_component_engine(package.path())?;
    let a = source.create_session()?;
    for &token in expected.iter().take(2) {
        assert_eq!(
            &*source
                .generate_in_session(a, tokens(&[2, 4, 3], 1))?
                .token_ids,
            &[token]
        );
    }
    let saved = workflow_file(&source, a)?;
    for destination_mode in ["fresh", "active", "inactive"] {
        let mut destination = portable_component_engine(package.path())?;
        let target = destination.create_session()?;
        let other = destination.create_session()?;
        if destination_mode != "fresh" {
            destination.generate_in_session(target, tokens(&[2, 4, 3], 1))?;
        }
        destination.generate_in_session(other, tokens(&[2, 4, 3], 1))?;
        if destination_mode == "active" {
            destination.generate_in_session(target, tokens(&[2, 4, 3], 1))?;
        }
        let other_count = destination.session_token_count(other)?;
        destination.restore_workflow_session_state(target, &mut &saved[..], Default::default())?;
        assert_eq!(
            workflow_file(&destination, target)?,
            saved,
            "complete tensor/effect/stream/capsule re-encoding for {destination_mode}"
        );
        assert_eq!(destination.session_token_count(other)?, other_count);
        for &token in expected.iter().skip(2).take(4) {
            assert_eq!(
                &*destination
                    .generate_in_session(target, tokens(&[2, 4, 3], 1))?
                    .token_ids,
                &[token],
                "continued actual kernel stream for {destination_mode}"
            );
        }
        assert_eq!(
            &*destination
                .generate_in_session(other, tokens(&[2, 4, 3], 1))?
                .token_ids,
            &[expected[1]],
            "unrelated owner retains actual kernel progression"
        );
    }
    assert_eq!(
        &*source
            .generate_in_session(a, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[2]],
        "writing a file is nonmutating"
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn workflow_file_migration_refusal_preserves_source_and_success_resumes_at_destination()
-> anyhow::Result<()> {
    let package = native_random_component_package()?;
    let expected = native_component_stream_reference(package.path())?;
    let mut source = portable_component_engine(package.path())?;
    let owner = source.create_session()?;
    let request = || tokens(&[2, 4, 3], 1);
    assert_eq!(
        &*source.generate_in_session(owner, request())?.token_ids,
        &[expected[0]]
    );

    let incompatible = native_random_component_package()?;
    let sampler = incompatible
        .path()
        .join("policies/token_sampler.onnx.textproto");
    let original = std::fs::read_to_string(&sampler)?;
    let changed = original.replace("f: 7", "f: 13");
    assert_ne!(changed, original);
    std::fs::write(sampler, changed)?;
    let mut wrong_worker = portable_component_engine(incompatible.path())?;
    let wrong_owner = wrong_worker.create_session()?;
    let before = workflow_file(&wrong_worker, wrong_owner)?;
    let error = source
        .migrate_workflow_session_state(owner, &mut wrong_worker, wrong_owner, Default::default())
        .expect_err("incompatible destination cannot admit migrated state");
    assert!(
        format!("{error:#}").contains("package identity"),
        "{error:#}"
    );
    assert_eq!(workflow_file(&wrong_worker, wrong_owner)?, before);
    assert_eq!(
        &*source.generate_in_session(owner, request())?.token_ids,
        &[expected[1]],
        "the refused migration leaves the source callable and unchanged"
    );

    let mut destination = portable_component_engine(package.path())?;
    let target = destination.create_session()?;
    let saved = workflow_file(&source, owner)?;
    let moved = source.migrate_workflow_session_state(
        owner,
        &mut destination,
        target,
        Default::default(),
    )?;
    assert!(source.session_token_count(owner).is_err());
    assert_eq!(
        destination.session_token_count(target)?,
        moved.logical_tokens
    );
    assert_eq!(workflow_file(&destination, target)?, saved);
    for &token in expected.iter().skip(2).take(4) {
        assert_eq!(
            &*destination
                .generate_in_session(target, request())?
                .token_ids,
            &[token]
        );
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
fn rewrite_workflow_manifest(
    bytes: &[u8],
    edit: impl FnOnce(&mut serde_json::Value),
) -> anyhow::Result<Vec<u8>> {
    use sha2::{Digest, Sha256};
    let length = usize::try_from(u64::from_le_bytes(bytes[40..48].try_into()?))?;
    let mut json: serde_json::Value = serde_json::from_slice(&bytes[56..56 + length])?;
    edit(&mut json);
    let json = serde_json::to_vec(&json)?;
    let mut result = bytes[..56].to_vec();
    result[40..48].copy_from_slice(&(json.len() as u64).to_le_bytes());
    result.extend_from_slice(&json);
    result.extend_from_slice(&bytes[56 + length..bytes.len() - 32]);
    let digest = Sha256::digest(&result);
    result.extend_from_slice(&digest);
    Ok(result)
}

#[cfg(feature = "native-backend")]
#[test]
fn workflow_file_corrupt_inventory_checksum_eof_and_quota_refuse_without_mutation()
-> anyhow::Result<()> {
    use onnx_runtime_memory_api::Tier;
    let package = native_random_component_package()?;
    let mut engine = portable_component_engine(package.path())?;
    let owner = engine.create_session()?;
    engine.generate_in_session(owner, tokens(&[2, 4, 3], 1))?;
    let original = workflow_file(&engine, owner)?;
    let mut bad_version = original.clone();
    bad_version[7] = b'2';
    let mut reader = std::io::Cursor::new(&bad_version);
    let error = engine
        .restore_workflow_session_state(owner, &mut reader, Default::default())
        .expect_err("unknown format version must not publish");
    assert!(format!("{error:#}").contains("unsupported workflow state magic/version"));
    assert_eq!(reader.position(), 8, "reject before reading identity");
    assert_eq!(workflow_file(&engine, owner)?, original);
    let mut bad_checksum = original.clone();
    let last = bad_checksum.len() - 1;
    bad_checksum[last] ^= 1;
    let mut trailing = original.clone();
    trailing.push(7);
    let duplicate = rewrite_workflow_manifest(&original, |m| {
        let entry = m["cells"][0].clone();
        m["cells"].as_array_mut().unwrap().push(entry);
    })?;
    let unknown = rewrite_workflow_manifest(&original, |m| {
        m["components"][0]["name"] = serde_json::json!("unknown component")
    })?;
    let overflow = rewrite_workflow_manifest(&original, |m| {
        m["cells"][0]["tensor"]["shape"] = serde_json::json!([-1])
    })?;
    for invalid in [
        bad_checksum,
        trailing,
        duplicate,
        unknown,
        overflow,
        original[..original.len() - 1].to_vec(),
    ] {
        let manager = engine.governor().process_memory_manager();
        let before = manager.process_used(Tier::Host);
        let error = engine
            .restore_workflow_session_state(owner, &mut &invalid[..], Default::default())
            .expect_err("invalid file must not publish");
        assert!(!format!("{error:#}").is_empty());
        assert_eq!(
            manager.process_used(Tier::Host),
            before,
            "failed decode must refund actual Host/process admission"
        );
        assert_eq!(
            workflow_file(&engine, owner)?,
            original,
            "invalid file leaves every committed participant unchanged"
        );
    }
    let manager = engine.governor().process_memory_manager();
    let old = manager.process_limit(Tier::Host);
    let before = manager.process_used(Tier::Host);
    manager.set_process_limit(Tier::Host, before)?;
    let mut input = std::io::Cursor::new(&original);
    let denied = engine.restore_workflow_session_state(owner, &mut input, Default::default());
    let after = manager.process_used(Tier::Host);
    manager.set_process_limit(Tier::Host, old)?;
    assert!(
        denied.is_err(),
        "real zero-headroom Host/process admission must refuse"
    );
    assert_eq!(
        input.position(),
        56,
        "admission refuses before manifest/payload read"
    );
    assert_eq!(after, before);
    assert_eq!(workflow_file(&engine, owner)?, original);
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn workflow_file_fixed_loaded_identity_and_local_restore_version_are_not_imported_authority()
-> anyhow::Result<()> {
    let package = native_random_component_package()?;
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm/tokenizer.json"),
        package.path().join("tokenizer.json"),
    )?;
    let mut engine = portable_component_engine(package.path())?;
    let owner = engine.create_session()?;
    engine.generate_in_session(owner, tokens(&[2, 4, 3], 1))?;
    let original = workflow_file(&engine, owner)?;
    let plan = engine.prepare_session_fork(
        owner,
        SessionPosition::new(engine.session_token_count(owner)?),
    )?;
    engine.restore_workflow_session_state(owner, &mut &original[..], Default::default())?;
    assert!(
        engine.fork_session(plan).is_err(),
        "same-length restore invalidates the preexisting prepared fork"
    );
    let path = package.path().join("tokenizer.json");
    let mut tokenizer: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    // A harmless unused vocabulary spelling still changes actual loaded tokenizer identity.
    let vocabulary = tokenizer["model"]["vocab"]
        .as_object_mut()
        .expect("fixture vocabulary");
    let id = vocabulary
        .remove("tok31")
        .unwrap_or_else(|| vocabulary.remove("world").expect("fixture token"));
    vocabulary.insert("changed_portable_identity".into(), id);
    std::fs::write(&path, serde_json::to_vec(&tokenizer)?)?;
    assert_eq!(
        workflow_file(&engine, owner)?,
        original,
        "saving never reopens edited tokenizer/metadata files"
    );
    let mut changed = portable_component_engine(package.path())?;
    let target = changed.create_session()?;
    let mut input = std::io::Cursor::new(&original);
    let error = changed
        .restore_workflow_session_state(target, &mut input, Default::default())
        .unwrap_err();
    assert!(format!("{error:#}").contains("identity"));
    assert_eq!(
        input.position(),
        40,
        "wrong loaded identity refuses before inventory lengths or payload admission"
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn workflow_file_preserves_nested_lexical_kernel_capsules_including_unexecuted_branches()
-> anyhow::Result<()> {
    let package = native_random_component_package()?;
    let model_path = package.path().join("policies/token_sampler.onnx.textproto");
    let mut model = std::fs::read_to_string(&model_path)?;
    let start = model
        .find("node { input: \"temperature\"")
        .expect("fixture random node");
    let end = model[start..]
        .find("node { input: \"random\"")
        .expect("fixture cast node")
        + start;
    let mut branch = String::from(
        "initializer { name: \"portable_axes\" data_type: 7 dims: 1 int64_data: 0 }\nnode { input: \"active\" input: \"portable_axes\" output: \"portable_condition\" op_type: \"Squeeze\" }\nnode { input: \"portable_condition\" output: \"random\" name: \"portable_branch\" op_type: \"If\"\n",
    );
    for (attribute, seed) in [("then_branch", 7), ("else_branch", 13)] {
        branch.push_str(&format!("attribute {{ name: \"{attribute}\" type: GRAPH g {{ name: \"{attribute}\" node {{ input: \"temperature\" output: \"draw\" name: \"same_local_random_identity\" op_type: \"RandomUniformLike\" attribute {{ name: \"seed\" type: FLOAT f: {seed} }} attribute {{ name: \"low\" type: FLOAT f: 0 }} attribute {{ name: \"high\" type: FLOAT f: 2 }} }} output {{ name: \"draw\" type {{ tensor_type {{ elem_type: 1 shape {{ dim {{ dim_param: \"batch\" }} }} }} }} }} }}}} \n"));
    }
    branch.push_str("}\n");
    model.replace_range(start..end, &branch);
    assert!(
        !model.contains("value_info"),
        "the original legal graph must infer its Bool scalar Squeeze output and lexical captures without intermediate annotations"
    );
    std::fs::write(&model_path, model)?;
    let expected = native_component_stream_reference(package.path())?;
    let mut source = portable_component_engine(package.path())?;
    let a = source.create_session()?;
    for &token in expected.iter().take(2) {
        assert_eq!(
            &*source
                .generate_in_session(a, tokens(&[2, 4, 3], 1))?
                .token_ids,
            &[token]
        );
    }
    let saved = workflow_file(&source, a)?;
    let manifest_length = usize::try_from(u64::from_le_bytes(saved[40..48].try_into()?))?;
    let manifest: serde_json::Value = serde_json::from_slice(&saved[56..56 + manifest_length])?;
    let attributes = manifest["components"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|component| component["nodes"].as_array().unwrap())
        .flat_map(|node| node["graphs"].as_array().unwrap())
        .map(|step| step["attribute"].as_str().unwrap())
        .collect::<std::collections::BTreeSet<_>>();
    assert!(
        attributes.contains("then_branch") && attributes.contains("else_branch"),
        "complete lexical inventory includes both branches, even without executing the other specialization"
    );
    let mut destination = portable_component_engine(package.path())?;
    let b = destination.create_session()?;
    destination.restore_workflow_session_state(b, &mut &saved[..], Default::default())?;
    assert_eq!(workflow_file(&destination, b)?, saved);
    for &token in expected.iter().skip(2).take(4) {
        assert_eq!(
            &*destination
                .generate_in_session(b, tokens(&[2, 4, 3], 1))?
                .token_ids,
            &[token]
        );
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn workflow_file_identity_is_fixed_for_actual_artifacts_and_semantic_metadata() -> anyhow::Result<()>
{
    for artifact in [true, false] {
        let package = native_random_component_package()?;
        let mut source = portable_component_engine(package.path())?;
        let owner = source.create_session()?;
        source.generate_in_session(owner, tokens(&[2, 4, 3], 1))?;
        let saved = workflow_file(&source, owner)?;
        if artifact {
            let path = package.path().join("policies/token_sampler.onnx.textproto");
            let original = std::fs::read_to_string(&path)?;
            let changed = original.replace("f: 7", "f: 13");
            assert_ne!(
                original, changed,
                "change the actual seeded kernel artifact"
            );
            std::fs::write(path, changed)?;
        } else {
            let path = package.path().join("inference_metadata.yaml");
            let mut metadata: serde_yaml::Value =
                serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
            metadata["pipeline"]["workflow"]["inputs"]["package.max_context"]["default"] =
                serde_yaml::Value::from(4096);
            std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
        }
        assert_eq!(
            workflow_file(&source, owner)?,
            saved,
            "saving binds the already loaded package, never edited disk contents"
        );
        let mut destination = portable_component_engine(package.path())?;
        let target = destination.create_session()?;
        let before = workflow_file(&destination, target)?;
        let mut reader = std::io::Cursor::new(&saved);
        let error = destination
            .restore_workflow_session_state(target, &mut reader, Default::default())
            .unwrap_err();
        assert!(format!("{error:#}").contains("package identity"));
        assert_eq!(
            reader.position(),
            40,
            "identity refusal precedes inventory lengths, manifest and payload reads"
        );
        assert_eq!(workflow_file(&destination, target)?, before);
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn workflow_file_explicit_limits_and_io_errors_refund_without_publication() -> anyhow::Result<()> {
    use onnx_genai_engine::WorkflowStateFileLimits;
    use onnx_runtime_memory_api::Tier;
    let package = native_random_component_package()?;
    let mut engine = portable_component_engine(package.path())?;
    let owner = engine.create_session()?;
    engine.generate_in_session(owner, tokens(&[2, 4, 3], 1))?;
    let saved = workflow_file(&engine, owner)?;
    let manifest_len = u64::from_le_bytes(saved[40..48].try_into()?);
    for limits in [
        WorkflowStateFileLimits {
            max_bytes: 88,
            ..Default::default()
        },
        WorkflowStateFileLimits {
            max_manifest_bytes: 1,
            ..Default::default()
        },
        WorkflowStateFileLimits {
            max_entries: 1,
            ..Default::default()
        },
        WorkflowStateFileLimits {
            max_logical_tokens: 0,
            ..Default::default()
        },
    ] {
        let used = engine
            .governor()
            .process_memory_manager()
            .process_used(Tier::Host);
        let mut input = std::io::Cursor::new(&saved);
        assert!(
            engine
                .restore_workflow_session_state(owner, &mut input, limits)
                .is_err()
        );
        assert!(
            input.position() <= 56 + manifest_len,
            "explicit limits refuse before payload reads"
        );
        assert_eq!(
            engine
                .governor()
                .process_memory_manager()
                .process_used(Tier::Host),
            used
        );
        assert_eq!(workflow_file(&engine, owner)?, saved);
    }
    struct FailingReader<'a> {
        data: &'a [u8],
        left: usize,
    }
    impl std::io::Read for FailingReader<'_> {
        fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
            if self.left == 0 {
                return Err(std::io::Error::other("injected reader failure"));
            }
            let count = dst.len().min(self.left).min(self.data.len());
            dst[..count].copy_from_slice(&self.data[..count]);
            self.data = &self.data[count..];
            self.left -= count;
            Ok(count)
        }
    }
    let used = engine
        .governor()
        .process_memory_manager()
        .process_used(Tier::Host);
    let mut input = FailingReader {
        data: &saved,
        left: usize::try_from(56 + manifest_len + 1)?,
    };
    let error = engine
        .restore_workflow_session_state(owner, &mut input, Default::default())
        .unwrap_err();
    assert!(format!("{error:#}").contains("injected reader failure"));
    assert_eq!(
        engine
            .governor()
            .process_memory_manager()
            .process_used(Tier::Host),
        used
    );
    assert_eq!(workflow_file(&engine, owner)?, saved);
    struct FailingWriter;
    impl std::io::Write for FailingWriter {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("injected writer failure"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let error = engine
        .write_workflow_session_state(owner, &mut FailingWriter, Default::default())
        .unwrap_err();
    assert!(format!("{error:#}").contains("discard partial output"));
    assert_eq!(
        engine
            .governor()
            .process_memory_manager()
            .process_used(Tier::Host),
        used
    );
    assert_eq!(workflow_file(&engine, owner)?, saved);
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn workflow_file_policy_refuses_disabled_and_ort_without_reading_or_changing_streams()
-> anyhow::Result<()> {
    let package = native_random_component_package()?;
    let expected = native_component_stream_reference(package.path())?;
    let mut source = portable_component_engine(package.path())?;
    let owner = source.create_session()?;
    source.generate_in_session(owner, tokens(&[2, 4, 3], 1))?;
    let file = workflow_file(&source, owner)?;
    let mut disabled = native_random_component_engine(package.path())?;
    let target = disabled.create_session()?;
    assert_eq!(
        &*disabled
            .generate_in_session(target, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[0]]
    );
    let before = disabled.session_token_count(target)?;
    let mut writer = Vec::new();
    let error = disabled
        .write_workflow_session_state(target, &mut writer, Default::default())
        .unwrap_err();
    assert!(format!("{error:#}").contains("disabled or unsupported"));
    assert!(writer.is_empty());
    let mut reader = std::io::Cursor::new(&file);
    assert!(
        disabled
            .restore_workflow_session_state(target, &mut reader, Default::default())
            .is_err()
    );
    assert_eq!(
        reader.position(),
        0,
        "disabled profile refuses before reading a header"
    );
    assert_eq!(disabled.session_token_count(target)?, before);
    assert_eq!(
        &*disabled
            .generate_in_session(target, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[1]]
    );
    let result = Engine::from_dir(
        package.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            native_state_files: onnx_genai_engine::NativeStateFilePolicy::Required,
            ..EngineConfig::default()
        },
    );
    let error = match result {
        Ok(_) => {
            anyhow::bail!("ORT reference must refuse required Native workflow file participants")
        }
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("backend=native"));
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn workflow_file_schema_refuses_absent_unsupported_carriers_and_ort_when_supported_infers()
-> anyhow::Result<()> {
    use onnx_genai_engine::NativeStateFilePolicy;
    let package = native_random_component_package()?;
    let path = package.path().join("inference_metadata.yaml");
    let original = std::fs::read_to_string(&path)?;
    let mut metadata: serde_yaml::Value = serde_yaml::from_str(&original)?;
    metadata["pipeline"]["workflow"]["outputs"]
        .as_mapping_mut()
        .unwrap()
        .insert(
            serde_yaml::Value::String("unrepresented_text".into()),
            serde_yaml::from_str(
                "contract: {dtype: string, shape: []}\nrole: text\nstage: pre_adapter\n",
            )?,
        );
    std::fs::write(&path, serde_yaml::to_string(&metadata)?)?;
    // This is intentionally invalid tensor metadata. Absence of a published
    // value never exempts its declared carrier from authoritative validation.
    for policy in [
        NativeStateFilePolicy::Required,
        NativeStateFilePolicy::WhenSupported,
        NativeStateFilePolicy::Disabled,
    ] {
        let error = match Engine::from_dir(
            package.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                native_state_files: policy,
                ..EngineConfig::default()
            },
        ) {
            Ok(_) => anyhow::bail!("state file policy must not bypass tensor metadata validation"),
            Err(error) => error,
        };
        let message = format!("{error:#}");
        assert!(
            message.contains("unrepresented_text") && message.contains("dtype 'string'"),
            "{message}"
        );
    }
    std::fs::write(&path, original)?;
    // A valid ORT reference profile really can infer under WhenSupported,
    // while it has no admitted Native workflow-file participant.
    let mut reference = Engine::from_dir(
        package.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            native_state_files: NativeStateFilePolicy::WhenSupported,
            ..EngineConfig::default()
        },
    )?;
    let owner = reference.create_session()?;
    assert_eq!(
        reference
            .generate_in_session(owner, tokens(&[2, 4, 3], 1))?
            .token_ids
            .len(),
        1
    );
    let mut output = Vec::new();
    let error = reference
        .write_workflow_session_state(owner, &mut output, Default::default())
        .unwrap_err();
    assert!(format!("{error:#}").contains("Native CPU"));
    assert!(output.is_empty());
    let mut input = std::io::Cursor::new([0u8; 56]);
    assert!(
        reference
            .restore_workflow_session_state(owner, &mut input, Default::default())
            .is_err()
    );
    assert_eq!(input.position(), 0);
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn workflow_import_fork_metadata_is_funded_and_survives_source_close_and_worker_drop()
-> anyhow::Result<()> {
    use onnx_runtime_memory_api::Tier;
    let package = native_random_component_package()?;
    let expected = native_component_stream_reference(package.path())?;
    let mut source = portable_component_engine(package.path())?;
    let owner = source.create_session()?;
    source.generate_in_session(owner, tokens(&[2, 4, 3], 1))?;
    let saved = workflow_file(&source, owner)?;
    let mut destination = portable_component_engine(package.path())?;
    let imported = destination.create_session()?;
    destination.restore_workflow_session_state(imported, &mut &saved[..], Default::default())?;
    drop(source);
    let manager = destination.governor().process_memory_manager();
    let position =
        onnx_genai_engine::SessionPosition::new(destination.session_token_count(imported)?);
    let baseline = manager.process_used(Tier::Host);
    for _ in 0..3 {
        let plan = destination.prepare_session_fork(imported, position)?;
        assert!(
            manager.process_used(Tier::Host) > baseline,
            "new fork descriptor copies must acquire new funding, not only clone the imported grant"
        );
        drop(plan);
        assert_eq!(
            manager.process_used(Tier::Host),
            baseline,
            "abandoned fork metadata and payload copies must refund without accumulating ancestry"
        );
    }
    let old_limit = manager.process_limit(Tier::Host);
    manager.set_process_limit(Tier::Host, baseline)?;
    let rejected = destination.prepare_session_fork(imported, position);
    manager.set_process_limit(Tier::Host, old_limit)?;
    assert!(
        rejected.is_err(),
        "a real metadata copy cannot bypass Host pressure by sharing its source grant"
    );
    assert_eq!(manager.process_used(Tier::Host), baseline);
    assert_eq!(workflow_file(&destination, imported)?, saved);
    let prepared = destination.prepare_session_fork(imported, position)?;
    let child = destination.fork_session(prepared)?;
    destination.close_session(imported)?;
    assert_eq!(workflow_file(&destination, child)?, saved);
    for &token in expected.iter().skip(1).take(4) {
        assert_eq!(
            &*destination
                .generate_in_session(child, tokens(&[2, 4, 3], 1))?
                .token_ids,
            &[token]
        );
    }
    destination.close_session(child)?;
    drop(destination);
    assert_eq!(
        manager.process_used(Tier::Host),
        0,
        "last worker/snapshot close releases retained metadata and payload owners"
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn workflow_portable_declared_tokenizer_asset_uses_loaded_embedded_json_across_restart()
-> anyhow::Result<()> {
    mod fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_tokenizer_source_package.rs"
        ));
    }
    let original = native_random_component_package()?;
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm/tokenizer.json"),
        original.path().join("tokenizer.json"),
    )?;
    let package = fixture::package(original.path(), true)?;
    assert!(!package.path().join("tokenizer.json").exists());
    let expected = native_component_stream_reference(package.path())?;
    let mut source = portable_component_engine(package.path())?;
    let owner = source.create_session()?;
    assert_eq!(
        &*source
            .generate_in_session(owner, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[0]]
    );
    let saved = workflow_file(&source, owner)?;
    let mut destination = portable_component_engine(package.path())?;
    let target = destination.create_session()?;
    // Both workers own the selected loaded tokenizer; saves must not fall back
    // to tokenizer.json or re-open an edited/deleted container at export time.
    std::fs::remove_file(package.path().join("assets/vocabulary.container"))?;
    assert_eq!(workflow_file(&source, owner)?, saved);
    destination.restore_workflow_session_state(target, &mut &saved[..], Default::default())?;
    drop(source);
    assert_eq!(workflow_file(&destination, target)?, saved);
    assert_eq!(
        &*destination
            .generate_in_session(target, tokens(&[2, 4, 3], 1))?
            .token_ids,
        &[expected[1]]
    );
    Ok(())
}
