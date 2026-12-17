//! Single-owner lifecycle coordination for atomic generation and prefill turns.
//!
//! Every decode backend (ORT bare decoder, Native bare decoder, ORT/Native
//! workflow, and prefill) owns its own physical KV/graph state and participant
//! baseline, but they all share one resolution contract:
//!
//! 1. **Work** produces either `Ok((output, pending_publication))` or `Err`.
//! 2. **Commit** (`Ok` path): commits the participant, marks
//!    `GenerationControl::finish_commit`, runs `settle` (e.g. returning session
//!    ownership and completing the scheduler entry), and **only then** invokes
//!    `publish`. A post-commit delivery/callback error never rolls back
//!    committed state.
//! 3. **Abort** (`Err` path): marks `GenerationControl::abort_commit`, maps
//!    `GenerationCancelled` to [`TurnAbortReason::Cancellation`] (otherwise
//!    [`TurnAbortReason::ExecutionFailure`]), invokes `abort` to restore the
//!    captured baseline, preserves both the original error and any rollback
//!    failure in the error chain, and runs `settle`.

use crate::pipeline::{GenerationControl, TurnAbortReason};

mod ort_participant;
pub(crate) use ort_participant::DecoderTurnParticipant;
#[cfg(test)]
pub(crate) use ort_participant::restore_full_prompt_pages;

#[cfg(feature = "native-backend")]
mod native_participant;
#[cfg(all(test, feature = "native-cuda"))]
pub(crate) use native_participant::CudaOwnerSwapUndo;
#[cfg(feature = "native-backend")]
pub(crate) use native_participant::{
    NativeBufferedExecution, NativeCommittedTurn, NativeDecoderTurnParticipant,
    NativePreparedSessionPrompt, NativeSessionTarget, NativeTurnBaseline,
    NativeTurnOutputAuthority, NativeTurnPreparation, native_semantic_prefix_key,
    native_state_boundary,
};

/// Map a turn execution error to its canonical [`TurnAbortReason`].
#[must_use]
pub(crate) fn abort_reason_for_error(error: &anyhow::Error) -> TurnAbortReason {
    TurnAbortReason::from_error(error)
}

/// Resolve an admitted turn transaction with single-owner commit/abort and
/// post-commit publication ordering.
///
/// Consuming `turn` by value guarantees at compile time that every exit path
/// resolves the participant exactly once and that `publish` cannot run unless
/// `commit` succeeded.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_turn<Ctx, Turn, Prepared, Output, PendingPub>(
    label: &'static str,
    ctx: &mut Ctx,
    turn: Turn,
    control: Option<&GenerationControl>,
    work_result: anyhow::Result<Prepared>,
    commit: impl FnOnce(&mut Ctx, Turn, Prepared) -> anyhow::Result<(Output, PendingPub)>,
    after_commit: impl FnOnce(&mut Ctx, &mut Output) -> anyhow::Result<()>,
    abort: impl FnOnce(&mut Ctx, Turn, TurnAbortReason) -> anyhow::Result<()>,
    settle: impl FnOnce(&mut Ctx),
    publish: impl FnOnce(PendingPub, &Output) -> anyhow::Result<()>,
) -> anyhow::Result<Output> {
    let settled_result = match work_result {
        Ok(prepared) => match commit(ctx, turn, prepared) {
            Ok((mut output, pending_publication)) => {
                if let Some(control) = control {
                    control.finish_commit();
                }
                match after_commit(ctx, &mut output) {
                    Ok(()) => Ok((output, pending_publication)),
                    Err(error) => Err(error),
                }
            }
            Err(error) => {
                if let Some(control) = control {
                    control.abort_commit();
                }
                Err(error)
            }
        },
        Err(error) => {
            if let Some(control) = control {
                control.abort_commit();
            }
            let reason = abort_reason_for_error(&error);
            match abort(ctx, turn, reason) {
                Ok(()) => Err(error),
                Err(rollback) => Err(error.context(format!(
                    "atomic {label} turn failed and its baseline restoration also failed: {rollback:#}"
                ))),
            }
        }
    };
    settle(ctx);
    settled_result.and_then(|(output, pending_publication)| {
        publish(pending_publication, &output)?;
        Ok(output)
    })
}

/// Resolve an admitted turn transaction that has no post-commit publication
/// step (for example, prompt-only prefill).
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_turn_without_publication<Ctx, Turn, Prepared, Output>(
    label: &'static str,
    ctx: &mut Ctx,
    turn: Turn,
    control: Option<&GenerationControl>,
    work_result: anyhow::Result<Prepared>,
    commit: impl FnOnce(&mut Ctx, Turn, Prepared) -> anyhow::Result<Output>,
    after_commit: impl FnOnce(&mut Ctx, &mut Output) -> anyhow::Result<()>,
    abort: impl FnOnce(&mut Ctx, Turn, TurnAbortReason) -> anyhow::Result<()>,
    settle: impl FnOnce(&mut Ctx),
) -> anyhow::Result<Output> {
    resolve_turn(
        label,
        ctx,
        turn,
        control,
        work_result,
        |ctx, turn, prepared| commit(ctx, turn, prepared).map(|output| (output, ())),
        after_commit,
        abort,
        settle,
        |(), _| Ok(()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{
        GenerationCancelled, TurnPublicationMode, TurnTransaction, TurnTransactionId,
        TurnTransactionOutcome,
    };

    #[derive(Debug, Default)]
    struct MockEngine {
        events: Vec<String>,
        state: usize,
    }

    #[derive(Debug)]
    struct MockParticipant {
        baseline: usize,
        fail_commit: bool,
        fail_abort: bool,
    }

    impl MockParticipant {
        fn new(engine: &MockEngine) -> Self {
            Self {
                baseline: engine.state,
                fail_commit: false,
                fail_abort: false,
            }
        }

        fn commit(self, engine: &mut MockEngine) -> anyhow::Result<()> {
            engine.events.push("commit".into());
            if self.fail_commit {
                anyhow::bail!("injected commit failure");
            }
            Ok(())
        }

        fn abort(self, engine: &mut MockEngine, reason: TurnAbortReason) -> anyhow::Result<()> {
            engine.events.push(format!("abort:{reason:?}"));
            if self.fail_abort {
                anyhow::bail!("injected rollback failure");
            }
            engine.state = self.baseline;
            Ok(())
        }
    }

    #[test]
    fn cancel_before_commit_aborts_restores_baseline_and_skips_publish() {
        let mut engine = MockEngine {
            events: Vec::new(),
            state: 4,
        };
        let turn = MockParticipant::new(&engine);
        let control = GenerationControl::new();
        control.cancel();

        // Simulate partial mutation before cancellation is observed.
        engine.state = 7;
        let mut published = false;
        let err = resolve_turn(
            "test-cancel",
            &mut engine,
            turn,
            Some(&control),
            Err::<(usize, &'static str), _>(anyhow::Error::new(GenerationCancelled {
                boundary: crate::pipeline::GenerationBoundary::BeforeSemanticCommit,
            })),
            |eng, t, (out, pending)| {
                t.commit(eng)?;
                Ok((out, pending))
            },
            |_, _| Ok(()),
            |eng, t, reason| t.abort(eng, reason),
            |eng| eng.events.push("settle".into()),
            |_, _| {
                published = true;
                Ok(())
            },
        )
        .unwrap_err();

        assert!(err.downcast_ref::<GenerationCancelled>().is_some());
        assert!(!published);
        assert_eq!(engine.state, 4, "baseline must be restored on cancel");
        assert_eq!(
            engine.events,
            vec!["abort:Cancellation".to_string(), "settle".to_string()]
        );
    }

    #[test]
    fn execution_failure_with_rollback_failure_preserves_both_errors_and_settles() {
        let mut engine = MockEngine {
            events: Vec::new(),
            state: 2,
        };
        let mut turn = MockParticipant::new(&engine);
        turn.fail_abort = true;

        let mut published = false;
        let err = resolve_turn(
            "test-decoder",
            &mut engine,
            turn,
            None,
            Err::<usize, _>(anyhow::anyhow!("kernel step failed")),
            |eng, t, out| {
                t.commit(eng)?;
                Ok((out, ()))
            },
            |_, _| Ok(()),
            |eng, t, reason| t.abort(eng, reason),
            |eng| eng.events.push("settle".into()),
            |(), _| {
                published = true;
                Ok(())
            },
        )
        .unwrap_err();

        let chain = format!("{err:#}");
        assert!(!published);
        assert!(
            chain.contains("atomic test-decoder turn failed")
                && chain.contains("injected rollback failure")
                && chain.contains("kernel step failed"),
            "error chain must retain both outer rollback and original cause: {chain}"
        );
        assert_eq!(
            engine.events,
            vec!["abort:ExecutionFailure".to_string(), "settle".to_string()]
        );
    }

    #[test]
    fn post_commit_publish_failure_does_not_rollback_committed_state() {
        let mut engine = MockEngine {
            events: Vec::new(),
            state: 3,
        };
        let turn = MockParticipant::new(&engine);
        let control = GenerationControl::new();
        control.require_commit().unwrap();

        engine.state = 9;
        let mut published_log = String::new();
        let err = resolve_turn(
            "test-publish",
            &mut engine,
            turn,
            Some(&control),
            Ok((9usize, "staged-tokens")),
            |eng, t, (out, pending)| {
                t.commit(eng)?;
                Ok((out, pending))
            },
            |eng, _| {
                eng.events.push("after_commit".into());
                Ok(())
            },
            |eng, t, reason| t.abort(eng, reason),
            |eng| eng.events.push("settle".into()),
            |payload, output| {
                published_log = format!("publish:{payload}:{output}");
                anyhow::bail!("downstream SSE client disconnected")
            },
        )
        .unwrap_err();

        assert!(
            err.to_string()
                .contains("downstream SSE client disconnected")
        );
        assert_eq!(published_log, "publish:staged-tokens:9");
        assert_eq!(
            engine.state, 9,
            "committed state must stay intact after post-commit delivery failure"
        );
        assert_eq!(
            engine.events,
            vec![
                "commit".to_string(),
                "after_commit".to_string(),
                "settle".to_string()
            ]
        );
    }

    #[test]
    fn commit_failure_aborts_control_settles_and_skips_publish() {
        let mut engine = MockEngine {
            events: Vec::new(),
            state: 1,
        };
        let mut turn = MockParticipant::new(&engine);
        turn.fail_commit = true;
        let control = GenerationControl::new();
        control.require_commit().unwrap();

        let mut published = false;
        let mut cancelled_at_settle = false;
        let err = resolve_turn(
            "test-commit-fail",
            &mut engine,
            turn,
            Some(&control),
            Ok(5usize),
            |eng, t, out| {
                t.commit(eng)?;
                Ok((out, ()))
            },
            |eng, _| {
                eng.events.push("after_commit".into());
                Ok(())
            },
            |eng, t, reason| t.abort(eng, reason),
            |eng| {
                cancelled_at_settle = control
                    .check(crate::pipeline::GenerationBoundary::BeforeSemanticCommit)
                    .is_err();
                eng.events.push("settle".into());
            },
            |(), _| {
                published = true;
                Ok(())
            },
        )
        .unwrap_err();

        assert!(err.to_string().contains("injected commit failure"));
        assert!(!published);
        assert!(
            cancelled_at_settle,
            "commit failure must transition GenerationControl out of COMMITTING via abort_commit"
        );
        assert_eq!(
            engine.events,
            vec!["commit".to_string(), "settle".to_string()]
        );
    }

    #[test]
    fn retry_after_aborted_turn_commits_cleanly_from_restored_baseline() {
        let mut engine = MockEngine {
            events: Vec::new(),
            state: 5,
        };

        // First attempt mutates state and fails -> rolls back to 5.
        let turn1 = MockParticipant::new(&engine);
        engine.state = 8;
        let first = resolve_turn_without_publication(
            "retry-first",
            &mut engine,
            turn1,
            None,
            Err::<usize, _>(anyhow::anyhow!("transient failure")),
            |eng, t, out| {
                t.commit(eng)?;
                Ok(out)
            },
            |_, _| Ok(()),
            |eng, t, reason| t.abort(eng, reason),
            |eng| eng.events.push("settle1".into()),
        );
        assert!(first.is_err());
        assert_eq!(engine.state, 5);

        // Retry starts cleanly from restored baseline 5 and commits 6.
        let turn2 = MockParticipant::new(&engine);
        engine.state = 6;
        let second = resolve_turn_without_publication(
            "retry-second",
            &mut engine,
            turn2,
            None,
            Ok(6usize),
            |eng, t, out| {
                t.commit(eng)?;
                Ok(out)
            },
            |_, _| Ok(()),
            |eng, t, reason| t.abort(eng, reason),
            |eng| eng.events.push("settle2".into()),
        )
        .unwrap();
        assert_eq!(second, 6);
        assert_eq!(engine.state, 6);
    }

    #[test]
    fn workflow_turn_transaction_abort_and_retry_matrix() {
        let mut turn = TurnTransaction::admit_runtime_participant(TurnTransactionId(1));
        let outcome = turn.abort(TurnAbortReason::Cancellation).unwrap();
        assert!(matches!(
            outcome,
            TurnTransactionOutcome::AbortToBaseline {
                transaction: TurnTransactionId(1),
                reason: TurnAbortReason::Cancellation,
                ..
            }
        ));

        let mut retry = TurnTransaction::admit_runtime_participant(TurnTransactionId(2));
        assert_eq!(retry.publication_mode(), TurnPublicationMode::CommitOnly);
        let committed = retry.commit_runtime_participant().unwrap();
        assert!(matches!(
            committed,
            TurnTransactionOutcome::Committed {
                transaction: TurnTransactionId(2),
                ..
            }
        ));
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_bare_decoder_turn_matrix_cancel_retry_and_post_commit_callback_failure()
    -> anyhow::Result<()> {
        use crate::{
            Engine, EngineConfig, EngineDecodeBackend, GenerateOptions, GeneratePrompt,
            GenerateRequest, NativeDecodeDevice,
        };
        use std::path::Path;

        let model_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
        let mut engine = Engine::from_dir(
            &model_dir,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;

        // 1. Pre-commit cancellation leaves baseline intact and publishes nothing.
        let cancel = GenerationControl::new();
        cancel.cancel();
        let mut published_on_cancel = 0usize;
        let mut cancel_cb = |_: crate::GenerateToken| {
            published_on_cancel += 1;
            Ok(())
        };
        let cancel_err = engine
            .generate_with_control_callbacks(
                GenerateRequest {
                    prompt: GeneratePrompt::TokenIds(vec![1, 2]),
                    options: GenerateOptions {
                        max_new_tokens: 2,
                        temperature: 0.0,
                        ..Default::default()
                    },
                },
                cancel,
                None,
                Some(&mut cancel_cb),
            )
            .unwrap_err();
        assert!(cancel_err.downcast_ref::<GenerationCancelled>().is_some());
        assert_eq!(published_on_cancel, 0);

        // 2. Retry after cancellation succeeds cleanly.
        let retry = engine.generate(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![1, 2]),
            options: GenerateOptions {
                max_new_tokens: 2,
                temperature: 0.0,
                ..Default::default()
            },
        })?;
        assert!(!retry.token_ids.is_empty());

        // 3. Post-commit callback failure returns the callback error without
        //    corrupting committed state — a subsequent turn still runs cleanly.
        let mut failing_cb = |_: crate::GenerateToken| anyhow::bail!("sink closed after commit");
        let cb_err = engine
            .generate_with_callback(
                GenerateRequest {
                    prompt: GeneratePrompt::TokenIds(vec![1, 2]),
                    options: GenerateOptions {
                        max_new_tokens: 2,
                        temperature: 0.0,
                        ..Default::default()
                    },
                },
                Some(&mut failing_cb),
            )
            .unwrap_err();
        assert!(cb_err.to_string().contains("sink closed after commit"));

        let after_cb_err = engine.generate(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![1, 2]),
            options: GenerateOptions {
                max_new_tokens: 2,
                temperature: 0.0,
                ..Default::default()
            },
        })?;
        assert_eq!(after_cb_err.token_ids, retry.token_ids);
        Ok(())
    }
}
