use crate::engine::*;

/// Typed baseline for the runtime-owned half of an admitted decoder turn.
///
/// Workflow cells use `TurnTransaction` directly. Decoder sessions cannot be
/// represented as `Value`s: their KV pages, runner bindings, and optional
/// draft session are owned by the engine. This participant uses the same
/// transaction/baseline identities and snapshots every one of those owners
/// before the first mutation.
pub(crate) struct DecoderTurnParticipant {
    turn: crate::pipeline::TurnTransaction,
    tokens: Vec<TokenId>,
    kv_token_count: usize,
    sampled_fastpath_failed: bool,
    speculative_stats: SpeculativeStats,
    connector_stats: ConnectorStats,
    decode: crate::decode::DecodeTurnBaseline,
    draft: Option<DraftTurnParticipant>,
    full_prompt_undo: Option<Box<FullPromptUndo>>,
}

struct DraftTurnParticipant {
    tokens: Vec<TokenId>,
    kv_token_count: usize,
    decode: crate::decode::DecodeTurnBaseline,
}

// Full replacement can destroy already committed KV. Keep the original
// decoder owners and a COW page reference until the replacement turn commits.
struct FullPromptUndo {
    target_decode: DecodeState,
    target_pages: SessionId,
    draft: Option<(DecodeState, SessionId)>,
}

pub(crate) fn restore_full_prompt_pages(
    cache: &mut PagedKvCache,
    destination: SessionId,
    backup: SessionId,
) -> anyhow::Result<()> {
    let length = cache
        .len(backup)
        .context("Full prompt rollback lost its retained KV sequence")?;
    let start = cache
        .page_table
        .sequence_start(backup)
        .context("Full prompt rollback lost its retained KV start")?;
    let sink = cache.page_table.sequence_sink_len(backup).unwrap_or(0);
    // Transfer retained references; removing sequence metadata does not free pages.
    let pages = cache.page_table.remove_sequence(backup);
    let discarded = cache.page_table.remove_sequence(destination);
    for page in discarded {
        cache.page_table.free(page);
    }
    // rewind_to adjusts a shared last page's filled metadata. The old bytes
    // stayed protected by COW; restore every retained page extent as well.
    let retained = sink + length.saturating_sub(start.max(sink));
    let page_size = cache.page_table.page_size;
    for (index, id) in pages.iter().enumerate() {
        let filled = retained.saturating_sub(index * page_size).min(page_size);
        if let Some(page) = cache.page_table.pages.get_mut(id) {
            page.filled = page.filled.max(filled);
        }
    }
    // Move the original page-list allocation back instead of growing a new
    // list while handling an execution failure.
    // Recreate all metadata entries removed with the candidate sequence.
    // set_sequence_* update existing entries; they do not insert absent ones.
    cache.page_table.create_sequence(destination);
    cache.page_table.sequences.insert(destination, pages);
    cache.page_table.set_sequence_len(destination, length);
    cache.page_table.set_sequence_start(destination, start);
    cache.page_table.set_sequence_sink_len(destination, sink);
    Ok(())
}

impl DecoderTurnParticipant {
    pub(crate) fn admit(
        transaction: crate::pipeline::TurnTransactionId,
        state: &mut EngineSession,
        speculative_stats: SpeculativeStats,
        connector_stats: ConnectorStats,
    ) -> anyhow::Result<Self> {
        let decode = state
            .decode_state
            .snapshot_turn_baseline(state.kv_token_count)
            .context("cannot admit atomic decoder turn for target state")?;
        let draft = state
            .draft
            .as_mut()
            .map(|draft| {
                Ok::<DraftTurnParticipant, anyhow::Error>(DraftTurnParticipant {
                    tokens: draft.tokens.clone(),
                    kv_token_count: draft.kv_token_count,
                    decode: draft
                        .decode_state
                        .snapshot_turn_baseline(draft.kv_token_count)
                        .context("cannot admit atomic decoder turn for draft state")?,
                })
            })
            .transpose()?;
        Ok(Self {
            turn: crate::pipeline::TurnTransaction::admit_runtime_participant(transaction),
            tokens: state.tokens.clone(),
            kv_token_count: state.kv_token_count,
            sampled_fastpath_failed: state.sampled_fastpath_failed,
            speculative_stats,
            connector_stats,
            decode,
            draft,
            full_prompt_undo: None,
        })
    }

    pub(crate) fn protect_full_prompt(
        &mut self,
        engine: &mut Engine,
        id: SessionId,
        state: &mut EngineSession,
        prompt: &[TokenId],
    ) -> anyhow::Result<()> {
        let materialized = if state.decode_state.has_runner() {
            state.decode_state.runner_len()
        } else {
            state.kv_token_count
        };
        let keep = crate::kv_bridge::common_prefix_len(&state.tokens, prompt)
            .min(materialized)
            .min(prompt.len().saturating_sub(1));
        let draft_rewinds = state.draft.as_ref().is_some_and(|draft| {
            crate::kv_bridge::common_prefix_len(&draft.tokens, prompt).min(keep)
                < draft.kv_token_count
        });
        if keep == materialized && !draft_rewinds {
            return Ok(());
        }
        if state.tokens.is_empty() {
            return Ok(());
        }
        let candidate = state.decode_state.clone_for_session_fork(
            engine.new_target_decode_state()?, state.kv_token_count, "Full prompt target", "ort"
        ).context("Full prompt replacement requires an independently cloneable decoder; use Append or a decoder with owned KV export/import")?;
        let draft_candidate = match (&engine.draft, &state.draft) {
            (Some(model), Some(draft)) => Some(
                draft
                    .decode_state
                    .clone_for_session_fork(
                        DecodeState::new_for_path_with_io(
                            &model.session,
                            &model.decode_path,
                            model.io.as_ref(),
                        )?,
                        draft.kv_token_count,
                        "Full prompt draft",
                        "ort",
                    )
                    .context(
                        "Full prompt replacement requires an independently cloneable draft decoder",
                    )?,
            ),
            (None, None) => None,
            _ => anyhow::bail!(
                "Full prompt replacement cannot change the admitted draft participant topology"
            ),
        };
        let target_pages = engine
            .kv_cache
            .fork(id, engine.kv_cache.len(id)?)
            .context("cannot retain target KV pages before Full prompt replacement")?;
        let draft_pages = match (&mut engine.draft, &state.draft) {
            (Some(model), Some(draft)) => match model
                .kv_cache
                .len(draft.seq)
                .and_then(|length| model.kv_cache.fork(draft.seq, length))
            {
                Ok(seq) => Some(seq),
                Err(error) => {
                    engine.kv_cache.remove(target_pages)?;
                    return Err(error)
                        .context("cannot retain draft KV pages before Full prompt replacement");
                }
            },
            _ => None,
        };
        let target_decode = std::mem::replace(&mut state.decode_state, candidate);
        let draft = match (&mut state.draft, draft_candidate, draft_pages) {
            (Some(state), Some(candidate), Some(seq)) => {
                Some((std::mem::replace(&mut state.decode_state, candidate), seq))
            }
            _ => None,
        };
        self.full_prompt_undo = Some(Box::new(FullPromptUndo {
            target_decode,
            target_pages,
            draft,
        }));
        Ok(())
    }

    pub(crate) fn commit(
        mut self,
        engine: &mut Engine,
    ) -> anyhow::Result<crate::pipeline::TurnTransactionOutcome> {
        if let Some(undo) = self.full_prompt_undo.take() {
            engine.kv_cache.remove(undo.target_pages)?;
            if let Some((_, seq)) = undo.draft {
                engine
                    .draft
                    .as_mut()
                    .context("Full prompt commit lost its draft decoder")?
                    .kv_cache
                    .remove(seq)?;
            }
        }
        Ok(self.turn.commit_runtime_participant()?)
    }

    /// Publish commit-only token output after all decoder participants have
    /// committed. Callback delivery is deliberately outside the turn: a callback
    /// error reports a failed delivery of an already committed result, never an
    /// execution failure that would require retracting an irrevocable publication.
    pub(crate) fn publish_committed_tokens(
        pieces: Option<&crate::TokenTextFragments>,
        result: &GenerateResult,
        token_timings: &[(TokenId, Option<crate::config::GenerationTimings>)],
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<()> {
        let Some(callback) = callback else {
            return Ok(());
        };
        let pieces = pieces.context(
            "committed decoder callback fragments were not admitted before semantic commit",
        )?;
        for (index, (token_id, text)) in result
            .token_ids
            .iter()
            .copied()
            .zip(pieces.iter())
            .enumerate()
        {
            callback(crate::config::GenerateToken {
                channels: result.channel_fragments.get(index).cloned(),
                timings: token_timings.get(index).and_then(|(_, sample)| *sample),
                logprob: result
                    .logprobs
                    .as_ref()
                    .and_then(|values| values.get(index))
                    .cloned(),
                token_id,
                text: text.clone(),
                finish_reason: (index + 1 == result.token_ids.len())
                    .then(|| result.finish_reason.clone()),
            })?;
        }
        Ok(())
    }

    pub(crate) fn abort(
        mut self,
        engine: &mut Engine,
        session_id: SessionId,
        state: &mut EngineSession,
        reason: crate::pipeline::TurnAbortReason,
    ) -> anyhow::Result<crate::pipeline::TurnTransactionOutcome> {
        let full_undo = self.full_prompt_undo.take();
        let restored_full = full_undo.is_some();
        if let Some(undo) = full_undo {
            restore_full_prompt_pages(&mut engine.kv_cache, session_id, undo.target_pages)?;
            state.decode_state = undo.target_decode;
            state.tokens = self.tokens.clone();
            state.kv_token_count = self.kv_token_count;
            match (
                engine.draft.as_mut(),
                state.draft.as_mut(),
                undo.draft,
                self.draft.as_ref(),
            ) {
                (Some(model), Some(state), Some((decode, pages)), Some(baseline)) => {
                    restore_full_prompt_pages(&mut model.kv_cache, state.seq, pages)?;
                    state.decode_state = decode;
                    state.tokens = baseline.tokens.clone();
                    state.kv_token_count = baseline.kv_token_count;
                }
                (None, None, None, None) => {}
                _ => anyhow::bail!("Full prompt rollback lost its admitted draft participant"),
            }
        }
        let session = engine.session.as_deref().context(MISSING_ORT_SESSION)?;
        if !restored_full {
            crate::kv_bridge::restore_decode_turn_baseline(crate::kv_bridge::DecodeTurnRestore {
                session,
                kv_model: engine.kv_model.as_ref(),
                kv_cache: &mut engine.kv_cache,
                seq: session_id,
                tokens: &mut state.tokens,
                decode_state: &mut state.decode_state,
                kv_token_count: &mut state.kv_token_count,
                baseline_tokens: &self.tokens,
                baseline_kv_token_count: self.kv_token_count,
                baseline: &self.decode,
            })
            .context("failed to restore target decoder participant to atomic-turn baseline")?;
        }
        state.sampled_fastpath_failed = self.sampled_fastpath_failed;
        engine.last_speculative_stats = self.speculative_stats;
        engine.connector.restore_stats(self.connector_stats);
        if !restored_full {
            match (engine.draft.as_mut(), state.draft.as_mut(), self.draft) {
                (Some(model), Some(state), Some(baseline)) => {
                    crate::kv_bridge::restore_decode_turn_baseline(
                        crate::kv_bridge::DecodeTurnRestore {
                            session: &model.session,
                            kv_model: model.kv_model.as_ref(),
                            kv_cache: &mut model.kv_cache,
                            seq: state.seq,
                            tokens: &mut state.tokens,
                            decode_state: &mut state.decode_state,
                            kv_token_count: &mut state.kv_token_count,
                            baseline_tokens: &baseline.tokens,
                            baseline_kv_token_count: baseline.kv_token_count,
                            baseline: &baseline.decode,
                        },
                    )
                    .context(
                        "failed to restore draft decoder participant to atomic-turn baseline",
                    )?;
                }
                (None, None, None) => {}
                _ => anyhow::bail!(
                    "cannot abort atomic decoder turn: draft participant topology changed during \
                 execution; retain the admitted draft session until the turn resolves"
                ),
            }
        }
        Ok(self.turn.abort(reason)?)
    }
}
