//! Rebuild a historical target prefix through its real decoder, then restore the
//! complete original live target on every outcome. No logical cursor is forged.
use super::funded_owner::FundedRc;
use super::target_anchor::MtpTargetAnchor;
use crate::{TokenId, native_decode::NativeDecodeSession};
use anyhow::Context;

// Temporary target mutation and its cleanup share the Engine rollback fence:
// an unwind must become Result so the complete turn's other undo/poison runs.
use crate::engine::native_state_boundary;

pub(super) fn replay_prefix(
    target: &mut NativeDecodeSession,
    start: &MtpTargetAnchor,
    history: &[TokenId],
    end: usize,
    mut before_input: impl FnMut(&mut NativeDecodeSession, usize, TokenId) -> anyhow::Result<()>,
) -> anyhow::Result<FundedRc<MtpTargetAnchor>> {
    start.validate_for_target(target)?;
    let live_len = target.current_len();
    let begin = start.history().values().len();
    anyhow::ensure!(
        begin <= end
            && end <= live_len
            && live_len <= history.len()
            && history.starts_with(start.history().values()),
        "MTP target replay range/history differs from its actual retained anchor and live cursor; abort the complete owning proposal"
    );
    let live = MtpTargetAnchor::capture(target, &history[..live_len])?;
    let mut arena = None;
    let replay = native_state_boundary("MTP historical target replay", || {
        start
            .restore_complete(target)
            .context("restore actual MTP target replay anchor before historical seed execution")?;
        if begin < end {
            arena = Some(target.begin_historical_host_arena(end - begin)?);
        }
        for (offset, &token) in history[begin..end].iter().enumerate() {
            let position = begin
                .checked_add(offset)
                .context("MTP historical target input position overflows")?;
            native_state_boundary("MTP historical before-input callback", || {
                before_input(target, position, token)
            })
            .with_context(|| {
                format!("prepare actual historical MTP input {token} at target position {position}")
            })?;
            drop(native_state_boundary("MTP historical target decode", || target.decode_historical_replay_input(&[token], position, arena.as_ref().context("historical replay must retain its original storage ticket")?))
                .with_context(|| format!("execute actual historical target input {token} at position {position} to obtain its next conditioning seed"))?);
        }
        MtpTargetAnchor::capture(target, &history[..end])
    });
    // Both cleanup phases are attempted independently. A failed provider fence
    // leaves an invalid storage owner; semantic installation then refuses before
    // CPU/node writes and the enclosing turn must still attempt proposer undo.
    let retired = native_state_boundary("MTP historical Host arena retirement", || {
        match arena.take() {
            Some(ticket) => target.finish_historical_host_arena(ticket),
            None => Ok(()),
        }
    });
    let restored = native_state_boundary("MTP live target restoration after historical replay", || {
        live.restore_complete(target)
    }).context("restore complete live target after MTP historical replay; the enclosing turn must restore its retained owner if this fails");
    let cleanup = match (retired, restored) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), Ok(())) => Err(error),
        (Ok(()), Err(error)) => Err(error),
        (Err(retire), Err(restore)) => Err(retire).context(format!("complete live target restoration also failed: {restore:#}; invalidate this generation and preserve both owning participants")),
    };
    match (replay, cleanup) {
        (Ok(anchor), Ok(())) => Ok(anchor),
        (Err(primary), Ok(())) => Err(primary).context("MTP target replay failed; original Host storage and complete live target restored"),
        (Ok(_), Err(cleanup)) => Err(cleanup),
        (Err(primary), Err(cleanup)) => Err(primary).context(format!("historical storage/semantic cleanup also failed: {cleanup:#}; abort the enclosing full turn and reload if its independent restores fail")),
    }
}
