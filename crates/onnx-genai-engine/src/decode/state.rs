//! Per-session decode state (`DecodeState`).
//!
//! Pure code motion from `decode.rs`.

use super::resolved_io::ResolvedIo;
use super::values::{
    concat_value_axis, slice_value_axis, sole_axis_with_extent, validate_fixed_state_budget,
};
use super::*;

pub(crate) struct DecodeState {
    pub(crate) use_kv: bool,
    /// The cached KV tensors. Private so it cannot be assigned without also
    /// updating `kv_len`: the two must move together or the length silently
    /// describes tokens the cache no longer holds. Every mutation routes
    /// through [`DecodeState::set_past`] (external code) or the length-aware
    /// methods on this type (`rewind_kv`, `apply_window_after_step`,
    /// `rewind_windowed`, `rewind_runner`).
    past: HashMap<String, Value>,
    /// Absolute number of KV tokens `past` represents. For a runner-backed
    /// state the runner owns the length instead (`runner_len`), so this stays
    /// `0` and [`DecodeState::current_kv_len`] reads the runner. For a windowed
    /// state this is the absolute position count, which is larger than the
    /// physically retained rows (`retained_kv_len`).
    kv_len: usize,
    pub(crate) present_to_past: HashMap<String, String>,
    pub(crate) kv_inputs: Vec<String>,
    pub(crate) io: ResolvedIo,
    pub(super) loop_state: HashMap<String, Value>,
    pub(super) positions: Option<PositionProgram>,
    pub(super) next_positions: Option<Vec<i64>>,
    pub(super) sliding_window: Option<usize>,
    pub(super) sink_tokens: usize,
    pub(super) retained_kv_len: usize,
    pub(super) runner: Option<DecodeRunner>,
    #[cfg(test)]
    pub(super) test_runner_marker: bool,
}

/// Owned snapshot of the fixed loop-carried bindings that do not have a
/// position-addressable KV representation.
///
/// The transaction layer deliberately treats these separately from paged KV:
/// a recurrent/convolution state cannot be recovered by merely rewinding a
/// token cursor.
pub(crate) struct FixedLoopStateSnapshot {
    values: HashMap<String, Value>,
}

/// The non-KV portion of a decode turn baseline.
///
/// Paged KV is owned by the engine and is snapshotted by its sequence position;
/// this object owns the state that has no position in that page table. Keeping
/// them together prevents a caller from restoring KV while accidentally
/// retaining a newer recurrent or convolution state.
pub(crate) struct DecodeTurnBaseline {
    fixed_loop_state: FixedLoopStateSnapshot,
    next_positions: Option<Vec<i64>>,
    #[cfg(feature = "native-backend")]
    recurrent: Option<crate::native_decode::RecurrentStateSnapshot>,
}

impl DecodeState {
    pub(crate) fn fixed_state_names(&self) -> Vec<String> {
        let mut names = self
            .io
            .state_pairs
            .iter()
            .map(|(input, _)| input.clone())
            .collect::<Vec<_>>();
        for name in self.loop_state.keys() {
            if !names.contains(name) {
                names.push(name.clone());
            }
        }
        names.sort();
        names
    }

    /// Clone every mutable decoder value into a freshly constructed state for
    /// a semantic session fork.
    ///
    /// `target` must come from the same engine/model configuration. Fixed
    /// recurrent and convolution bindings are deep-cloned. A runner is admitted
    /// only when it can export owned KV and the fresh runner can import it;
    /// fixed shared-buffer/static-cache identities are refused before a child
    /// sequence is created.
    pub(crate) fn clone_for_session_fork(
        &self,
        mut target: DecodeState,
        materialized_len: usize,
        participant: &str,
        backend: &str,
    ) -> anyhow::Result<DecodeState> {
        if self.has_test_runner_marker() {
            anyhow::bail!(
                "cannot fork participant '{participant}' state type 'runner-backed test backend' \
                 on backend '{backend}': the backend declares no independent clone/import \
                 capability"
            );
        }
        if self.use_kv {
            let actual = self.current_kv_len();
            anyhow::ensure!(
                actual == materialized_len,
                "cannot fork participant '{participant}' on backend '{backend}': decoder KV \
                 materialization is at token {actual}, but the committed semantic baseline is at \
                 token {materialized_len}; materialize the complete committed prefix first"
            );
        }

        let mut loop_state = HashMap::with_capacity(self.loop_state.len());
        for (name, value) in &self.loop_state {
            loop_state.insert(
                name.clone(),
                clone_value(value).with_context(|| {
                    format!(
                        "cannot fork participant '{participant}' fixed state '{name}' with dtype \
                         {:?} on backend '{backend}'",
                        value.dtype()
                    )
                })?,
            );
        }

        match (&self.runner, &mut target.runner) {
            (None, None) => {
                let mut past = HashMap::with_capacity(self.past.len());
                for (name, value) in &self.past {
                    past.insert(
                        name.clone(),
                        clone_value(value).with_context(|| {
                            format!(
                                "cannot fork participant '{participant}' KV tensor '{name}' with \
                                 dtype {:?} on backend '{backend}'",
                                value.dtype()
                            )
                        })?,
                    );
                }
                target.past = past;
                target.kv_len = self.kv_len;
            }
            (Some(DecodeRunner::PastPresent(source)), Some(DecodeRunner::PastPresent(target))) => {
                if source.mode() != DecodeKvMode::ZeroCopyRebind
                    || target.mode() != DecodeKvMode::ZeroCopyRebind
                {
                    anyhow::bail!(
                        "cannot fork participant '{participant}' state type \
                         'past-present shared-buffer KV' on backend '{backend}': the runner owns \
                         fixed mutable buffers with no independent export/import path; configure \
                         zero-copy rebind KV or use a backend that implements semantic clone"
                    );
                }
                if materialized_len > 0 {
                    let exported = source.export_kv().with_context(|| {
                        format!(
                            "cannot export participant '{participant}' from backend '{backend}'"
                        )
                    })?;
                    target
                        .import_kv(materialized_len, exported)
                        .with_context(|| {
                            format!(
                                "cannot import participant '{participant}' into an independent \
                             backend '{backend}' runner"
                            )
                        })?;
                }
            }
            (Some(DecodeRunner::StaticCache(_)), Some(DecodeRunner::StaticCache(_))) => {
                anyhow::bail!(
                    "cannot fork participant '{participant}' state type 'indexed static-cache \
                     buffers' on backend '{backend}': the runner exposes a rewind cursor but no \
                     independent buffer clone/import operation"
                );
            }
            #[cfg(feature = "native-backend")]
            (Some(DecodeRunner::Native(_)), Some(DecodeRunner::Native(_))) => {
                anyhow::bail!(
                    "cannot fork participant '{participant}' state type 'native decoder KV and \
                     recurrent state' on backend '{backend}': native per-session snapshot/import \
                     is not implemented"
                );
            }
            _ => {
                anyhow::bail!(
                    "cannot fork participant '{participant}' on backend '{backend}': source and \
                     child decoder state resolved different runner types"
                );
            }
        }

        target.loop_state = loop_state;
        target.next_positions = self.next_positions.clone();
        target.retained_kv_len = self.retained_kv_len;
        Ok(target)
    }

    /// Construct decode state from metadata or unambiguous tensor shapes.
    pub(crate) fn new_with_io(
        session: &dyn GraphIo,
        io: Option<&onnx_genai_metadata::DecoderAbi>,
    ) -> anyhow::Result<Self> {
        Self::new_with_io_and_positions(session, io, None)
    }

    /// Construct generic decoder state from explicit graph I/O and the pipeline's
    /// declared position program.
    pub(crate) fn new_with_io_and_positions(
        session: &dyn GraphIo,
        io: Option<&onnx_genai_metadata::DecoderAbi>,
        positions: Option<&PositionProgram>,
    ) -> anyhow::Result<Self> {
        Self::new_with_io_positions_and_state_budget(session, io, positions, u64::MAX)
    }

    pub(crate) fn new_with_io_positions_and_state_budget(
        session: &dyn GraphIo,
        io: Option<&onnx_genai_metadata::DecoderAbi>,
        positions: Option<&PositionProgram>,
        fixed_state_budget_bytes: u64,
    ) -> anyhow::Result<Self> {
        let resolved = ResolvedIo::resolve_with_positions(session, io, positions)?;
        validate_fixed_state_budget(session, &resolved.state_pairs, fixed_state_budget_bytes)?;
        Self::from_resolved(resolved, positions.cloned())
    }

    fn from_resolved(
        resolved: ResolvedIo,
        positions: Option<PositionProgram>,
    ) -> anyhow::Result<Self> {
        let kv_inputs = resolved
            .kv_pairs
            .iter()
            .map(|(past, _)| past.clone())
            .collect::<Vec<_>>();
        let present_to_past = resolved
            .kv_pairs
            .iter()
            .map(|(past, present)| (present.clone(), past.clone()))
            .collect::<HashMap<_, _>>();
        let use_kv = !resolved.kv_pairs.is_empty();
        Ok(Self {
            use_kv,
            past: HashMap::new(),
            kv_len: 0,
            present_to_past,
            kv_inputs,
            io: resolved,
            loop_state: HashMap::new(),
            positions,
            next_positions: None,
            sliding_window: None,
            sink_tokens: 0,
            retained_kv_len: 0,
            runner: None,
            #[cfg(test)]
            test_runner_marker: false,
        })
    }

    /// Create decode state for a selected path, resolving ports from explicit
    /// metadata or unambiguous tensor shapes.
    pub(crate) fn new_for_path_with_io(
        session: &Arc<Session>,
        path: &ModelDecodePath,
        io: Option<&onnx_genai_metadata::DecoderAbi>,
    ) -> anyhow::Result<Self> {
        Self::new_for_path_with_io_positions_and_state_budget(session, path, io, None, u64::MAX)
    }

    pub(crate) fn new_for_path_with_io_positions_and_state_budget(
        session: &Arc<Session>,
        path: &ModelDecodePath,
        io: Option<&onnx_genai_metadata::DecoderAbi>,
        positions: Option<&PositionProgram>,
        fixed_state_budget_bytes: u64,
    ) -> anyhow::Result<Self> {
        match path {
            ModelDecodePath::Generic => Self::new_with_io_positions_and_state_budget(
                session.as_ref(),
                io,
                positions,
                fixed_state_budget_bytes,
            ),
            ModelDecodePath::StaticCache { .. } => {
                let resolved = ResolvedIo::resolve_with_positions(session.as_ref(), io, positions)?;
                if !resolved.state_pairs.is_empty() || positions.is_some() {
                    anyhow::bail!(
                        "static-cache decode does not support declared generic positions or fixed loop-carried state; select the past/present or generic decode path"
                    );
                }
                Ok(Self {
                    use_kv: true,
                    past: HashMap::new(),
                    kv_len: 0,
                    present_to_past: HashMap::new(),
                    kv_inputs: Vec::new(),
                    io: resolved,
                    loop_state: HashMap::new(),
                    positions: None,
                    next_positions: None,
                    sliding_window: None,
                    sink_tokens: 0,
                    retained_kv_len: 0,
                    runner: Some(DecodeRunner::StaticCache(
                        StaticCacheDecodeSession::new_owned(
                            Arc::clone(session),
                            StaticCacheDecodeOptions { batch_size: 1 },
                            io,
                        )?,
                    )),
                    #[cfg(test)]
                    test_runner_marker: false,
                })
            }
            ModelDecodePath::PastPresent {
                shared_buffer,
                max_len,
                sliding_window,
                sink_tokens,
            } => {
                let mut state = Self::new_with_io_positions_and_state_budget(
                    session.as_ref(),
                    io,
                    positions,
                    fixed_state_budget_bytes,
                )?;
                state.sliding_window = *sliding_window;
                state.sink_tokens = sink_tokens.unwrap_or(0);
                if state.use_kv
                    && sliding_window.is_none()
                    && state.io.state_pairs.is_empty()
                    && state.positions.is_none()
                {
                    state.runner =
                        Some(DecodeRunner::PastPresent(DecodeSession::new_owned_with_io(
                            Arc::clone(session),
                            DecodeSessionOptions {
                                batch_size: 1,
                                max_length: *max_len,
                                past_present_share_buffer: Some(*shared_buffer),
                            },
                            io,
                        )?));
                }
                Ok(state)
            }
        }
    }

    pub(crate) fn has_runner(&self) -> bool {
        self.runner.is_some() || self.has_test_runner_marker()
    }

    #[cfg(test)]
    fn has_test_runner_marker(&self) -> bool {
        self.test_runner_marker
    }

    #[cfg(not(test))]
    fn has_test_runner_marker(&self) -> bool {
        false
    }

    pub(crate) fn is_windowed(&self) -> bool {
        self.sliding_window.is_some()
    }

    pub(crate) fn sliding_window(&self) -> Option<usize> {
        self.sliding_window
    }

    /// Number of pinned leading attention-sink tokens (0 if disabled).
    pub(crate) fn sink_tokens(&self) -> usize {
        self.sink_tokens
    }

    pub(crate) fn validate_rewind_to_len(
        &self,
        absolute_current_len: usize,
        target_len: usize,
        has_paged_materialization: bool,
        runner_policy: crate::kv_bridge::RewindRunnerPolicy,
    ) -> anyhow::Result<()> {
        if !self.use_kv || absolute_current_len == target_len {
            return Ok(());
        }
        if self.has_runner() {
            if runner_policy == crate::kv_bridge::RewindRunnerPolicy::AllowRunnerRewind {
                return Ok(());
            }
            anyhow::bail!(
                "cannot rewind runner-backed decoder state to token {target_len}; start a fresh session and replay the prefix instead"
            );
        }
        if self.is_windowed() {
            return self.validate_windowed_rewind(absolute_current_len, target_len);
        }
        if !has_paged_materialization {
            anyhow::bail!("cannot rewind ORT KV tensors without paged KV materialization");
        }
        Ok(())
    }

    fn validate_windowed_rewind(
        &self,
        absolute_current_len: usize,
        target_len: usize,
    ) -> anyhow::Result<()> {
        let window_size = self
            .sliding_window
            .context("windowed rewind requires sliding-window state")?;
        if self.retained_kv_len >= absolute_current_len {
            return Ok(());
        }
        let required_window_start = target_len.saturating_sub(window_size);
        let sink = self.sink_tokens.min(self.retained_kv_len);
        let window_abs_start = absolute_current_len.saturating_sub(self.retained_kv_len - sink);
        anyhow::ensure!(
            required_window_start.max(sink) >= target_len.min(window_abs_start),
            "cannot rewind sliding-window decoder tensors to token {target_len}: required rows were evicted from [{sink}, {window_abs_start}); restore a saved boundary or rebuild the prefix"
        );
        if self.sink_tokens == 0 {
            let retained_start = absolute_current_len.saturating_sub(self.retained_kv_len);
            if target_len < retained_start {
                anyhow::bail!(
                    "cannot rewind sliding-window KV to absolute position {target_len}; positions before {retained_start} were evicted"
                );
            }
            return Ok(());
        }

        let sink = self.sink_tokens.min(self.retained_kv_len);
        let window_len = self.retained_kv_len - sink;
        let window_abs_start = absolute_current_len.saturating_sub(window_len);
        if target_len >= window_abs_start || target_len <= sink {
            return Ok(());
        }
        anyhow::bail!(
            "cannot rewind sliding-window KV to absolute position {target_len}; positions in the evicted gap [{sink}, {window_abs_start}) are unavailable"
        );
    }

    pub(crate) fn retained_kv_len(&self, absolute_past_len: usize) -> usize {
        if self.is_windowed() {
            self.retained_kv_len
        } else {
            absolute_past_len
        }
    }

    pub(crate) fn runner_len(&self) -> usize {
        match &self.runner {
            Some(DecodeRunner::StaticCache(session)) => session.current_len(),
            Some(DecodeRunner::PastPresent(session)) => session.past_len(),
            #[cfg(feature = "native-backend")]
            Some(DecodeRunner::Native(session)) => session.current_len(),
            None => 0,
        }
    }

    /// The KV tensors this state currently holds. Read-only; writes go through
    /// [`set_past`](Self::set_past) or the length-aware rewind/window methods so
    /// the tracked length can never diverge from the tensors it describes.
    pub(crate) fn past(&self) -> &HashMap<String, Value> {
        &self.past
    }

    /// Replace the cached KV and its absolute length together. This is the only
    /// way code outside this module can write `past`; the length is not
    /// optional, so a caller cannot leave it stale.
    pub(crate) fn set_past(&mut self, past: HashMap<String, Value>, kv_len: usize) {
        self.past = past;
        self.kv_len = kv_len;
    }

    /// Absolute KV length this state owns. A runner-backed state defers to the
    /// runner (which owns its own cursor); every other state tracks the length
    /// next to the `past` tensors it describes, so the pipeline no longer has
    /// to thread it in from the retained context.
    ///
    /// No production caller today: the generic workflow still threads `past_len`
    /// into each decode step, and the composite prefix-reuse component that read
    /// this was retired. Kept (and exercised by the tests below) because it is
    /// the read side of the `past`/`kv_len` invariant `set_past` maintains.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn current_kv_len(&self) -> usize {
        match self.runner {
            Some(_) => self.runner_len(),
            None => self.kv_len,
        }
    }

    /// Drop the KV for everything past `target`, reusing the shared prefix a
    /// diverging prompt still has in common. The state owns its length, so it is
    /// not told `current_len` from outside.
    ///
    /// No production caller today: the composite pipeline's prefix-reuse
    /// component was retired, and the generic workflow has not yet declared a
    /// rollback capability. Kept as the tested primitive that a future rollback
    /// step will drive.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn rewind_kv(&mut self, target: usize) -> anyhow::Result<bool> {
        self.truncate_past(self.current_kv_len(), target)
    }

    /// Whether the active runner can select the greedy token internally via
    /// [`DecodeBackend::decode_argmax`] without materializing host logits. Only
    /// the shared-buffer past/present runner supports this today; the check is
    /// side-effect-free so callers can decide before consuming any input.
    pub(crate) fn runner_supports_argmax(&self) -> bool {
        self.runner
            .as_ref()
            .is_some_and(DecodeRunner::supports_argmax)
    }

    pub(crate) fn runner_supports_sampled(&self) -> bool {
        self.runner
            .as_ref()
            .is_some_and(DecodeRunner::supports_sampled)
    }

    /// Drop the KV for everything past `target_len`, so a prompt that diverges
    /// from the retained context can still reuse the part it shares.
    ///
    /// Returns `false` when the state cannot be truncated soundly, which is a
    /// normal outcome, not an error: the caller recomputes instead.
    ///
    /// A pipeline component's past is an opaque per-graph tensor with no
    /// declared sequence axis, so the axis is identified by extent — the one
    /// dimension equal to the current KV length. When more than one axis
    /// matches, the choice is a guess, and guessing wrong silently corrupts
    /// attention, so this refuses instead.
    /// A bare state holding only `past`, for testing truncation mechanics.
    #[cfg(test)]
    pub(crate) fn for_test_with_past(past: HashMap<String, Value>) -> Self {
        Self {
            use_kv: true,
            past,
            kv_len: 0,
            present_to_past: HashMap::new(),
            kv_inputs: Vec::new(),
            io: ResolvedIo::default(),
            loop_state: HashMap::new(),
            positions: None,
            next_positions: None,
            sliding_window: None,
            sink_tokens: 0,
            retained_kv_len: 0,
            runner: None,
            test_runner_marker: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test_windowed(sliding_window: usize, retained_kv_len: usize) -> Self {
        Self {
            use_kv: true,
            past: HashMap::new(),
            kv_len: 0,
            present_to_past: HashMap::new(),
            kv_inputs: Vec::new(),
            io: ResolvedIo::default(),
            loop_state: HashMap::new(),
            positions: None,
            next_positions: None,
            sliding_window: Some(sliding_window),
            sink_tokens: 0,
            retained_kv_len,
            runner: None,
            test_runner_marker: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test_runner_backed() -> Self {
        Self {
            use_kv: true,
            past: HashMap::new(),
            kv_len: 0,
            present_to_past: HashMap::new(),
            kv_inputs: Vec::new(),
            io: ResolvedIo::default(),
            loop_state: HashMap::new(),
            positions: None,
            next_positions: None,
            sliding_window: None,
            sink_tokens: 0,
            retained_kv_len: 0,
            runner: None,
            test_runner_marker: true,
        }
    }

    /// Borrow the active native runner iff it carries recurrent (GDN SSM /
    /// conv1d) state, so the speculative loop can snapshot/commit that state
    /// around a verify window. `None` for every non-native or pure-dense target,
    /// keeping the commit path inert elsewhere.
    #[cfg(feature = "native-backend")]
    pub(crate) fn native_recurrent_runner_mut(
        &mut self,
    ) -> Option<&mut crate::native_decode::NativeDecodeSession> {
        self.runner
            .as_mut()
            .and_then(DecodeRunner::native_recurrent_mut)
    }

    pub(crate) fn snapshot_fixed_loop_state(&self) -> anyhow::Result<FixedLoopStateSnapshot> {
        let mut values = HashMap::with_capacity(self.loop_state.len());
        for (name, value) in &self.loop_state {
            values.insert(name.clone(), clone_value(value)?);
        }
        Ok(FixedLoopStateSnapshot { values })
    }

    pub(crate) fn restore_fixed_loop_state(
        &mut self,
        snapshot: &FixedLoopStateSnapshot,
    ) -> anyhow::Result<()> {
        let mut values = HashMap::with_capacity(snapshot.values.len());
        for (name, value) in &snapshot.values {
            values.insert(name.clone(), clone_value(value)?);
        }
        self.loop_state = values;
        Ok(())
    }

    /// Rewind a runner while restoring fixed bindings from an atomic-turn
    /// baseline. The ordinary public rewind refuses this because it cannot
    /// reconstruct the erased bindings; the transaction holds that snapshot.
    pub(crate) fn rewind_runner_to_fixed_baseline(
        &mut self,
        target_len: usize,
        snapshot: &FixedLoopStateSnapshot,
    ) -> anyhow::Result<()> {
        let current = std::mem::take(&mut self.loop_state);
        let rewind = self.rewind_runner(target_len);
        if let Err(error) = rewind {
            self.loop_state = current;
            return Err(error);
        }
        self.restore_fixed_loop_state(snapshot)
    }

    /// Capture the mutable decoder bindings that a position-only KV rewind
    /// cannot reconstruct. This is performed at turn admission, before the
    /// first decode/prefill mutation.
    pub(crate) fn snapshot_turn_baseline(
        &mut self,
        kv_token_count: usize,
    ) -> anyhow::Result<DecodeTurnBaseline> {
        let fixed_loop_state = self.snapshot_fixed_loop_state()?;
        #[cfg(not(feature = "native-backend"))]
        let _ = kv_token_count;
        #[cfg(feature = "native-backend")]
        let recurrent = self
            .native_recurrent_runner_mut()
            .filter(|_| kv_token_count > 0)
            .map(|runner| {
                runner.snapshot_recurrent_state().with_context(|| {
                    "cannot admit atomic turn: native recurrent state cannot be snapshotted; \
                     expose a snapshot/restore implementation for this decoder before mutation"
                })
            })
            .transpose()?;
        Ok(DecodeTurnBaseline {
            fixed_loop_state,
            next_positions: self.next_positions.clone(),
            #[cfg(feature = "native-backend")]
            recurrent,
        })
    }

    /// Restore an admitted turn's non-KV decode state after its KV sequence has
    /// been rewound to `target_len`.
    pub(crate) fn restore_turn_baseline(
        &mut self,
        target_len: usize,
        baseline: &DecodeTurnBaseline,
    ) -> anyhow::Result<()> {
        #[cfg(feature = "native-backend")]
        if let Some(snapshot) = &baseline.recurrent {
            let current = std::mem::take(&mut self.loop_state);
            let restored = self
                .native_recurrent_runner_mut()
                .context(
                    "cannot abort atomic turn: the native state snapshot participant disappeared",
                )
                .and_then(|runner| runner.restore_state_snapshot_at(snapshot, target_len));
            if let Err(error) = restored {
                self.loop_state = current;
                return Err(error);
            }
            self.restore_fixed_loop_state(&baseline.fixed_loop_state)?;
            self.next_positions = baseline.next_positions.clone();
            return Ok(());
        }
        if self.has_runner() {
            self.rewind_runner_to_fixed_baseline(target_len, &baseline.fixed_loop_state)?;
        } else {
            self.restore_fixed_loop_state(&baseline.fixed_loop_state)?;
        }
        self.next_positions = baseline.next_positions.clone();
        Ok(())
    }

    /// Length-aware primitive behind [`rewind_kv`](Self::rewind_kv). Private:
    /// production callers go through `rewind_kv`, which passes
    /// `self.current_kv_len()` so `current_len` can never disagree with the
    /// tracked length. On every successful outcome `self.kv_len` is updated in
    /// lockstep with `self.past`, so the two cannot drift apart.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn truncate_past(
        &mut self,
        current_len: usize,
        target_len: usize,
    ) -> anyhow::Result<bool> {
        if !self.use_kv || target_len > current_len {
            return Ok(false);
        }
        if target_len == current_len {
            self.kv_len = target_len;
            return Ok(true);
        }
        // Fixed loop-carried state advances with the sequence but exposes no
        // position to rewind to; `rewind_runner` refuses this for the same
        // reason.
        if !self.loop_state.is_empty() || self.runner.is_some() {
            return Ok(false);
        }
        let mut truncated = HashMap::with_capacity(self.past.len());
        for (name, value) in &self.past {
            let Some(axis) = sole_axis_with_extent(value.shape(), current_len) else {
                return Ok(false);
            };
            truncated.insert(name.clone(), slice_value_axis(value, axis, 0, target_len)?);
        }
        self.past = truncated;
        self.kv_len = target_len;
        // Positions are rebuilt from the absolute past length on the next step;
        // a carried value would describe tokens that no longer exist.
        self.next_positions = None;
        Ok(true)
    }

    pub(crate) fn rewind_runner(&mut self, target_len: usize) -> anyhow::Result<()> {
        if target_len != 0 && !self.loop_state.is_empty() {
            anyhow::bail!(
                "cannot rewind fixed loop-carried decoder state to token {target_len}; reset to zero and replay the prefix instead"
            );
        }
        match &mut self.runner {
            Some(DecodeRunner::StaticCache(session)) => session.rewind(target_len)?,
            Some(DecodeRunner::PastPresent(session)) => session.rewind(target_len)?,
            #[cfg(feature = "native-backend")]
            Some(DecodeRunner::Native(session)) => session.rewind(target_len)?,
            None => {
                self.past.clear();
                self.kv_len = 0;
            }
        }
        if target_len == 0 {
            self.loop_state.clear();
            self.next_positions = None;
        }
        Ok(())
    }

    /// Whether this state's runner can hand off its KV cache as owned host
    /// tensors (export/import) — true only for a `PastPresent` runner in
    /// [`DecodeKvMode::ZeroCopyRebind`]. Shared-buffer / static-cache runners own
    /// fixed device buffers that are not portable across sessions, so the
    /// connector cannot extract or inject their KV.
    pub(crate) fn runner_supports_kv_handoff(&self) -> bool {
        matches!(
            &self.runner,
            Some(DecodeRunner::PastPresent(session))
                if session.mode() == DecodeKvMode::ZeroCopyRebind
        )
    }

    pub(crate) fn runner_prefix_bytes(&self, len: usize) -> anyhow::Result<u64> {
        match &self.runner {
            Some(DecodeRunner::PastPresent(session)) => Ok(session.kv_prefix_bytes(len)?),
            _ => anyhow::bail!("this decoder runner cannot export a portable KV prefix"),
        }
    }

    pub(crate) fn export_runner_prefix(&self, len: usize) -> anyhow::Result<Vec<(String, Value)>> {
        match &self.runner {
            Some(DecodeRunner::PastPresent(session)) => Ok(session.export_kv_prefix(len)?),
            _ => anyhow::bail!("this decoder runner cannot export a portable KV prefix"),
        }
    }

    /// Export the runner's current KV as owned `(past_key_values.* name, Value)`
    /// pairs covering `[0, runner_len())`. Only valid when
    /// [`runner_supports_kv_handoff`](Self::runner_supports_kv_handoff) is true.
    pub(crate) fn export_runner_kv(&self) -> anyhow::Result<Vec<(String, Value)>> {
        match &self.runner {
            Some(DecodeRunner::PastPresent(session)) => Ok(session.export_kv()?),
            _ => anyhow::bail!("no ZeroCopyRebind PastPresent runner to export KV from"),
        }
    }

    /// Replace the runner's KV with `kv` (covering `len` tokens) so the next
    /// decode step continues from `len` tokens of context. Only valid when
    /// [`runner_supports_kv_handoff`](Self::runner_supports_kv_handoff) is true.
    pub(crate) fn import_runner_kv(
        &mut self,
        len: usize,
        kv: Vec<(String, Value)>,
    ) -> anyhow::Result<()> {
        match &mut self.runner {
            Some(DecodeRunner::PastPresent(session)) => {
                session.import_kv(len, kv)?;
                Ok(())
            }
            _ => anyhow::bail!("no ZeroCopyRebind PastPresent runner to import KV into"),
        }
    }

    pub(crate) fn apply_window_after_step(
        &mut self,
        session: &Session,
        _absolute_total_len: usize,
        present_len: usize,
    ) -> anyhow::Result<()> {
        let Some(window_size) = self.sliding_window else {
            return Ok(());
        };
        let sink = self.sink_tokens.min(present_len);
        let window_start = present_len.saturating_sub(window_size);
        // The sink prefix and the window cover the whole present buffer: keep it.
        if window_start <= sink {
            self.retained_kv_len = present_len;
            return Ok(());
        }
        let window_len = present_len - window_start;
        for input_name in &self.kv_inputs {
            let info = session
                .inputs()
                .iter()
                .find(|info| info.name == *input_name)
                .with_context(|| format!("missing KV input metadata for '{input_name}'"))?;
            let seq_axis = info
                .shape
                .len()
                .checked_sub(2)
                .context("KV input rank must be at least 2")?;
            let value = self
                .past
                .get(input_name)
                .with_context(|| format!("missing cached KV tensor for '{input_name}'"))?;
            let trimmed = if sink == 0 {
                slice_value_axis(value, seq_axis, window_start, window_len)?
            } else {
                // StreamingLLM: pin sink rows, then the trailing window rows.
                let head = slice_value_axis(value, seq_axis, 0, sink)?;
                let tail = slice_value_axis(value, seq_axis, window_start, window_len)?;
                concat_value_axis(&head, &tail, seq_axis)?
            };
            self.past.insert(input_name.clone(), trimmed);
        }
        self.retained_kv_len = sink + window_len;
        Ok(())
    }

    pub(crate) fn rewind_windowed(
        &mut self,
        absolute_current_len: usize,
        target_len: usize,
    ) -> anyhow::Result<()> {
        let window_size = self
            .sliding_window
            .context("windowed rewind requires sliding-window state")?;

        if self.sink_tokens == 0 {
            let retained_start = absolute_current_len.saturating_sub(self.retained_kv_len);
            if target_len < retained_start {
                anyhow::bail!(
                    "cannot rewind sliding-window KV to absolute position {target_len}; positions before {retained_start} were evicted"
                );
            }
            let target_retained_len = target_len - retained_start;
            if target_retained_len < self.retained_kv_len {
                for value in self.past.values_mut() {
                    let seq_axis = value
                        .shape()
                        .len()
                        .checked_sub(2)
                        .context("KV tensor rank must be at least 2")?;
                    *value = slice_value_axis(value, seq_axis, 0, target_retained_len)?;
                }
            }
            self.retained_kv_len = target_retained_len.min(window_size);
            self.kv_len = target_len;
            return Ok(());
        }

        // Sink-aware layout: the buffer holds `sink` pinned rows followed by the
        // window rows, so the absolute retained set is `[0, sink) ∪ [ws, len)`.
        let sink = self.sink_tokens.min(self.retained_kv_len);
        let window_len = self.retained_kv_len - sink;
        let window_abs_start = absolute_current_len.saturating_sub(window_len);
        let new_retained = if target_len >= window_abs_start {
            sink + (target_len - window_abs_start)
        } else if target_len <= sink {
            target_len
        } else {
            anyhow::bail!(
                "cannot rewind sliding-window KV to absolute position {target_len}; positions in the evicted gap [{sink}, {window_abs_start}) are unavailable"
            );
        };
        if new_retained < self.retained_kv_len {
            for value in self.past.values_mut() {
                let seq_axis = value
                    .shape()
                    .len()
                    .checked_sub(2)
                    .context("KV tensor rank must be at least 2")?;
                *value = slice_value_axis(value, seq_axis, 0, new_retained)?;
            }
        }
        self.retained_kv_len = new_retained;
        self.kv_len = target_len;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    /// Truncation is what lets a forked or edited conversation keep the head it
    /// still shares, and a wrong slice silently corrupts attention rather than
    /// failing, so the mechanics are pinned directly here.
    mod truncate_past_tests {
        use super::super::DecodeState;
        use onnx_genai_model_io::Value;
        use std::collections::HashMap;

        /// A state holding one `[1, 2, seq, 2]` past tensor whose elements count up,
        /// so a slice along the wrong axis is visible in the values.
        fn state_with_past(seq: usize) -> DecodeState {
            let data: Vec<f32> = (0..(4 * seq)).map(|value| value as f32).collect();
            let mut past = HashMap::new();
            past.insert(
                "past_key_values.0.key".to_string(),
                Value::from_vec_f32(data, &[1, 2, seq as i64, 2]).expect("build a past tensor"),
            );
            DecodeState::for_test_with_past(past)
        }

        /// The whole point of making `past` private and pairing it with `kv_len`:
        /// the owned length can never describe a different number of tokens than
        /// the tensors physically hold. `set_past` writes both, `rewind_kv` moves
        /// both, and there is no way to touch one without the other.
        ///
        /// This is falsifiable: drop the `self.kv_len = target_len` write in
        /// `truncate_past` (or make `set_past` ignore its `kv_len` argument) and
        /// this goes red because `current_kv_len()` reports a length the sequence
        /// axis no longer matches.
        #[test]
        fn the_owned_kv_length_cannot_diverge_from_the_past_tensors() {
            let data: Vec<f32> = (0..12).map(|value| value as f32).collect();
            let mut past = HashMap::new();
            past.insert(
                "past_key_values.0.key".to_string(),
                Value::from_vec_f32(data, &[1, 2, 3, 2]).expect("build a past tensor"),
            );
            let mut state = DecodeState::for_test_with_past(HashMap::new());

            // A write sets the length alongside the tensors.
            state.set_past(past, 3);
            assert_eq!(state.current_kv_len(), 3);
            assert_eq!(
                state.past()["past_key_values.0.key"].shape()[2],
                3,
                "the reported length must match the sequence axis extent"
            );

            // A rewind moves both in lockstep.
            assert!(state.rewind_kv(2).expect("rewind succeeds"));
            assert_eq!(state.current_kv_len(), 2);
            assert_eq!(
                state.past()["past_key_values.0.key"].shape()[2],
                2,
                "after a rewind the length must still match the sequence axis extent"
            );
        }

        #[test]
        fn truncating_keeps_the_leading_positions_of_the_sequence_axis() {
            let mut state = state_with_past(3);
            assert!(state.truncate_past(3, 2).expect("truncation succeeds"));

            let kept = &state.past()["past_key_values.0.key"];
            assert_eq!(
                kept.shape(),
                &[1, 2, 2, 2],
                "only the sequence axis shrinks"
            );
            assert_eq!(
                kept.to_vec_f32().expect("read the truncated tensor"),
                // Head 0 keeps positions 0-1 (0,1,2,3); head 1 keeps its own
                // positions 0-1 (6,7,8,9). Slicing the wrong axis would not produce
                // this.
                vec![0.0, 1.0, 2.0, 3.0, 6.0, 7.0, 8.0, 9.0]
            );
        }

        #[test]
        fn truncating_to_the_current_length_is_a_no_op() {
            let mut state = state_with_past(3);
            assert!(state.truncate_past(3, 3).expect("no-op succeeds"));
            assert_eq!(state.past()["past_key_values.0.key"].shape(), &[1, 2, 3, 2]);
        }

        #[test]
        fn an_ambiguous_sequence_axis_declines_rather_than_guesses() {
            // [1, 3, 3, 2]: both the head axis and the sequence axis are 3, so
            // "the axis whose extent is the KV length" has two answers. Picking
            // either would silently scramble attention.
            let data: Vec<f32> = (0..18).map(|value| value as f32).collect();
            let mut past = HashMap::new();
            past.insert(
                "past_key_values.0.key".to_string(),
                Value::from_vec_f32(data, &[1, 3, 3, 2]).expect("build a past tensor"),
            );
            let mut state = DecodeState::for_test_with_past(past);

            assert!(
                !state
                    .truncate_past(3, 2)
                    .expect("declining is not an error"),
                "an ambiguous axis must decline"
            );
            assert_eq!(
                state.past()["past_key_values.0.key"].shape(),
                &[1, 3, 3, 2],
                "a declined truncation must leave the KV untouched"
            );
        }

        #[test]
        fn fixed_loop_carried_state_cannot_be_truncated() {
            let mut state = state_with_past(3);
            state.loop_state.insert(
                "state".to_string(),
                Value::from_slice_f32(&[1.0], &[1]).unwrap(),
            );
            assert!(
                !state
                    .truncate_past(3, 2)
                    .expect("declining is not an error")
            );
        }

        #[test]
        fn atomic_baseline_restores_fixed_loop_state_after_a_mutation() {
            let mut state = state_with_past(3);
            state.loop_state.insert(
                "recurrent".to_string(),
                Value::from_slice_f32(&[1.0, 2.0], &[2]).unwrap(),
            );
            state.next_positions = Some(vec![3]);
            let baseline = state
                .snapshot_turn_baseline(3)
                .expect("the fixed-state participant snapshots at admission");

            state.loop_state.insert(
                "recurrent".to_string(),
                Value::from_slice_f32(&[9.0, 9.0], &[2]).unwrap(),
            );
            state.loop_state.insert(
                "newer".to_string(),
                Value::from_slice_f32(&[3.0], &[1]).unwrap(),
            );
            state.next_positions = Some(vec![9]);
            state
                .restore_turn_baseline(3, &baseline)
                .expect("an abort restores the admitted fixed-state baseline");

            assert_eq!(state.loop_state.len(), 1);
            assert_eq!(
                state.loop_state["recurrent"].to_vec_f32().unwrap(),
                vec![1.0, 2.0]
            );
            assert_eq!(state.next_positions, Some(vec![3]));
        }

        #[test]
        fn a_state_without_kv_declines() {
            let mut state = state_with_past(3);
            state.use_kv = false;
            assert!(
                !state
                    .truncate_past(3, 2)
                    .expect("declining is not an error")
            );
        }

        #[test]
        fn the_sole_matching_axis_is_found_and_ambiguity_is_rejected() {
            assert_eq!(
                crate::decode::values::sole_axis_with_extent(&[1, 2, 5, 4], 5),
                Some(2)
            );
            assert_eq!(
                crate::decode::values::sole_axis_with_extent(&[1, 5, 5, 4], 5),
                None
            );
            assert_eq!(
                crate::decode::values::sole_axis_with_extent(&[1, 2, 3], 9),
                None
            );
        }
    }
}
