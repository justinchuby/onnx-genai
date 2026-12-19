//! A separately placed prefill executor for a fresh fixed-state request.
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A named member of a group sharing primary and alternate executors.
#[derive(Clone, Debug)]
pub struct PrefillParticipant {
    pub model: String,
    pub load: Arc<PrefillLoad>,
    pub estimate: Option<PrefillCost>,
    /// Sorted, distinct calibrated lengths. Empty for unguarded participants.
    pub decode_guard_rows: Vec<NonZeroUsize>,
    /// Opt into request-level overlap detection with a bounded arrival window.
    pub peer_wait_us: Option<std::num::NonZeroU16>,
}

/// One warm prefill measurement including the state handoff.
#[derive(Clone, Copy, Debug)]
pub struct PrefillCost {
    pub rows: NonZeroUsize,
    pub ns: std::num::NonZeroU64,
}
impl PrefillCost {
    // Throughput extrapolation is only a filter for starting a live
    // trial. Keep measurements for different lengths strictly separate.
    fn estimate_ns(self, rows: usize) -> u64 {
        let ns = (u128::from(self.ns.get()) * rows as u128).div_ceil(self.rows.get() as u128);
        ns.min(u128::from(u64::MAX)) as u64
    }
}

/// In-flight forwards on shared devices. No tensors cross owner threads.
#[derive(Default, Debug)]
pub struct PrefillLoad {
    prompt: AtomicUsize,
    token: AtomicUsize,
    host: AtomicUsize,
    peers: std::sync::Mutex<usize>,
    arrival: std::sync::Condvar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pressure {
    Idle,
    Decode,
    Prefill,
}

pub(super) struct Active<'a>(&'a AtomicUsize);
impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl PrefillParticipant {
    // Sample peer activity before announcing our own forward. The slot
    // covers both full Host prefill and Host prefixes on the same device.
    pub(super) fn guard_slot(&self, rows: usize) -> Option<Active<'_>> {
        let group = &self.load;
        let overlap = self
            .decode_guard_rows
            .binary_search_by_key(&rows, |r| r.get())
            .is_ok()
            && group.host.load(Ordering::Relaxed) == 0
            && self.peer_wait_us.map_or_else(
                || group.token.load(Ordering::Relaxed) > 0,
                |us| group.wait_for_peer(us),
            );
        overlap.then(|| group.try_host()).flatten()
    }
}

impl PrefillLoad {
    /// Mark a peer token forward for the lifetime of an external replay step.
    pub fn decode_forward(&self) -> impl Drop + '_ {
        self.enter(1, false)
    }

    /// Announce an independent primary request until completion or cancellation.
    /// Scoped to the catalog. No lock spans a forward or a token callback.
    pub fn primary_request(self: &Arc<Self>) -> impl Drop + use<> {
        struct Request(Arc<PrefillLoad>);
        impl Drop for Request {
            fn drop(&mut self) {
                *self.0.peers.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
            }
        }
        *self.peers.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        self.arrival.notify_all();
        Request(self.clone())
    }

    /// Include the wait in time to first token, even for isolated requests.
    pub fn wait_for_peer(&self, us: std::num::NonZeroU16) -> bool {
        let peers = self.peers.lock().unwrap_or_else(|e| e.into_inner());
        let (peers, _) = self
            .arrival
            .wait_timeout_while(
                peers,
                std::time::Duration::from_micros(u64::from(us.get())),
                |count| *count == 0 && self.pressure() == Pressure::Idle,
            )
            .unwrap_or_else(|e| e.into_inner());
        *peers > 0 || self.pressure() != Pressure::Idle
    }

    fn pressure(&self) -> Pressure {
        if self.prompt.load(Ordering::Relaxed) > 0 {
            Pressure::Prefill
        } else if self.token.load(Ordering::Relaxed) > 0 {
            Pressure::Decode
        } else {
            Pressure::Idle
        }
    }
    pub(super) fn enter(&self, rows: usize, host: bool) -> Active<'_> {
        let counter = if host {
            &self.host
        } else if rows > 1 {
            &self.prompt
        } else {
            &self.token
        };
        counter.fetch_add(1, Ordering::Relaxed);
        Active(counter)
    }
    // Fixed Host work can still start while an adaptive call is running.
    fn try_host(&self) -> Option<Active<'_>> {
        self.host
            .compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed)
            .ok()
            .map(|_| Active(&self.host))
    }
}

#[derive(Debug, Clone)]
pub struct HostPrefill {
    pub placement: Arc<dyn HostPlacement>,
    /// Minimum number of prompt rows needed to use the Host executor.
    pub min_tokens: NonZeroUsize,
    /// Representative prompt for startup warmup. Explicit guard lengths
    /// take precedence. No synthetic state is handed to the primary.
    pub warmup_rows: Option<NonZeroUsize>,
    /// Compare successful live forwards of equal row count and output mode.
    pub calibrate: bool,
}

pub(super) struct Worker {
    session: NativeDecodeSession,
    min_tokens: NonZeroUsize,
    warmup_rows: Option<NonZeroUsize>,
    calibration: Option<Calibration>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Output {
    Greedy,
    LastLogits,
    AllLogits,
    Pipeline { busy: bool, last_logits: bool },
}

#[derive(Default)]
pub(crate) struct Calibration {
    // Keep a fixed per-worker footprint even with adversarial prompt lengths.
    entries: [Option<Trial>; 16],
    replace: usize,
}

impl Calibration {
    // Several owners can execute the same trial concurrently. Record only
    // the first reservation, even if another owner finishes sooner. Evicted
    // trials and aborted invocations cannot advance a replacement trial.
    pub(crate) fn finish(&mut self, ticket: &Arc<()>, ns: u64) {
        let weak = Arc::downgrade(ticket);
        if let Some(trial) = self
            .entries
            .iter_mut()
            .flatten()
            .find(|t| t.reservation.ptr_eq(&weak))
        {
            trial.observe(ns);
        }
    }
    pub(crate) fn trial(&mut self, rows: usize, output: Output) -> &mut Trial {
        self.under_load(rows, output, Pressure::Idle)
    }
    fn under_load(&mut self, rows: usize, output: Output, pressure: Pressure) -> &mut Trial {
        let index = self
            .entries
            .iter()
            .position(|entry| {
                entry
                    .as_ref()
                    .is_some_and(|t| (t.rows, t.output, t.pressure) == (rows, output, pressure))
            })
            .unwrap_or_else(|| {
                let index = self.replace;
                self.replace = (self.replace + 1) % self.entries.len();
                self.entries[index] = None;
                index
            });
        self.entries[index].get_or_insert(Trial {
            rows,
            output,
            pressure,
            screen: Screen::default(),
            calls: 0,
            samples: [[0; 3]; 2],
            selected_host: None,
            reservation: Default::default(),
        })
    }
}

pub(crate) struct Trial {
    rows: usize,
    output: Output,
    pressure: Pressure,
    screen: Screen,
    calls: usize,
    samples: [[u64; 3]; 2],
    selected_host: Option<bool>,
    reservation: std::sync::Weak<()>,
}

fn wins(primary_ns: u64, host_ns: u64) -> bool {
    u128::from(host_ns) * 100 < u128::from(primary_ns) * 95
}

// Ignore first use. Recheck the median of each successive group of three
// primary calls so a sustained slowdown can release the live A/B trial.
#[derive(Default)]
struct Screen {
    warmed: bool,
    samples: [u64; 3],
    count: usize,
    released: bool,
}
impl Screen {
    fn record(&mut self, ns: u64, expected: u64) -> Option<u64> {
        if !self.warmed {
            self.warmed = true;
            return None;
        }
        self.samples[self.count] = ns;
        self.count += 1;
        if self.count != 3 {
            return None;
        }
        self.count = 0;
        self.samples.sort_unstable();
        let median = self.samples[1];
        self.released = wins(median, expected);
        Some(median)
    }
}

impl Trial {
    pub(crate) fn reserve(&mut self) -> Option<Arc<()>> {
        if self.selected_host.is_some() || self.reservation.upgrade().is_some() {
            return None;
        }
        let ticket = Arc::new(());
        self.reservation = Arc::downgrade(&ticket);
        Some(ticket)
    }
    pub(crate) fn host(&self) -> bool {
        self.selected_host.unwrap_or(self.calls % 2 == 1)
    }

    pub(crate) fn observe(&mut self, elapsed_ns: u64) {
        if self.selected_host.is_some() {
            return;
        }
        // Start on the primary decoder. Exclude one cold call from each path.
        if self.calls >= 2 {
            self.samples[self.calls % 2][self.calls / 2 - 1] = elapsed_ns;
        }
        self.calls += 1;
        if self.calls == 8 {
            let [primary_ns, host_ns] = self.samples.map(|mut values| {
                values.sort_unstable();
                values[1]
            });
            // Favor the primary session when savings are smaller than jitter.
            let use_host = wins(primary_ns, host_ns);
            self.selected_host = Some(use_host);
            if let Output::Pipeline { busy, last_logits } = self.output {
                tracing::info!(
                    rows = self.rows,
                    busy,
                    last_logits,
                    primary_ns,
                    split_ns = host_ns,
                    split = use_host,
                    "layer pipeline calibration"
                );
            } else {
                tracing::info!(rows=self.rows, output=?self.output,pressure=?self.pressure, primary_ns,host_ns,use_host,"prefill calibration");
            }
        }
    }
}

impl NativeDecodeSession {
    /// Freeze the admitted placement for sibling decoders. Mutable KV, the
    /// allocator loan, and per-worker prefill measurements stay independent.
    pub(crate) fn sibling_prefill_policy(&self) -> anyhow::Result<Option<HostPrefill>> {
        self.prefill_worker
            .as_ref()
            .map(|worker| {
                Ok(HostPrefill {
                    placement: worker
                        .session
                        .placement_run
                        .as_ref()
                        .context("split prefill has no reusable Host placement")?
                        .worker_policy(),
                    min_tokens: worker.min_tokens,
                    warmup_rows: worker.warmup_rows,
                    calibrate: worker.calibration.is_some(),
                })
            })
            .transpose()
    }

    pub(crate) fn install_host_prefill(
        &mut self,
        mut session: Self,
        policy: &HostPrefill,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.prefill_worker.is_none() && session.prefill_worker.is_none(),
            "split prefill needs two independent executors without nested workers"
        );
        session.share_fixed_prefix_outputs_with(self)?;
        self.prefill_worker = Some(Box::new(Worker {
            session,
            min_tokens: policy.min_tokens,
            warmup_rows: policy.warmup_rows,
            calibration: policy.calibrate.then(Calibration::default),
        }));
        Ok(())
    }

    /// Exercise the calibrated alternate directly. Startup has no peer
    /// pressure and must never hand a synthetic prefix to the live decoder.
    pub(crate) fn warmup_prefill_routes(
        &mut self,
        mut make_tokens: impl FnMut(usize) -> Vec<TokenId>,
    ) -> anyhow::Result<()> {
        if let Some(peer) = self.prefill_load.clone()
            && !peer.decode_guard_rows.is_empty()
        {
            for rows in &peer.decode_guard_rows {
                self.warmup_prefill_shape(rows.get(), &mut make_tokens)?;
            }
        } else if let Some(worker) = &self.prefill_worker
            && let Some(rows) = worker.warmup_rows
            && rows >= worker.min_tokens
        {
            self.warmup_prefill_shape(rows.get(), make_tokens)?;
        }
        Ok(())
    }

    fn warmup_prefill_shape(
        &mut self,
        rows: usize,
        make_tokens: impl FnOnce(usize) -> Vec<TokenId>,
    ) -> anyhow::Result<()> {
        self.check_fixed_attention_context(0, rows)?;
        if self.fixed_pipeline.is_some() {
            // Exercise the measured shape without announcing a synthetic
            // peer to other models. Restore the guard before propagating errors.
            self.reset()?;
            let tokens = make_tokens(rows);
            let prior = self
                .fixed_pipeline_counts()
                .context("missing fixed pipeline counters")?;
            let participant = self.prefill_load.take();
            let result = self.decode_argmax(&tokens, 0);
            self.prefill_load = participant;
            self.reset()
                .context("reset KV after guarded pipeline warmup")?;
            result.context("warm guarded prefix. Check the calibrated cut and prompt shape")?;
            anyhow::ensure!(
                self.fixed_pipeline_counts()
                    .is_some_and(|after| after[1] > prior[1]),
                "guarded pipeline warmup missed the prefix. Check fixed KV aliasing and prefill chunk size"
            );
            tracing::info!(rows, "warmed guarded prefill pipeline");
            return Ok(());
        }
        let worker = self.prefill_worker.as_mut().context(
            "prefill warmup requires a Host prefill executor. Reload the calibrated placement",
        )?;
        let source = &mut worker.session;
        let started = std::time::Instant::now();
        source.reset()?;
        source.prefill_chunk_size = self.prefill_chunk_size;
        let tokens = make_tokens(rows);
        let result = source.decode_argmax(&tokens, 0);
        source
            .reset()
            .context("reset Host state after prefill warmup")?;
        match result {
            Ok(_) => tracing::info!(
                rows,
                elapsed_ms = started.elapsed().as_millis() as u64,
                "warmed Host prefill executor"
            ),
            Err(error) => {
                tracing::warn!(rows, error = %error, "prefill warmup failed. Check the Host placement and prompt shape before serving requests")
            }
        }
        Ok(())
    }

    pub(super) fn route_prefill(&self, rows: usize) -> bool {
        self.prefill_worker.as_ref().is_some_and(|worker| {
            self.current_len == 0
                && rows >= worker.min_tokens.get()
                && !self.has_request_static_inputs()
                && self.conditioning_identity.is_none()
        })
    }

    pub(super) fn run_prefill<T>(
        &mut self,
        rows: usize,
        mode: Output,
        forward: impl FnOnce(&mut Self) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        // Detach while forwarding so a trial on the primary decoder cannot
        // recursively enter the same placement policy.
        struct Loan<'a> {
            target: &'a mut NativeDecodeSession,
            worker: Option<Box<Worker>>,
            moved_progress: bool,
        }
        impl Drop for Loan<'_> {
            fn drop(&mut self) {
                if let Some(mut worker) = self.worker.take() {
                    if self.moved_progress {
                        self.target.prefill_progress = worker.session.prefill_progress.take();
                    }
                    self.target.prefill_worker = Some(worker);
                }
            }
        }
        let mut loan = Loan {
            worker: self.prefill_worker.take(),
            target: self,
            moved_progress: false,
        };
        let worker = loan
            .worker
            .as_mut()
            .context("missing admitted prefill executor")?;
        let participant = loan.target.prefill_load.clone();
        let pressure = participant
            .as_ref()
            .map_or(Pressure::Idle, |p| p.load.pressure());
        let mut trial = worker
            .calibration
            .as_mut()
            .map(|c| c.under_load(rows, mode, pressure));
        // Only the first alternate call needs the structural check. A
        // rejected shape stays primary until this trial is evicted.
        if let Some(p) = &participant
            && let Some(t) = trial.as_deref_mut()
            && t.calls == 1
            && t.selected_host.is_none()
            && let Some(run) = worker.session.placement_run.as_ref()
            && !run.has_prefill_work(
                worker.session.compiled_graph(),
                NonZeroUsize::new(rows).context("adaptive prefill needs a nonempty prompt")?,
            )?
        {
            t.selected_host = Some(false);
            tracing::debug!(model=%p.model,rows,?pressure,"no admitted prefill work for this shape");
        }
        let mut host = trial.as_ref().is_none_or(|t| t.host());
        let _active = if let Some(p) = &participant {
            let group = &p.load;
            if !p.decode_guard_rows.is_empty() {
                let slot = p.guard_slot(rows);
                host = slot.is_some();
                tracing::debug!(rows, ?mode, ?pressure, host, model=%p.model, peer_wait_us=?p.peer_wait_us, "decode guard prefill");
                slot
            } else if trial.is_none() {
                Some(group.enter(rows, true))
            } else {
                let slot = host.then(|| group.try_host()).flatten();
                if (host && slot.is_none()) || (!host && group.host.load(Ordering::Relaxed) > 0) {
                    // A forced primary call cannot stand in for either
                    // half of the paired calibration.
                    trial = None;
                    host = false;
                }
                tracing::debug!(
                    rows,
                    ?mode,
                    ?pressure,
                    host,
                    model=%p.model,
                    forced = trial.is_none(),
                    "shared prefill route"
                );
                slot
            }
        } else {
            None
        };
        let start = std::time::Instant::now();
        let output = if host {
            // An interrupted forward can leave a partial prefix only on the
            // worker. Reset it before transferring the progress callback.
            let source = &mut worker.session;
            source.reset()?;
            source.prefill_chunk_size = loan.target.prefill_chunk_size;
            source.prefill_progress = loan.target.prefill_progress.take();
            loan.moved_progress = true;
            let output = forward(source).context("run Host prefill")?;
            anyhow::ensure!(
                source.current_len == rows,
                "Host prefill committed {} of {rows} rows",
                source.current_len
            );
            let begin = std::time::Instant::now();
            source.transfer_fixed_prefix_to(loan.target)?;
            tracing::info!(
                rows,
                handoff_us = begin.elapsed().as_micros() as u64,
                "transferred shared prefill state"
            );
            output
        } else {
            forward(loan.target)?
        };
        if let Some(trial) = trial {
            let elapsed = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            if let Some(p) = participant.as_ref()
                && let Some(cost) = p.estimate
                && matches!(mode, Output::Greedy | Output::LastLogits)
                && !trial.screen.released
            {
                let estimated_host_ns = cost.estimate_ns(rows);
                if let Some(primary_ns) = trial.screen.record(elapsed, estimated_host_ns) {
                    tracing::debug!(
                        model=%p.model,rows,?pressure,primary_ns,estimated_host_ns,
                        explore=trial.screen.released,
                        "prefill cost comparison"
                    );
                }
            } else {
                trial.observe(elapsed);
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_prefill_cost_screen_checks_sustained_slowdown() {
        let mut cost = PrefillCost {
            rows: NonZeroUsize::new(2).unwrap(),
            ns: std::num::NonZeroU64::new(95).unwrap(),
        };
        assert_eq!(cost.estimate_ns(1), 48);
        assert_eq!(cost.estimate_ns(2), 95);
        assert_eq!(cost.estimate_ns(4), 190);
        cost.ns = std::num::NonZeroU64::MAX;
        assert_eq!(cost.estimate_ns(usize::MAX), u64::MAX);
        let mut s = Screen::default();
        assert_eq!(s.record(u64::MAX, 95), None);
        for ns in [100, u64::MAX, 100] {
            s.record(ns, 95);
        }
        assert!(!s.released);
        assert_eq!(s.record(120, 95), None);
        assert_eq!(s.record(50, 95), None);
        assert_eq!(s.record(140, 95), Some(120));
        assert!(s.released);
    }

    #[test]
    fn split_prefill_load_separates_prompt_token_and_idle_trials() {
        let group = PrefillLoad::default();
        let mut c = Calibration::default();
        let mode = Output::Greedy;
        let token = group.enter(1, false);
        assert_eq!(group.pressure(), Pressure::Decode);
        let other = group.enter(1, false);
        drop(token);
        assert_eq!(group.pressure(), Pressure::Decode);
        let prompt = group.enter(2, false);
        assert_eq!(group.pressure(), Pressure::Prefill);
        for _ in 0..4 {
            let trial = c.under_load(2, mode, group.pressure());
            trial.observe(100);
            trial.observe(70);
        }
        assert!(c.under_load(2, mode, group.pressure()).host());
        drop(prompt);
        assert!(!c.under_load(2, mode, group.pressure()).host());
        drop(other);
        assert_eq!(group.pressure(), Pressure::Idle);
        assert!(!c.under_load(2, mode, group.pressure()).host());
    }

    #[test]
    fn split_prefill_warmup_keeps_synthetic_state_out_of_both_decoders() -> anyhow::Result<()> {
        let mut target = super::super::tests::fixed_test_decoder(8)?;
        let mut source = super::super::tests::fixed_test_decoder(8)?;
        target.fixed_prefix_identity = Some([42; 32]);
        source.fixed_prefix_identity = target.fixed_prefix_identity;
        target.prefill_worker = Some(Box::new(Worker {
            session: source,
            min_tokens: NonZeroUsize::new(2).unwrap(),
            warmup_rows: None,
            calibration: None,
        }));
        target.warmup_prefill_routes(|_| panic!("no warmup requested"))?;
        target.prefill_worker.as_mut().unwrap().warmup_rows = NonZeroUsize::MIN.into();
        target.warmup_prefill_routes(|_| panic!("below minimum"))?;
        target.prefill_worker.as_mut().unwrap().warmup_rows = NonZeroUsize::new(4);
        let mut fixed = vec![];
        target.warmup_prefill_routes(|rows| {
            fixed.push(rows);
            vec![7; rows]
        })?;
        assert_eq!(fixed, [4]);
        assert_eq!(target.current_len(), 0);
        assert_eq!(
            target
                .prefill_worker
                .as_ref()
                .unwrap()
                .session
                .current_len(),
            0
        );
        assert_eq!(target.decode_next_logits(&[1, 2], 0)?[0][0], 3.);
        target.reset()?;
        let load = Arc::new(PrefillLoad::default());
        target.prefill_load = Some(Arc::new(PrefillParticipant {
            model: "test".into(),
            load: load.clone(),
            estimate: None,
            peer_wait_us: None,
            decode_guard_rows: vec![NonZeroUsize::new(2).unwrap(), NonZeroUsize::new(3).unwrap()],
        }));
        let mut observed = vec![];
        target.warmup_prefill_routes(|rows| {
            observed.push(rows);
            vec![7; rows]
        })?;
        assert_eq!(observed, [2, 3]);
        assert_eq!(target.current_len(), 0);
        assert_eq!(
            target
                .prefill_worker
                .as_ref()
                .unwrap()
                .session
                .current_len(),
            0
        );
        assert_eq!(load.pressure(), Pressure::Idle);
        let peer = load.enter(1, false);
        assert_eq!(target.decode_next_logits(&[1, 2, 3], 0)?[0][0], 6.);
        drop(peer);
        assert_eq!(target.decode(&[4], 3)?[0][0], 10.);
        Ok(())
    }

    #[test]
    fn split_prefill_peer_window_tracks_overlapping_requests_until_last_drop() {
        let group = Arc::new(PrefillLoad::default());
        let other_catalog = PrefillLoad::default();
        let short = std::num::NonZeroU16::MIN;
        assert!(!group.wait_for_peer(short));
        let first = group.primary_request();
        let second = group.primary_request();
        assert!(group.wait_for_peer(short));
        assert!(!other_catalog.wait_for_peer(short));
        drop(first);
        assert!(group.wait_for_peer(short));
        drop(second);
        assert!(!group.wait_for_peer(short));
        let prompt = group.enter(2, false);
        assert!(group.wait_for_peer(short));
        drop(prompt);
        assert!(!group.wait_for_peer(short));
    }

    #[test]
    fn split_prefill_decode_guard_requires_a_peer_matching_rows_and_free_slot() -> anyhow::Result<()>
    {
        let mut target = super::super::tests::fixed_test_decoder(8)?;
        let mut source = super::super::tests::fixed_test_decoder(8)?;
        target.fixed_prefix_identity = Some([42; 32]);
        source.fixed_prefix_identity = target.fixed_prefix_identity;
        let group = Arc::new(PrefillLoad::default());
        target.prefill_load = Some(Arc::new(PrefillParticipant {
            model: "test".into(),
            load: group.clone(),
            estimate: None,
            peer_wait_us: None,
            decode_guard_rows: vec![NonZeroUsize::new(2).unwrap()],
        }));
        target.prefill_worker = Some(Box::new(Worker {
            session: source,
            min_tokens: NonZeroUsize::new(2).unwrap(),
            warmup_rows: None,
            calibration: None,
        }));
        let mut primary = |rows| {
            target.run_prefill(rows, Output::Greedy, |d| {
                assert!(d.prefill_load.is_some());
                Ok(())
            })
        };
        primary(2)?;
        let prompt = group.enter(8, false);
        primary(2)?;
        drop(prompt);
        let decode = group.enter(1, false);
        primary(3)?;
        let busy = group.try_host().unwrap();
        primary(2)?;
        drop(busy);
        let cancelled: anyhow::Result<()> = target.run_prefill(2, Output::Greedy, |d| {
            assert!(d.prefill_load.is_none() && group.try_host().is_none());
            anyhow::bail!("cancelled")
        });
        assert!(cancelled.is_err() && group.try_host().is_some());
        assert_eq!(target.decode_argmax(&[4, 5], 0)?, Some(0));
        drop(decode);
        assert_eq!(target.decode(&[2], 2)?[0][0], 11.);
        target.reset()?;
        Arc::make_mut(target.prefill_load.as_mut().unwrap()).peer_wait_us =
            Some(std::num::NonZeroU16::MIN);
        let peer = group.primary_request();
        let aborted: anyhow::Result<()> = target.run_prefill(2, Output::Greedy, |d| {
            assert!(d.prefill_load.is_none());
            anyhow::bail!("cancelled")
        });
        assert!(aborted.is_err());
        drop(peer);
        target.run_prefill(2, Output::Greedy, |d| {
            assert!(d.prefill_load.is_some());
            Ok(())
        })?;
        Ok(())
    }

    #[test]
    fn split_prefill_busy_host_and_cancellation_do_not_spend_a_trial() -> anyhow::Result<()> {
        let mut target = super::super::tests::fixed_test_decoder(8)?;
        let mut source = super::super::tests::fixed_test_decoder(8)?;
        target.fixed_prefix_identity = Some([42; 32]);
        source.fixed_prefix_identity = target.fixed_prefix_identity;
        let group = Arc::new(PrefillLoad::default());
        target.prefill_load = Some(Arc::new(PrefillParticipant {
            model: "test".into(),
            load: group.clone(),
            estimate: None,
            peer_wait_us: None,
            decode_guard_rows: vec![],
        }));
        let mut c = Calibration::default();
        let mode = Output::LastLogits;
        c.trial(2, mode).observe(1);
        target.prefill_worker = Some(Box::new(Worker {
            session: source,
            min_tokens: NonZeroUsize::MIN,
            warmup_rows: None,
            calibration: Some(c),
        }));
        let competing = group.try_host().unwrap();
        assert!(group.try_host().is_none());
        target.run_prefill(2, mode, |decoder| {
            assert!(decoder.prefill_load.is_some());
            Ok(())
        })?;
        drop(competing);
        let failed: anyhow::Result<()> = target.run_prefill(2, mode, |decoder| {
            assert!(decoder.prefill_load.is_none());
            assert!(group.try_host().is_none());
            anyhow::bail!("cancelled")
        });
        assert!(failed.is_err());
        assert!(group.try_host().is_some());
        assert_eq!(
            target
                .prefill_worker
                .as_mut()
                .unwrap()
                .calibration
                .as_mut()
                .unwrap()
                .trial(2, mode)
                .calls,
            1
        );
        let logits = target.decode_next_logits(&[3, 5], 0)?;
        assert_eq!(logits[0][0], 8.);
        assert_eq!(target.current_len(), 2);
        assert!(group.try_host().is_some());
        Ok(())
    }

    #[test]
    fn split_prefill_excludes_cold_calls_and_separates_shapes() {
        let mut calibration = Calibration::default();
        for (rows, host_ns, winner) in [(64, 94, true), (65, 95, false), (66, 102, false)] {
            let trial = calibration.trial(rows, Output::Greedy);
            for (i, sample) in [0, u64::MAX, 100, host_ns, 100, host_ns, u64::MAX, u64::MAX]
                .into_iter()
                .enumerate()
            {
                assert_eq!(trial.host(), i % 2 == 1);
                trial.observe(sample);
            }
            assert_eq!(trial.selected_host, Some(winner));
            trial.observe(0);
            assert_eq!(trial.host(), winner);
        }
        assert_eq!(calibration.trial(64, Output::LastLogits).calls, 0);
        assert!(calibration.trial(64, Output::Greedy).host());
        for rows in 100..116 {
            calibration.trial(rows, Output::Greedy).observe(5);
        }
        assert_eq!(calibration.trial(64, Output::Greedy).calls, 0);
    }

    #[test]
    fn fixed_pipeline_separates_contention_and_output_modes() {
        let mut cal = Calibration::default();
        for busy in [true, false] {
            let trial = cal.trial(
                1,
                Output::Pipeline {
                    busy,
                    last_logits: true,
                },
            );
            for _ in 0..4 {
                trial.observe(100);
                trial.observe(if busy { 75 } else { 125 });
            }
        }
        for busy in [true, false] {
            assert_eq!(
                cal.trial(
                    1,
                    Output::Pipeline {
                        busy,
                        last_logits: true
                    }
                )
                .selected_host,
                Some(busy)
            );
            assert_eq!(
                cal.trial(
                    1,
                    Output::Pipeline {
                        busy,
                        last_logits: false
                    }
                )
                .calls,
                0
            );
        }
    }

    #[test]
    fn split_prefill_retries_after_interruption_and_keeps_continuations_on_target()
    -> anyhow::Result<()> {
        let mut target = super::super::tests::fixed_test_decoder(8)?;
        let mut source = super::super::tests::fixed_test_decoder(8)?;
        target.fixed_prefix_identity = Some([42; 32]);
        source.fixed_prefix_identity = target.fixed_prefix_identity;
        target.prefill_worker = Some(Box::new(Worker {
            session: source,
            min_tokens: NonZeroUsize::new(2).unwrap(),
            warmup_rows: None,
            calibration: None,
        }));
        assert!(!target.route_prefill(1));
        assert!(target.route_prefill(2));
        let interrupted: anyhow::Result<()> = target.run_prefill(2, Output::LastLogits, |source| {
            source.decode(&[7], 0)?;
            anyhow::bail!("cancelled")
        });
        assert!(interrupted.is_err());
        assert_eq!(target.current_len(), 0);
        assert!(target.route_prefill(2));
        let result = target.decode_next_logits(&[3, 5], 0)?;
        assert_eq!(result[0][0], 8.);
        drop(result);
        assert_eq!(target.current_len(), 2);
        assert!(!target.route_prefill(2));
        assert_eq!(target.decode(&[1, 2], 2)?[1][0], 11.);
        target.reset()?;
        assert_eq!(target.decode_argmax(&[4, 5], 0)?, Some(0));
        assert_eq!(target.decode(&[2], 2)?[0][0], 11.);
        Ok(())
    }
}
