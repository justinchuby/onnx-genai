//! A separately placed prefill executor for a fresh fixed-state request.
use super::*;

#[derive(Debug, Clone)]
pub struct HostPrefill {
    pub placement: Arc<dyn HostPlacement>,
    /// Minimum number of prompt rows needed to use the Host executor.
    pub min_tokens: NonZeroUsize,
    /// Compare successful live forwards of equal row count and output mode.
    pub calibrate: bool,
}

pub(super) struct Worker {
    session: NativeDecodeSession,
    min_tokens: NonZeroUsize,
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
        let index = self
            .entries
            .iter()
            .position(|entry| {
                entry
                    .as_ref()
                    .is_some_and(|t| (t.rows, t.output) == (rows, output))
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
    calls: usize,
    samples: [[u64; 3]; 2],
    selected_host: Option<bool>,
    reservation: std::sync::Weak<()>,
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
            let use_host = u128::from(host_ns) * 100 < u128::from(primary_ns) * 95;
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
                tracing::info!(rows=self.rows, output=?self.output, primary_ns,host_ns,use_host,"prefill calibration");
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
            calibration: policy.calibrate.then(Calibration::default),
        }));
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
        let trial = worker.calibration.as_mut().map(|c| c.trial(rows, mode));
        let host = trial.as_ref().is_none_or(|trial| trial.host());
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
            trial.observe(start.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
