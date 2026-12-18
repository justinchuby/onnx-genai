//! Two independent single-row calls can share one synchronous dispatch.
//! Only surface contents survive a wait. No borrowed tensor or workspace
//! ever moves to the other caller.
use super::{Result, error};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

#[derive(Default, PartialEq)]
enum Phase {
    #[default]
    Idle,
    Waiting,
    Ready,
    Failed,
}

#[derive(Default)]
pub(super) struct State<T> {
    pub value: T,
    phase: Phase,
}

#[derive(Default)]
pub(super) struct Bank<T> {
    state: Mutex<State<T>>,
    changed: Condvar,
}

fn poisoned<T>(_: T) -> nxrt_ep_api::EpError {
    error("ANE surface lock poisoned during execution. Reload the model before retrying")
}

impl<T> Bank<T> {
    pub fn lock(&self, join: bool) -> Result<MutexGuard<'_, State<T>>> {
        let state = self.state.lock().map_err(poisoned)?;
        if state.phase == Phase::Idle {
            return Ok(state);
        }
        self.changed
            .wait_while(state, |s| {
                s.phase != Phase::Idle && !(join && s.phase == Phase::Waiting)
            })
            .map_err(poisoned)
    }

    pub fn submit<'a>(
        &'a self,
        mut state: MutexGuard<'a, State<T>>,
        wait: Duration,
        write: impl FnOnce(&T, usize) -> Result<()>,
        run: impl FnOnce(&T, usize) -> Result<()>,
        read: impl FnOnce(&T, usize) -> Result<()>,
    ) -> Result<()> {
        if state.phase == Phase::Waiting {
            let result = write(&state.value, 1).and_then(|()| run(&state.value, 2));
            state.phase = if result.is_ok() {
                Phase::Ready
            } else {
                Phase::Failed
            };
            self.changed.notify_all();
            result?;
            return read(&state.value, 1);
        }
        write(&state.value, 0)?;
        state.phase = Phase::Waiting;
        self.changed.notify_all();
        // Reacquiring the bank also waits for an already admitted run.
        // Test the phase under lock even when the timeout elapsed.
        let (mut state, _) = self
            .changed
            .wait_timeout_while(state, wait, |s| s.phase == Phase::Waiting)
            .map_err(poisoned)?;
        let phase = std::mem::take(&mut state.phase);
        self.changed.notify_all();
        match phase {
            Phase::Ready => {}
            Phase::Waiting => run(&state.value, 1)?,
            Phase::Failed => {
                return Err(error(
                    "paired ANE dispatch failed. Check the peer error and retry without pairing",
                ));
            }
            Phase::Idle => {
                return Err(error(
                    "lost pending ANE input. Reload the model before retrying",
                ));
            }
        }
        read(&state.value, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn join_runs_once_and_keeps_results_until_both_reads() {
        let bank = Bank::<[Cell<usize>; 2]>::default();
        std::thread::scope(|scope| {
            let (send, recv) = std::sync::mpsc::channel();
            let bank = &bank;
            let first = scope.spawn(move || {
                bank.submit(
                    bank.lock(true)?,
                    Duration::from_secs(5),
                    |slots, row| {
                        assert_eq!(row, 0);
                        slots[row].set(7);
                        send.send(()).unwrap();
                        Ok(())
                    },
                    |_, _| panic!("unexpected timeout"),
                    |slots, row| {
                        assert_eq!(slots[row].get(), 21);
                        Ok(())
                    },
                )
            });
            recv.recv_timeout(Duration::from_secs(5)).unwrap();
            bank.submit(
                bank.lock(true).unwrap(),
                Duration::ZERO,
                |slots, row| {
                    assert_eq!(row, 1);
                    slots[row].set(13);
                    Ok(())
                },
                |slots, width| {
                    assert_eq!(width, 2);
                    for x in slots {
                        x.set(x.get() * 3);
                    }
                    Ok(())
                },
                |slots, row| {
                    assert_eq!(slots[row].get(), 39);
                    Ok(())
                },
            )
            .unwrap();
            first.join().unwrap().unwrap();
        });
        assert!(bank.lock(false).unwrap().phase == Phase::Idle);
    }

    #[test]
    fn failed_dispatch_wakes_peer_and_solo_retry_uses_one_row() {
        let bank = Bank::<()>::default();
        std::thread::scope(|scope| {
            let (send, recv) = std::sync::mpsc::channel();
            let bank = &bank;
            let first = scope.spawn(move || {
                bank.submit(
                    bank.lock(true)?,
                    Duration::from_secs(5),
                    |_, _| {
                        send.send(()).unwrap();
                        Ok(())
                    },
                    |_, _| panic!("unexpected timeout"),
                    |_, _| panic!("stale read"),
                )
            });
            recv.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(
                bank.submit(
                    bank.lock(true).unwrap(),
                    Duration::ZERO,
                    |_, _| Ok(()),
                    |_, _| Err(error("injected failure")),
                    |_, _| panic!("stale read")
                )
                .is_err()
            );
            assert!(first.join().unwrap().is_err());
        });
        bank.submit(
            bank.lock(true).unwrap(),
            Duration::ZERO,
            |_, row| {
                assert_eq!(row, 0);
                Ok(())
            },
            |_, width| {
                assert_eq!(width, 1);
                Ok(())
            },
            |_, row| {
                assert_eq!(row, 0);
                Ok(())
            },
        )
        .unwrap();
    }
}
