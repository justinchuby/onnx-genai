//! Host-side protocol fixture. The optional Metal producer is test-feature-only;
//! no shipped plugin exports this submission/wait capability.

use std::{mem::ManuallyDrop, ops::Range, rc::Rc};

use super::kernel_error;
use crate::Result;

#[cfg(target_os = "macos")]
#[path = "device_interval_metal_tests.rs"]
mod metal;

#[derive(Clone)]
struct WriteScope {
    allocation: Rc<()>,
    submission: Rc<()>,
    bytes: Range<usize>,
    producer: Option<(usize, u64)>,
}

impl WriteScope {
    fn matches(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.allocation, &other.allocation)
            && Rc::ptr_eq(&self.submission, &other.submission)
            && self.bytes == other.bytes
            && self.producer == other.producer
    }
}

struct Receipt<T, P> {
    scope: WriteScope,
    wait: fn(&T, &P, &Range<usize>) -> Result<()>,
}

struct Resident<T> {
    generation: Rc<()>,
    extent: usize,
    available: Option<T>,
}

impl<T> Resident<T> {
    fn new(owner: T, extent: usize) -> Self {
        Self {
            generation: Rc::new(()),
            extent,
            available: Some(owner),
        }
    }

    fn begin<P>(&mut self, bytes: Range<usize>, other_pins: P) -> Result<Pending<'_, T, P>> {
        if bytes.is_empty() || bytes.end > self.extent {
            return Err(kernel_error(format!(
                "interval {bytes:?} is empty or outside allocation extent {}; bind a nonempty in-bounds write",
                self.extent
            )));
        }
        let owner = self.available.take().ok_or_else(|| {
            kernel_error("resident allocation is quarantined; use an independent allocation")
        })?;
        Ok(Pending {
            scope: WriteScope {
                allocation: Rc::clone(&self.generation),
                submission: Rc::new(()),
                bytes,
                producer: None,
            },
            resident: self,
            pins: Some((owner, other_pins)),
        })
    }
}

struct Pending<'a, T, P> {
    scope: WriteScope,
    resident: &'a mut Resident<T>,
    pins: Option<(T, P)>,
}

impl<T, P> Pending<'_, T, P> {
    fn scope(&self) -> WriteScope {
        self.scope.clone()
    }

    fn finish(mut self, receipt: Receipt<T, P>) -> Result<Range<usize>> {
        if !self.scope.matches(&receipt.scope) {
            return Err(kernel_error(
                "receipt does not cover this allocation generation, submission and interval; publication withheld and owners quarantined",
            ));
        }
        // The receipt only borrows the wait state; an uncertain wait must not
        // drop its completion primitive or the code backing the callback.
        let (owner, other_pins) = self.pins.as_ref().expect("pending write owns the pins");
        (receipt.wait)(owner, other_pins, &self.scope.bytes).map_err(|e| {
            kernel_error(format!(
                "interval {:?} wait failed ({e}); publication withheld and owners quarantined",
                self.scope.bytes
            ))
        })?;
        let (owner, _other_pins) = self.pins.take().expect("pending write owns the pins");
        self.resident.available = Some(owner);
        Ok(self.scope.bytes.clone())
    }
}

impl<T, P> Drop for Pending<'_, T, P> {
    fn drop(&mut self) {
        // No matching successful wait: keep the allocation unavailable and
        // retain every touched owner for the life of the process.
        let _quarantined = ManuallyDrop::new(self.pins.take());
    }
}

#[test]
fn matching_receipt_publishes_only_its_interval_and_allows_a_second_write() {
    use std::cell::RefCell;

    let target = Rc::new(RefCell::new([91_u8, 92, 93, 94, 95, 96]));
    let observer = Rc::downgrade(&target);
    let mut resident = Resident::new(target, 6);
    let mut published = Vec::new();
    for (row, value) in [(1, 17_u8), (4, 29)] {
        let source = Rc::new(value);
        let source_observer = Rc::downgrade(&source);
        let pending = resident.begin(row..row + 1, source).unwrap();
        let receipt: Receipt<_, Rc<u8>> = Receipt {
            scope: pending.scope(),
            wait: |target: &Rc<RefCell<[u8; 6]>>, source, bytes| {
                target.borrow_mut()[bytes.start] = **source;
                Ok(())
            },
        };
        assert_eq!(observer.upgrade().unwrap().borrow()[row], 91 + row as u8);
        published.push(pending.finish(receipt).unwrap());
        assert!(source_observer.upgrade().is_none());
    }
    assert_eq!(published, [1..2, 4..5]);
    assert_eq!(
        *observer.upgrade().unwrap().borrow(),
        [91, 17, 93, 94, 29, 96]
    );
    drop(resident);
    assert!(observer.upgrade().is_none());
}

#[test]
fn rejects_foreign_stale_and_wrong_interval_receipts_without_wait_or_publication() {
    for mismatch in ["allocation", "submission", "interval"] {
        let owner = Rc::new(());
        let observer = Rc::downgrade(&owner);
        let mut resident = Resident::new(owner, 8);
        let first = resident.begin(2..4, ()).unwrap();
        let previous = first.scope();
        first
            .finish(Receipt {
                scope: previous.clone(),
                wait: |_, _, _| Ok(()),
            })
            .unwrap();
        let pending = resident.begin(2..4, ()).unwrap();
        let mut wrong = pending.scope();
        match mismatch {
            "allocation" => wrong.allocation = Rc::new(()),
            "submission" => wrong.submission = previous.submission,
            "interval" => wrong.bytes = 4..6,
            _ => unreachable!(),
        }
        let result = pending.finish(Receipt {
            scope: wrong,
            wait: |_, _, _| panic!("a mismatched receipt must not be waited on"),
        });
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("publication withheld")
        );
        assert!(resident.begin(2..4, ()).is_err());
        drop(resident);
        assert!(observer.upgrade().is_some());
    }
}

#[test]
fn uncertain_wait_or_abandoned_submission_quarantines_all_touched_owners() {
    for abandon in [false, true] {
        let target = Rc::new(());
        let source = Rc::new(());
        let producer = Rc::new(());
        let observers = [&target, &source, &producer].map(Rc::downgrade);
        let mut resident = Resident::new(target, 8);
        assert!(resident.begin(7..9, ()).is_err());
        let pending = resident.begin(2..4, (source, producer)).unwrap();
        if abandon {
            drop(pending);
        } else {
            let receipt = Receipt {
                scope: pending.scope(),
                wait: |_, _, _| {
                    Err(kernel_error(
                        "injected producer wait failure after submission",
                    ))
                },
            };
            let result = pending.finish(receipt).unwrap_err().to_string();
            assert!(
                result.contains("injected producer wait failure")
                    && result.contains("publication withheld")
            );
        }
        assert!(resident.begin(2..4, ()).is_err());
        drop(resident);
        assert!(observers.iter().all(|owner| owner.upgrade().is_some()));

        let mut independent = Resident::new((), 8);
        let pending = independent.begin(2..4, ()).unwrap();
        let scope = pending.scope();
        assert_eq!(
            pending
                .finish(Receipt {
                    scope,
                    wait: |_, _, _| Ok(())
                })
                .unwrap(),
            2..4
        );
    }
}
