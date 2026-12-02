//! Scoped dispatch of an already prepared routed operation.
//!
//! The compiled kernel owns selection semantics, borrowed operation storage and
//! provider-local expert execution. A runtime driver can inspect the immutable
//! snapshot and hold residency guards around that execution. It cannot replace
//! it with a kernel that reroutes, or retain its borrowed payload beyond dispatch.
use crate::{
    EpError, Result, TensorMut, TensorView,
    routed_experts::{ExpertGroupIndex, ExpertRoutes, ExpertSchedule},
};
use std::cell::Cell;

/// Optional capability of an already selected, compiled kernel. This entry uses
/// resident tensor views and the same executor-admitted workspace as ordinary
/// execution. Preparation errors must return before invoking the driver; every
/// successful preparation dispatches exactly one completed route snapshot.
/// All work and provider-local workers must settle before this call returns.
pub trait RoutedProgram {
    fn execute_routed(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: crate::resources::KernelExecutionContext<'_>,
        driver: &mut dyn RoutedDriver,
    ) -> Result<()>;
}

/// One synchronous dispatch boundary, not a new executor or allocation domain.
/// The driver may acquire guards using `operation.routes()` and keeps them alive
/// until `operation.run()` returns, including errors and unwinding. Success
/// without running the supplied operation is rejected before output publication.
pub trait RoutedDriver {
    fn execute(&mut self, operation: RoutedOperation<'_>) -> Result<()>;
}

/// A single-use borrow of exactly the execution associated with this snapshot.
/// Private fields prevent replacing the callback or manufacturing completion.
pub struct RoutedOperation<'a> {
    routes: &'a ExpertRoutes<'a>,
    execute: &'a mut dyn FnMut(ExpertSchedule<'_>) -> Result<()>,
    completed: &'a Cell<bool>,
}
impl RoutedOperation<'_> {
    pub fn routes(&self) -> &ExpertRoutes<'_> {
        self.routes
    }
    pub fn run(self) -> Result<()> {
        (self.execute)(ExpertSchedule::all(self.routes))?;
        self.completed.set(true);
        Ok(())
    }
    /// Validate the complete partition plan, then execute the supplied subsets
    /// inside one provider-local operation. No partial schedule can publish Y.
    pub fn run_partitions(self, partitions: &[&[ExpertGroupIndex]]) -> Result<()> {
        let schedule = ExpertSchedule::partitioned(self.routes, partitions)?;
        (self.execute)(schedule)?;
        self.completed.set(true);
        Ok(())
    }
}

/// Default provider-local driver for direct kernel callers. Runtime dispatch
/// supplies its own guard-holding driver without changing the expert body.
pub struct ProviderLocalRoutedDriver;
impl RoutedDriver for ProviderLocalRoutedDriver {
    fn execute(&mut self, operation: RoutedOperation<'_>) -> Result<()> {
        operation.run()
    }
}

/// Lend prepared parts synchronously and require successful execution before
/// the provider publishes Y. No heap allocation or resource admission occurs.
pub fn dispatch_routed(
    routes: &ExpertRoutes<'_>,
    execute: &mut dyn FnMut(ExpertSchedule<'_>) -> Result<()>,
    driver: &mut dyn RoutedDriver,
) -> Result<()> {
    let completed = Cell::new(false);
    driver.execute(RoutedOperation {
        routes,
        execute,
        completed: &completed,
    })?;
    if !completed.get() {
        return Err(EpError::KernelFailed(
            "routed driver returned success without successfully completing its prepared snapshot; run the supplied operation exactly once before publishing outputs".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn direct_driver_executes_once_and_skipping_cannot_publish_success() {
        struct Skip;
        impl RoutedDriver for Skip {
            fn execute(&mut self, _: RoutedOperation<'_>) -> Result<()> {
                Ok(())
            }
        }
        let routes = ExpertRoutes::empty(1).unwrap();
        let calls = Cell::new(0);
        let mut body = |_: ExpertSchedule<'_>| {
            calls.set(calls.get() + 1);
            Ok(())
        };
        let error = dispatch_routed(&routes, &mut body, &mut Skip)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("without successfully completing its prepared snapshot"),
            "{error}"
        );
        assert_eq!(calls.get(), 0);
        dispatch_routed(&routes, &mut body, &mut ProviderLocalRoutedDriver).unwrap();
        assert_eq!(calls.get(), 1);
    }
    #[test]
    fn driver_guard_spans_body_failure_and_unwind() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        struct Guard<'a>(&'a Cell<bool>);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                self.0.set(false);
            }
        }
        struct Guarded<'a>(&'a Cell<bool>);
        impl RoutedDriver for Guarded<'_> {
            fn execute(&mut self, operation: RoutedOperation<'_>) -> Result<()> {
                self.0.set(true);
                let _guard = Guard(self.0);
                operation.run()
            }
        }
        let routes = ExpertRoutes::empty(2).unwrap();
        let live = Cell::new(false);
        let error = dispatch_routed(
            &routes,
            &mut |_| {
                assert!(live.get());
                Err(EpError::KernelFailed("injected expert failure".into()))
            },
            &mut Guarded(&live),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("injected expert failure"));
        assert!(!live.get());
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = dispatch_routed(
                    &routes,
                    &mut |_| {
                        assert!(live.get());
                        panic!("injected expert unwind");
                    },
                    &mut Guarded(&live),
                );
            }))
            .is_err()
        );
        assert!(!live.get());
    }
    #[test]
    fn invalid_last_partition_never_starts_the_body_and_valid_empty_partitions_are_skipped_by_consumers()
     {
        use crate::routed_experts::RouteDecision;
        use std::{mem::MaybeUninit, num::NonZeroUsize};
        struct Plan<'a>(&'a [&'a [ExpertGroupIndex]]);
        impl RoutedDriver for Plan<'_> {
            fn execute(&mut self, operation: RoutedOperation<'_>) -> Result<()> {
                operation.run_partitions(self.0)
            }
        }
        let decisions = [
            RouteDecision {
                expert: 2,
                weight: 1.,
            },
            RouteDecision {
                expert: 5,
                weight: 1.,
            },
            RouteDecision {
                expert: 9,
                weight: 1.,
            },
        ];
        let mut order = [MaybeUninit::uninit(); 3];
        let mut counts = [0; 10];
        let mut starts = [0; 11];
        let mut active = [0; 10];
        let routes = ExpertRoutes::group(
            &decisions,
            &mut order,
            &mut counts,
            &mut starts,
            &mut active,
            NonZeroUsize::new(1).unwrap(),
        )
        .unwrap();
        let idx = ExpertGroupIndex::new;
        for partitions in [
            vec![vec![idx(0)], vec![idx(1), idx(9)]],
            vec![vec![idx(0)], vec![idx(0), idx(2)]],
            vec![vec![idx(0)], vec![idx(1)]],
            vec![vec![idx(2), idx(0)], vec![idx(1)]],
            vec![vec![idx(0), idx(0)], vec![idx(2)]],
            Vec::new(),
        ] {
            let parts = partitions.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let calls = Cell::new(0);
            let error = dispatch_routed(
                &routes,
                &mut |_| {
                    calls.set(calls.get() + 1);
                    Ok(())
                },
                &mut Plan(&parts),
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains("partition"), "{error}");
            assert_eq!(calls.get(), 0);
        }
        let first = [idx(2)];
        let second = [idx(0), idx(1)];
        let parts = [&first[..], &[][..], &second[..]];
        let mut visited = Vec::new();
        dispatch_routed(
            &routes,
            &mut |schedule| {
                for subset in schedule.subsets() {
                    visited.extend(subset.groups().map(|g| g.expert()));
                }
                Ok(())
            },
            &mut Plan(&parts),
        )
        .unwrap();
        assert_eq!(visited, [9, 2, 5]);
        let empty = ExpertRoutes::empty(1).unwrap();
        let calls = Cell::new(0);
        dispatch_routed(
            &empty,
            &mut |schedule| {
                assert_eq!(schedule.subsets().len(), 0);
                calls.set(calls.get() + 1);
                Ok(())
            },
            &mut Plan(&[]),
        )
        .unwrap();
        assert_eq!(calls.get(), 1);
    }
}
