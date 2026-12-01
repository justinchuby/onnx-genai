//! Scoped dispatch of an already prepared routed operation.
//!
//! The compiled kernel owns selection semantics, borrowed operation storage and
//! provider-local expert execution. A runtime driver can inspect the immutable
//! snapshot and hold residency guards around that execution. It cannot replace
//! it with a kernel that reroutes, or retain its borrowed payload beyond dispatch.
use crate::{EpError, Result, TensorMut, TensorView, WorkspaceView, routed_experts::ExpertRoutes};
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
        workspace: Option<WorkspaceView>,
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
    execute: &'a mut dyn FnMut() -> Result<()>,
    completed: &'a Cell<bool>,
}
impl RoutedOperation<'_> {
    pub fn routes(&self) -> &ExpertRoutes<'_> {
        self.routes
    }
    pub fn run(self) -> Result<()> {
        (self.execute)()?;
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
    execute: &mut dyn FnMut() -> Result<()>,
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
        let mut body = || {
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
            &mut || {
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
                    &mut || {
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
}
