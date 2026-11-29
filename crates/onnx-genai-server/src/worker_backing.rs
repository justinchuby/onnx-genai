//! Addressable backing owned by the serving pool, funded before allocation.
//!
//! This measures the actual Rust vector payload capacity. Allocator headers,
//! Arc/channel internals, OS stacks, graph IR and whole RSS are not inferred.
use anyhow::Context;
use onnx_genai_engine::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission,
};
use std::ops::Deref;

#[derive(Debug)]
pub(crate) struct WorkerBacking<T> {
    values: Vec<T>,
    // Backing drops before its unique grant, which retains the canonical domain.
    _admission: Option<ProcessorExternalAdmission>,
}
pub(crate) struct WorkerBackingAdmission<T> {
    count: usize,
    label: &'static str,
    admission: ProcessorExternalAdmission,
    _element: std::marker::PhantomData<T>,
}
impl<T> WorkerBackingAdmission<T> {
    pub(crate) fn bytes(&self) -> u64 {
        self.admission.bytes()
    }
    pub(crate) fn allocate(self) -> anyhow::Result<WorkerBacking<T>> {
        let mut values = Vec::new();
        values.try_reserve_exact(self.count).with_context(||format!("allocate {} backing for --parallel {} after canonical Host admission; reduce --parallel or release host memory",self.label,self.count))?;
        anyhow::ensure!(
            std::mem::size_of::<T>() > 0 && values.capacity() == self.count,
            "{} allocator exposed capacity outside its pre-admitted layout; no pool was published; reduce --parallel and report the allocator mismatch",
            self.label
        );
        Ok(WorkerBacking {
            values,
            _admission: Some(self.admission),
        })
    }
}
impl<T> WorkerBacking<T> {
    pub(crate) fn admit(
        scope: &ProcessorAllocationScope,
        count: usize,
        label: &'static str,
    ) -> anyhow::Result<WorkerBackingAdmission<T>> {
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .with_context(|| {
                format!("--parallel {count} overflows {label} backing layout; select fewer workers")
            })?;
        let bytes=u64::try_from(bytes).with_context(||format!("--parallel {count} {label} backing does not fit the Host accounting domain; select fewer workers"))?;
        let admission=scope.reserve_external(bytes,ProcessorAllocationRole::ServingMetadata)
            .with_context(||format!("admit {label} for --parallel {count} ({bytes} bytes of actual vector payload capacity); reduce --parallel or release/increase canonical Host quota"))?;
        Ok(WorkerBackingAdmission {
            count,
            label,
            admission,
            _element: std::marker::PhantomData,
        })
    }
    pub(crate) fn push(&mut self, value: T) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.values.len() < self.values.capacity(),
            "worker pool metadata exceeds its pre-admitted backing; no unfunded vector growth is allowed; reload the model and report this invariant failure"
        );
        self.values.push(value);
        Ok(())
    }
    pub(crate) fn remove_first(&mut self) -> anyhow::Result<T> {
        anyhow::ensure!(
            !self.values.is_empty(),
            "worker startup returned no ready owner; no model was published; inspect the worker initialization failure"
        );
        Ok(self.values.remove(0))
    }
    #[cfg(test)]
    pub(crate) fn for_test(values: Vec<T>) -> Self {
        Self {
            values,
            _admission: None,
        }
    }
}
impl<T> Deref for WorkerBacking<T> {
    type Target = [T];
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn real_vector_capacity_is_funded_before_allocation_and_refunded_after_drop() {
        let scope = ProcessorAllocationScope::standalone(32);
        let plan = WorkerBacking::<u64>::admit(&scope, 4, "test owner metadata").unwrap();
        assert!(WorkerBacking::<u8>::admit(&scope, 1, "competing metadata").is_err());
        let mut backing = plan.allocate().unwrap();
        for value in 0..4 {
            backing.push(value).unwrap();
        }
        assert_eq!(&*backing, &[0, 1, 2, 3]);
        assert!(
            backing.push(4).is_err(),
            "funded payloads cannot grow implicitly"
        );
        assert!(WorkerBacking::<u8>::admit(&scope, 1, "held backing").is_err());
        drop(backing);
        assert_eq!(
            WorkerBacking::<u64>::admit(&scope, 4, "same retry")
                .unwrap()
                .allocate()
                .unwrap()
                .len(),
            0
        );
    }
    #[test]
    fn count_layout_overflow_refuses_before_payload_allocation() {
        let scope = ProcessorAllocationScope::standalone(32);
        let error = match WorkerBacking::<u64>::admit(&scope, usize::MAX, "overflow table") {
            Ok(_) => panic!("overflow layout must refuse"),
            Err(error) => format!("{error:#}"),
        };
        assert!(
            error.contains("overflows") && error.contains("--parallel"),
            "{error}"
        );
        assert!(WorkerBacking::<u64>::admit(&scope, 4, "after refusal").is_ok());
    }
}
