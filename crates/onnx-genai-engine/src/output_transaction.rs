//! Fresh output publication belongs to the actual turn, not a second success
//! receipt. The synchronous binding never holds a TLS borrow over allocation.
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission};
use anyhow::{Context as _, ensure};
use std::{
    cell::RefCell,
    marker::PhantomData,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

struct Epoch {
    committed: AtomicBool,
    parent: Option<OutputReadLease>,
}
/// Actual epoch storage precedes its original funding in every last-owner drop.
#[derive(Clone)]
pub(crate) struct OutputReadLease {
    epoch: Arc<Epoch>,
    _metadata: Arc<ProcessorExternalAdmission>,
}
impl std::fmt::Debug for OutputReadLease {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OutputReadLease")
            .field("pending", &self.is_pending())
            .finish_non_exhaustive()
    }
}
impl OutputReadLease {
    pub(crate) fn is_pending(&self) -> bool {
        let mut current = Some(self);
        while let Some(lease) = current {
            if !lease.epoch.committed.load(Ordering::Acquire) {
                return true;
            }
            current = lease.epoch.parent.as_ref();
        }
        false
    }
}
#[derive(Clone)]
struct Binding {
    scope: ProcessorAllocationScope,
    lease: OutputReadLease,
}
thread_local! { static CURRENT: RefCell<Option<Binding>> = const { RefCell::new(None) }; }
pub(crate) struct OutputPreparationBinding {
    previous: Option<Binding>,
    _synchronous: PhantomData<Rc<()>>,
}
impl Drop for OutputPreparationBinding {
    fn drop(&mut self) {
        let displaced = CURRENT.with(|slot| slot.replace(self.previous.take()));
        // Original metadata/funding and provider destructors may reenter this
        // thread. Their final owners drop only after the TLS borrow has ended.
        drop(displaced);
    }
}
pub(crate) struct PendingOutputTransaction {
    scope: ProcessorAllocationScope,
    lease: OutputReadLease,
}
impl PendingOutputTransaction {
    pub(crate) fn new(scope: &ProcessorAllocationScope) -> anyhow::Result<Self> {
        let previous = CURRENT.with(|slot| slot.borrow().clone());
        let parent = previous
            .filter(|b| b.scope.same_scope(scope) && b.lease.is_pending())
            .map(|b| b.lease);
        let metadata = scope.reserve_external(
            crate::shared_owner::arc_allocation_bytes::<Epoch>()?,
            ProcessorAllocationRole::SemanticState,
        ).context("admit actual output publication epoch before allocation; release retained output or increase Host/process metadata headroom")?;
        Ok(Self {
            scope: scope.clone(),
            lease: OutputReadLease {
                epoch: Arc::new(Epoch {
                    committed: AtomicBool::new(false),
                    parent,
                }),
                _metadata: Arc::new(metadata),
            },
        })
    }
    pub(crate) fn enter(
        &self,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<OutputPreparationBinding> {
        ensure!(
            self.scope.same_scope(scope),
            "output preparation belongs to a different request scope; bind the actual turn's original processor scope"
        );
        let next = Binding {
            scope: self.scope.clone(),
            lease: self.lease.clone(),
        };
        Ok(OutputPreparationBinding {
            previous: CURRENT.with(|slot| slot.replace(Some(next))),
            _synchronous: PhantomData,
        })
    }
    /// Only TurnTransaction calls this after all its fallible commit checks.
    pub(crate) fn commit(&self) {
        self.lease.epoch.committed.store(true, Ordering::Release);
    }
}
pub(crate) fn current(scope: &ProcessorAllocationScope) -> anyhow::Result<Option<OutputReadLease>> {
    // Clone and release the TLS borrow before any provider callback. A closed
    // binding is an error, not a fallback to unguarded ordinary publication.
    let binding = CURRENT
        .with(|slot| slot.borrow().clone())
        .filter(|b| b.scope.same_scope(scope));
    let Some(binding) = binding else {
        return Ok(None);
    };
    ensure!(
        !binding.lease.epoch.committed.load(Ordering::Acquire),
        "output publication binding already committed its turn; end this binding and admit the next actual turn or quantum before allocating new output"
    );
    Ok(Some(binding.lease))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{TurnTransaction, TurnTransactionId};
    use onnx_runtime_ep_api::{
        DeviceBuffer, EpConfig, ExecutionProvider, Fence, HostPayloadFunding, Kernel, KernelMatch,
        Result as EpResult,
    };
    use onnx_runtime_ir::{DataType, DeviceId, DeviceType, Node, Shape, TensorLayout};
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    use std::sync::atomic::AtomicUsize;

    struct TeardownProvider {
        cpu: onnx_runtime_ep_cpu::CpuExecutionProvider,
        drops: Arc<AtomicUsize>,
        reentered: Arc<AtomicBool>,
    }
    impl Drop for TeardownProvider {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
            // This is the real original allocator's destructor, reached only
            // after its final admitted Scope/epoch owner drops. Do not panic
            // inside Drop: record whether an actual TLS reader can reenter.
            self.reentered.store(
                CURRENT.with(|slot| slot.try_borrow().is_ok_and(|binding| binding.is_none())),
                Ordering::SeqCst,
            );
        }
    }
    impl ExecutionProvider for TeardownProvider {
        fn name(&self) -> &str {
            "output_teardown_probe"
        }
        fn device_type(&self) -> DeviceType {
            self.cpu.device_type()
        }
        fn device_id(&self) -> DeviceId {
            self.cpu.device_id()
        }
        fn host_payload_funding(&self) -> Option<HostPayloadFunding> {
            self.cpu.host_payload_funding()
        }
        fn initialize(&mut self, config: &EpConfig) -> EpResult<()> {
            self.cpu.initialize(config)
        }
        fn shutdown(&mut self) -> EpResult<()> {
            self.cpu.shutdown()
        }
        fn supports_op(
            &self,
            op: &Node,
            opset: u64,
            shapes: &[Shape],
            dtypes: &[DataType],
            layouts: &[TensorLayout],
        ) -> KernelMatch {
            self.cpu.supports_op(op, opset, shapes, dtypes, layouts)
        }
        fn get_kernel(
            &self,
            op: &Node,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.cpu.get_kernel(op, shapes, opset)
        }
        fn allocate(&self, size: usize, alignment: usize) -> EpResult<DeviceBuffer> {
            self.cpu.allocate(size, alignment)
        }
        fn deallocate(&self, buffer: DeviceBuffer) -> EpResult<()> {
            self.cpu.deallocate(buffer)
        }
        fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> EpResult<()> {
            self.cpu.copy(src, dst, size)
        }
        fn copy_async(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            size: usize,
        ) -> EpResult<Fence> {
            self.cpu.copy_async(src, dst, size)
        }
        fn sync(&self) -> EpResult<()> {
            self.cpu.sync()
        }
    }
    #[test]
    fn actual_original_host_provider_teardown_can_reenter_output_tls_after_binding_drop()
    -> anyhow::Result<()> {
        let manager = ProcessMemoryManager::new()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1 << 20,
            0,
        )));
        let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone())?;
        let cpu = onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
            onnx_runtime_ep_cpu::CpuMemoryResources::default()
                .with_buffer_memory(memory.clone())?,
        )?;
        let drops = Arc::new(AtomicUsize::new(0));
        let reentered = Arc::new(AtomicBool::new(false));
        let allocator =
            onnx_runtime_session::HostTensorAllocator::new(Arc::new(TeardownProvider {
                cpu,
                drops: drops.clone(),
                reentered: reentered.clone(),
            }))?;
        let scope = ProcessorAllocationScope::host(books.clone(), &manager, allocator)?;
        let mut turn = TurnTransaction::admit_runtime_participant(TurnTransactionId(97));
        let binding = turn.output_preparation().bind(&scope)?;
        assert!(
            books.used(Tier::Host) > 0,
            "actual epoch metadata is admitted before allocation"
        );
        assert!(manager.process_used(Tier::Host) > 0);
        drop(turn);
        drop(scope);
        assert_eq!(
            drops.load(Ordering::SeqCst),
            0,
            "binding retains the original provider"
        );
        drop(binding);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(
            reentered.load(Ordering::SeqCst),
            "original provider teardown must run after the TLS RefCell borrow ends"
        );
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(memory.retained_bytes(), 0);
        Ok(())
    }
}
