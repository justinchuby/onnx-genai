//! Explicit cold storage policy for lazily created sibling executor headers.
use crate::{Result, executor::Executor};
use onnx_runtime_ep_api::resources::{ResourceClass, ResourceFunding, ResourceGrant};

/// A validated capability for actual Host/process capacity. Kernel execution
/// receives no issuer; this capability is used only during sibling preparation.
#[derive(Clone)]
pub struct HostExecutorFunding(ResourceFunding);
impl HostExecutorFunding {
    pub fn new(funding: ResourceFunding) -> Result<Self> {
        if funding.device() != onnx_runtime_memory_api::DeviceKey::HOST {
            return Err(onnx_runtime_ep_api::EpError::KernelFailed(format!(
                "sibling executor headers require physical Host funding, received {:?}; pass the model's actual Host authority rather than its execution-device budget",
                funding.device()
            )).into());
        }
        Ok(Self(funding))
    }
}

/// Header storage for optional decode/verify sibling executors. This does not
/// claim admission of the executor's existing graph, maps or tensor payloads.
#[derive(Clone, Default)]
pub enum SiblingStoragePolicy {
    /// Ordinary system allocator, with no header quota claim. This is the
    /// explicit default for low-level sessions without a Host authority.
    #[default]
    SystemHost,
    /// Reserve the exact new header backing before building a sibling.
    HostFunding(HostExecutorFunding),
}
impl SiblingStoragePolicy {
    /// Resolve only declared ordinary Host sources during cold preparation.
    pub fn from_host_provider(
        provider: &dyn onnx_runtime_ep_api::ExecutionProvider,
    ) -> Result<Self> {
        Self::resolve(None, provider, None)
    }
    pub(crate) fn resolve(
        explicit: Option<&Self>,
        primary: &dyn onnx_runtime_ep_api::ExecutionProvider,
        fallback: Option<&dyn onnx_runtime_ep_api::ExecutionProvider>,
    ) -> Result<Self> {
        // Capture one ordinary-buffer attestation and retain its provider.
        // A model-domain Host source may fund a different service/book; it is
        // not interchangeable with this allocator merely because both are Host.
        let selected = primary
            .host_payload_funding()
            .map(|proof| (primary, proof))
            .or_else(|| {
                fallback.and_then(|provider| {
                    provider
                        .host_payload_funding()
                        .map(|proof| (provider, proof))
                })
            });
        match (explicit, selected.as_ref()) {
            (Some(Self::HostFunding(funding)), Some((_, proof))) => {
                if !funding.0.matches_host_payload(proof) {
                    return Err(onnx_runtime_ep_api::EpError::KernelFailed(
                        "sibling executor header funding and ordinary Host buffers have different authorities or process managers; pass the session's actual Host capability".into(),
                    ).into());
                }
                return Ok(Self::HostFunding(funding.clone()));
            }
            (Some(Self::SystemHost), Some(_)) => return Err(onnx_runtime_ep_api::EpError::KernelFailed(
                "SystemHost metadata cannot bypass this session's governed Host source; select its actual HostFunding for sibling executor headers".into(),
            ).into()),
            (None, Some((provider, proof))) => {
                let domain = provider.resource_domain().ok_or_else(|| onnx_runtime_ep_api::EpError::KernelFailed(
                    "ordinary Host provider has no cold funding domain for sibling headers; explicitly supply matching HostFunding or bind its actual Host resources".into(),
                ))?;
                let funding = HostExecutorFunding::new(domain.funding(onnx_runtime_memory_api::DeviceKey::HOST)
                    .map_err(|source| onnx_runtime_ep_api::EpError::Backend {
                        operation: "resolve ordinary Host sibling header funding",
                        source: Box::new(source),
                    })?)?;
                if !funding.0.matches_host_payload(proof) {
                    return Err(onnx_runtime_ep_api::EpError::KernelFailed(
                        "ordinary Host provider's domain funding differs from its actual buffer authority or process manager; bind matching Host resources or explicitly supply their HostFunding".into(),
                    ).into());
                }
                return Ok(Self::HostFunding(funding));
            }
            _ => {}
        }
        let mut actual = None;
        // No provider declares ordinary Host buffers. A declared Host workspace
        // source can still fund metadata; execution-device-only domains cannot.
        for provider in std::iter::once(primary).chain(fallback) {
            let Some(domain) = provider.resource_domain() else {
                continue;
            };
            if !domain.has_funding(onnx_runtime_memory_api::DeviceKey::HOST)? {
                continue;
            }
            actual = Some(HostExecutorFunding::new(
                domain.funding(onnx_runtime_memory_api::DeviceKey::HOST)?,
            )?);
            break;
        }
        match (explicit, actual) {
            (Some(Self::SystemHost), Some(_)) => Err(onnx_runtime_ep_api::EpError::KernelFailed(
                "SystemHost metadata cannot bypass this session's governed Host source; select its actual HostFunding for sibling executor headers".into(),
            ).into()),
            (Some(Self::HostFunding(chosen)), Some(actual)) => {
                if !chosen.0.shares_physical_authority(&actual.0) {
                    return Err(onnx_runtime_ep_api::EpError::KernelFailed(
                        "sibling executor header Host funding differs from the prepared Host authority/process; retain the original model source".into(),
                    ).into());
                }
                Ok(Self::HostFunding(chosen.clone()))
            }
            (Some(policy), None) => Ok(policy.clone()),
            (None, Some(actual)) => Ok(Self::HostFunding(actual)),
            (None, None) => Ok(Self::SystemHost),
        }
    }
    pub(crate) fn reserve(&self) -> Result<SiblingHeaderCredit> {
        Ok(SiblingHeaderCredit {
            _grant: match self {
                Self::SystemHost => None,
                Self::HostFunding(funding) => Some(
                    funding
                        .0
                        .reserve(
                            ResourceClass::SessionWorkspace,
                            std::mem::size_of::<Executor>() as u64,
                        )
                        .map_err(|source| onnx_runtime_ep_api::EpError::Backend {
                            operation: "admit Host sibling executor header backing",
                            source: Box::new(source),
                        })?,
                ),
            },
        })
    }
}

pub(crate) struct SiblingHeaderCredit {
    _grant: Option<ResourceGrant>,
}

/// Grant is outside the Box: its capacity remains owned through Executor::drop
/// AND deallocation of the Box itself. This is never a shared mutable executor.
pub(crate) struct OwnedSibling {
    backing: Box<Executor>,
    _header_credit: SiblingHeaderCredit,
}
impl OwnedSibling {
    pub(crate) fn new(executor: Executor, credit: SiblingHeaderCredit) -> Self {
        Self {
            backing: Box::new(executor),
            _header_credit: credit,
        }
    }
}
impl std::ops::Deref for OwnedSibling {
    type Target = Executor;
    fn deref(&self) -> &Executor {
        &self.backing
    }
}
impl std::ops::DerefMut for OwnedSibling {
    fn deref_mut(&mut self) -> &mut Executor {
        &mut self.backing
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    use std::sync::Arc;

    fn policy(
        limit: u64,
    ) -> (
        SiblingStoragePolicy,
        ProcessMemoryManager,
        Arc<LedgerGovernor>,
    ) {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            limit,
            0,
        )));
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "real sibling header books",
                Arc::new(()),
                books.clone(),
            )
            .unwrap();
        let domain = onnx_runtime_ep_api::resources::ResourceDomain::new(&manager);
        let funding = domain
            .register_funding(authority, "actual sibling header owner")
            .unwrap();
        (
            SiblingStoragePolicy::HostFunding(HostExecutorFunding::new(funding).unwrap()),
            manager,
            books,
        )
    }
    fn session(policy: SiblingStoragePolicy) -> crate::InferenceSession {
        crate::InferenceSession::builder()
            .model_graph(
                onnx_runtime_ir::Graph::new(),
                Arc::new(onnx_runtime_loader::WeightStore::new()),
            )
            .sibling_executor_storage(policy)
            .build()
            .unwrap()
    }
    #[test]
    fn optional_sibling_headers_are_compact_and_none_never_spends_host_capacity() {
        assert!(std::mem::size_of::<Option<OwnedSibling>>() < std::mem::size_of::<Executor>());
        let (policy, manager, books) = policy(0);
        let mut session = session(policy);
        assert!(!session.enable_decode_inline().unwrap());
        assert!(!session.decode_inline_ready());
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(books.used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
        drop(session);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
    #[test]
    fn exact_header_quota_refuses_before_box_then_retries_and_releases_once() {
        let bytes = std::mem::size_of::<Executor>() as u64;
        let (too_small, rejected_manager, rejected_books) = policy(bytes - 1);
        let mut rejected = session(too_small);
        let error = rejected.enable_verify_sibling().unwrap_err();
        assert!(
            format!("{error:#}").contains("sibling executor header"),
            "{error:#}"
        );
        assert!(!rejected.verify_sibling_ready());
        assert_eq!(rejected_manager.process_used(Tier::Host), 0);
        assert_eq!(rejected_books.used(Tier::Host), 0);
        drop(rejected);
        let (exact, manager, books) = policy(bytes);
        let mut session = session(exact);
        assert!(session.enable_verify_sibling().unwrap());
        assert_eq!(manager.process_used(Tier::Host), bytes);
        assert_eq!(books.used(Tier::Host), bytes);
        let original = session.verify_exec.as_deref().unwrap() as *const Executor;
        assert!(session.enable_verify_sibling().unwrap());
        assert_eq!(
            original,
            session.verify_exec.as_deref().unwrap() as *const Executor
        );
        assert_eq!(manager.process_used(Tier::Host), bytes);
        drop(session);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(books.used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
    }
    #[test]
    fn device_capacity_cannot_masquerade_as_host_header_funding() {
        let manager = ProcessMemoryManager::new().unwrap();
        let device = DeviceKey::device(0);
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            device, 1024, 0, 0,
        )));
        let authority = manager
            .register_authority(device, "device-only capacity", Arc::new(()), books)
            .unwrap();
        let domain = onnx_runtime_ep_api::resources::ResourceDomain::new(&manager);
        let funding = domain
            .register_funding(authority, "device-only owner")
            .unwrap();
        let error = match HostExecutorFunding::new(funding) {
            Ok(_) => panic!("device book admitted as Host"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("physical Host funding"),
            "{error}"
        );
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Device), 0);
    }
}

#[cfg(test)]
mod managed_entry_tests {
    use super::*;
    use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    use std::sync::Arc;

    use onnx_runtime_ep_api::resources::ResourceDomain;
    use onnx_runtime_ep_api::{DeviceBuffer, EpConfig, ExecutionProvider, Fence, Kernel};

    struct HostFixture {
        cpu: Arc<CpuExecutionProvider>,
        domain: ResourceDomain,
        manager: ProcessMemoryManager,
        books: Arc<LedgerGovernor>,
        memory: CpuBufferMemory,
    }
    fn host_fixture(limit: u64) -> HostFixture {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            limit,
            0,
        )));
        let buffers = CpuBufferMemory::governed(&manager, books.clone()).unwrap();
        let cpu = Arc::new(
            CpuExecutionProvider::initialized_with_resources(
                CpuMemoryResources::default()
                    .with_buffer_memory(buffers.clone())
                    .unwrap(),
            )
            .unwrap(),
        );
        let domain = cpu.resource_domain().unwrap().clone();
        HostFixture {
            cpu,
            domain,
            manager,
            books,
            memory: buffers,
        }
    }
    enum HostAttestation {
        ActualAllocator,
        SystemHost,
    }
    struct DomainView {
        cpu: Arc<CpuExecutionProvider>,
        domain: ResourceDomain,
        attestation: HostAttestation,
    }
    impl ExecutionProvider for DomainView {
        fn name(&self) -> &str {
            "header_domain_view"
        }
        fn device_type(&self) -> onnx_runtime_ir::DeviceType {
            self.cpu.device_type()
        }
        fn device_id(&self) -> onnx_runtime_ir::DeviceId {
            self.cpu.device_id()
        }
        fn resource_domain(&self) -> Option<&ResourceDomain> {
            Some(&self.domain)
        }
        fn host_payload_funding(&self) -> Option<onnx_runtime_ep_api::HostPayloadFunding> {
            match self.attestation {
                HostAttestation::ActualAllocator => self.cpu.host_payload_funding(),
                HostAttestation::SystemHost => None,
            }
        }
        fn initialize(&mut self, _: &EpConfig) -> onnx_runtime_ep_api::Result<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> onnx_runtime_ep_api::Result<()> {
            Ok(())
        }
        fn supports_op(
            &self,
            node: &onnx_runtime_ir::Node,
            opset: u64,
            shapes: &[Vec<onnx_runtime_ir::Dim>],
            dtypes: &[onnx_runtime_ir::DataType],
            layouts: &[onnx_runtime_ir::TensorLayout],
        ) -> onnx_runtime_ep_api::KernelMatch {
            self.cpu.supports_op(node, opset, shapes, dtypes, layouts)
        }
        fn get_kernel(
            &self,
            node: &onnx_runtime_ir::Node,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
            self.cpu.get_kernel(node, shapes, opset)
        }
        fn allocate(
            &self,
            bytes: usize,
            align: usize,
        ) -> onnx_runtime_ep_api::Result<DeviceBuffer> {
            self.cpu.allocate(bytes, align)
        }
        fn deallocate(&self, buffer: DeviceBuffer) -> onnx_runtime_ep_api::Result<()> {
            self.cpu.deallocate(buffer)
        }
        fn copy(
            &self,
            source: &DeviceBuffer,
            target: &mut DeviceBuffer,
            bytes: usize,
        ) -> onnx_runtime_ep_api::Result<()> {
            self.cpu.copy(source, target, bytes)
        }
        fn copy_async(
            &self,
            source: &DeviceBuffer,
            target: &mut DeviceBuffer,
            bytes: usize,
        ) -> onnx_runtime_ep_api::Result<Fence> {
            self.cpu.copy_async(source, target, bytes)
        }
        fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
            self.cpu.sync()
        }
    }
    fn empty_builder() -> crate::SessionBuilder {
        crate::InferenceSession::builder().model_graph(
            onnx_runtime_ir::Graph::new(),
            Arc::new(onnx_runtime_loader::WeightStore::new()),
        )
    }
    #[test]
    fn automatic_domain_host_must_match_the_actual_ordinary_allocator() {
        let bytes = std::mem::size_of::<Executor>() as u64;
        let a = host_fixture(bytes + 64);
        let b = host_fixture(bytes + 64);
        let buffer = b.cpu.allocate(16, 64).unwrap();
        assert_eq!(b.manager.process_used(Tier::Host), 16);
        let provider = Arc::new(DomainView {
            cpu: b.cpu.clone(),
            domain: a.domain.clone(),
            attestation: HostAttestation::ActualAllocator,
        });
        let mut session = empty_builder()
            .execution_provider(provider)
            .build()
            .unwrap();
        let error = session.enable_verify_sibling().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("domain funding differs from its actual buffer authority"),
            "{error}"
        );
        assert!(!session.verify_sibling_ready());
        assert_eq!(a.manager.process_used(Tier::Host), 0);
        assert_eq!(a.books.used(Tier::Host), 0);
        assert_eq!(b.manager.process_used(Tier::Host), 16);
        drop(session);
        let mut corrected = empty_builder()
            .execution_provider(b.cpu.clone())
            .build()
            .unwrap();
        assert!(corrected.enable_verify_sibling().unwrap());
        assert_eq!(a.manager.process_used(Tier::Host), 0);
        assert_eq!(b.manager.process_used(Tier::Host), bytes + 16);
        drop(corrected);
        assert_eq!(b.manager.process_used(Tier::Host), 16);
        b.cpu.deallocate(buffer).unwrap();
        assert_eq!(
            b.manager.process_used(Tier::Host),
            16,
            "published idle control keeps its original admission"
        );
        assert_eq!(b.books.used(Tier::Host), 16);
        assert_eq!(b.memory.retained_bytes(), 16);
        assert_eq!(b.memory.trim_idle(u64::MAX).unwrap(), 16);
        assert_eq!(b.manager.process_used(Tier::Host), 0);
        assert_eq!(b.books.used(Tier::Host), 0);
    }
    #[test]
    fn automatic_header_funding_uses_the_selected_fallback_allocator_not_primary_domain() {
        let bytes = std::mem::size_of::<Executor>() as u64;
        let a = host_fixture(bytes + 64);
        let b = host_fixture(bytes + 64);
        let buffer = b.cpu.allocate(16, 64).unwrap();
        let primary = Arc::new(DomainView {
            cpu: Arc::new(
                CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
            ),
            domain: a.domain.clone(),
            attestation: HostAttestation::SystemHost,
        });
        let mut session = empty_builder()
            .execution_provider(primary)
            .fallback_execution_provider(b.cpu.clone())
            .build()
            .unwrap();
        assert!(session.enable_verify_sibling().unwrap());
        assert_eq!(a.manager.process_used(Tier::Host), 0);
        assert_eq!(a.books.used(Tier::Host), 0);
        assert_eq!(b.manager.process_used(Tier::Host), bytes + 16);
        assert_eq!(b.books.used(Tier::Host), bytes + 16);
        drop(session);
        assert_eq!(b.manager.process_used(Tier::Host), 16);
        b.cpu.deallocate(buffer).unwrap();
        assert_eq!(
            b.manager.process_used(Tier::Host),
            16,
            "published idle control keeps its original admission"
        );
        assert_eq!(b.books.used(Tier::Host), 16);
        assert_eq!(b.memory.retained_bytes(), 16);
        assert_eq!(b.memory.trim_idle(u64::MAX).unwrap(), 16);
        assert_eq!(b.manager.process_used(Tier::Host), 0);
        assert_eq!(b.books.used(Tier::Host), 0);
    }

    #[test]
    fn direct_managed_entry_resolves_real_host_and_refuses_system_or_foreign_bypass() {
        let manager = ProcessMemoryManager::new().unwrap();
        let bytes = std::mem::size_of::<Executor>() as u64;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            bytes,
            0,
        )));
        let buffers = CpuBufferMemory::governed(&manager, books.clone()).unwrap();
        let provider = Arc::new(
            CpuExecutionProvider::initialized_with_resources(
                CpuMemoryResources::default()
                    .with_buffer_memory(buffers)
                    .unwrap(),
            )
            .unwrap(),
        );
        let mut direct = crate::InferenceSession::from_graph_with_provider(
            onnx_runtime_ir::Graph::new(),
            Arc::new(onnx_runtime_loader::WeightStore::new()),
            std::path::Path::new("."),
            provider.clone(),
            None,
        )
        .unwrap();
        assert!(direct.enable_verify_sibling().unwrap());
        assert_eq!(manager.process_used(Tier::Host), bytes);
        assert_eq!(books.used(Tier::Host), bytes);
        drop(direct);
        assert_eq!(manager.process_used(Tier::Host), 0);
        let mut bypass = crate::InferenceSession::builder()
            .model_graph(
                onnx_runtime_ir::Graph::new(),
                Arc::new(onnx_runtime_loader::WeightStore::new()),
            )
            .execution_provider(provider.clone())
            .sibling_executor_storage(SiblingStoragePolicy::SystemHost)
            .build()
            .unwrap();
        let error = bypass.enable_verify_sibling().unwrap_err();
        assert!(error.to_string().contains("cannot bypass"), "{error}");
        assert!(!bypass.verify_sibling_ready());
        assert_eq!(manager.process_used(Tier::Host), 0);
        drop(bypass);
        let foreign_manager = ProcessMemoryManager::new().unwrap();
        let foreign_books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            bytes,
            0,
        )));
        let authority = foreign_manager
            .register_authority(
                DeviceKey::HOST,
                "foreign header books",
                Arc::new(()),
                foreign_books.clone(),
            )
            .unwrap();
        let domain = onnx_runtime_ep_api::resources::ResourceDomain::new(&foreign_manager);
        let funding = HostExecutorFunding::new(
            domain
                .register_funding(authority, "foreign header owner")
                .unwrap(),
        )
        .unwrap();
        let mut foreign = crate::InferenceSession::builder()
            .model_graph(
                onnx_runtime_ir::Graph::new(),
                Arc::new(onnx_runtime_loader::WeightStore::new()),
            )
            .execution_provider(provider)
            .sibling_executor_storage(SiblingStoragePolicy::HostFunding(funding))
            .build()
            .unwrap();
        let error = foreign.enable_verify_sibling().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("different authorities or process managers"),
            "{error}"
        );
        assert!(!foreign.verify_sibling_ready());
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(foreign_manager.process_used(Tier::Host), 0);
        assert_eq!(foreign_books.used(Tier::Host), 0);
    }
}
