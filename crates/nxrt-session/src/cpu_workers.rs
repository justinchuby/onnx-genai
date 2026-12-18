//! A loaded-model prerequisite, not a complete governed Engine worker factory.

use std::{path::Path, sync::Arc};

use nxrt_ep_cpu::{CpuExecutionProvider, CpuMemoryResources};
use nxrt_ir::Graph;
use nxrt_loader::{EpContextDumpConfig, ModelMetadata, WeightStore};

use crate::{ExecutionProviderOrder, InferenceSession, SessionError, error::Result};

/// Immutable external-mapped CPU model descriptors and their existing backing.
///
/// Each worker has a fresh provider, executor identity, scratch, kernel caches,
/// bindings, outputs and trace state. Only the already loaded external weight
/// store is shared. No model files or external weights are reopened or reparsed.
/// Inline payloads, heap-backed value attributes (including strings/opaque
/// bytes and numeric lists), Constant kernels, nested graphs/functions, sparse
/// data, unresolved attribute references, EPContext and existing decode-inline/
/// verify siblings are explicitly refused, independent of payload contents.
/// Scalar and type-descriptor attributes remain metadata. Their descriptors,
/// type lists, node/value names and model metadata can still allocate IR heap;
/// cloning that descriptive heap is not payload admission or a whole-heap limit.
///
/// `CpuMemoryResources` governs workspace and derived/packed weight caches. It
/// does NOT newly meter ordinary provider allocations, IR or session buffers.
/// Before enabling Engine/server workers, the caller must separately admit
/// per-worker KV and general buffer residency and retain the Engine's existing
/// fixed-model-weight lease for the entire lifetime of this plan and its workers.
/// An `Arc<WeightStore>` preserves the store's backing and any admission leases
/// explicitly acquired by its mapping policy. A standalone store without that
/// policy proves no accounting coverage; inline/IR payloads remain outside it.
#[derive(Clone)]
pub struct CpuWorkerPlan {
    load_limits: nxrt_loader::OnnxLoadLimits,
    runtime_policy: crate::SessionRuntimePolicy,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    graph: Arc<Graph>,
    weights: Arc<WeightStore>,
    model_metadata: ModelMetadata,
}

impl InferenceSession {
    /// Freeze the supported loaded CPU ownership profile without moving or
    /// exposing any mutable state of this executor to a second worker.
    pub fn cpu_worker_plan(&self) -> Result<CpuWorkerPlan> {
        if self.decode_inline_exec.is_some() || self.verify_exec.is_some() {
            return Err(SessionError::UnsupportedCpuWorkerPlan {
                reason: "decode-inline or speculative verify siblings have separate mutable execution state; disable those modes for this initial profile".into(),
            });
        }
        self.exec.require_selected(|| SessionError::UnsupportedCpuWorkerPlan {
            reason: "the loaded executor is heterogeneous or is not CPU; GPU/provider state cannot be shared by this CPU-only plan".into(),
        })?;
        let exec = self.exec.core();
        let (graph, weights) = exec.cpu_worker_parts()?;
        Ok(CpuWorkerPlan {
            load_limits: exec.load_limits(),
            runtime_policy: exec.runtime_policy(),
            execution_resources: exec.execution_resources().cloned(),
            graph: Arc::new(graph),
            weights,
            model_metadata: self.model_metadata.clone(),
        })
    }
}

impl CpuWorkerPlan {
    /// Build on the owning worker thread with explicit model-authority resources.
    ///
    /// No memory budget is copied or created here. Engine integrations must
    /// supply resources over the same model-wide authorities, retain the fixed
    /// weight accounting owner, and admit their ordinary buffers/KV separately.
    /// Governed derived weights without a workspace pool are not rejected just
    /// because it is incomplete for some kernels: the CPU provider validates
    /// the pool at the first actual workspace demand and fails closed there.
    /// Zero-workspace graphs can therefore use governed derived-weight resources
    /// without constructing an otherwise unused workspace pool.
    pub fn build_worker(&self, resources: CpuMemoryResources) -> Result<InferenceSession> {
        if !resources.has_governed_weights() {
            return Err(SessionError::UnsupportedCpuWorkerPlan {
                reason: "CPU worker derived-weight resources are ungoverned; construct DerivedWeightMemory::governed from the model's shared Host authority before building the worker".into(),
            });
        }
        let provider = Arc::new(CpuExecutionProvider::initialized_with_resources(resources)?);
        let sibling_storage = crate::SiblingStoragePolicy::from_host_provider(provider.as_ref())?;
        let worker = InferenceSession::from_parts(
            self.graph.as_ref().clone(),
            Arc::clone(&self.weights),
            Path::new("."),
            EpContextDumpConfig::default(),
            self.model_metadata.clone(),
            crate::SessionExecutionConfig {
                load_limits: self.load_limits,
                runtime_policy: self.runtime_policy,
                sibling_storage: Some(sibling_storage),
                providers: ExecutionProviderOrder::new(provider),
                fallback_provider: None,
                execution_resources: self.execution_resources.clone(),
                shared_weights: None,
                placement_plan: None,
            },
        )?;
        // Fresh placement must not silently introduce an inline constant or
        // initializer upload. Failure drops the newly constructed executor and
        // its caches; the source executor and the immutable plan are untouched.
        worker.exec.core().validate_cpu_worker_ownership()?;
        Ok(worker)
    }
}

#[cfg(test)]
mod tests;
