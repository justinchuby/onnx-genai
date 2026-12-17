//! The [`CpuExecutionProvider`]: a host execution provider backed by pure-Rust
//! reference kernels (`docs/architecture/ORT2.md` §4.4).
//!
//! # Memory & safety invariants (ep-api safety review)
//!
//! This EP is the allocator/deallocator for every buffer it hands out. It
//! upholds the five must-hold invariants from the ep-api safety review:
//!
//! 1. **View bounds** — kernels only read/write within the extent a
//!    [`TensorView`](onnx_runtime_ep_api::TensorView)'s shape/strides/offset
//!    describe; the caller that owns the backing buffer verifies storage bounds
//!    via [`crate::strided::view_in_bounds`] before dispatch (a `TensorView`
//!    cannot see its allocation size).
//! 2. **Single-free** — every [`allocate`](CpuExecutionProvider::allocate)
//!    pairs with exactly one [`deallocate`](CpuExecutionProvider::deallocate);
//!    `DeviceBuffer` has no `Drop`, so a dropped handle leaks but never
//!    double-frees.
//! 3. **No cross-EP free** — `deallocate`/`copy` assert the buffer's device
//!    matches this EP's device.
//! 4. **`copy` size** — `copy`/`copy_async` reject `size` larger than either
//!    endpoint.
//! 5. **Thread-affine allocators** — N/A: host `malloc` addresses are portable,
//!    so `DeviceBuffer` is soundly `Send`/`Sync` (documented in ep-api).

use onnx_runtime_ep_api::{
    Cost, DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, Kernel, KernelMatch,
    OpRegistry, Result, deny, structural_input_bytes,
};
use onnx_runtime_ir::{DataType, DeviceId, DeviceType, Node, Shape, TensorLayout};

use crate::CpuMemoryResources;
use crate::kernels::build_cpu_registry_with_resources;
use crate::optimizer::{
    cpu_compute_optimization_passes, cpu_routed_preparation_passes, cpu_sparse_preparation_passes,
};

/// CPU execution provider. Always available; the fallback EP for any op.
///
/// Holds the CPU op → kernel-factory registry, built once at construction. The
/// registry is also exposed to the session (Track D) so placement and kernel
/// instantiation share one source of truth.
pub struct CpuExecutionProvider {
    standalone: bool,
    device: DeviceId,
    initialized: bool,
    context: std::sync::Arc<CpuExecutionContext>,
    graph_compiler: Option<std::sync::Arc<dyn onnx_runtime_ep_api::GraphKernelCompiler>>,
    expert_target: Option<std::sync::Arc<ExpertBodyTarget>>,
}

struct ExpertBodyTarget {
    provider: std::sync::Arc<dyn ExecutionProvider>,
    eligible_experts: ExpertEligibility,
    placement: onnx_runtime_ep_api::ExpertPlacementPolicy,
}

#[derive(Debug)]
enum ExpertEligibility {
    All,
    Ids(Vec<usize>),
}
impl ExpertEligibility {
    fn last(&self) -> Option<&usize> {
        match self {
            Self::All => None,
            Self::Ids(ids) => ids.last(),
        }
    }
    fn resolve(&self, count: usize) -> Vec<usize> {
        match self {
            Self::All => (0..count).collect(),
            Self::Ids(ids) => ids.clone(),
        }
    }
}

/// One immutable resource family shared by the facade and every native leaf.
/// In particular the lazy local workspace belongs here, not to each fork.
struct CpuExecutionContext {
    backend: crate::CpuBackend,
    registry: OpRegistry,
    resources: CpuMemoryResources,
    local_workspace: std::sync::OnceLock<
        std::result::Result<
            onnx_runtime_memory_governor::HostWorkspacePool,
            std::sync::Arc<onnx_runtime_memory_governor::HostPoolError>,
        >,
    >,
    /// Where this EP's buffers come from.
    ///
    /// The same `DeviceAllocator` contract the ONNX Runtime side uses, so an
    /// allocator a caller writes serves both backends instead of having to be
    /// written twice. Defaults to `HostAllocator`, which is the `std::alloc`
    /// code this EP used to inline.
    memory: std::sync::Arc<dyn onnx_runtime_memory_api::DeviceAllocator>,
}

impl std::fmt::Debug for CpuExecutionProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuExecutionProvider")
            .field("device", &self.device)
            .field("backend", &self.context.backend)
            .field("initialized", &self.initialized)
            .field("registered_ops", &self.context.registry.len())
            .finish()
    }
}

/// The allocator every CPU EP uses unless a caller installs another.
///
/// # Why this is not `HostAllocator`
///
/// Graph outputs are handed to the caller by *moving* the produced buffer out of
/// the executor, which is zero-copy but forfeits that value's cross-run buffer
/// reuse: the next run allocates the output afresh. For an output large enough
/// that glibc serves it with `mmap` — every attention activation and every
/// present-KV tensor in a real model — that means a fresh, demand-zeroed mapping
/// per run, so each page traps and is zeroed by the kernel before the first
/// store to it can retire. Measured on a Whisper cross-attention graph with a
/// 180 MB output, this was exactly one `mmap`/`munmap` pair and 511 minor faults
/// **per run**, against an ONNX Runtime arm that pays neither because its CPU
/// allocator reuses memory it already owns.
///
/// [`LargeAllocCache`] recycles exactly that band and delegates everything
/// smaller to `HostAllocator` untouched, so the small-allocation path this
/// project already measured as best-served-by-the-system-allocator is unchanged.
///
/// Set `ONNX_GENAI_HOST_ALLOC_CACHE_BYTES=0` to get the old behaviour back.
///
/// # Why one cache per EP rather than one per process
///
/// The executor allocates a moved-out output through its own EP and hands that
/// same EP to the resulting tensor, so the matching free comes back to the EP
/// that made the allocation. Scoping the cache to the EP therefore loses no
/// reuse, and it bounds retention by the session's life instead of the
/// process's.
fn default_cpu_memory() -> std::sync::Arc<dyn onnx_runtime_memory_api::DeviceAllocator> {
    std::sync::Arc::new(onnx_runtime_memory_governor::LargeAllocCache::default())
}

impl CpuExecutionProvider {
    /// The explicit expert target determines which boundaries must survive an
    /// enclosing device claim. Ordinary CPU/plugin placement retains its prior
    /// optimization order and does not preempt standard grouped device kernels.
    fn expert_boundary_passes(
        &self,
    ) -> Vec<Box<dyn onnx_runtime_ir::graph_rewrite::OptimizationPass>> {
        let cached_experts = self.expert_target.as_ref().is_some_and(|target| {
            matches!(
                target.placement,
                onnx_runtime_ep_api::ExpertPlacementPolicy::Cached(_)
            )
        });
        let mut passes: Vec<Box<dyn onnx_runtime_ir::graph_rewrite::OptimizationPass>> = Vec::new();
        if cached_experts {
            passes.push(Box::new(
                onnx_runtime_optimizer::routed_moe::softmax_first_expand::Expand,
            ));
        }
        passes.extend(cpu_routed_preparation_passes());
        if self.context.registry.supports(
            onnx_runtime_ir::routed_moe::softmax_first::OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ) {
            // Source arithmetic must be recognized before CPU SiLU/identity
            // rewrites; this remains immediately after grouped normalization.
            let fusion = onnx_runtime_optimizer::routed_moe::softmax_first::Fusion::new(
                crate::kernels::routed_moe::softmax_first::admits,
            );
            // Independent projection placement already owns bounded encoded
            // caches. Keep source routing and the complete activation barrier
            // when both projection programs can use that configured driver.
            let fusion = if cached_experts {
                fusion.preserve_placeable_projections()
            } else {
                fusion
            };
            // Routed source arithmetic must see all earlier grouped boundary
            // normalizations, regardless of how many preparatory passes exist.
            passes.push(Box::new(fusion));
        }
        passes
    }

    /// Construct a CPU EP bound to `CPU:0` with all Phase-1 kernels registered.
    pub fn new() -> Result<Self> {
        Self::with_resources(CpuMemoryResources::default())
    }

    /// Construct all CPU factories with the same immutable session resources.
    pub fn with_resources(resources: CpuMemoryResources) -> Result<Self> {
        Ok(Self::with_resources_and_backend(
            resources,
            crate::CpuBackend::from_env()?,
        ))
    }

    /// Construct an explicitly configured CPU EP without reading process settings.
    pub fn with_resources_and_backend(
        resources: CpuMemoryResources,
        backend: crate::CpuBackend,
    ) -> Self {
        Self::shared_kernels(resources, true, backend)
    }

    /// CPU provider for ORT: retain legacy Celu and omit standalone-only kernels and passes.
    pub fn for_ort_plugin() -> Result<Self> {
        Ok(Self::for_ort_plugin_with_backend(
            crate::CpuBackend::from_env()?,
        ))
    }

    /// Construct an ORT CPU EP with an already resolved immutable backend.
    pub fn for_ort_plugin_with_backend(backend: crate::CpuBackend) -> Self {
        Self::shared_kernels(CpuMemoryResources::default(), false, backend)
    }

    /// The immutable backend used by this provider and its native forks.
    pub fn backend(&self) -> crate::CpuBackend {
        self.context.backend
    }

    fn shared_kernels(
        resources: CpuMemoryResources,
        standalone: bool,
        backend: crate::CpuBackend,
    ) -> Self {
        Self {
            standalone,
            device: DeviceId::cpu(),
            initialized: false,
            context: std::sync::Arc::new(CpuExecutionContext {
                registry: build_cpu_registry_with_resources(resources.clone(), standalone, backend),
                backend,
                resources,
                local_workspace: std::sync::OnceLock::new(),
                memory: default_cpu_memory(),
            }),
            graph_compiler: None,
            expert_target: None,
        }
    }

    /// Take ordinary tensor buffers from `memory` instead of the system allocator.
    /// Workspace backing is explicitly supplied by CpuMemoryResources; its pool
    /// owns the managed charge and must not stack on this allocator's idle cache.
    ///
    /// The same `DeviceAllocator` a caller installs on the ONNX Runtime side.
    /// That is the point of the contract living in a crate both backends
    /// depend on: an allocator is written once, not once per backend.
    pub fn with_memory(
        mut self,
        memory: std::sync::Arc<dyn onnx_runtime_memory_api::DeviceAllocator>,
    ) -> Result<Self> {
        self.context_mut()?.memory = memory;
        Ok(self)
    }

    fn context_mut(&mut self) -> Result<&mut CpuExecutionContext> {
        std::sync::Arc::get_mut(&mut self.context).ok_or_else(|| EpError::KernelFailed(
            "CPU execution context is already shared with a native graph; configure its allocator before publishing or forking the provider, rather than splitting its workspace and memory authorities".into()
        ))
    }

    /// Install the host runtime's graph compiler. Native leaf forks omit this
    /// hook so compiling a control-flow graph cannot recursively compile itself.
    pub fn with_graph_compiler(
        mut self,
        compiler: std::sync::Arc<dyn onnx_runtime_ep_api::GraphKernelCompiler>,
    ) -> Self {
        self.graph_compiler = Some(compiler);
        self
    }

    /// Explicit expert eligibility and placement policy for factories that
    /// export complete programs. StaticEligible preserves fixed placement;
    /// EstimatedCosts selects once per complete routed group. All other
    /// factories retain their ordinary CPU execution.
    /// The target must compile caller-provided Host tensor boundaries. Native
    /// leaf forks retain this policy without retaining the control-flow hook.
    /// If an exporting factory rejects this source encoding, configuration
    /// fails with its reason instead of silently changing requested placement.
    pub fn fork_with_expert_body_provider(
        &self,
        provider: std::sync::Arc<dyn ExecutionProvider>,
        mut eligible_experts: Vec<usize>,
        placement: onnx_runtime_ep_api::ExpertPlacementPolicy,
    ) -> Result<std::sync::Arc<Self>> {
        if !self.initialized {
            return Err(EpError::KernelFailed("initialize the CPU provider before forking an expert placement context; this fork must share the original initialized memory/workspace authorities".into()));
        }
        eligible_experts.sort_unstable();
        if eligible_experts.is_empty() || eligible_experts.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(EpError::KernelFailed("eligible expert placement requires a nonempty set of distinct global expert IDs; supply each target expert once".into()));
        }
        self.fork_expert_target(
            provider,
            ExpertEligibility::Ids(eligible_experts),
            placement,
        )
    }

    /// Select every expert independently for each exporting operator's actual bank.
    /// Unlike an explicit ID list, this supports different expert counts per node.
    pub fn fork_with_all_expert_body_provider(
        &self,
        provider: std::sync::Arc<dyn ExecutionProvider>,
        placement: onnx_runtime_ep_api::ExpertPlacementPolicy,
    ) -> Result<std::sync::Arc<Self>> {
        self.fork_expert_target(provider, ExpertEligibility::All, placement)
    }

    fn fork_expert_target(
        &self,
        provider: std::sync::Arc<dyn ExecutionProvider>,
        eligible_experts: ExpertEligibility,
        placement: onnx_runtime_ep_api::ExpertPlacementPolicy,
    ) -> Result<std::sync::Arc<Self>> {
        if !self.initialized {
            return Err(EpError::KernelFailed("initialize the CPU provider before forking expert placement; retain the original memory/workspace authorities".into()));
        }
        Ok(std::sync::Arc::new(Self {
            standalone: self.standalone,
            device: self.device,
            initialized: true,
            context: self.context.clone(),
            graph_compiler: self.graph_compiler.clone(),
            expert_target: Some(std::sync::Arc::new(ExpertBodyTarget {
                provider,
                eligible_experts,
                placement,
            })),
        }))
    }

    fn expert_builder(
        &self,
        graph: &onnx_runtime_ir::Graph,
        node: &Node,
    ) -> Result<Option<Box<dyn onnx_runtime_ep_api::ExpertProgramBuilder>>> {
        let Some(opset) = graph.effective_opset(node) else {
            return Ok(None);
        };
        let Some(factory) = self
            .context
            .registry
            .lookup(&node.op_type, node.domain(), opset)
        else {
            return Ok(None);
        };
        let builder = factory.expert_program(graph, node).map_err(|source| {
            EpError::KernelFailed(format!(
                "expert program export for node #{} {}::{}: {source}",
                node.id().0,
                node.domain(),
                node.op_type
            ))
        })?;
        if let (Some(builder), Some(target)) = (&builder, &self.expert_target)
            && target
                .eligible_experts
                .last()
                .is_some_and(|&id| id >= builder.experts())
        {
            return Err(EpError::KernelFailed(format!(
                "node #{} expert placement {:?} is outside 0..{}; select global expert IDs valid for this node",
                node.id().0,
                target.eligible_experts,
                builder.experts()
            )));
        }
        Ok(builder)
    }

    pub fn fork_for_native_execution(&self) -> Result<std::sync::Arc<Self>> {
        if !self.initialized {
            return Err(EpError::KernelFailed("cannot fork an uninitialized CPU execution context; initialize the provider before compiling native graphs".into()));
        }
        Ok(std::sync::Arc::new(Self {
            standalone: self.standalone,
            device: self.device,
            initialized: true,
            context: std::sync::Arc::clone(&self.context),
            graph_compiler: None,
            expert_target: self.expert_target.clone(),
        }))
    }

    /// Construct and initialize a CPU EP with explicit session memory resources.
    pub fn initialized_with_resources(resources: CpuMemoryResources) -> Result<Self> {
        let mut ep = Self::with_resources(resources)?;
        ep.initialize(&Default::default())?;
        Ok(ep)
    }

    fn workspace_pool(&self) -> Result<&onnx_runtime_memory_governor::HostWorkspacePool> {
        if let Some(pool) = self.context.resources.workspace_pool() {
            return Ok(pool);
        }
        if self.context.resources.has_governed_weights() {
            return Err(EpError::KernelFailed("CPU workspace has governed weights but no Host workspace resource domain; supply CpuMemoryResources::with_workspace_pool from the same model governor before constructing the provider".into()));
        }
        self.context
            .local_workspace
            .get_or_init(|| {
                onnx_runtime_memory_governor::HostWorkspacePool::ungoverned()
                    .map_err(std::sync::Arc::new)
            })
            .as_ref()
            .map_err(|source| EpError::Backend {
                operation: "construct ungoverned CPU execution workspace",
                source: Box::new(source.clone()),
            })
    }

    /// Borrow the CPU op registry (shared with the session layer).
    pub fn registry(&self) -> &OpRegistry {
        &self.context.registry
    }
}

/// Smallest host copy worth splitting across threads.
///
/// Calibrated **in the session**, not in a micro-benchmark. A loop that copies
/// the same buffer repeatedly measures an L3-resident copy and says the
/// crossover is tens of MiB; the session copies a graph input that the previous
/// run's output and intermediates have already evicted, so the read comes from
/// DRAM and parallelises far earlier. Trusting the micro-benchmark set this
/// threshold 6x too high and left a 3.3x win on the floor.
///
/// Measured with `bench_generic --phase-profile`, `run_scoped.bind_inputs`
/// microseconds per run, 25 runs after 10 warmups, 16-thread decode budget,
/// median of 3 interleaved repetitions on an AMD EPYC 9V74 (16C/32T, 32 MiB L3)
/// shared with other tenants:
///
/// `input` is the total over a graph's inputs; the `kvcat_*` rows take two large
/// past-KV tensors each, so the per-tensor size that actually decides the path
/// is half the figure shown.
///
/// | graph | input | serial | parallel | parallel/serial |
/// |---|--:|--:|--:|--:|
/// | `sm_decode_h32_kv1024` | 0.125 MiB | **4.8 us** | 108.5 | 22.6x worse |
/// | `sm_decode_h32_kv4096` | 0.5 MiB | **15.6** | 134.9 | 8.6x worse |
/// | `sm_decode_h32_kv8192` | 1 MiB | **31.5** | 130.4 | 4.1x worse |
/// | `rope_llama3_s1` | 2 MiB | **62.2** | 231.4 | 3.7x worse |
/// | `tr_bert_b8_s128` | 3 MiB | 372.6 | **120.9** | 3.1x better |
/// | `rope_llama3_s128` | 4 MiB | 353.4 | **255.9** | 1.4x better |
/// | `sm_bert_b8_s128` | 6 MiB | 391.8 | **126.1** | 3.1x better |
/// | `tr_llama3_s512` | 8 MiB | 589.8 | **178.3** | 3.3x better |
/// | `rope_llama3_s512` | 10 MiB | 718.0 | **314.9** | 2.3x better |
/// | `kvcat_llama3_p2047` | 16 MiB | 698.8 | **645.6** | 1.08x better |
/// | `kvcat_llama3_p4095` | 32 MiB | 1714.9 | **1525.6** | 1.12x better |
/// | `kvcat_llama3_p8191` | 64 MiB | 3501.3 | **3032.9** | 1.15x better |
/// | `kvcat_llama3_b8_p2047` | 128 MiB | 7377.6 | **7188.5** | 1.03x better |
///
/// Two honest caveats about that table:
///
/// * The cliff between 2 MiB (3.7x worse) and 3 MiB (3.1x better) is not really
///   a *size* effect. Below it the serial copy runs at 33-34 GB/s, which is a
///   cache-resident rate; above it, at 8-12 GB/s, which is a DRAM rate. What the
///   threshold actually separates is "the input survives in L3 between runs"
///   from "it does not", and byte count is only a proxy for that. A model whose
///   working set happens to stay resident above the threshold would pay the
///   fan-out for nothing.
/// * That fan-out is ~110 us here, which is large for Rayon and reflects a
///   contended host where waking eight sleeping workers waits on the OS
///   scheduler. On an idle machine it is smaller and the threshold could be
///   lower; it is not tuned for the idle case because production hosts are not
///   idle.
///
/// So the threshold sits at 4 MiB: above every measured loss, at or below every
/// measured win, and one whole step clear of the 2 MiB cliff rather than
/// balanced on it. The 3 MiB win is knowingly left on the floor to buy that
/// margin.
const HOST_COPY_PARALLEL_MIN_BYTES: usize = 4 << 20;

#[cfg(test)]
thread_local! {
    /// Per-thread threshold override for tests.
    static TEST_HOST_COPY_THRESHOLD: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Active parallel host-copy threshold.
fn host_copy_parallel_min_bytes() -> usize {
    #[cfg(test)]
    if let Some(forced) = TEST_HOST_COPY_THRESHOLD.with(std::cell::Cell::get) {
        return forced;
    }
    HOST_COPY_PARALLEL_MIN_BYTES
}

/// Workers available to a host copy: the decode budget, never the raw machine.
///
/// Only call this once a copy is known to be over the threshold:
/// `rayon::current_num_threads()` initialises the global Rayon pool, so calling
/// it on the small-copy path would spawn worker threads in processes that never
/// run a parallel kernel.
///
/// `rayon::current_num_threads()` is the whole machine unless something bounded
/// the global pool. `--native-threads` / `ONNX_GENAI_CPU_DECODE_THREADS` does
/// bound it (`bound_process_to_decode_budget`), so reading the pool here
/// respects an explicit budget while still capping at 8. The cap is an a priori
/// choice, not a measured optimum - a host copy is bandwidth-bound, so widening
/// the fan-out should only add workers to wake for the same DRAM - and the whole
/// ladder above was measured at this cap. No width sweep is included, so 8 is
/// not demonstrated to beat 16.
fn host_copy_workers() -> usize {
    rayon::current_num_threads().clamp(1, 8)
}

#[cfg(test)]
thread_local! {
    /// Test-only count of copies that actually took the parallel path, per
    /// thread.
    ///
    /// Without it a test that sets the threshold to 1 proves nothing on a
    /// machine whose Rayon pool is one worker wide - it would silently measure
    /// the serial path twice and pass. CI runners are exactly such machines. It
    /// is thread-local, not a global atomic, so a concurrently running test
    /// cannot bump another test's count and make its non-vacuity check pass
    /// spuriously.
    static PARALLEL_HOST_COPIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `dst.copy_from_slice(src)`, split across the decode budget when that is
/// faster and byte-for-byte identical either way.
///
/// May be called from inside a Rayon worker. The nested `par_chunks` then runs
/// on the same global pool, which Rayon supports - the outer worker
/// participates rather than blocking - so there is no deadlock, only a wider
/// split than the caller may expect.
fn copy_host_bytes(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    // Size first, and *only* size: this is a cached atomic load, whereas
    // `host_copy_workers` calls `rayon::current_num_threads()`, which
    // initialises the global Rayon pool on first use. Asking it here would
    // spawn a thread pool in every process that binds a graph input, including
    // ones that never run a parallel kernel. Below the threshold nothing may
    // touch Rayon.
    let threshold = host_copy_parallel_min_bytes();
    if threshold == 0 || src.len() < threshold {
        dst.copy_from_slice(src);
        return;
    }
    let workers = host_copy_workers();
    if workers < 2 {
        dst.copy_from_slice(src);
        return;
    }
    // Equal contiguous chunks, so no worker straddles the boundary and the
    // union is exactly `src`. `par_chunks_mut`/`par_chunks` walk the same
    // split, so chunk `i` of the destination receives chunk `i` of the source.
    #[cfg(test)]
    PARALLEL_HOST_COPIES.with(|n| n.set(n.get() + 1));
    let chunk = src.len().div_ceil(workers);
    use rayon::prelude::*;
    dst.par_chunks_mut(chunk)
        .zip(src.par_chunks(chunk))
        .for_each(|(d, s)| d.copy_from_slice(s));
}

fn current_workspace_context() -> onnx_runtime_ep_api::WorkspaceContextKey {
    // Outside a worker, kernels use Rayon's lazy, immutable global pool.
    // Do not initialize that pool for graphs that need no Rayon workspace.
    if rayon::current_thread_index().is_none() {
        onnx_runtime_ep_api::WorkspaceContextKey::STABLE
    } else {
        onnx_runtime_ep_api::WorkspaceContextKey::new(rayon::current_num_threads() as u64)
    }
}

// Restore whichever owner remains on refusal, error or unwind. Tight retirement
// consumes the old owner; optional upgrade may leave its funded successor.
struct ManagedHostWorkspaceSlot<'a> {
    slot: &'a mut Option<onnx_runtime_ep_api::WorkspaceAllocation>,
    owner: Option<Box<onnx_runtime_memory_governor::ManagedAllocation>>,
    device: DeviceId,
}
impl Drop for ManagedHostWorkspaceSlot<'_> {
    fn drop(&mut self) {
        *self.slot = self.owner.take().map(|owner| {
            onnx_runtime_ep_api::WorkspaceAllocation::new(DeviceBuffer::from_managed_allocation(
                owner,
                self.device,
            ))
        });
    }
}

impl<'a> ManagedHostWorkspaceSlot<'a> {
    fn take(
        slot: &'a mut Option<onnx_runtime_ep_api::WorkspaceAllocation>,
        device: DeviceId,
    ) -> Result<Self> {
        // This adapter reconstructs a reusable descriptor after optional growth.
        // A one-way retirement request cannot be weakened by that transfer.
        if slot
            .as_ref()
            .is_some_and(|workspace| workspace.buffer().requires_backing_release())
        {
            return Err(EpError::KernelFailed(
                "CPU Host workspace is marked for backing release and cannot be reused or upgraded; retire this exact owner before allocating another workspace".into(),
            ));
        }
        if let Some(previous) = slot.as_ref()
            && (previous.device() != device || previous.managed_owner().is_none())
        {
            return Err(EpError::KernelFailed(format!(
                "CPU Host workspace operation requires its own managed Host allocation on {:?}, got {:?} with managed ownership={}; retain and return the original provider owner",
                device,
                previous.device(),
                previous.managed_owner().is_some()
            )));
        }
        let owner = slot.take().map(|workspace| {
            let Ok(onnx_runtime_ep_api::BoundBufferOwnership::Managed(owner)) =
                workspace.into_buffer().into_bound_ownership()
            else {
                unreachable!("exclusive preflight proved managed workspace ownership")
            };
            owner
        });
        Ok(Self {
            slot,
            owner,
            device,
        })
    }
}

impl onnx_runtime_ep_api::SynchronousHostWorkspace for CpuExecutionProvider {
    fn try_upgrade(
        &self,
        current: &mut Option<onnx_runtime_ep_api::WorkspaceAllocation>,
        preferred: u64,
        alignment: usize,
        role: onnx_runtime_memory_api::MemoryRole,
    ) -> Result<bool> {
        let target =
            onnx_runtime_memory_governor::TightWorkspaceRequest::new(preferred, alignment, role)
                .map_err(|source| EpError::Backend {
                    operation: "validate optional CPU Host workspace upgrade",
                    source: Box::new(source),
                })?;
        let pool = self.workspace_pool()?;
        let mut restore = ManagedHostWorkspaceSlot::take(current, self.device)?;
        pool.try_upgrade(&mut restore.owner, target)
            .map_err(|source| EpError::Backend {
                operation: "upgrade optional CPU Host workspace",
                source: Box::new(source),
            })
    }

    fn replace_tight(
        &self,
        old: &mut Option<onnx_runtime_ep_api::WorkspaceAllocation>,
        minimum: u64,
        alignment: usize,
        role: onnx_runtime_memory_api::MemoryRole,
    ) -> Result<onnx_runtime_ep_api::WorkspaceAllocation> {
        let request =
            onnx_runtime_memory_governor::TightWorkspaceRequest::new(minimum, alignment, role)
                .map_err(|source| EpError::Backend {
                    operation: "validate CPU cold workspace replacement",
                    source: Box::new(source),
                })?;
        let pool = self.workspace_pool()?;
        let mut restore = ManagedHostWorkspaceSlot::take(old, self.device)?;
        let owner = pool
            .replace_tight(&mut restore.owner, request)
            .map_err(|source| EpError::Backend {
                operation: "replace CPU cold Host workspace",
                source: Box::new(source),
            })?;
        Ok(onnx_runtime_ep_api::WorkspaceAllocation::new(
            DeviceBuffer::from_managed_allocation(owner, self.device),
        ))
    }
}

fn specialized_gguf_node(op: &Node) -> Option<(Node, u64)> {
    let specialized = onnx_runtime_ep_nxrt_ops::gguf::specialize_verified(op)?;
    let opset = if specialized.is_default_domain() {
        29
    } else {
        1
    };
    Some((specialized, opset))
}

impl ExecutionProvider for CpuExecutionProvider {
    fn resource_domain(&self) -> Option<&onnx_runtime_ep_api::resources::ResourceDomain> {
        self.context.resources.resource_domain()
    }

    fn supports_overridable_initializer_inputs(&self) -> bool {
        self.graph_compiler.is_none()
    }

    fn nested_graph_policy(&self) -> onnx_runtime_ep_api::NestedGraphPolicy {
        self.graph_compiler.as_ref().map_or(
            onnx_runtime_ep_api::NestedGraphPolicy::PartitionIndependently,
            |compiler| compiler.nested_graph_policy(),
        )
    }

    fn claim_graph(&self, graph: &onnx_runtime_ir::Graph) -> Result<Vec<onnx_runtime_ir::NodeId>> {
        let mut claims = match &self.graph_compiler {
            Some(compiler) => {
                // Borrow a hook-free facade during discovery: no executor or
                // workspace is built, and recursive capability queries terminate.
                let leaf = Self {
                    standalone: self.standalone,
                    device: self.device,
                    initialized: self.initialized,
                    context: std::sync::Arc::clone(&self.context),
                    graph_compiler: None,
                    expert_target: self.expert_target.clone(),
                };
                compiler.claim_graph(graph, &leaf)
            }
            None => Ok(Vec::new()),
        }?;
        if self.expert_target.is_some() {
            for (id, node) in graph.nodes().iter() {
                if self.expert_builder(graph, node)?.is_some() && !claims.contains(&id) {
                    claims.push(id);
                }
            }
        }
        Ok(claims)
    }

    fn get_graph_kernel(
        &self,
        request: onnx_runtime_ep_api::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        if let Some(target) = &self.expert_target
            && let Some(builder) = self.expert_builder(request.graph, request.node)?
        {
            if request.inputs != request.node.inputs() || shapes.len() != request.inputs.len() {
                return Err(EpError::KernelFailed(format!(
                    "expert node #{} requires its original positional input boundary and matching shapes; preserve the selected factory's input slots",
                    request.node.id().0
                )));
            }
            let graph = builder.graph();
            let nodes = graph
                .topological_order()
                .map_err(|error| EpError::KernelFailed(format!("expert body topology: {error}")))?;
            let body =
                target
                    .provider
                    .get_tensor_body_kernel(onnx_runtime_ep_api::TensorBodyRequest {
                        initializer_resolver: request.initializer_resolver,
                        execution_resources: request.execution_resources,
                        output_storage:
                            onnx_runtime_ep_api::TensorBodyOutputStorage::CallerProvided,
                        scope: request.scope,
                        graph,
                        nodes: &nodes,
                        inputs: graph.inputs(),
                        outputs: graph.outputs(),
                    })?;
            let eligible = target.eligible_experts.resolve(builder.experts());
            return builder.finish(
                body,
                target.provider.clone(),
                &eligible,
                target.placement,
                onnx_runtime_ep_api::ExpertProgramContext {
                    scope: request.scope,
                    resources: request.execution_resources.cloned(),
                },
            );
        }
        let compiler = self.graph_compiler.as_ref().ok_or_else(|| EpError::KernelFailed(format!(
            "CPU graph node #{} has no compiler; install a GraphKernelCompiler before claiming graph-backed nodes", request.node.id().0
        )))?;
        compiler.compile(request, self.fork_for_native_execution()?, shapes, opset)
    }

    fn get_tensor_body_kernel(
        &self,
        request: onnx_runtime_ep_api::TensorBodyRequest<'_>,
    ) -> Result<Box<dyn Kernel>> {
        let compiler = self.graph_compiler.as_ref().ok_or_else(|| EpError::KernelFailed(format!(
            "CPU tensor body nodes {:?} has no compiler; install a GraphKernelCompiler supporting tensor bodies", request.nodes
        )))?;
        compiler.compile_tensor_body(request, self.fork_for_native_execution()?)
    }

    fn workspace_preparation_context(&self) -> onnx_runtime_ep_api::WorkspaceContextReader {
        onnx_runtime_ep_api::WorkspaceContextReader::new(current_workspace_context)
    }

    fn create_node_run_state(
        &self,
        node: &Node,
        opset: u64,
    ) -> Result<Option<Box<dyn onnx_runtime_ep_api::NodeRunState>>> {
        let specialized = specialized_gguf_node(node);
        let (node, opset) = specialized.as_ref().map_or((node, opset), |(s, o)| (s, *o));
        let factory = self.context.registry.lookup(&node.op_type, node.domain(), opset)
            .ok_or_else(|| EpError::KernelFailed(format!(
                "CPU semantic-state inventory has no factory for node '{}' ({} opset{}); use a supported registered operator",
                node.name, node.op_type, opset
            )))?;
        factory.create_node_run_state(node)
    }

    fn weight_delivery(&self, node: &Node, opset: u64) -> onnx_runtime_ep_api::NodeWeightDelivery {
        let specialized = specialized_gguf_node(node);
        let (node, opset) = specialized.as_ref().map_or((node, opset), |(s, o)| (s, *o));
        self.context
            .registry
            .lookup(&node.op_type, node.domain(), opset)
            .map_or(
                onnx_runtime_ep_api::NodeWeightDelivery::Resident,
                |factory| factory.weight_delivery(node),
            )
    }

    fn prepare_static_constants(
        &self,
        node: &Node,
        opset: u64,
        constant_inputs: &[bool],
        constants: &[Option<onnx_runtime_ep_api::KernelConstantInput<'_>>],
    ) -> Result<Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>> {
        let specialized = specialized_gguf_node(node);
        let (node, opset) = specialized.as_ref().map_or((node, opset), |(s, o)| (s, *o));
        self.context
            .registry
            .lookup(&node.op_type, node.domain(), opset)
            .map_or(Ok(None), |factory| {
                factory.prepare_static_constants(node, constant_inputs, constants)
            })
    }

    fn retains_model_function(
        &self,
        node: &Node,
        opset: u64,
        dtypes: &[DataType],
        function: &onnx_runtime_ir::onnx::FunctionProto,
        has_local_calls: bool,
    ) -> bool {
        if !has_local_calls
            && let Some(specialized) =
                onnx_runtime_ep_nxrt_ops::gguf::specialize_for_function(node, function)
        {
            let specialized_opset = if specialized.is_default_domain() {
                29
            } else {
                1
            };
            return self
                .supports_op(&specialized, specialized_opset, &[], dtypes, &[])
                .is_supported();
        }
        self.supports_op(node, opset, &[], dtypes, &[])
            .is_supported()
    }

    fn name(&self) -> &str {
        "cpu_ep"
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }

    fn device_id(&self) -> DeviceId {
        self.device
    }

    fn initialize(&mut self, _config: &EpConfig) -> Result<()> {
        // Pure-Rust kernels need no device resources or external libraries. This
        // is the earliest per-session hook that runs before any GEMM, so it is
        // where the explicit decode budget is turned into a process-wide bound
        // on native prefill Rayon parallelism (and, on Linux, CPU affinity) -- a
        // no-op unless a budget is set.
        crate::kernels::matmul_nbits::try_bound_process_to_decode_budget()
            .map_err(EpError::KernelFailed)?;
        self.initialized = true;
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        self.initialized = false;
        Ok(())
    }

    /// This EP never hands a node back to the host.
    ///
    /// # Why there is no performance-based decline
    ///
    /// An earlier design measured each op against ORT's CPU kernel and
    /// declined the shape/dtype ranges it lost, so ORT's CPU EP ran those
    /// nodes instead. That is withdrawn as an architectural rule: when this EP
    /// is selected it owns every node it supports, and a range where it is
    /// slower than ORT is a kernel to optimize, not a node to give away.
    ///
    /// The reasons are structural rather than about any single ratio. A
    /// deferral splits the graph, so the session pays a partition boundary and
    /// loses the fusion, prepack and buffer reuse that only hold inside one
    /// partition — and mixed ownership makes latency depend on which side won a
    /// microbenchmark on the machine the thresholds were tuned on. Selecting
    /// this EP is a request for this EP.
    ///
    /// There is no longer a routing-preference hook to override: the
    /// `ClaimPreference` type and the `claim_preference`/`claim_preference_node`
    /// trait methods were deleted from `onnx-runtime-ep-api`, so
    /// [`ExecutionProvider::supports_op`] is the only claim-time answer and a
    /// deferral cannot be reintroduced by overriding a default.
    ///
    /// The measured ORT gaps this EP still has to close are tracked in
    /// `docs/performance/CPU_ACTIVATION_GAPS.md`.
    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        _layouts: &[TensorLayout],
    ) -> KernelMatch {
        let specialized = specialized_gguf_node(op);
        let (op, opset) = specialized.as_ref().map_or((op, opset), |(s, o)| (s, *o));
        // Keyed on (op_type, domain, opset) via the registry — the single source
        // of truth for "is this operator version supported". This
        // accepts standard default-domain (`""`/`ai.onnx`) ops and any contrib
        // ops (e.g. fused `com.microsoft` ops) the registry knows, without a
        // hardcoded op/domain whitelist.
        let domain = if op.domain().is_empty() {
            "ai.onnx"
        } else {
            op.domain()
        };
        let Some(factory) = self
            .context
            .registry
            .lookup(&op.op_type, op.domain(), opset)
        else {
            if let Some(since) = self
                .context
                .registry
                .earliest_since_version(&op.op_type, op.domain())
            {
                deny!(
                    "no handler for {}::{} at opset {} — this EP registers {} since opset {} (or: add a claim+handler)",
                    domain,
                    op.op_type,
                    opset,
                    op.op_type,
                    since
                );
            }
            deny!(
                "no handler for {}::{} at opset {} — add a claim+handler",
                domain,
                op.op_type,
                opset
            );
        };
        if op.is_default_domain()
            && op.op_type == "Transpose"
            && let Some(&dtype) = input_dtypes.first()
            && let Err(reason) = onnx_runtime_ir::transpose::validate_dtype(dtype, opset)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Err(reason) =
            onnx_runtime_ir::pooling::validate_dtype_at_opset(op, opset, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            onnx_runtime_ep_api::random::unsupported_reason(op, opset, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            onnx_runtime_ep_api::packed_routed::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = input_dtypes.first().and_then(|&dtype| {
            onnx_runtime_ir::trig::bf16_unsupported_reason(&op.op_type, op.domain(), opset, dtype)
        }) {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            onnx_runtime_ep_api::standard_math::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if self.standalone
            && op.op_type == "Celu"
            && onnx_runtime_ir::is_default_domain(op.domain())
            && let Some(&dtype) = input_dtypes.first()
        {
            let allowed = crate::kernels::supported_dtypes_for_op("Celu", "");
            if !allowed.contains(&dtype) {
                deny!("Celu at opset {opset}: X dtype {dtype:?} is unsupported; use {allowed:?}");
            }
        }
        if let Some(reason) =
            onnx_runtime_ep_api::det::unsupported_reason(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.is_default_domain()
            && op.op_type == "MaxUnpool"
            && let Err(reason) =
                onnx_runtime_ir::max_unpool::validate_claim(op, opset, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if self.standalone
            && op.op_type == "Mod"
            && onnx_runtime_ir::is_default_domain(op.domain())
            && let Err(reason) = onnx_runtime_ir::modulo::ModMode::parse(op).and_then(|mode| {
                input_dtypes
                    .first()
                    .map_or(Ok(()), |&dtype| mode.validate_dtype(opset, dtype))
            })
        {
            deny!("Mod: {reason}");
        }
        if op.op_type == "Equal"
            && onnx_runtime_ir::is_default_domain(op.domain())
            && input_dtypes.contains(&DataType::String)
        {
            let since = crate::kernels::logical::EQUAL_STRING_SINCE;
            if opset < since {
                deny!(
                    "Equal does not accept tensor(string) at opset {opset}; export at opset {since} or later, or supply matching non-string operands"
                );
            }
            if input_dtypes != [DataType::String, DataType::String] {
                deny!(
                    "Equal requires two tensor(string) operands when either operand is String; got {input_dtypes:?}"
                );
            }
        }
        if let Some(reason) = onnx_runtime_ep_api::rnn::unsupported_reason(op, input_dtypes) {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            onnx_runtime_ep_api::standard_activation::unsupported_reason(op, opset, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = onnx_runtime_ep_api::mean_variance_normalization::unsupported_reason(
            op,
            shapes,
            input_dtypes,
        ) {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            onnx_runtime_ir::roi_align::unsupported_reason(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "DequantizePacked"
            && onnx_runtime_ir::is_default_domain(op.domain())
            && let Err(reason) =
                onnx_runtime_ir::dequantize_packed::validate_claim(op, shapes, input_dtypes)
        {
            deny!("DequantizePacked: {reason}");
        }
        if op.op_type == "Dropout"
            && onnx_runtime_ir::is_default_domain(op.domain())
            && let Err(reason) =
                onnx_runtime_ir::dropout::validate_claim(op, opset, shapes, input_dtypes)
        {
            deny!("Dropout: {reason}");
        }
        if op.op_type == "InstanceNormalization"
            && onnx_runtime_ir::is_default_domain(op.domain())
            && opset < 22
            && input_dtypes.first() == Some(&DataType::BFloat16)
        {
            deny!(
                "InstanceNormalization input dtype BFloat16 requires ONNX opset 22 or later; export this node at opset 22+, or use Float16, Float32, or Float64 at opset {opset}"
            );
        }
        if op.op_type == "OneHot"
            && onnx_runtime_ir::is_default_domain(op.domain())
            && let Err(reason) =
                onnx_runtime_ep_api::one_hot::validate_values_dtype(opset, input_dtypes)
        {
            deny!("OneHot: {reason}");
        }
        if op.op_type == "EyeLike"
            && onnx_runtime_ir::is_default_domain(op.domain())
            && let Err(reason) =
                onnx_runtime_ir::eye_like::validate_claim(op, opset, shapes, input_dtypes)
        {
            deny!("EyeLike: {reason}");
        }
        // The numeric extrema kernel predates BOOL, which entered both schemas in opset 20.
        if opset < 20
            && onnx_runtime_ir::is_default_domain(op.domain())
            && matches!(op.op_type.as_str(), "ReduceMax" | "ReduceMin")
            && input_dtypes.first() == Some(&DataType::Bool)
        {
            deny!(
                "{} does not accept BOOL data at opset {opset}; export at opset 20 or later, or supply a numeric tensor",
                op.op_type
            );
        }
        if opset >= 28
            && onnx_runtime_ir::is_default_domain(op.domain())
            && matches!(op.op_type.as_str(), "ReduceLogSum" | "ReduceLogSumExp")
            && let Some(&dtype) = input_dtypes.first()
            && !matches!(
                dtype,
                DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
            )
        {
            deny!(
                "{} does not accept {dtype:?} data at opset {opset}; the opset-28 schema is float-only, so cast the data input to Float16, BFloat16, Float32, or Float64",
                op.op_type
            );
        }
        if op.op_type == "LpPool"
            && domain == "ai.onnx"
            && let Some(&dtype) = input_dtypes.first()
            && let Err(reason) = onnx_runtime_ir::lp_pool::validate_dtype(opset, dtype)
        {
            return KernelMatch::unsupported(format!("LpPool: {reason}"));
        }
        // Structural kernel limits belong to the versioned factory selected
        // above, alongside the parser that creation uses. No operator-name
        // dispatch table is needed here to keep those two boundaries aligned.
        if let Some(reason) = factory.unsupported_reason(op, opset, shapes, input_dtypes) {
            return KernelMatch::unsupported(reason);
        }
        if self.standalone
            && onnx_runtime_ir::space_depth::Direction::from_node(op).is_some()
            && let Err(reason) = onnx_runtime_ir::space_depth::SpaceDepth::validate_claim(
                op,
                opset,
                shapes,
                input_dtypes,
            )
        {
            return KernelMatch::unsupported(format!("{}: {reason}", op.op_type));
        }
        if op.op_type == "Pad"
            && op.is_default_domain()
            && let Some(&dtype) = input_dtypes.first().filter(|&&t| t != DataType::Undefined)
            && let Err(reason) = onnx_runtime_ir::pad::validate_dtype(dtype, opset)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = onnx_runtime_ep_api::reverse_sequence::unsupported_reason(
            op,
            opset,
            shapes,
            input_dtypes,
        ) {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = onnx_runtime_ep_api::negative_log_likelihood_loss::unsupported_reason(
            op,
            opset,
            shapes,
            input_dtypes,
        ) {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "GatherND"
            && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(&dtype) = input_dtypes.get(1)
            && let Err(reason) =
                onnx_runtime_ir::scatter::validate_nd_index_type("GatherND", opset, dtype)
        {
            return KernelMatch::unsupported(reason);
        }
        // The reference kernels produce contiguous row-major outputs and accept
        // strided inputs, so no input layout is required.
        let output_layouts = vec![TensorLayout::contiguous(); op.outputs().len()];
        // Report *structure only*, never a machine rate (issue #995). The EP
        // knows how many bytes this node reads from its real dtypes and shapes;
        // it does NOT know this host's memory bandwidth, FLOP/s, or launch
        // latency, so it must not invent a per-element time. The old
        // `Cost::new(elems, elems, 0.0).with_bytes_moved(elems*4)` fabricated
        // both: a CPU-is-100×-slower-than-CUDA constant and an f32 byte count
        // (wrong by 8× for int4 weights). Time components are left zero — the
        // placement cost model (`onnx-runtime-cost-model`) divides this
        // structural `bytes_moved` by the host's *measured* rate. `bytes_moved`
        // stays monotonic in problem size so any interim consumer still prefers
        // a smaller op over a larger one.
        let bytes_moved = structural_input_bytes(shapes, input_dtypes);
        let cost = Cost::ZERO.with_bytes_moved(bytes_moved);
        KernelMatch::Supported {
            workspace_planning: self
                .context
                .registry
                .workspace_planning(&op.op_type, op.domain(), opset)
                .expect("supported kernel has a versioned registration"),
            cost,
            required_input_layouts: None,
            output_layouts,
        }
    }

    fn expert_bank_metadata(
        &self,
        graph: &onnx_runtime_ir::Graph,
        node: &Node,
    ) -> Result<Vec<onnx_runtime_ep_api::ExpertBankMetadata>> {
        let specialized = specialized_gguf_node(node);
        let (node, opset) = match specialized.as_ref() {
            Some((s, o)) => (s, *o),
            None => {
                let Some(opset) = graph.effective_opset(node) else {
                    return Ok(Vec::new());
                };
                (node, opset)
            }
        };
        let Some(factory) = self
            .context
            .registry
            .lookup(&node.op_type, node.domain(), opset)
        else {
            return Ok(Vec::new());
        };
        factory.expert_bank_metadata(graph, node)
    }

    fn get_kernel(&self, op: &Node, shapes: &[Vec<usize>], opset: u64) -> Result<Box<dyn Kernel>> {
        let specialized = specialized_gguf_node(op);
        let (op, opset) = specialized.as_ref().map_or((op, opset), |(s, o)| (s, *o));
        // Select the highest registered `since_version` that is <= the graph's
        // effective opset for this op's domain. Ops with a single registration
        // (since_version 1) always match; opset-specialized ops (e.g. Softmax,
        // registered at both 1 and 13) get the version-correct kernel.
        let factory = self
            .context
            .registry
            .lookup(&op.op_type, op.domain(), opset)
            .ok_or_else(|| EpError::NoEpForOp {
                domain: if op.domain().is_empty() {
                    "ai.onnx".to_string()
                } else {
                    op.domain().to_owned()
                },
                op_type: op.op_type.clone(),
                opset,
            })?;
        let mut versioned = op.clone();
        if versioned.version.is_none() {
            versioned.version = i64::try_from(opset).ok();
        }
        factory.create(&versioned, shapes)
    }

    fn partition_preparation_passes(
        &self,
    ) -> Vec<Box<dyn onnx_runtime_ir::graph_rewrite::OptimizationPass>> {
        let mut passes = if self.expert_target.is_some() {
            self.expert_boundary_passes()
        } else {
            Vec::new()
        };
        // A sparse Gather's exclusive decoded producer cannot simultaneously
        // be the directly decoded bank of a GroupedMatMul. Shared/escaping
        // decoded values are deliberately not fused by either recognizer.
        passes.extend(cpu_sparse_preparation_passes());
        passes
    }

    fn custom_passes(&self) -> Vec<Box<dyn onnx_runtime_ir::graph_rewrite::OptimizationPass>> {
        // Specialize verified `pkg.gguf` calls early EXCEPT Float32 packed
        // projections whose format is handled by `BlockQuantizedMatMul`: leave
        // those in `pkg.gguf::MulMat` form so `AffineMatMulFusion` lowers
        // constant-weight projections to `BlockQuantizedMatMul` (unlocking
        // SIMD/multi-threaded execution, downstream Bias/ShortConv/SwiGLU/
        // Sibling/Epilogue fusions, and GGUF LoRA streaming proofs).
        let mut passes: Vec<Box<dyn onnx_runtime_ir::graph_rewrite::OptimizationPass>> =
            vec![Box::new(
                onnx_runtime_ep_nxrt_ops::gguf::SpecializeGgufFunctions::selecting_with_dtypes(
                    |node, input_dtypes| {
                        let is_cpu_bqmm_candidate = node.domain()
                            == onnx_runtime_ir::RUNTIME_DOMAIN
                            && node.op_type == onnx_runtime_ir::packed_matmul::OP
                            && input_dtypes.first() == Some(&DataType::Float32)
                            && node.attr("output_dtype").is_none()
                            && node
                                .attr("format")
                                .and_then(onnx_runtime_ir::Attribute::as_str)
                                .is_some_and(|f| {
                                    crate::kernels::block_quantized_matmul::packed_matmul_layout(f)
                                        .is_some()
                                });
                        !is_cpu_bqmm_candidate
                            && (node.domain() == onnx_runtime_ir::RUNTIME_DOMAIN
                                || (node.is_default_domain() && node.op_type == "DequantizePacked"))
                    },
                ),
            )];
        if self.expert_target.is_none() {
            passes.extend(self.expert_boundary_passes());
        }
        passes.extend(cpu_compute_optimization_passes());
        // Any remaining `pkg.gguf::MulMat` declined by `AffineMatMulFusion`
        // (e.g. dynamic non-initializer weights) specializes to `PackedMatMul`.
        passes.push(Box::new(
            onnx_runtime_ep_nxrt_ops::gguf::SpecializeGgufFunctions::selecting(|node| {
                node.domain() == onnx_runtime_ir::RUNTIME_DOMAIN
                    && node.op_type == onnx_runtime_ir::packed_matmul::OP
            }),
        ));
        if self.context.registry.supports(
            onnx_runtime_ir::routed_moe::OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ) {
            // This consumes the earlier grouped rewrite and CPU compute
            // normalizations. Keep its established position after those passes.
            passes.push(Box::new(
                onnx_runtime_optimizer::routed_moe::RoutedMoeFusion,
            ));
        }
        passes
    }

    fn host_payload_funding(&self) -> Option<onnx_runtime_ep_api::HostPayloadFunding> {
        self.context
            .resources
            .buffer_memory()
            .map(crate::CpuBufferMemory::host_payload_funding)
    }

    fn allocate(&self, size: usize, alignment: usize) -> Result<DeviceBuffer> {
        if let Some(memory) = self.context.resources.buffer_memory() {
            return memory.allocate(size, alignment, self.device);
        }

        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(EpError::AlignmentError);
        }
        // One allocator for the whole project: the same `DeviceAllocator` a
        // caller can install on the ONNX Runtime side backs this one, so an
        // allocator is written once rather than once per backend. The default
        // is `HostAllocator`, which is the `std::alloc` code this used to
        // inline.
        let ptr = self
            .context
            .memory
            .allocate(size, alignment)
            .map_err(|error| {
                // Keep what the allocator said. Reporting every failure as "out of
                // memory" describes an alignment rejection, or a substituted
                // allocator refusing for its own reason, as exhausted RAM and sends
                // the reader looking in the wrong place.
                EpError::KernelFailed(format!(
                    "cpu_ep: could not allocate {size} bytes aligned to {alignment}: {error}"
                ))
            })?;
        // SAFETY: `ptr` is a fresh, unique, non-null allocation of at least
        // `size` bytes aligned to `alignment`, owned by this EP and freed
        // exactly once in `deallocate` (invariant #2). No other handle aliases
        // it. We record the caller-requested `size`.
        Ok(unsafe {
            DeviceBuffer::from_raw_parts(ptr.as_ptr().cast(), self.device, size, alignment)
        })
    }

    fn stable_input_backing<'a>(
        &self,
        buffer: &'a DeviceBuffer,
    ) -> Option<onnx_runtime_ep_api::StableInputBacking<'a>> {
        let memory = self.context.resources.buffer_memory()?;
        let owner = buffer.managed_owner()?;
        if buffer.device() != self.device || !memory.owns(owner) {
            return None;
        }
        // SAFETY: this exact managed owner belongs to CpuBufferMemory's
        // private HostAllocator mechanism. It has no remap/decommit capability;
        // funded reuse is possible only after the actual owner is returned.
        Some(unsafe { onnx_runtime_ep_api::StableInputBacking::new(buffer) })
    }

    fn synchronous_host_workspace(
        &self,
    ) -> Option<&dyn onnx_runtime_ep_api::SynchronousHostWorkspace> {
        Some(self)
    }

    fn allocate_workspace(
        &self,
        capacity: onnx_runtime_ep_api::CapacityRange,
        alignment: usize,
        role: onnx_runtime_memory_api::MemoryRole,
    ) -> Result<onnx_runtime_ep_api::WorkspaceAllocation> {
        let owner = self
            .workspace_pool()?
            .checkout(capacity, alignment, role)
            .map_err(|source| EpError::Backend {
                operation: "borrow CPU execution workspace",
                source: Box::new(source),
            })?;
        Ok(onnx_runtime_ep_api::WorkspaceAllocation::new(
            DeviceBuffer::from_managed_allocation(owner, self.device),
        ))
    }
    fn deallocate_workspace(
        &self,
        workspace: onnx_runtime_ep_api::WorkspaceAllocation,
    ) -> Result<()> {
        let buffer = workspace.into_buffer();
        if buffer.requires_backing_release() {
            return self.deallocate(buffer);
        }
        let pool = self.workspace_pool()?;
        let onnx_runtime_ep_api::BoundBufferOwnership::Managed(owner)=buffer.into_bound_ownership().map_err(|_|EpError::KernelFailed("CPU workspace is missing managed backing ownership; use this provider's allocate_workspace".into()))? else {
            return Err(EpError::KernelFailed("CPU workspace must retain its managed backing owner; return workspace obtained from this provider's allocate_workspace".into()));
        };
        pool.recycle_completed(owner)
            .map_err(|source| EpError::Backend {
                operation: "return completed CPU execution workspace",
                source: Box::new(source),
            })
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
        // Invariant #3: never free a buffer that belongs to another EP/device.
        assert_eq!(
            buffer.device(),
            self.device,
            "cpu_ep: refusing to deallocate a buffer from device {:?}",
            buffer.device()
        );
        // Borrowed buffers alias foreign memory (e.g. an mmap'd weight file)
        // that this EP never allocated — freeing it would be undefined
        // behavior. The real owner outlives the buffer and frees it itself.
        if buffer.is_borrowed() {
            return Ok(());
        }
        let require_backing_release = buffer.requires_backing_release();
        let buffer = match buffer.into_bound_ownership() {
            Ok(onnx_runtime_ep_api::BoundBufferOwnership::Managed(owner)) => {
                if !require_backing_release
                    && let Some(memory) = self.context.resources.buffer_memory()
                    && memory.owns(owner.as_ref())
                {
                    return memory.recycle_completed(owner);
                }
                let outcome = owner.release_now().map_err(|source| EpError::Backend {
                    operation: "release CPU ordinary managed Host payload",
                    source: Box::new(source),
                })?;
                return if outcome.is_complete() {
                    Ok(())
                } else {
                    Err(EpError::KernelFailed(format!(
                        "CPU ordinary Host payload release retained funded ownership: {outcome:?}; inspect the process memory quarantine and resolve the backing release failure"
                    )))
                };
            }
            Ok(onnx_runtime_ep_api::BoundBufferOwnership::Binding(owner)) => {
                // This provider never issues bare bound ordinary allocations.
                // Dropping preserves the binding's unresolved ownership record.
                drop(owner);
                return Err(EpError::KernelFailed("CPU ordinary Host payload lacks a managed allocation token; return the complete owner issued by this provider".into()));
            }
            Err(buffer) => buffer,
        };
        let size = buffer.len();
        let align = buffer.alignment();
        let ptr = buffer.into_raw() as *mut u8;
        let Some(ptr) = std::ptr::NonNull::new(ptr) else {
            return Ok(());
        };
        // SAFETY: `ptr`, `size` and `align` are the triple this EP obtained
        // from `self.context.memory` in `allocate` (invariant #2); `into_raw` consumed
        // the owning handle so no alias remains, and this is the single free of
        // that allocation.
        let outcome = unsafe {
            if require_backing_release {
                self.context.memory.release_backing(ptr, size, align)
            } else {
                self.context.memory.release(ptr, size, align)
            }
        };
        if outcome.is_complete() {
            Ok(())
        } else {
            std::mem::forget(std::sync::Arc::clone(&self.context.memory));
            Err(EpError::KernelFailed(format!(
                "CPU raw Host allocation at {ptr:p} retained {size} bytes after release: {outcome:?}; allocator/context remain pinned because physical release was not proven"
            )))
        }
    }

    /// Host upload, parallelised above a calibrated size.
    ///
    /// The session copies every graph input through here once per run, so for
    /// a large activation or KV-cache input this is the single biggest item in
    /// a run - measured at 3.6 ms of a 7.3 ms `Concat` benchmark, moving 64 MiB
    /// at 18.5 GB/s on one core. Splitting the copy across the decode budget
    /// reaches roughly 37 GB/s on this host.
    ///
    /// It is *only* a win once the copy is large enough to pay for the
    /// fan-out - below a few MiB the input is still cache-resident and one core
    /// already saturates it, so splitting costs up to 22x. Hence the threshold,
    /// and hence the base implementation stays exactly as it was below it. See
    /// [`HOST_COPY_PARALLEL_MIN_BYTES`] for the measured ladder.
    fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> Result<()> {
        if !dst.device().is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "{}: host upload is not implemented for device {:?}",
                self.name(),
                dst.device()
            )));
        }
        if src.len() > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "{}: host upload of {} bytes exceeds destination {} bytes",
                self.name(),
                src.len(),
                dst.len()
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: host accessibility and `src.len() <= dst.len()` are checked
        // above, and `dst` is uniquely borrowed, so this names a live host
        // allocation of at least `src.len()` bytes that nothing else aliases.
        //
        // The default implementation this overrides writes through the raw
        // pointer instead of forming a slice, which avoids naming
        // possibly-uninitialised memory as `&mut [u8]`. That distinction is
        // immaterial for `u8`: it has no invalid bit patterns and no niche, so
        // every byte of a fresh allocation is a valid `u8` whatever it holds,
        // and the reference is only written through.
        let out =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), src.len()) };
        copy_host_bytes(src, out);
        Ok(())
    }

    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<()> {
        // Invariant #3: both endpoints must belong to this EP.
        assert_eq!(
            src.device(),
            self.device,
            "cpu_ep::copy: foreign src buffer"
        );
        assert_eq!(
            dst.device(),
            self.device,
            "cpu_ep::copy: foreign dst buffer"
        );
        // Invariant #4: never read/write past either endpoint.
        if size > src.len() || size > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "cpu_ep::copy: size {size} exceeds src {} or dst {}",
                src.len(),
                dst.len()
            )));
        }
        if size == 0 {
            return Ok(());
        }
        let src_ptr = src.as_ptr() as *const u8;
        let dst_ptr = dst.as_mut_ptr() as *mut u8;
        // SAFETY: both pointers are valid host allocations of at least `size`
        // bytes (checked above). Borrowed buffer descriptors may name the same
        // backing or shifted ranges; their Rust borrows do not prove raw-range
        // disjointness. memmove semantics preserve the source under overlap.
        unsafe {
            std::ptr::copy(src_ptr, dst_ptr, size);
        }
        Ok(())
    }

    fn copy_async(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<Fence> {
        // Host copies are synchronous; perform it and return a signaled fence.
        self.copy(src, dst, size)?;
        Ok(Fence::default())
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod host_copy_tests {
    use super::{
        HOST_COPY_PARALLEL_MIN_BYTES, PARALLEL_HOST_COPIES, TEST_HOST_COPY_THRESHOLD,
        copy_host_bytes, host_copy_parallel_min_bytes, host_copy_workers,
    };
    use onnx_runtime_ep_api::{DeviceType, ExecutionProvider};

    fn ramp(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (i.wrapping_mul(31) ^ (i >> 5)) as u8)
            .collect()
    }

    /// Force the threshold for this thread only, restoring it afterwards even
    /// on panic. Deliberately not the environment variable: `cargo test` runs
    /// these on parallel threads, and `set_var` racing another thread's
    /// `getenv` is a data race under Rust 2024 as well as a flake source.
    fn with_threshold<R>(bytes: usize, f: impl FnOnce() -> R) -> R {
        struct Restore(Option<usize>);
        impl Drop for Restore {
            fn drop(&mut self) {
                TEST_HOST_COPY_THRESHOLD.with(|c| c.set(self.0));
            }
        }
        let _restore = Restore(TEST_HOST_COPY_THRESHOLD.with(std::cell::Cell::get));
        TEST_HOST_COPY_THRESHOLD.with(|c| c.set(Some(bytes)));
        f()
    }

    fn parallel_copies_on_this_thread() -> usize {
        PARALLEL_HOST_COPIES.with(std::cell::Cell::get)
    }

    /// The whole point: whichever side of the threshold a copy lands on, the
    /// destination bytes are identical. A chunking bug that dropped, doubled or
    /// misordered a boundary chunk would show here.
    #[test]
    fn the_parallel_and_serial_copies_produce_identical_bytes() {
        // Sizes that straddle the chunk split awkwardly: primes, one byte over
        // a chunk boundary, and a size that is not a multiple of the worker
        // count.
        for &len in &[
            1usize,
            7,
            4095,
            4096,
            4097,
            1 << 20,
            (1 << 20) + 13,
            3 * (1 << 20) + 1,
        ] {
            let src = ramp(len);
            let mut serial = vec![0u8; len];
            let mut parallel = vec![0u8; len];

            // Both paths are exercised explicitly by moving the threshold, not
            // by hoping `len` lands on either side of it.
            with_threshold(0, || copy_host_bytes(&src, &mut serial));
            let before = parallel_copies_on_this_thread();
            with_threshold(1, || copy_host_bytes(&src, &mut parallel));
            let took_parallel = parallel_copies_on_this_thread() > before;

            // On a single-worker pool the "parallel" arm is the serial path and
            // proves nothing; say so rather than passing vacuously.
            if host_copy_workers() >= 2 {
                assert!(
                    took_parallel,
                    "threshold 1 did not reach the parallel path at len {len}"
                );
            }
            assert_eq!(serial, src, "serial copy is not the source at len {len}");
            assert_eq!(
                parallel, src,
                "parallel copy diverges from the source at len {len}"
            );
        }
    }

    /// A falsifier for the calibration, not a restatement of the constant. The
    /// in-session ladder (see the constant's docs) measured 2 MiB inputs 3.7x
    /// *slower* with threads and 4 MiB inputs 1.4x faster, so the threshold has
    /// to land strictly between them. Retuning inside that band is fine;
    /// moving outside it has to fail the build.
    ///
    /// This is a compile-time check on purpose: a mis-tuned constant should
    /// never get as far as a test run.
    const _CALIBRATION_BAND: () = {
        assert!(
            HOST_COPY_PARALLEL_MIN_BYTES > 2 << 20,
            "2 MiB inputs were 3.7x slower parallel in-session; the threshold must exclude them"
        );
        assert!(
            HOST_COPY_PARALLEL_MIN_BYTES <= 4 << 20,
            "4 MiB inputs were 1.4x faster parallel in-session; the threshold must admit them"
        );
    };

    /// The override parser has to accept what the sweep passes it and reject
    /// what it does not, or the ladder that produced the table above measured
    /// nothing. Tested on the parser rather than through the environment so it
    /// cannot race a concurrently running test.
    /// A forced threshold has to actually reach `copy_host_bytes`, or every
    /// other test here is measuring the default and proving nothing.
    #[test]
    fn a_forced_threshold_replaces_the_calibrated_one() {
        with_threshold(12345, || {
            assert_eq!(host_copy_parallel_min_bytes(), 12345);
        });
        assert_eq!(host_copy_parallel_min_bytes(), HOST_COPY_PARALLEL_MIN_BYTES);
    }

    /// The fan-out is capped at the width the ladder was measured with,
    /// regardless of how wide the Rayon pool is.
    #[test]
    fn the_worker_count_is_capped_at_the_measured_optimum() {
        let workers = host_copy_workers();
        assert!(
            (1..=8).contains(&workers),
            "host copy fan-out {workers} left the measured 1..=8 range"
        );
    }

    /// A below-threshold copy must decide using size alone.
    ///
    /// `host_copy_workers` calls `rayon::current_num_threads()`, which
    /// initialises the global Rayon pool. If the worker query ran before the
    /// size gate, every process that binds a graph input would spawn a thread
    /// pool - including ones that never run a parallel kernel. CI caught
    /// exactly that: a session test binary that had never used Rayon started
    /// one, and Miri then reported crossbeam-epoch's teardown as UB.
    ///
    /// This asserts only the observable half of that property: with the
    /// threshold at its calibrated value, a small copy is correct and stays
    /// serial. It is named for what it observes, not for the ordering - it
    /// would still pass with the gates swapped back, because the size gate
    /// returns first either way. The
    /// ordering itself is enforced by the Miri job, which is the real falsifier
    /// and fails if the query moves back above the gate - `cargo test` gives no
    /// ordering guarantee, so a process-global "was the pool started" assertion
    /// would be answered by whichever other test ran first.
    #[test]
    fn a_small_copy_stays_serial() {
        let src = ramp(4096);
        let mut dst = vec![0u8; 4096];
        with_threshold(HOST_COPY_PARALLEL_MIN_BYTES, || {
            let before = parallel_copies_on_this_thread();
            copy_host_bytes(&src, &mut dst);
            assert_eq!(
                parallel_copies_on_this_thread(),
                before,
                "a 4 KiB copy took the parallel path"
            );
        });
        assert_eq!(dst, src);
    }

    /// End-to-end through the EP: a real upload larger than the threshold must
    /// land every byte in the destination buffer.
    #[test]
    fn a_large_upload_through_the_provider_lands_every_byte() {
        let ep = super::CpuExecutionProvider::new().unwrap();
        assert_eq!(ep.device_type(), DeviceType::Cpu);
        let len = (HOST_COPY_PARALLEL_MIN_BYTES) + 4097;
        let src = ramp(len);
        let mut buf = ep.allocate(len, 64).expect("allocate");
        ep.copy_from_host(&src, &mut buf).expect("upload");
        // SAFETY: `buf` is a live host allocation of `len` bytes from this EP.
        let got = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), len) };
        assert_eq!(got, &src[..]);
        ep.deallocate(buf).expect("free");
    }

    /// An upload smaller than the destination must not touch the tail, and one
    /// larger than the destination must be rejected rather than overrun it.
    #[test]
    fn a_short_upload_leaves_the_tail_alone_and_an_oversized_one_is_rejected() {
        let ep = super::CpuExecutionProvider::new().unwrap();
        let cap = 1 << 12;
        let mut buf = ep.allocate(cap, 64).expect("allocate");
        // SAFETY: `buf` is a live host allocation of `cap` bytes.
        unsafe { std::ptr::write_bytes(buf.as_mut_ptr().cast::<u8>(), 0xAB, cap) };
        let src = ramp(cap / 2);
        ep.copy_from_host(&src, &mut buf).expect("short upload");
        // SAFETY: as above.
        let got = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), cap) };
        assert_eq!(&got[..cap / 2], &src[..]);
        assert!(
            got[cap / 2..].iter().all(|&b| b == 0xAB),
            "a short upload overwrote bytes past its own length"
        );
        assert!(ep.copy_from_host(&ramp(cap + 1), &mut buf).is_err());
        ep.deallocate(buf).expect("free");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_attention_claim_prepares_nonzero_metadata_workspace() {
        use onnx_runtime_ep_api::{OutputMetadata, TensorMetadata, WorkspacePlanning};
        use onnx_runtime_ir::storage_attention::{
            KV_COMPUTE_DTYPE, KvComputePrecision, OP, SOURCE_OPSET,
        };
        use onnx_runtime_ir::{Attribute, ValueId, static_shape};

        let ep = CpuExecutionProvider::new().unwrap();
        let mut node = Node::new(
            NodeId(0),
            OP,
            (0..3).map(|id| Some(ValueId(id))).collect(),
            vec![ValueId(3)],
        );
        node.set_domain(onnx_runtime_ir::RUNTIME_DOMAIN);
        node.version = Some(1);
        node.attributes
            .insert(SOURCE_OPSET.into(), Attribute::Int(25));
        node.attributes.insert(
            KV_COMPUTE_DTYPE.into(),
            KvComputePrecision::Storage.attribute(),
        );
        let concrete = [vec![1, 4, 2, 3], vec![1, 1, 2, 3], vec![1, 1, 2, 5]];
        let shapes: Vec<_> = concrete
            .iter()
            .map(|shape| static_shape(shape.clone()))
            .collect();
        let dtypes = [DataType::Float32, DataType::Float16, DataType::BFloat16];
        let claim = ep.supports_op(&node, 1, &shapes, &dtypes, &[]);
        assert!(
            matches!(
                claim,
                KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    ..
                }
            ),
            "{claim:?}"
        );
        let kernel = ep.get_kernel(&node, &concrete, 1).unwrap();
        let metadata: Vec<_> = concrete
            .iter()
            .zip(dtypes)
            .map(|(shape, dtype)| TensorMetadata::new(dtype, shape, true))
            .collect();
        let outputs = [OutputMetadata::Unresolved {
            dtype: DataType::Float32,
        }];
        let requirement = kernel
            .workspace_requirement(&metadata, &outputs)
            .unwrap()
            .require_ready()
            .unwrap();
        assert!(
            requirement.capacity.minimum() > 0,
            "registered StorageAttention must prepare its governed scratch before admission"
        );

        node.op_type = "Attention".into();
        node.set_domain("");
        node.version = Some(25);
        node.attributes.clear();
        let claim = ep.supports_op(&node, 25, &shapes, &[DataType::Float32; 3], &[]);
        assert!(
            matches!(
                claim,
                KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::None,
                    ..
                }
            ),
            "{claim:?}"
        );
    }

    #[test]
    fn expert_metadata_forwarding_selects_effective_registry_revision_without_compilation() {
        use onnx_runtime_ep_api::{ExpertBankMetadata, KernelFactory, OpKey, WorkspacePlanning};

        use onnx_runtime_ir::weight_layout::{
            ExpertQuantization, ExpertStorageOrder, ExpertTensorLayout,
        };
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        struct Factory {
            block: usize,
            creates: Arc<AtomicUsize>,
        }
        impl KernelFactory for Factory {
            fn weight_delivery(&self, _node: &Node) -> onnx_runtime_ep_api::NodeWeightDelivery {
                onnx_runtime_ep_api::NodeWeightDelivery::Independent(vec![(
                    0,
                    onnx_runtime_ep_api::LazyWeightDelivery::PageBeforeExecution {
                        boundary: if self.block == 1 {
                            onnx_runtime_ep_api::LazyWeightBoundary::MatMul
                        } else {
                            onnx_runtime_ep_api::LazyWeightBoundary::MatMulNBits
                        },
                        prefetch: true,
                    },
                )])
            }
            fn expert_bank_metadata(
                &self,
                _: &onnx_runtime_ir::Graph,
                node: &Node,
            ) -> Result<Vec<ExpertBankMetadata>> {
                Ok(vec![ExpertBankMetadata {
                    value: node.inputs()[0].unwrap(),
                    layout: ExpertTensorLayout {
                        version: 1,
                        source_shape: vec![1],
                        experts: 1,
                        rows_per_expert: 1,
                        storage_elements_per_row: 1,
                        order: ExpertStorageOrder::ExpertMajor,
                        quantization: Some(ExpertQuantization {
                            bits: 4,
                            block_size: self.block,
                            blocks_per_row: 1,
                        }),
                    },
                }])
            }
            fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                self.creates.fetch_add(1, Ordering::Relaxed);
                Err(EpError::KernelFailed(
                    "metadata query must not compile a kernel".into(),
                ))
            }
        }
        let creates = Arc::new(AtomicUsize::new(0));
        let mut provider = CpuExecutionProvider::new().unwrap();
        let registry = &mut Arc::get_mut(&mut provider.context).unwrap().registry;
        for (since, end) in [(1, 4), (5, 7)] {
            registry.register_through(
                OpKey::new("MetadataProbe", "test.expert", since),
                end,
                WorkspacePlanning::None,
                Box::new(Factory {
                    block: since as usize,
                    creates: creates.clone(),
                }),
            );
        }
        let mut graph = onnx_runtime_ir::Graph::new();
        let value = graph.create_value(DataType::Uint8, onnx_runtime_ir::static_shape([1]));
        let mut node = Node::new(
            onnx_runtime_ir::NodeId(0),
            "MetadataProbe",
            vec![Some(value)],
            vec![],
        );
        node.set_domain("test.expert");
        assert!(
            provider
                .expert_bank_metadata(&graph, &node)
                .unwrap()
                .is_empty()
        );
        for (opset, expected) in [
            (1, Some(1)),
            (4, Some(1)),
            (5, Some(5)),
            (7, Some(5)),
            (8, None),
        ] {
            graph.set_opset_import(node.domain(), opset);
            assert_eq!(
                provider
                    .weight_delivery(&node, graph.effective_opset(&node).unwrap())
                    .input(0)
                    .boundary(),
                expected.map(|v| if v == 1 {
                    onnx_runtime_ep_api::LazyWeightBoundary::MatMul
                } else {
                    onnx_runtime_ep_api::LazyWeightBoundary::MatMulNBits
                })
            );
            assert_eq!(
                provider.weight_delivery(&node, opset).input(1),
                onnx_runtime_ep_api::LazyWeightDelivery::Resident
            );
            let facts = provider.expert_bank_metadata(&graph, &node).unwrap();
            assert_eq!(
                facts
                    .first()
                    .map(|f| f.layout.quantization.unwrap().block_size),
                expected
            );
        }
        // A real per-node source revision takes precedence over graph imports.
        node.version = Some(1);
        assert_eq!(
            provider.expert_bank_metadata(&graph, &node).unwrap()[0]
                .layout
                .quantization
                .unwrap()
                .block_size,
            1
        );
        node.op_type = "UnregisteredProbe".into();
        assert!(
            provider
                .expert_bank_metadata(&graph, &node)
                .unwrap()
                .is_empty()
        );
        assert_eq!(creates.load(Ordering::Relaxed), 0);
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "Miri cannot spawn the isolated environment witness process"
    )]
    fn backend_configuration_is_frozen_across_environment_changes_and_native_forks() {
        const CHILD: &str = "NXRT_CPU_BACKEND_CONTEXT_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["provider::tests::backend_configuration_is_frozen_across_environment_changes_and_native_forks", "--exact", "--test-threads=1"])
                .env(CHILD, "1")
                .env("NXRT_CPU_GEMM_BACKEND", "generic")
                .output().unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed; 0 ignored;")
            );
            return;
        }
        let mut provider = CpuExecutionProvider::new().unwrap();
        provider.initialize(&Default::default()).unwrap();
        assert_eq!(provider.backend(), crate::CpuBackend::Generic);
        // SAFETY: only this exact test runs in this isolated child process;
        // the mutation happens before any numerical execution starts workers.
        unsafe { std::env::set_var("NXRT_CPU_GEMM_BACKEND", "invalid-backend") };
        assert!(CpuExecutionProvider::new().is_err());
        assert!(CpuExecutionProvider::with_resources(Default::default()).is_err());
        assert!(CpuExecutionProvider::for_ort_plugin().is_err());
        assert!(crate::kernels::build_cpu_registry().is_err());
        let fork = provider.fork_for_native_execution().unwrap();
        for ep in [&provider, fork.as_ref()] {
            assert_eq!(ep.backend(), crate::CpuBackend::Generic);
            let a = [2.0f32, 3.0];
            let b = [4.0f32, 5.0];
            let mut output = [f32::NAN];
            let inputs = [
                onnx_runtime_ep_api::TensorView::new(
                    onnx_runtime_ep_api::DevicePtr(a.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 2],
                    &[2, 1],
                    DeviceId::cpu(),
                ),
                onnx_runtime_ep_api::TensorView::new(
                    onnx_runtime_ep_api::DevicePtr(b.as_ptr().cast()),
                    DataType::Float32,
                    &[2, 1],
                    &[1, 1],
                    DeviceId::cpu(),
                ),
            ];
            let mut outputs = [onnx_runtime_ep_api::TensorMut::new(
                onnx_runtime_ep_api::DevicePtrMut(output.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, 1],
                &[1, 1],
                DeviceId::cpu(),
            )];
            let kernel = ep
                .get_kernel(
                    &Node::new(onnx_runtime_ir::NodeId(0), "MatMul", vec![], vec![]),
                    &[vec![1, 2], vec![2, 1]],
                    13,
                )
                .unwrap();
            kernel.execute(&inputs, &mut outputs).unwrap();
            assert_eq!(output, [23.]);
        }
    }

    #[test]
    fn static_constant_preparation_uses_versioned_factory_without_creating_kernel() {
        use onnx_runtime_ep_api::{KernelConstantInput, KernelFactory, OpKey, WorkspacePlanning};
        struct Factory(u32);
        impl KernelFactory for Factory {
            fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                panic!("static preparation must not construct a runtime kernel")
            }
            fn prepare_static_constants(
                &self,
                node: &Node,
                constant_inputs: &[bool],
                constants: &[Option<KernelConstantInput<'_>>],
            ) -> Result<Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>> {
                assert_eq!(node.op_type, "ConstantProbe");
                assert_eq!(constant_inputs, [false, true]);
                assert!(constants[0].is_none());
                assert_eq!(constants[1].as_ref().unwrap().bytes, 1.25f32.to_le_bytes());
                if self.0 == 99 {
                    return Err(EpError::KernelFailed(
                        "ConstantProbe: preparation rejected test storage; bind readable immutable bytes".into(),
                    ));
                }
                Ok(Some(std::sync::Arc::new(self.0)))
            }
        }
        struct NoPreparation;
        impl KernelFactory for NoPreparation {
            fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                panic!("a factory with no preparation capability must not be created")
            }
        }
        let mut provider = CpuExecutionProvider::new().unwrap();
        let registry = &mut std::sync::Arc::get_mut(&mut provider.context)
            .unwrap()
            .registry;
        for (since, through, id) in [(1, 12, 1), (13, 18, 13), (20, 20, 20), (21, 21, 99)] {
            registry.register_through(
                OpKey::new("ConstantProbe", "", since),
                through,
                WorkspacePlanning::None,
                Box::new(Factory(id)),
            );
        }
        registry.register(
            OpKey::new("ConstantProbe", "pkg.nxrt._private", 3),
            WorkspacePlanning::None,
            Box::new(Factory(7)),
        );
        registry.register(
            OpKey::new("NoPreparation", "", 1),
            WorkspacePlanning::None,
            Box::new(NoPreparation),
        );
        let bytes = 1.25f32.to_le_bytes();
        let constants = [
            None,
            Some(KernelConstantInput {
                dtype: onnx_runtime_ir::DataType::Float32,
                shape: &[1],
                bytes: &bytes,
                immutable_owner: None,
            }),
        ];
        for (domain, opset, expected) in [
            ("", 0, None),
            ("", 1, Some(1)),
            ("ai.onnx", 12, Some(1)),
            ("", 13, Some(13)),
            ("ai.onnx", 18, Some(13)),
            ("", 19, None),
            ("", 20, Some(20)),
            ("", 22, None),
            ("other.domain", 20, None),
            ("pkg.nxrt._private", 2, None),
            ("pkg.nxrt._private", 3, Some(7)),
        ] {
            let mut node = Node::new(onnx_runtime_ir::NodeId(0), "ConstantProbe", vec![], vec![]);
            node.set_domain(domain);
            let state = provider
                .prepare_static_constants(&node, opset, &[false, true], &constants)
                .unwrap();
            assert_eq!(
                state.map(|s| *s.downcast_ref::<u32>().unwrap()),
                expected,
                "domain={domain}, opset={opset}"
            );
        }
        let node = Node::new(onnx_runtime_ir::NodeId(0), "ConstantProbe", vec![], vec![]);
        let error = provider
            .prepare_static_constants(&node, 21, &[false, true], &constants)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("ConstantProbe: preparation rejected test storage")
        );
        let node = Node::new(onnx_runtime_ir::NodeId(0), "NoPreparation", vec![], vec![]);
        assert!(
            provider
                .prepare_static_constants(&node, 1, &[false, true], &constants)
                .unwrap()
                .is_none()
        );
        assert!(provider.context.local_workspace.get().is_none());
    }

    #[test]
    fn logarithmic_reductions_apply_opset_28_float_boundary_at_admission() {
        let ep = CpuExecutionProvider::new().unwrap();
        for op_type in ["ReduceLogSum", "ReduceLogSumExp"] {
            let node = Node::new(NodeId(0), op_type, vec![], vec![]);
            assert!(
                ep.supports_op(&node, 27, &[], &[DataType::Int64], &[])
                    .is_supported(),
                "{op_type} opset 27 must preserve the legacy integer admission contract"
            );

            let current = ep.supports_op(&node, 28, &[], &[DataType::Int64], &[]);
            assert!(
                !current.is_supported(),
                "{op_type} opset 28 must reject Int64"
            );
            let current_reason = current
                .reason()
                .expect("opset-28 rejection must explain the boundary");
            assert!(
                current_reason.contains("does not accept Int64 data at opset 28"),
                "{current_reason}"
            );
            assert!(
                current_reason.contains("opset-28 schema is float-only"),
                "{current_reason}"
            );
            assert!(
                ep.supports_op(&node, 28, &[], &[DataType::Float64], &[])
                    .is_supported(),
                "{op_type} opset 28 accepts Float64"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "Miri cannot spawn the child process this needs")]
    fn workspace_context_is_lazy_and_distinguishes_selected_pool_widths() {
        const CHILD: &str = "NXRT_WORKSPACE_CONTEXT_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let ep = CpuExecutionProvider::with_resources(Default::default()).unwrap();
            assert_eq!(
                ep.workspace_preparation_context().read(),
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE
            );
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build_global()
                .expect("context getter must not eagerly initialize global Rayon");
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            assert_eq!(
                pool.install(|| ep.workspace_preparation_context().read()),
                onnx_runtime_ep_api::WorkspaceContextKey::new(4)
            );
            assert_eq!(
                ep.workspace_preparation_context().read(),
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE
            );
            return;
        }
        let name =
            "provider::tests::workspace_context_is_lazy_and_distinguishes_selected_pool_widths";
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&result.stdout);
        assert!(
            result.status.success(),
            "{stdout}\n{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(stdout.contains(&format!("test {name} ... ok")), "{stdout}");
    }

    use onnx_runtime_ep_api::abi::OrtGraphView;
    use onnx_runtime_ir::{Attribute, FrozenGraph, Graph, NodeId, static_shape};
    use std::ffi::c_void;

    fn stateful_csa_node(ratio: i64, input_count: usize, output_count: usize) -> Node {
        let mut graph = Graph::new();
        let inputs = (0..input_count)
            .map(|index| {
                Some(graph.create_named_value(
                    format!("input_{index}"),
                    DataType::Float32,
                    static_shape([]),
                ))
            })
            .collect();
        let outputs = (0..output_count)
            .map(|index| {
                graph.create_named_value(
                    format!("output_{index}"),
                    DataType::Float32,
                    static_shape([]),
                )
            })
            .collect();
        let mut node = Node::new(NodeId(0), "CompressedSparseAttention", inputs, outputs);
        node.set_domain("pkg.nxrt._private");
        node.attributes
            .insert("num_heads".into(), Attribute::Int(1));
        node.attributes
            .insert("head_dim".into(), Attribute::Int(512));
        node.attributes
            .insert("qk_rope_head_dim".into(), Attribute::Int(64));
        node.attributes
            .insert("compression_ratio".into(), Attribute::Int(ratio));
        if ratio == 4 {
            node.attributes
                .insert("index_num_heads".into(), Attribute::Int(1));
            node.attributes
                .insert("index_head_dim".into(), Attribute::Int(128));
            node.attributes
                .insert("index_topk".into(), Attribute::Int(1));
        }
        node
    }

    #[test]
    fn execution_workspace_keeps_one_managed_peak_and_yields_idle_backing_to_kv() {
        use onnx_runtime_memory_api::{DeviceKey, MemoryRole, Tier};
        use onnx_runtime_memory_governor::{
            HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
            ProcessMemoryManager,
        };
        let books = std::sync::Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64,
            0,
        )));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let first = CpuExecutionProvider::with_resources(resources.clone()).unwrap();
        let second = CpuExecutionProvider::with_resources(resources).unwrap();
        let role = MemoryRole::Workspace { step_scoped: true };
        let slot = first
            .allocate_workspace(onnx_runtime_ep_api::CapacityRange::exact(64), 16, role)
            .unwrap();
        let identity = slot.managed_owner().unwrap().identity();
        let wrapper = std::ptr::from_ref(slot.managed_owner().unwrap());
        let buffer = slot.into_buffer();
        first
            .deallocate_workspace(onnx_runtime_ep_api::WorkspaceAllocation::new(buffer))
            .unwrap();
        for _ in 0..32 {
            let next = second
                .allocate_workspace(onnx_runtime_ep_api::CapacityRange::exact(16), 8, role)
                .unwrap();
            assert_eq!(next.managed_owner().unwrap().identity(), identity);
            assert_eq!(std::ptr::from_ref(next.managed_owner().unwrap()), wrapper);
            assert_eq!(next.len(), 64);
            second.deallocate_workspace(next).unwrap();
        }
        assert_eq!(books.used(Tier::Host), 64);
        assert_eq!(manager.process_used(Tier::Host), 64);
        let snapshot = manager.snapshot().unwrap();
        assert_eq!(snapshot.allocations.len(), 1);
        assert_eq!(snapshot.allocations[0].role, role);
        let kv = books
            .reserve(Tier::Host, 64, MemoryRole::KvCache, HolderId::new(99))
            .unwrap();
        assert_eq!(books.used(Tier::Host), 64);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().allocations.is_empty());
        drop(kv);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn optional_host_workspace_upgrade_preserves_mandatory_owner_and_weights() {
        use onnx_runtime_memory_api::{DeviceKey, MemoryRole, Tier};
        use onnx_runtime_memory_governor::{
            HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
            ProcessMemoryManager,
        };
        let books = std::sync::Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            80,
            0,
        )));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let ep = CpuExecutionProvider::with_resources(resources).unwrap();
        let role = MemoryRole::Workspace { step_scoped: true };
        let mut current = Some(
            ep.allocate_workspace(onnx_runtime_ep_api::CapacityRange::exact(16), 16, role)
                .unwrap(),
        );
        let identity = current
            .as_ref()
            .unwrap()
            .managed_owner()
            .unwrap()
            .identity();
        // SAFETY: exclusive access to 16 live Host bytes; no workspace view exists.
        unsafe {
            current
                .as_mut()
                .unwrap()
                .as_mut_ptr()
                .cast::<u8>()
                .write_bytes(0x5a, 16);
        }
        let weight = books
            .reserve(Tier::Host, 32, MemoryRole::Weights, HolderId::new(99))
            .unwrap();
        let service = ep.synchronous_host_workspace().unwrap();
        assert!(!service.try_upgrade(&mut current, 48, 64, role).unwrap());
        assert_eq!(
            current
                .as_ref()
                .unwrap()
                .managed_owner()
                .unwrap()
                .identity(),
            identity
        );
        // SAFETY: refusal retained the original live allocation and its contents.
        assert!(
            unsafe {
                std::slice::from_raw_parts(current.as_ref().unwrap().as_ptr().cast::<u8>(), 16)
            }
            .iter()
            .all(|byte| *byte == 0x5a)
        );
        assert_eq!(books.used(Tier::Host), 48);
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = ManagedHostWorkspaceSlot::take(&mut current, ep.device).unwrap();
            panic!("injected operation unwind");
        }));
        assert!(unwind.is_err());
        assert_eq!(
            current
                .as_ref()
                .unwrap()
                .managed_owner()
                .unwrap()
                .identity(),
            identity
        );
        assert_eq!(books.used(Tier::Host), 48);
        drop(weight);
        assert!(service.try_upgrade(&mut current, 48, 64, role).unwrap());
        let identity = current
            .as_ref()
            .unwrap()
            .managed_owner()
            .unwrap()
            .identity();
        assert_eq!(current.as_ref().unwrap().len(), 48);
        assert_eq!(current.as_ref().unwrap().alignment(), 64);
        assert_eq!(books.used(Tier::Host), 48);
        assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
        for _ in 0..128 {
            assert!(service.try_upgrade(&mut current, 48, 64, role).unwrap());
            assert_eq!(
                current
                    .as_ref()
                    .unwrap()
                    .managed_owner()
                    .unwrap()
                    .identity(),
                identity
            );
        }
        ep.deallocate_workspace(current.take().unwrap()).unwrap();
        assert_eq!(pool.trim_idle(u64::MAX).unwrap(), 48);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }

    #[test]
    fn cold_host_workspace_replacement_retires_active_peak_before_exact_admission() {
        use onnx_runtime_memory_api::{DeviceKey, MemoryRole, Tier};
        use onnx_runtime_memory_governor::{
            HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
            ProcessMemoryManager,
        };
        let books = std::sync::Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64,
            0,
        )));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let ep = CpuExecutionProvider::with_resources(resources).unwrap();
        let role = MemoryRole::Workspace { step_scoped: true };
        let mut old = Some(
            ep.allocate_workspace(onnx_runtime_ep_api::CapacityRange::exact(64), 64, role)
                .unwrap(),
        );
        let identity = old.as_ref().unwrap().managed_owner().unwrap().identity();
        assert!(
            books
                .reserve(Tier::Host, 40, MemoryRole::Weights, HolderId::new(99))
                .is_err()
        );
        let service = ep.synchronous_host_workspace().unwrap();
        let fresh = service.replace_tight(&mut old, 8, 16, role).unwrap();
        assert!(old.is_none());
        assert_eq!(fresh.len(), 8);
        assert_eq!(fresh.alignment(), 16);
        assert_ne!(fresh.managed_owner().unwrap().identity(), identity);
        assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
        assert_eq!(manager.process_used(Tier::Host), 8);
        let weight = books
            .reserve(Tier::Host, 40, MemoryRole::Weights, HolderId::new(99))
            .unwrap();
        assert_eq!(books.used(Tier::Host), 48);
        ep.deallocate_workspace(fresh).unwrap();
        drop(weight);
        assert_eq!(pool.trim_idle(u64::MAX).unwrap(), 8);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn cold_host_workspace_preflight_preserves_invalid_borrowed_and_foreign_owners() {
        use onnx_runtime_memory_api::MemoryRole;
        let ep = CpuExecutionProvider::new().unwrap();
        let role = MemoryRole::Workspace { step_scoped: true };
        let mut old = Some(
            ep.allocate_workspace(onnx_runtime_ep_api::CapacityRange::exact(32), 16, role)
                .unwrap(),
        );
        let identity = old.as_ref().unwrap().managed_owner().unwrap().identity();
        let service = ep.synchronous_host_workspace().unwrap();
        for (minimum, alignment, request_role) in [
            (0, 16, role),
            (8, 3, role),
            (8, 16, MemoryRole::Weights),
            (8, 16, MemoryRole::Workspace { step_scoped: false }),
        ] {
            assert!(
                service
                    .replace_tight(&mut old, minimum, alignment, request_role)
                    .is_err()
            );
            assert!(
                service
                    .try_upgrade(&mut old, minimum, alignment, request_role)
                    .is_err()
            );
            assert_eq!(
                old.as_ref().unwrap().managed_owner().unwrap().identity(),
                identity
            );
        }
        let view = old
            .as_ref()
            .unwrap()
            .managed_owner()
            .unwrap()
            .view(0, 8)
            .unwrap();
        assert!(service.try_upgrade(&mut old, 64, 16, role).is_err());
        let error = service.replace_tight(&mut old, 8, 16, role).unwrap_err();
        assert!(
            error.to_string().contains("outstanding owned views"),
            "{error}"
        );
        assert_eq!(
            old.as_ref().unwrap().managed_owner().unwrap().identity(),
            identity
        );
        drop(view);
        let other = CpuExecutionProvider::new().unwrap();
        assert!(
            other
                .synchronous_host_workspace()
                .unwrap()
                .try_upgrade(&mut old, 64, 16, role)
                .is_err()
        );
        assert!(
            other
                .synchronous_host_workspace()
                .unwrap()
                .replace_tight(&mut old, 8, 16, role)
                .is_err()
        );
        assert_eq!(
            old.as_ref().unwrap().managed_owner().unwrap().identity(),
            identity
        );
        ep.deallocate_workspace(old.take().unwrap()).unwrap();
    }

    #[test]
    fn governed_workspace_requires_the_same_host_authority_as_weights() {
        use onnx_runtime_memory_api::DeviceKey;
        use onnx_runtime_memory_governor::{
            HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
        };
        let books = std::sync::Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64,
            0,
        )));
        let resources = CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap();
        let ep = CpuExecutionProvider::with_resources(resources.clone()).unwrap();
        assert!(
            ep.allocate_workspace(
                onnx_runtime_ep_api::CapacityRange::exact(16),
                16,
                onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: true }
            )
            .unwrap_err()
            .to_string()
            .contains("no Host workspace resource domain")
        );
        let other = std::sync::Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64,
            0,
        )));
        let pool =
            HostWorkspacePool::governed(&ProcessMemoryManager::new().unwrap(), other).unwrap();
        assert!(
            resources
                .with_workspace_pool(pool)
                .err()
                .unwrap()
                .to_string()
                .contains("different Host authorities")
        );
    }

    #[test]
    fn ungoverned_cpu_workspace_reuses_real_backing_without_inventing_a_budget() {
        let ep = CpuExecutionProvider::new().unwrap();
        let role = onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: true };
        let first = ep
            .allocate_workspace(onnx_runtime_ep_api::CapacityRange::exact(64), 16, role)
            .unwrap();
        let identity = first.managed_owner().unwrap().identity();
        assert!(ep.workspace_pool().unwrap().authority_id().is_none());
        ep.deallocate_workspace(first).unwrap();
        let next = ep
            .allocate_workspace(onnx_runtime_ep_api::CapacityRange::exact(32), 16, role)
            .unwrap();
        assert_eq!(next.managed_owner().unwrap().identity(), identity);
        ep.deallocate_workspace(next).unwrap();
    }

    #[test]
    fn expert_partition_preparation_preserves_cpu_order_and_is_explicit() {
        let mut cpu = CpuExecutionProvider::with_resources_and_backend(
            CpuMemoryResources::default(),
            crate::CpuBackend::Generic,
        );
        cpu.initialize(&EpConfig::default()).unwrap();
        let names = |passes: Vec<Box<dyn onnx_runtime_ir::graph_rewrite::OptimizationPass>>| {
            passes
                .iter()
                .map(|pass| pass.name().to_owned())
                .collect::<Vec<_>>()
        };
        let sparse = names(cpu.partition_preparation_passes());
        assert_eq!(
            sparse,
            ["AffineGatherFusion", "DequantizePackedGatherFusion"]
        );
        let mut ordinary = sparse;
        ordinary.extend(names(cpu.custom_passes()));
        let target = std::sync::Arc::new(CpuExecutionProvider::with_resources_and_backend(
            CpuMemoryResources::default(),
            crate::CpuBackend::Generic,
        ));
        let hybrid = cpu
            .fork_with_all_expert_body_provider(
                target,
                onnx_runtime_ep_api::ExpertPlacementPolicy::Cached(
                    onnx_runtime_ep_api::ExpertCachePolicy::new(2 << 20, 0.5, 8).unwrap(),
                ),
            )
            .unwrap();
        let preparation = names(hybrid.partition_preparation_passes());
        assert!(
            preparation
                .iter()
                .any(|name| name == "QuantizedGroupedFusion")
        );
        assert!(
            preparation
                .iter()
                .any(|name| name == "DequantizePackedGatherFusion")
        );
        let compute = names(hybrid.custom_passes());
        assert!(!compute.iter().any(|name| preparation.contains(name)));
        let mut combined = preparation;
        combined.extend(compute);
        // Sparse roots and directly decoded grouped banks do not compete;
        // only the relative phase of the routed boundary changes.
        for passes in [&combined, &ordinary] {
            let grouped = passes
                .iter()
                .position(|name| name == "QuantizedGroupedFusion")
                .unwrap();
            let transpose = passes
                .iter()
                .position(|name| name == "GroupedMatMulTransposeFusion")
                .unwrap();
            assert!(transpose < grouped);
            let silu = passes
                .iter()
                .position(|name| name == "CpuSiluFusion")
                .unwrap();
            assert!(grouped < silu);
            if let Some(softmax) = passes
                .iter()
                .position(|name| name == "SoftmaxFirstMoeFusion")
            {
                assert!(grouped < softmax && softmax < silu);
            }
        }
        let expansion = combined
            .iter()
            .position(|name| name == "SoftmaxFirstMoeExpansion")
            .unwrap();
        let grouped = combined
            .iter()
            .position(|name| name == "QuantizedGroupedFusion")
            .unwrap();
        assert!(expansion < grouped);
        assert!(
            !ordinary
                .iter()
                .any(|name| name == "SoftmaxFirstMoeExpansion")
        );
        combined.remove(expansion);
        combined.sort();
        ordinary.sort();
        assert_eq!(
            combined, ordinary,
            "each normalization must run exactly once"
        );
    }

    #[test]
    fn identity_and_lifecycle() {
        let mut ep = CpuExecutionProvider::new().unwrap();
        assert_eq!(ep.name(), "cpu_ep");
        assert_eq!(ep.device_type(), DeviceType::Cpu);
        assert_eq!(ep.device_id(), DeviceId::cpu());
        ep.initialize(&EpConfig::default()).unwrap();
        assert!(ep.initialized);
        ep.shutdown().unwrap();
        assert!(!ep.initialized);
    }

    #[test]
    fn graph_view_capabilities_follow_the_cpu_kernel_registry() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let input = graph.create_value(DataType::Float32, static_shape([2]));
        let add_out = graph.create_value(DataType::Float32, static_shape([2]));
        let custom_out = graph.create_value(DataType::Float32, static_shape([2]));
        let relu_out = graph.create_value(DataType::Float32, static_shape([2]));
        graph.add_input(input);
        let add = graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(input), Some(input)],
            vec![add_out],
        ));
        let custom = graph.insert_node(Node::new(
            NodeId(0),
            "UnregisteredCustom",
            vec![Some(add_out)],
            vec![custom_out],
        ));
        let relu = graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(custom_out)],
            vec![relu_out],
        ));
        graph.add_output(relu_out);

        let frozen = FrozenGraph::build(graph).unwrap();
        let view = frozen.view();
        let ep = CpuExecutionProvider::new().unwrap();
        let claims = OrtGraphView::new(&view).query_capabilities(&ep).unwrap();
        assert_eq!(claims.len(), 2);
        assert_eq!(claims[0].node_ids, vec![add]);
        assert_eq!(claims[1].node_ids, vec![relu]);
        assert!(ep.registry().supports("Add", "", 17));
        assert!(!ep.registry().supports("UnregisteredCustom", "", 17));
        assert!(ep.registry().supports("Relu", "", 17));
        assert!(!claims.iter().any(|claim| claim.node_ids.contains(&custom)));
    }

    #[test]
    fn gemm_29_claim_is_strict_without_changing_legacy_widening() {
        let ep = CpuExecutionProvider::new().unwrap();
        let node = Node::new(NodeId(0), "Gemm", vec![], vec![]);
        let shapes = [static_shape([2, 3]), static_shape([3, 4])];
        let mixed = [DataType::Float64, DataType::Float32];
        let homogeneous = [DataType::Float64, DataType::Float64];
        let unsupported = [DataType::Float32, DataType::Int32];
        assert!(
            ep.supports_op(&node, 28, &shapes, &mixed, &[])
                .is_supported()
        );
        assert!(
            !ep.supports_op(&node, 29, &shapes, &mixed, &[])
                .is_supported()
        );
        assert!(
            ep.supports_op(&node, 29, &shapes, &homogeneous, &[])
                .is_supported()
        );
        assert!(
            !ep.supports_op(&node, 28, &shapes, &unsupported, &[])
                .is_supported()
        );
    }

    #[test]
    fn allocate_deallocate_single_free_and_aligned() {
        let ep = CpuExecutionProvider::new().unwrap();
        let buf = ep.allocate(256, 64).unwrap();
        assert_eq!(buf.len(), 256);
        assert_eq!(buf.alignment(), 64);
        assert_eq!(buf.device(), DeviceId::cpu());
        // 64-byte aligned base.
        assert_eq!(buf.as_ptr() as usize % 64, 0);
        // Single free — a double free would trip ASan/Miri.
        ep.deallocate(buf).unwrap();
    }

    #[test]
    fn allocate_zero_size_is_nonnull() {
        let ep = CpuExecutionProvider::new().unwrap();
        let buf = ep.allocate(0, 16).unwrap();
        assert_eq!(buf.len(), 0);
        assert!(!buf.as_ptr().is_null());
        ep.deallocate(buf).unwrap();
    }

    /// `deallocate` must be a no-op free for a borrowed buffer: it aliases
    /// memory the EP never allocated (here a `Vec`), so freeing it would be UB.
    /// After deallocation the backing must remain fully valid.
    #[test]
    fn deallocate_borrowed_buffer_is_a_noop_free() {
        let ep = CpuExecutionProvider::new().unwrap();
        let mut backing = vec![42u8; 128];
        let ptr = backing.as_mut_ptr() as *mut c_void;
        // SAFETY: `ptr`/`len` name `backing`'s live allocation; `backing`
        // outlives the buffer, we never write through it, and `deallocate` must
        // skip the free because the buffer is borrowed.
        let buf = unsafe { DeviceBuffer::from_borrowed_parts(ptr, ep.device_id(), 128, 1) };
        assert!(buf.is_borrowed());
        ep.deallocate(buf).unwrap();
        // No free happened: the Vec is still valid and unmodified.
        assert!(backing.iter().all(|&b| b == 42));
        backing[0] = 1; // proves the allocation is live (would be UAF if freed)
        assert_eq!(backing[0], 1);
    }

    #[test]
    fn allocate_rejects_bad_alignment() {
        let ep = CpuExecutionProvider::new().unwrap();
        assert!(matches!(ep.allocate(16, 0), Err(EpError::AlignmentError)));
        assert!(matches!(
            ep.allocate(16, 24), // not a power of two
            Err(EpError::AlignmentError)
        ));
    }

    #[test]
    fn copy_moves_bytes_and_checks_size() {
        let ep = CpuExecutionProvider::new().unwrap();
        let mut src = ep.allocate(16, 16).unwrap();
        let mut dst = ep.allocate(16, 16).unwrap();
        // Write a pattern into src.
        // SAFETY: host buffer of 16 bytes, unique &mut access.
        unsafe {
            let p = src.as_mut_ptr() as *mut u8;
            for i in 0..16u8 {
                *p.add(i as usize) = i;
            }
        }
        ep.copy(&src, &mut dst, 16).unwrap();
        // SAFETY: dst is a valid 16-byte host buffer.
        unsafe {
            let p = dst.as_ptr() as *const u8;
            for i in 0..16u8 {
                assert_eq!(*p.add(i as usize), i);
            }
        }
        // Oversized copy is rejected.
        assert!(ep.copy(&src, &mut dst, 32).is_err());
        ep.deallocate(src).unwrap();
        ep.deallocate(dst).unwrap();
    }

    #[test]
    fn deallocate_rejects_cross_device_buffer() {
        let ep = CpuExecutionProvider::new().unwrap();
        // Fabricate a buffer tagged with a CUDA device to trip invariant #3.
        let boxed = vec![0u8; 8].into_boxed_slice();
        let ptr = Box::into_raw(boxed) as *mut c_void;
        // SAFETY: valid 8-byte host allocation; we only use it to exercise the
        // device assert. The allocation is reclaimed after catching the panic.
        let foreign = unsafe { DeviceBuffer::from_raw_parts(ptr, DeviceId::cuda(0), 8, 8) };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ep.deallocate(foreign); // must panic before freeing
        }));
        let panic = result.expect_err("cross-device deallocate must panic before freeing");
        let message = if let Some(message) = panic.downcast_ref::<String>() {
            message.as_str()
        } else if let Some(message) = panic.downcast_ref::<&str>() {
            *message
        } else {
            panic!("cross-device deallocate panic used a non-string payload");
        };
        assert!(
            message.contains("cpu_ep: refusing to deallocate a buffer from device"),
            "unexpected deallocate panic: {message}"
        );
        assert!(
            message.contains("Cuda") || message.contains("cuda"),
            "cross-device deallocate panic did not identify the foreign CUDA device: {message}"
        );
        // SAFETY: `deallocate` panicked before freeing, so `ptr` still names the
        // original boxed slice allocation.
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                ptr as *mut u8,
                8,
            )));
        }
    }

    #[test]
    fn get_kernel_dispatches_phase1_ops() {
        let ep = CpuExecutionProvider::new().unwrap();
        for (i, op) in crate::kernels::PHASE1_OPS.iter().enumerate() {
            let random = matches!(
                *op,
                "RandomNormal" | "RandomNormalLike" | "RandomUniform" | "RandomUniformLike"
            );
            let random_like = matches!(*op, "RandomNormalLike" | "RandomUniformLike");
            let inputs = if random_like {
                vec![Some(onnx_runtime_ir::ValueId(0))]
            } else {
                Vec::new()
            };
            let outputs = if random {
                vec![onnx_runtime_ir::ValueId(1)]
            } else {
                Vec::new()
            };
            let mut node = Node::new(onnx_runtime_ir::NodeId(i as u32), *op, inputs, outputs);
            let shapes = if *op == "Einsum" {
                node.attributes
                    .insert("equation".into(), Attribute::String(b"i->i".to_vec()));
                vec![vec![2]]
            } else if random_like {
                vec![vec![2]]
            } else {
                Vec::new()
            };
            match *op {
                "BitShift" => {
                    node.attributes
                        .insert("direction".into(), Attribute::String(b"RIGHT".to_vec()));
                }
                "GRU" | "LSTM" => {
                    node.attributes
                        .insert("hidden_size".into(), Attribute::Int(2));
                }
                "Pack" | "Unpack" => {
                    node.attributes.insert("bits".into(), Attribute::Int(3));
                }
                "RandomNormal" | "RandomUniform" => {
                    node.attributes
                        .insert("shape".into(), Attribute::Ints(vec![2]));
                }
                _ => {}
            }
            let since = ep
                .context
                .registry
                .earliest_since_version(op, "")
                .unwrap_or_else(|| panic!("no standard-domain registration for {op}"));
            // Keep testing opset 18 for the original fixtures, but do not
            // construct newer operators using an opset that predates them.
            let opset = 18.max(since);
            if since > 18 {
                assert!(
                    matches!(
                        ep.get_kernel(&node, &shapes, since - 1),
                        Err(EpError::NoEpForOp { .. })
                    ),
                    "{op} unexpectedly dispatched before opset {since}"
                );
            }
            ep.get_kernel(&node, &shapes, opset)
                .unwrap_or_else(|err| panic!("cannot construct {op} at opset {opset}: {err}"));
        }
        let bad = Node::new(onnx_runtime_ir::NodeId(99), "UnknownOp", vec![], vec![]);
        assert!(ep.get_kernel(&bad, &[], 17).is_err());
    }

    /// Every attribute a kernel factory rejects must also be rejected by
    /// `supports_op`, because a factory rejection lands after ORT has compiled
    /// the node onto this EP and is a hard session failure no fallback recovers
    /// from — strictly worse than never claiming. This is the pure-Rust half of
    /// `plugin_ort_e2e::factory_only_capability_limits_are_declined_at_claim_time`,
    /// so a regression is caught even where ORT is unavailable.
    #[test]
    fn every_factory_attribute_rejection_is_mirrored_at_claim_time() {
        let ep = CpuExecutionProvider::new().unwrap();
        /// `(op, domain, opset, rejecting attribute, prerequisite attributes)`.
        type FactoryRejection = (
            &'static str,
            &'static str,
            u64,
            (&'static str, Attribute),
            &'static [(&'static str, Attribute)],
        );
        let cases: &[FactoryRejection] = &[
            (
                "MoE",
                "com.microsoft",
                1,
                ("use_sparse_mixer", Attribute::Int(1)),
                &[],
            ),
            (
                "QMoE",
                "com.microsoft",
                1,
                ("block_size", Attribute::Int(0)),
                &[],
            ),
            (
                "QMoE",
                "com.microsoft",
                1,
                ("expert_weight_bits", Attribute::Int(3)),
                &[("block_size", Attribute::Int(32))],
            ),
            (
                "GroupQueryAttention",
                "com.microsoft",
                1,
                ("smooth_softmax", Attribute::Int(1)),
                &[
                    ("num_heads", Attribute::Int(4)),
                    ("kv_num_heads", Attribute::Int(2)),
                ],
            ),
            (
                "GroupQueryAttention",
                "com.microsoft",
                1,
                ("qk_output", Attribute::Int(1)),
                &[
                    ("num_heads", Attribute::Int(4)),
                    ("kv_num_heads", Attribute::Int(2)),
                ],
            ),
            (
                "GroupQueryAttention",
                "com.microsoft",
                1,
                ("kv_cache_bit_width", Attribute::Int(8)),
                &[
                    ("num_heads", Attribute::Int(4)),
                    ("kv_num_heads", Attribute::Int(2)),
                ],
            ),
            (
                "Attention",
                "com.microsoft",
                1,
                ("do_rotary", Attribute::Int(1)),
                &[("num_heads", Attribute::Int(4))],
            ),
            (
                "Attention",
                "com.microsoft",
                1,
                ("past_present_share_buffer", Attribute::Int(1)),
                &[("num_heads", Attribute::Int(4))],
            ),
            (
                "Attention",
                "ai.onnx",
                23,
                ("qk_matmul_output_mode", Attribute::Int(7)),
                &[],
            ),
            (
                "Attention",
                "ai.onnx",
                24,
                ("left_window_size", Attribute::Int(0)),
                &[],
            ),
            (
                "Attention",
                "ai.onnx",
                25,
                ("right_window_size", Attribute::Int(-2)),
                &[],
            ),
            (
                "MultiHeadAttention",
                "com.microsoft",
                1,
                ("num_heads", Attribute::Int(0)),
                &[],
            ),
        ];

        for (op, domain, opset, (attr, value), extra) in cases {
            let mut node = Node::new(NodeId(0), *op, vec![], vec![]);
            node.set_domain(*domain);
            for (name, extra_value) in *extra {
                node.attributes.insert((*name).into(), extra_value.clone());
            }
            node.attributes.insert((*attr).into(), value.clone());

            let factory = ep.get_kernel(&node, &[], *opset);
            assert!(
                factory.is_err(),
                "{domain}::{op} with {attr} is expected to be a factory rejection; if the \
                 kernel now implements it, drop this row rather than the claim-time guard"
            );

            let claim = ep.supports_op(&node, *opset, &[], &[], &[]);
            assert!(
                !claim.is_supported(),
                "{domain}::{op} with {attr} is claimed but its factory rejects it, so the \
                 session dies at CreateSession with no fallback. Mirror the limit in \
                 `supports_op`."
            );
        }

        // `PackedMultiHeadAttention` needs a fully-formed node rather than a
        // table row. Its claim-time check inspects inputs, shapes and dtypes
        // before it reaches the attribute mirror, so an attribute-only node
        // declines for the *wrong* reason and the assertion would pass even
        // with the mirror deleted — which is exactly what review demonstrated.
        // Hence the explicit reason match.
        let mut graph = Graph::new();
        let value = |graph: &mut Graph, name: &str, dtype| {
            Some(graph.create_named_value(name.to_string(), dtype, static_shape([])))
        };
        let inputs = vec![
            value(&mut graph, "query", DataType::Float32),
            value(&mut graph, "key", DataType::Float32),
            value(&mut graph, "value", DataType::Float32),
            None,
            value(&mut graph, "token_offset", DataType::Int32),
            value(&mut graph, "cumulative_sequence_length", DataType::Int32),
        ];
        let output =
            graph.create_named_value("output".to_string(), DataType::Float32, static_shape([]));
        let mut node = Node::new(NodeId(0), "PackedMultiHeadAttention", inputs, vec![output]);
        node.set_domain("com.microsoft");
        node.attributes
            .insert("num_heads".into(), Attribute::Int(2));
        node.attributes
            .insert("scale".into(), Attribute::Float(f32::INFINITY));
        let shapes = [
            static_shape([4, 8]),
            static_shape([4, 8]),
            static_shape([4, 8]),
            static_shape([]),
            static_shape([1, 4]),
            static_shape([2]),
        ];
        let dtypes = [
            DataType::Float32,
            DataType::Float32,
            DataType::Float32,
            DataType::Float32,
            DataType::Int32,
            DataType::Int32,
        ];
        assert!(
            ep.get_kernel(&node, &[], 1).is_err(),
            "PackedMultiHeadAttention with a non-finite scale is expected to be a factory \
             rejection"
        );
        let claim = ep.supports_op(&node, 1, &shapes, &dtypes, &[]);
        let reason = claim.reason().unwrap_or_default().to_string();
        assert!(
            reason.contains("scale must be finite"),
            "PackedMultiHeadAttention's attribute mirror was not reached; the node declined \
             for `{reason}` instead, so this case would not catch the mirror being removed"
        );
    }

    #[test]
    fn claim_uses_selected_factory_metadata_without_creating_a_kernel() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Gate {
            revision: usize,
            queried: Arc<AtomicUsize>,
            created: Arc<AtomicUsize>,
        }
        impl onnx_runtime_ep_api::KernelFactory for Gate {
            fn unsupported_reason(
                &self,
                node: &Node,
                opset: u64,
                shapes: &[Shape],
                dtypes: &[DataType],
            ) -> Option<String> {
                assert_eq!(node.op_type, "FactoryMetadataProbe");
                assert_eq!(
                    node.attr("marker")
                        .and_then(onnx_runtime_ir::Attribute::as_int),
                    Some(42)
                );
                assert_eq!(shapes, &[onnx_runtime_ir::static_shape([2, 3, 4])]);
                assert_eq!(dtypes, &[DataType::Float32]);
                assert_eq!(usize::from(opset >= 13), self.revision);
                self.queried.fetch_add(1, Ordering::Relaxed);
                Some(format!(
                    "factory revision {} rejects this metadata",
                    self.revision
                ))
            }
            fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                self.created.fetch_add(1, Ordering::Relaxed);
                panic!("claim must not construct or prepare a kernel")
            }
        }
        struct NoGate;
        impl onnx_runtime_ep_api::KernelFactory for NoGate {
            fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                panic!("default metadata query must not construct a kernel")
            }
        }
        let mut ep = CpuExecutionProvider::new().unwrap();
        let created = Arc::new(AtomicUsize::new(0));
        let queried = [Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0))];
        for (revision, since) in [(0, 1), (1, 13)] {
            ep.context_mut().unwrap().registry.register(
                onnx_runtime_ep_api::OpKey::new("FactoryMetadataProbe", "pkg.claim", since),
                onnx_runtime_ep_api::WorkspacePlanning::None,
                Box::new(Gate {
                    revision,
                    queried: queried[revision].clone(),
                    created: created.clone(),
                }),
            );
        }
        let mut node = Node::new(NodeId(0), "FactoryMetadataProbe", vec![], vec![]);
        node.set_domain("pkg.claim");
        node.attributes
            .insert("marker".into(), onnx_runtime_ir::Attribute::Int(42));
        for opset in [1, 12, 13, 29] {
            let claim = ep.supports_op(
                &node,
                opset,
                &[onnx_runtime_ir::static_shape([2, 3, 4])],
                &[DataType::Float32],
                &[],
            );
            let expected = format!(
                "factory revision {} rejects this metadata",
                usize::from(opset >= 13)
            );
            assert_eq!(claim.reason(), Some(expected.as_str()));
        }
        assert_eq!(created.load(Ordering::Relaxed), 0);
        assert_eq!(queried[0].load(Ordering::Relaxed), 2);
        assert_eq!(queried[1].load(Ordering::Relaxed), 2);
        ep.context_mut().unwrap().registry.register(
            onnx_runtime_ep_api::OpKey::new("NoExtraGate", "pkg.claim", 1),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(NoGate),
        );
        let mut node = Node::new(NodeId(1), "NoExtraGate", vec![], vec![]);
        node.set_domain("pkg.claim");
        assert!(ep.supports_op(&node, 1, &[], &[], &[]).is_supported());
    }

    #[cfg(feature = "ops-cnn")]
    #[test]
    fn conv_claim_and_factory_share_the_registered_rank_boundary() {
        let ep = CpuExecutionProvider::new().unwrap();
        let node = Node::new(NodeId(0), "Conv", vec![], vec![]);
        for rank in [2, 6] {
            let shapes = vec![onnx_runtime_ir::static_shape(vec![2; rank]); 2];
            let claim = ep.supports_op(&node, 18, &shapes, &[DataType::Float32; 2], &[]);
            let reason = claim
                .reason()
                .expect("unsupported ranks must fail during claim");
            assert!(
                reason.contains("matching rank-3 NCL, rank-4 NCHW, or rank-5 NCDHW"),
                "{reason}"
            );
            let concrete = vec![vec![2; rank]; 2];
            let error = ep
                .get_kernel(&node, &concrete, 18)
                .err()
                .expect("factory must reject the same rank")
                .to_string();
            assert!(error.contains(reason), "claim={reason}; factory={error}");
        }
        // The current claim metadata cannot distinguish absent rank from a
        // scalar Shape. Concrete construction still knows and rejects rank 0.
        assert!(ep.get_kernel(&node, &[vec![], vec![]], 18).is_err());
        let mismatched = [
            onnx_runtime_ir::static_shape([1, 2, 9]),
            onnx_runtime_ir::static_shape([4, 2, 3, 3]),
        ];
        assert!(
            !ep.supports_op(&node, 18, &mismatched, &[DataType::Float32; 2], &[])
                .is_supported()
        );
        for shapes in [
            vec![
                onnx_runtime_ir::static_shape([1, 2, 9]),
                onnx_runtime_ir::static_shape([4, 2, 3]),
            ],
            vec![
                onnx_runtime_ir::static_shape([1, 2, 7, 9]),
                onnx_runtime_ir::static_shape([4, 2, 3, 3]),
            ],
            vec![vec![onnx_runtime_ir::Dim::Symbolic(onnx_runtime_ir::SymbolId(0)); 3]; 2],
            vec![vec![]; 2],
            vec![vec![], onnx_runtime_ir::static_shape([4, 2, 3])],
            vec![onnx_runtime_ir::static_shape([1, 2, 9]), vec![]],
            vec![],
        ] {
            assert!(
                ep.supports_op(&node, 18, &shapes, &[DataType::Float32; 2], &[])
                    .is_supported(),
                "{shapes:?}"
            );
        }
    }

    #[test]
    fn supports_op_reflects_selected_operator_groups() {
        let ep = CpuExecutionProvider::new().unwrap();
        let mm = Node::new(onnx_runtime_ir::NodeId(0), "MatMul", vec![], vec![]);
        assert!(ep.supports_op(&mm, 17, &[], &[], &[]).is_supported());
        let conv = Node::new(onnx_runtime_ir::NodeId(1), "Conv", vec![], vec![]);
        assert_eq!(
            ep.supports_op(&conv, 17, &[], &[], &[]).is_supported(),
            cfg!(feature = "ops-cnn")
        );
    }

    #[test]
    fn transpose_packed_cpu_claim_respects_onnx_type_versions() {
        let ep = CpuExecutionProvider::new().unwrap();
        let node = Node::new(onnx_runtime_ir::NodeId(0), "Transpose", vec![], vec![]);
        let shapes = [onnx_runtime_ir::static_shape([3, 5])];
        for (dtype, since) in [
            (DataType::Int4, 21),
            (DataType::Uint4, 21),
            (DataType::Float4E2M1, 23),
            (DataType::Float8E8M0, 24),
            (DataType::Int2, 25),
            (DataType::Uint2, 25),
        ] {
            let rejected = ep.supports_op(&node, since - 1, &shapes, &[dtype], &[]);
            let reason = rejected.reason().expect("older opset must be declined");
            assert!(reason.contains(&format!("use opset {since}")), "{reason}");
            assert!(
                ep.supports_op(&node, since, &shapes, &[dtype], &[])
                    .is_supported()
            );
        }
    }

    #[test]
    fn supports_op_is_opset_aware_for_standard_gelu() {
        let ep = CpuExecutionProvider::new().unwrap();
        let gelu = Node::new(onnx_runtime_ir::NodeId(0), "Gelu", vec![], vec![]);

        let rejected = ep.supports_op(&gelu, 19, &[], &[], &[]);
        let reason = rejected.reason().expect("opset 19 must be declined");
        assert!(
            reason.contains("no handler for ai.onnx::Gelu at opset 19"),
            "{reason}"
        );
        assert!(reason.contains("registers Gelu since opset 20"), "{reason}");

        assert!(ep.supports_op(&gelu, 20, &[], &[], &[]).is_supported());
    }

    #[test]
    fn activation_bf16_claims_start_at_opset_22() {
        let ep = CpuExecutionProvider::new().unwrap();
        for op_type in ["Elu", "HardSigmoid", "Selu", "Softplus", "Softsign"] {
            let node = Node::new(onnx_runtime_ir::NodeId(0), op_type, vec![], vec![]);
            let rejected = ep.supports_op(&node, 21, &[], &[DataType::BFloat16], &[]);
            let reason = rejected.reason().expect("opset 21 BF16 must be declined");
            assert!(
                reason.contains("does not admit BF16 at opset 21"),
                "{reason}"
            );
            assert!(reason.contains("opset 22"), "{reason}");
            assert!(
                ep.supports_op(&node, 22, &[], &[DataType::BFloat16], &[])
                    .is_supported(),
                "{op_type}"
            );
        }
    }

    #[test]
    fn registered_kernel_limits_cover_both_default_domain_spellings() {
        for domain in ["", "ai.onnx"] {
            let ep = CpuExecutionProvider::new().unwrap();
            let mut node = Node::new(NodeId(0), "STFT", vec![], vec![]);
            node.set_domain(domain);
            let unsupported =
                ep.supports_op(&node, 17, &[], &[DataType::Float64, DataType::Int64], &[]);
            let reason = unsupported
                .reason()
                .expect("STFT f64 is not implemented by the f32 kernel");
            assert!(reason.contains("STFT signal must"), "{domain}: {reason}");
            assert!(
                ep.supports_op(&node, 17, &[], &[DataType::Float32, DataType::Int64], &[])
                    .is_supported()
            );
            node.op_type = "TensorScatter".into();
            let unsupported = ep.supports_op(&node, 24, &[], &[DataType::Bool; 2], &[]);
            let reason = unsupported
                .reason()
                .expect("TensorScatter cannot dispatch BOOL arithmetic");
            assert!(
                reason.contains("TensorScatter: cache dtype Bool"),
                "{domain}: {reason}"
            );
            assert!(
                ep.supports_op(&node, 24, &[], &[DataType::Int32; 2], &[])
                    .is_supported()
            );
            node.op_type = "Einsum".into();
            node.attributes.insert(
                "equation".into(),
                onnx_runtime_ir::Attribute::String("ij,jk->ik".into()),
            );
            let shapes = [
                onnx_runtime_ir::static_shape([2, 3]),
                onnx_runtime_ir::static_shape([3, 4]),
            ];
            assert!(
                ep.supports_op(&node, 12, &shapes, &[DataType::BFloat16; 2], &[])
                    .is_supported()
            );
            assert!(
                ep.supports_op(&node, 12, &shapes, &[DataType::Float32; 2], &[])
                    .is_supported()
            );
        }
    }

    #[test]
    fn ort_plugin_keeps_official_einsum_dtype_boundary() {
        let ep = CpuExecutionProvider::for_ort_plugin().unwrap();
        let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
        node.attributes.insert(
            "equation".into(),
            onnx_runtime_ir::Attribute::String("ij,jk->ik".into()),
        );
        let shapes = [
            onnx_runtime_ir::static_shape([2, 3]),
            onnx_runtime_ir::static_shape([3, 4]),
        ];

        let support = ep.supports_op(&node, 27, &shapes, &[DataType::BFloat16; 2], &[]);
        let reason = support
            .reason()
            .expect("ORT plugin must retain the official Einsum-12 dtype boundary");
        assert!(reason.contains("not admitted by Einsum-12"), "{reason}");
    }

    #[cfg(feature = "ops-cnn")]
    #[test]
    fn deform_conv_claim_preserves_schema_versions_and_unknown_rank() {
        let ep = CpuExecutionProvider::new().unwrap();
        let mut node = Node::new(
            NodeId(0),
            "DeformConv",
            (0..3).map(|i| Some(onnx_runtime_ir::ValueId(i))).collect(),
            vec![onnx_runtime_ir::ValueId(3)],
        );
        let shapes = [
            onnx_runtime_ir::static_shape([1, 1, 3, 3]),
            onnx_runtime_ir::static_shape([1, 1, 1, 1]),
            onnx_runtime_ir::static_shape([1, 2, 3, 3]),
        ];
        for domain in ["", "ai.onnx"] {
            node.set_domain(domain);
            let old = ep.supports_op(&node, 19, &shapes, &[DataType::BFloat16; 3], &[]);
            let reason = old.reason().expect("BF16 entered DeformConv at opset 22");
            assert!(reason.contains("bfloat16 requires opset 22+"), "{reason}");
            assert!(
                ep.supports_op(&node, 22, &shapes, &[DataType::BFloat16; 3], &[])
                    .is_supported()
            );
            assert!(
                ep.supports_op(&node, 19, &vec![vec![]; 3], &[DataType::Float32; 3], &[])
                    .is_supported()
            );
        }
        let partial = [vec![], onnx_runtime_ir::static_shape([1, 1]), vec![]];
        assert!(
            !ep.supports_op(&node, 19, &partial, &[DataType::Float32; 3], &[])
                .is_supported()
        );
        node.push_input(Some(onnx_runtime_ir::ValueId(4)));
        node.push_input(Some(onnx_runtime_ir::ValueId(5)));
        node.push_input(Some(onnx_runtime_ir::ValueId(6)));
        assert!(
            !ep.supports_op(&node, 19, &[], &[DataType::Float32; 6], &[])
                .is_supported()
        );
    }

    #[test]
    fn stft_claims_only_the_kernel_compute_dtypes() {
        let ep = CpuExecutionProvider::new().unwrap();
        let stft = Node::new(onnx_runtime_ir::NodeId(0), "STFT", vec![], vec![]);
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            assert!(
                ep.supports_op(
                    &stft,
                    17,
                    &[],
                    &[dtype, DataType::Int64, DataType::Undefined, DataType::Int64],
                    &[],
                )
                .is_supported(),
                "{dtype:?} STFT should be claimed"
            );
        }

        let rejected = ep.supports_op(
            &stft,
            17,
            &[],
            &[
                DataType::Float64,
                DataType::Int64,
                DataType::Undefined,
                DataType::Int64,
            ],
            &[],
        );
        assert!(!rejected.is_supported());
        assert!(
            rejected.reason().unwrap().contains("computes in f32"),
            "{:?}",
            rejected.reason()
        );
    }

    #[test]
    fn qlinear_matmul_claim_gate_checks_quantized_dtypes() {
        let ep = CpuExecutionProvider::new().unwrap();
        let ort = CpuExecutionProvider::for_ort_plugin().unwrap();
        let node = Node::new(onnx_runtime_ir::NodeId(0), "QLinearMatMul", vec![], vec![]);
        let valid = [
            DataType::Uint8,
            DataType::Float32,
            DataType::Uint8,
            DataType::Int8,
            DataType::Float32,
            DataType::Int8,
            DataType::Float32,
            DataType::Uint8,
        ];
        assert!(
            ep.supports_op(&node, 10, &[], &valid, &[]).is_supported(),
            "valid QLinearMatMul types should be claimed"
        );
        assert!(ort.supports_op(&node, 21, &[], &valid, &[]).is_supported());
        let (_, descriptors) = crate::build_cpu_registry_with_descriptors().unwrap();
        let versions: Vec<_> = descriptors
            .iter()
            .filter(|op| op.op_type == "QLinearMatMul" && op.domain.is_empty())
            .map(|op| (op.since_version, op.end_version))
            .collect();
        assert_eq!(versions, [(10, u64::MAX)]);

        for half in [DataType::Float16, DataType::BFloat16] {
            let mut types = valid;
            for index in [1, 4, 6] {
                types[index] = half;
            }
            assert!(!ep.supports_op(&node, 9, &[], &types, &[]).is_supported());
            for opset in [10, 21] {
                assert!(
                    ep.supports_op(&node, opset, &[], &types, &[])
                        .is_supported()
                );
                let legacy = ort.supports_op(&node, opset, &[], &types, &[]);
                let reason = legacy.reason().unwrap();
                assert!(
                    reason.contains("half scales are only supported by standalone nxrt"),
                    "{reason}"
                );
            }
            types[6] = DataType::Float32;
            let mixed = ep.supports_op(&node, 21, &[], &types, &[]);
            let reason = mixed.reason().unwrap();
            assert!(
                reason.contains("y_scale dtype to match a_scale"),
                "{reason}"
            );
        }

        let mut invalid = valid;
        invalid[0] = DataType::Float32;
        let rejected = ep.supports_op(&node, 10, &[], &invalid, &[]);
        assert!(!rejected.is_supported());
        let reason = rejected.reason().unwrap();
        assert!(reason.contains("A must have Int8 or Uint8"), "{reason}");

        let valid_shapes = [
            static_shape([2, 3, 4]),
            static_shape([2, 3, 1]),
            static_shape([2, 3, 1]),
            static_shape([1, 4, 5]),
            static_shape([1, 1, 5]),
            static_shape([1, 1, 5]),
            static_shape([]),
            static_shape([]),
        ];
        assert!(
            ep.supports_op(&node, 10, &valid_shapes, &valid, &[])
                .is_supported(),
            "valid N-D per-row/per-column quantization should be claimed"
        );
        let valid_2d_shapes = [
            static_shape([3, 4]),
            static_shape([3]),
            static_shape([3]),
            static_shape([4, 5]),
            static_shape([5]),
            static_shape([5]),
            static_shape([1]),
            static_shape([1]),
        ];
        assert!(
            ep.supports_op(&node, 10, &valid_2d_shapes, &valid, &[])
                .is_supported(),
            "valid 2-D per-row/per-column quantization should be claimed"
        );

        let mut mismatched_pair = valid_shapes.clone();
        mismatched_pair[2] = static_shape([]);
        let rejected = ep.supports_op(&node, 10, &mismatched_pair, &valid, &[]);
        assert!(!rejected.is_supported());
        assert!(
            rejected.reason().unwrap().contains("shapes must match"),
            "{:?}",
            rejected.reason()
        );

        let mut invalid_nd_vector = valid_shapes;
        invalid_nd_vector[1] = static_shape([3]);
        invalid_nd_vector[2] = static_shape([3]);
        let rejected = ep.supports_op(&node, 10, &invalid_nd_vector, &valid, &[]);
        assert!(!rejected.is_supported());
        assert!(
            rejected.reason().unwrap().contains("invalid a"),
            "{:?}",
            rejected.reason()
        );
    }

    #[test]
    fn scatter_nd_claim_gate_only_accepts_executable_dtypes() {
        let ep = CpuExecutionProvider::new().unwrap();
        let node = Node::new(onnx_runtime_ir::NodeId(0), "ScatterND", vec![], vec![]);

        for dtype in [
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float64,
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::Uint8,
            DataType::Uint16,
            DataType::Uint32,
            DataType::Uint64,
        ] {
            assert!(
                ep.supports_op(&node, 18, &[], &[dtype, DataType::Int64, dtype], &[])
                    .is_supported(),
                "{dtype:?} should be claimed"
            );
        }

        for dtype in [
            DataType::String,
            DataType::Bool,
            DataType::Complex64,
            DataType::Complex128,
        ] {
            let rejected = ep.supports_op(&node, 18, &[], &[dtype, DataType::Int64, dtype], &[]);
            assert!(!rejected.is_supported(), "{dtype:?} must not be claimed");
            assert!(
                rejected.reason().unwrap().contains("not implemented"),
                "{dtype:?}"
            );
        }
    }

    #[test]
    fn supports_op_rejects_malformed_csa_ratio_specific_arity() {
        let ep = CpuExecutionProvider::new().unwrap();
        let mut ratio4_missing_index = stateful_csa_node(4, 19, 5);
        ratio4_missing_index.set_input(17, None);
        for (node, expected) in [
            (
                ratio4_missing_index,
                "ratio-4 requires all eight positional index inputs (11..=18)",
            ),
            (
                stateful_csa_node(4, 19, 4),
                "ratio-4 requires 5 or 6 outputs, got 4",
            ),
            (
                stateful_csa_node(128, 12, 3),
                "ratio-4-only inputs (11..=18)",
            ),
            (
                stateful_csa_node(128, 11, 4),
                "ratio-128 supports exactly 3 outputs, got 4",
            ),
        ] {
            let rejected = ep.supports_op(&node, 1, &[], &[], &[]);
            assert!(!rejected.is_supported());
            let reason = rejected.reason().expect("CSA claim must be denied");
            assert!(reason.contains(expected), "{reason}");
        }
    }

    /// Builds a `pkg.nxrt._private::DsaIndexSelect` node plus the `(shapes, dtypes)`
    /// claim metadata for a compatible baseline: batch=1, q_seq=2, heads=2,
    /// head_dim=4, key_seq=3, top_k=2. Each shape/dtype axis matches
    /// `DsaIndexSelectKernel::derive_dims`'s cross-input contract exactly, so
    /// callers can flip exactly one axis to prove exactly one rejection.
    fn dsa_index_select_baseline() -> (Node, Vec<Shape>, Vec<DataType>) {
        let mut graph = Graph::new();
        let value = |graph: &mut Graph, name: &str, dtype| {
            Some(graph.create_named_value(name.to_string(), dtype, static_shape([])))
        };
        let inputs = vec![
            value(&mut graph, "query", DataType::Float32),
            value(&mut graph, "key", DataType::Float32),
            value(&mut graph, "weights", DataType::Float32),
            value(&mut graph, "attention_bias", DataType::Float32),
        ];
        let output = graph.create_named_value(
            "selected_indices".to_string(),
            DataType::Int64,
            static_shape([]),
        );
        let mut node = Node::new(NodeId(0), "DsaIndexSelect", inputs, vec![output]);
        node.set_domain("pkg.nxrt._private");
        node.attributes.insert("top_k".into(), Attribute::Int(2));
        node.attributes
            .insert("scale".into(), Attribute::Float(1.0));
        let shapes = vec![
            static_shape([1, 2, 2, 4]), // query (B, S, H, D)
            static_shape([1, 3, 4]),    // key (B, T, D)
            static_shape([1, 2, 2]),    // weights (B, S, H)
            static_shape([1, 1, 2, 3]), // attention_bias (B, 1, S, T)
        ];
        let dtypes = vec![
            DataType::Float32,
            DataType::Float32,
            DataType::Float32,
            DataType::Float32,
        ];
        (node, shapes, dtypes)
    }

    #[test]
    fn dsa_index_select_claim_gate_accepts_a_compatible_node() {
        let ep = CpuExecutionProvider::new().unwrap();
        let (node, shapes, dtypes) = dsa_index_select_baseline();
        let claim = ep.supports_op(&node, 1, &shapes, &dtypes, &[]);
        assert!(
            claim.is_supported(),
            "a shape/dtype/attribute-compatible DsaIndexSelect node must be claimed; got {:?}",
            claim.reason()
        );
        // Claim/execute mirroring: the factory must accept the same node
        // (`DsaIndexSelectFactory::create` only parses attributes, so an
        // empty shape list is the correct call shape here).
        assert!(
            ep.get_kernel(&node, &[], 1).is_ok(),
            "a node the claim gate accepts must also be instantiable by the factory"
        );
    }

    #[test]
    fn dsa_index_select_claim_gate_rejects_non_f32_attention_bias() {
        // `attention_bias` carries the `-inf`/finfo.min causal-fill sentinel,
        // which is only meaningful at Float32 precision; the kernel and the
        // claim gate both hard-require Float32 for input 3 regardless of the
        // query/key/weights element type.
        let ep = CpuExecutionProvider::new().unwrap();
        let (node, shapes, mut dtypes) = dsa_index_select_baseline();
        dtypes[3] = DataType::Float16;
        let rejected = ep.supports_op(&node, 1, &shapes, &dtypes, &[]);
        assert!(!rejected.is_supported());
        let reason = rejected
            .reason()
            .expect("DsaIndexSelect claim must be denied");
        assert!(
            reason.contains("attention_bias") && reason.contains("expected Float32"),
            "{reason}"
        );
        // Mirror: the factory must reject with the same reasoning family, not
        // silently accept a node the claim gate declined.
        let mut execute_dtypes = dtypes.clone();
        execute_dtypes[3] = DataType::Float16;
        assert!(
            crate::kernels::dsa_index_select::unsupported_reason(&node, &shapes, &execute_dtypes)
                .unwrap()
                .contains("expected Float32")
        );
    }

    #[test]
    fn dsa_index_select_claim_gate_rejects_incompatible_shape() {
        // query/key head_dim mismatch (query D=4, key D=5): a cross-input
        // shape contract violation, not a rank or dtype issue.
        let ep = CpuExecutionProvider::new().unwrap();
        let (node, mut shapes, dtypes) = dsa_index_select_baseline();
        shapes[1] = static_shape([1, 3, 5]);
        let rejected = ep.supports_op(&node, 1, &shapes, &dtypes, &[]);
        assert!(!rejected.is_supported());
        let reason = rejected
            .reason()
            .expect("DsaIndexSelect claim must be denied");
        assert!(reason.contains("query/key head_dim"), "{reason}");
    }

    #[test]
    fn dsa_index_select_claim_gate_rejects_bad_bias_head_broadcast() {
        // `attention_bias` dim 1 must be exactly 1 (head-broadcast); a wider
        // dim 1 is a distinct rejection axis from rank or cross-seq mismatches.
        let ep = CpuExecutionProvider::new().unwrap();
        let (node, mut shapes, dtypes) = dsa_index_select_baseline();
        shapes[3] = static_shape([1, 2, 2, 3]);
        let rejected = ep.supports_op(&node, 1, &shapes, &dtypes, &[]);
        assert!(!rejected.is_supported());
        let reason = rejected
            .reason()
            .expect("DsaIndexSelect claim must be denied");
        assert!(reason.contains("head-broadcast"), "{reason}");
    }

    #[test]
    fn dsa_index_select_claim_gate_rejects_non_positive_top_k() {
        let ep = CpuExecutionProvider::new().unwrap();
        let (mut node, shapes, dtypes) = dsa_index_select_baseline();
        node.attributes.insert("top_k".into(), Attribute::Int(0));
        let rejected = ep.supports_op(&node, 1, &shapes, &dtypes, &[]);
        assert!(!rejected.is_supported());
        let reason = rejected
            .reason()
            .expect("DsaIndexSelect claim must be denied");
        assert!(
            reason.contains("top_k") && reason.contains("must be > 0"),
            "{reason}"
        );
        // Mirror: the factory (execute-time attribute parse) rejects for the
        // same reason, proving the claim gate did not invent a check the
        // kernel does not also enforce.
        assert!(ep.get_kernel(&node, &[], 1).is_err());
    }

    #[test]
    fn supports_fused_contrib_domain_layernorm() {
        let ep = CpuExecutionProvider::new().unwrap();
        // The optimizer emits fused LayerNormalization in `com.microsoft`; the
        // EP must accept it (bound to the same kernel as the standard op).
        let mut fused = Node::new(
            onnx_runtime_ir::NodeId(0),
            "LayerNormalization",
            vec![],
            vec![],
        );
        fused.set_domain("com.microsoft");
        assert!(ep.supports_op(&fused, 1, &[], &[], &[]).is_supported());
        assert!(ep.get_kernel(&fused, &[], 1).is_ok());

        // The fused `FusedMatMulBias` (MatMul+Add) now has a contrib-domain
        // kernel, so it is supported and instantiable.
        let mut fmb = Node::new(
            onnx_runtime_ir::NodeId(1),
            "FusedMatMulBias",
            vec![],
            vec![],
        );
        fmb.set_domain("com.microsoft");
        assert!(ep.supports_op(&fmb, 1, &[], &[], &[]).is_supported());
        assert!(ep.get_kernel(&fmb, &[], 1).is_ok());

        // The fused `FusedGemm` (MatMul+Add+Relu) now has a contrib-domain
        // kernel too, so it is supported and instantiable.
        let mut fg = Node::new(onnx_runtime_ir::NodeId(2), "FusedGemm", vec![], vec![]);
        fg.set_domain("com.microsoft");
        assert!(ep.supports_op(&fg, 1, &[], &[], &[]).is_supported());
        assert!(ep.get_kernel(&fg, &[], 1).is_ok());

        // The fused `FusedAttention` (SDPA core) is supported in the contrib
        // domain; its factory needs the synthesized `scale` attribute to
        // instantiate.
        let mut fa = Node::new(onnx_runtime_ir::NodeId(4), "FusedAttention", vec![], vec![]);
        fa.set_domain("com.microsoft");
        assert!(ep.supports_op(&fa, 1, &[], &[], &[]).is_supported());
        fa.attributes
            .insert("scale".to_string(), onnx_runtime_ir::Attribute::Float(0.5));
        assert!(ep.get_kernel(&fa, &[], 1).is_ok());

        // A contrib op with no kernel is still rejected — support is keyed on
        // (op_type, domain).
        let mut unknown = Node::new(
            onnx_runtime_ir::NodeId(3),
            "NotARealFusedOp",
            vec![],
            vec![],
        );
        unknown.set_domain("com.microsoft");
        assert!(!ep.supports_op(&unknown, 1, &[], &[], &[]).is_supported());
    }
    #[test]
    fn copy_handles_identical_and_shifted_borrowed_buffer_ranges() {
        let ep = CpuExecutionProvider::new().unwrap();
        for destination in [0usize, 4, 8] {
            let mut backing = (0..24).map(|v| v as u8).collect::<Vec<_>>();
            let mut expected = backing.clone();
            expected.copy_within(4..12, destination);
            let pointer = backing.as_mut_ptr();
            // SAFETY: backing stays live; only the destination handle writes,
            // and no owner access races the synchronous copy. Borrowed handles
            // never free the allocation and raw ranges may overlap.
            let (src, mut dst) = unsafe {
                (
                    DeviceBuffer::from_borrowed_parts(pointer.add(4).cast(), ep.device_id(), 8, 1),
                    DeviceBuffer::from_borrowed_mut_parts(
                        pointer.add(destination).cast(),
                        ep.device_id(),
                        8,
                        1,
                    )
                    .unwrap(),
                )
            };
            ep.copy(&src, &mut dst, 8).unwrap();
            ep.deallocate(src).unwrap();
            ep.deallocate(dst).unwrap();
            assert_eq!(backing, expected);
        }
    }
}

#[cfg(test)]
mod graph_execution_context_tests {
    use super::*;
    use onnx_runtime_ep_api::{GraphKernelCompiler, GraphKernelRequest};
    use onnx_runtime_ir::{Graph, NodeId};
    use std::sync::Arc;

    struct ProbeCompiler;
    impl GraphKernelCompiler for ProbeCompiler {
        fn claim_graph(&self, graph: &Graph, leaf: &dyn ExecutionProvider) -> Result<Vec<NodeId>> {
            assert!(
                leaf.claim_graph(graph)?.is_empty(),
                "leaf query cannot recurse into this compiler"
            );
            Ok(graph.nodes().keys().collect())
        }
        fn compile(
            &self,
            _: GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            _: &[Vec<usize>],
            _: u64,
        ) -> Result<Box<dyn Kernel>> {
            assert!(leaf.claim_graph(&Graph::new())?.is_empty());
            Err(EpError::KernelFailed(
                "probe compiler deliberately stops before executing".into(),
            ))
        }
    }

    #[test]
    fn expert_placement_forks_preserve_one_context_and_do_not_initialize_workspace() {
        let root = CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_graph_compiler(Arc::new(ProbeCompiler));
        let target =
            Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
        let configured = root
            .fork_with_expert_body_provider(
                target,
                vec![1],
                onnx_runtime_ep_api::ExpertPlacementPolicy::StaticEligible,
            )
            .unwrap();
        let leaf = configured.fork_for_native_execution().unwrap();
        assert!(root.expert_target.is_none());
        assert!(Arc::ptr_eq(&root.context, &configured.context));
        assert!(Arc::ptr_eq(&root.context, &leaf.context));
        assert!(Arc::ptr_eq(
            root.graph_compiler.as_ref().unwrap(),
            configured.graph_compiler.as_ref().unwrap()
        ));
        assert!(leaf.graph_compiler.is_none());
        assert!(Arc::ptr_eq(
            configured.expert_target.as_ref().unwrap(),
            leaf.expert_target.as_ref().unwrap()
        ));
        assert!(
            root.context.local_workspace.get().is_none(),
            "placement configuration cannot create an execution lane or resource grant"
        );
    }

    #[test]
    fn graph_leaf_forks_share_the_registry_allocator_and_single_lazy_workspace() {
        let root = CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap();
        assert!(root.context.local_workspace.get().is_none());
        let first = root.fork_for_native_execution().unwrap();
        let second = root.fork_for_native_execution().unwrap();
        assert!(Arc::ptr_eq(&root.context, &first.context));
        assert!(Arc::ptr_eq(&root.context, &second.context));
        assert!(Arc::ptr_eq(&root.context.memory, &first.context.memory));
        assert!(std::ptr::eq(root.registry(), second.registry()));
        assert!(first.context.local_workspace.get().is_none());
        assert!(std::ptr::eq(
            first.workspace_pool().unwrap(),
            second.workspace_pool().unwrap()
        ));
        assert!(std::ptr::eq(
            root.workspace_pool().unwrap(),
            first.workspace_pool().unwrap()
        ));
        let weak = Arc::downgrade(&root.context);
        drop(root);
        let buffer = first.allocate(32, 64).unwrap();
        second.deallocate(buffer).unwrap();
        drop(first);
        assert!(weak.upgrade().is_some());
        drop(second);
        assert!(weak.upgrade().is_none(), "last leaf releases the context");
    }

    #[test]
    fn fork_requires_initialization_and_rejects_allocator_splitting() {
        let root = CpuExecutionProvider::new().unwrap();
        let error = root.fork_for_native_execution().unwrap_err().to_string();
        assert!(error.contains("initialize the provider"), "{error}");
        let mut root = root;
        root.initialize(&Default::default()).unwrap();
        let leaf = root.fork_for_native_execution().unwrap();
        let error = root
            .with_memory(default_cpu_memory())
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("already shared") && error.contains("before publishing"),
            "{error}"
        );
        let buffer = leaf.allocate(8, 64).unwrap();
        leaf.deallocate(buffer).unwrap();
    }

    #[test]
    fn discovery_and_compilation_receive_hook_free_leaf_contexts() {
        let mut root = CpuExecutionProvider::new()
            .unwrap()
            .with_graph_compiler(Arc::new(ProbeCompiler));
        root.initialize(&Default::default()).unwrap();
        let mut graph = Graph::new();
        let id = graph.insert_node(Node::new(NodeId(0), "If", vec![], vec![]));
        assert_eq!(root.claim_graph(&graph).unwrap(), [id]);
        let leaf = root.fork_for_native_execution().unwrap();
        assert!(leaf.claim_graph(&graph).unwrap().is_empty());
        let error = match root.get_graph_kernel(
            GraphKernelRequest {
                initializer_resolver: None,
                execution_resources: None,
                scope: onnx_runtime_ep_api::GraphKernelScope::Unscoped,
                graph: &graph,
                node: graph.node(id),
                inputs: &[],
            },
            &[],
            24,
        ) {
            Ok(_) => panic!("probe must reach its deliberate error"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("probe compiler deliberately"), "{error}");
    }
}

#[cfg(test)]
#[path = "provider/partition_tests.rs"]
mod partition_tests;
