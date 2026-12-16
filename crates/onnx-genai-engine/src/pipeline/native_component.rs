//! Native (pure-Rust) execution backend for the universal workflow interpreter.
//!
//! The interpreter in [`super::workflow`] is backend-agnostic: it threads
//! `onnx_genai_model_io::Value` as its tensor currency and asks a backend to run
//! each declared ONNX component. This module supplies the native answer — a
//! set of [`onnx_runtime_session::InferenceSession`]s, one per declared
//! component graph — so `EngineDecodeBackend::Native` drives the *same*
//! interpreter (loops, branches, emits, loop-carried and shared state,
//! adapters, checkpoints) without any second workflow implementation.
//!
//! # Value seam, not a value copy-through
//!
//! `Value` is a device-capable *handle*, so it is the neutral currency the
//! interpreter already carries; this executor abstracts *execution*, not the
//! value type. On CPU a component boundary bridges `Value` ⇄
//! [`onnx_runtime_session::Tensor`] through the raw little-endian element
//! bytes both already agree on. It never routes a tensor through the
//! host-resident `ComponentTensor` seam, and it holds every session for the
//! life of the engine, so a recurring component edge (a decoder re-invoked each
//! loop iteration) reuses one native session rather than reloading or
//! re-serializing — observable through [`NativeComponentSet::run_count`].
//!
//! The CPU path lends ordinary inputs for a synchronous invocation, retaining
//! allocator-owned staging for heterogeneous plans and private proposals. It
//! retains output Tensor owners without copying their Host payload. The CUDA path
//! keeps tensors device-resident end-to-end: a device-resident input `Value` is
//! bound zero-copy into the native session through an external-memory
//! [`onnx_runtime_session::DeviceIoBinding`], and each device output
//! [`onnx_runtime_session::Tensor`] is wrapped in a `Value` that *owns* it
//! (`Value::from_external_memory_with_owner`), so a recurring or loop-carried
//! edge hands its device buffer to the next component with no host round-trip.
//! Host staging happens only at genuine host inputs (e.g. token ids) and
//! explicit host-materialization boundaries.

use std::collections::{BTreeMap, HashMap};
mod execution_state;
mod fork;
#[cfg(test)]
mod host_ownership_tests;
mod identity;
#[cfg(test)]
mod in_memory_source_tests;
pub(super) mod portable;
mod state;
pub(crate) use execution_state::{NativeGraphExecutionState, NativeGraphPortableLayout};
pub(crate) use fork::NativeComponentSnapshot;
pub(crate) use state::ComponentTurn;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;
use onnx_genai_model_io::DataType;
use onnx_genai_model_io::Value;
use onnx_runtime_ir::DataType as IrDataType;
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};

use crate::native_decode::NativeDecodeDevice;

/// Faithful IR→ORT element-type mapping for a native output re-entering the
/// interpreter's value pool.
///
/// Partial: the native runtime can carry element types (e.g. `Float64`,
/// `String`, the UZ float8 variants, sub-byte ints) that the workflow value
/// currency does not. Rather than coerce silently (Rule 4), an out-of-vocabulary
/// output fails with an actionable diagnostic naming the component, port, and
/// observed type.
fn workflow_output_dtype(
    component: &str,
    port: &str,
    dtype: IrDataType,
) -> anyhow::Result<DataType> {
    super::device_ops::workflow_value_dtype(dtype).with_context(|| {
        format!(
            "native workflow component '{component}' output '{port}' has element type {dtype:?}, \
             which the workflow value currency does not carry; the pipeline value pool supports \
             float{{32,16}}, bfloat16, float8{{e4m3fn,e5m2}}, int{{8,16,32,64}}, \
             uint{{8,16,32,64}}, and bool. Convert this graph output explicitly to a supported workflow dtype before crossing the component boundary."
        )
    })
}

/// A concrete (fully static) tensor shape as the native runtime expects it.
///
/// The interpreter only ever holds materialized tensors, so a dynamic
/// (negative) axis here is an invariant violation, reported as such rather than
/// silently truncated to zero.
fn native_shape(component: &str, port: &str, shape: &[i64]) -> anyhow::Result<Vec<usize>> {
    shape
        .iter()
        .map(|&dim| {
            usize::try_from(dim).map_err(|_| {
                anyhow::anyhow!(
                    "native workflow component '{component}' input '{port}' has a dynamic or \
                     negative axis in shape {shape:?}; a tensor crossing the component boundary \
                     must be fully static"
                )
            })
        })
        .collect()
}

/// Bridge a workflow value into a native input tensor on the CPU path.
///
/// A host-resident value is bridged through its little-endian element bytes —
/// the same on-wire form the native `Tensor` stores, and for a CPU device there
/// is no round-trip (both sides are host memory). A device-resident value is
/// never silently copied to the host here: on the CPU native device a
/// device-resident input cannot legitimately arise, so this fails closed with
/// an actionable diagnostic rather than reading device memory as host bytes.
/// The CUDA path never routes device inputs through this function — it binds
/// them zero-copy instead (see [`run_native_component_cuda`]).
pub(crate) fn value_to_native_tensor(
    component: &str,
    port: &str,
    value: &Value,
    allocator: &onnx_runtime_session::HostTensorAllocator,
) -> anyhow::Result<Tensor> {
    ensure_host_input(component, port, value)?;
    host_value_to_tensor(component, port, value, allocator)
}

fn ensure_host_input(component: &str, port: &str, value: &Value) -> anyhow::Result<()> {
    if !value.is_host_resident().with_context(|| {
        format!(
            "native workflow component '{component}' could not classify input '{port}' residency"
        )
    })? {
        anyhow::bail!(
            "native workflow component '{component}' received a device-resident input for port \
             '{port}' (device {}) on the CPU native path, which bridges through host bytes; run \
             this workflow on a CUDA native device (which binds device inputs zero-copy) or the \
             ORT backend.",
            value.device_id().unwrap_or(-1)
        );
    }
    Ok(())
}

#[cfg(test)]
#[derive(Debug)]
pub(crate) struct NativeHostAllocationEvent<'a> {
    pub(crate) phase: &'static str,
    pub(crate) component: &'a str,
    pub(crate) port: &'a str,
    pub(crate) allocation: Option<onnx_runtime_memory_api::AllocationIdentity>,
    pub(crate) buffer_bytes: Option<usize>,
}
#[cfg(test)]
type HostAllocationObserver = Box<dyn for<'a> Fn(NativeHostAllocationEvent<'a>)>;
#[cfg(test)]
thread_local! {
    static HOST_ALLOCATION_OBSERVER: std::cell::RefCell<Option<HostAllocationObserver>> = const { std::cell::RefCell::new(None) };
}
#[cfg(test)]
pub(crate) struct HostAllocationObserverGuard(std::marker::PhantomData<std::rc::Rc<()>>);
#[cfg(test)]
impl Drop for HostAllocationObserverGuard {
    fn drop(&mut self) {
        HOST_ALLOCATION_OBSERVER.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}
#[cfg(test)]
pub(crate) fn observe_host_allocations(
    callback: impl for<'a> Fn(NativeHostAllocationEvent<'a>) + 'static,
) -> anyhow::Result<HostAllocationObserverGuard> {
    HOST_ALLOCATION_OBSERVER.with(|slot| {
        anyhow::ensure!(slot.borrow().is_none(), "Native host allocation observer is already active on this test thread; finish its scope before installing another observer");
        *slot.borrow_mut() = Some(Box::new(callback));
        Ok(HostAllocationObserverGuard(std::marker::PhantomData))
    })
}
#[cfg(test)]
fn observe_host_tensor(phase: &'static str, component: &str, port: &str, tensor: &Tensor) {
    HOST_ALLOCATION_OBSERVER.with(|slot| {
        if let Some(callback) = slot.borrow().as_ref() {
            callback(NativeHostAllocationEvent {
                phase,
                component,
                port,
                allocation: tensor.managed_allocation_identity(),
                buffer_bytes: (tensor.device().is_host_accessible()
                    && tensor.dtype != onnx_runtime_ir::DataType::String)
                    .then(|| tensor.as_bytes().len()),
            });
        }
    });
}

/// Build a native input tensor from a value already known to be host-resident.
///
/// Shared by the CPU path (after its residency guard) and the CUDA path (for the
/// genuinely host inputs it feeds through `run_with_device_bindings`'s host
/// input slot, e.g. token ids that originate on the host).
fn host_value_to_tensor(
    component: &str,
    port: &str,
    value: &Value,
    allocator: &onnx_runtime_session::HostTensorAllocator,
) -> anyhow::Result<Tensor> {
    let dtype = value.dtype();
    let shape = native_shape(component, port, value.shape())?;
    let bytes = value.as_raw_bytes().with_context(|| {
        format!("native workflow component '{component}' could not read input '{port}' bytes")
    })?;
    allocator.from_raw(dtype, shape, bytes).with_context(|| {
        format!(
            "native workflow component '{component}' could not build input tensor for port \
             '{port}'"
        )
    })
}

/// Bridge a host-accessible native output tensor back into a workflow value.
///
/// A uniquely writable contiguous Host tensor transfers its owning buffer.
/// Borrowed, shared or strided outputs are materialized through their original
/// allocator before a workflow value may refill their bytes. A
/// device-resident output is **not** read as host bytes here (`Tensor::as_bytes`
/// is documented host-only and would be unsound): on the CUDA path a
/// device-resident output is instead wrapped zero-copy into an owning `Value`
/// by [`device_tensor_to_value`]. Reaching the guard below therefore means a
/// device tensor surfaced on a path that cannot own it (the CPU path), so it
/// fails closed rather than reading device memory as host bytes.
fn native_tensor_to_value(component: &str, port: &str, tensor: Tensor) -> anyhow::Result<Value> {
    native_tensor_to_value_inner(component, port, tensor, None)
}
fn native_tensor_to_value_inner(
    component: &str,
    port: &str,
    tensor: Tensor,
    publication: Option<crate::native_file_publication::NativeFileReadLease>,
) -> anyhow::Result<Value> {
    let tensor = onnx_runtime_session::PendingHostTensor::new(tensor);
    anyhow::ensure!(
        tensor.tensor().device().is_host_accessible(),
        "native workflow component '{component}' output '{port}' is on {:?}; use its device-owning value boundary rather than implicit Host transfer",
        tensor.tensor().device()
    );
    let dtype = workflow_output_dtype(component, port, tensor.tensor().dtype)?;
    let tensor = onnx_runtime_session::PendingHostTensor::new(tensor.publish().into_owned_host_contiguous()
        .with_context(|| format!("materialize exclusively writable Native component '{component}' output '{port}' through its original Host allocator"))?);
    let shape = tensor.tensor().shape.iter().map(|&dim| i64::try_from(dim))
        .collect::<Result<Vec<_>, _>>()
        .with_context(|| format!("Native component '{component}' output '{port}' shape exceeds workflow int64 geometry"))?;
    let elements = onnx_runtime_ir::checked_numel(&tensor.tensor().shape).with_context(|| {
        format!("Native component '{component}' output '{port}' element count overflows")
    })?;
    if elements == 0 {
        return Value::from_raw_bytes(Vec::new(), &shape, dtype).map_err(anyhow::Error::from);
    }
    let bytes = elements.checked_mul(dtype.byte_size()).with_context(|| {
        format!("Native component '{component}' output '{port}' byte count overflows")
    })?;
    anyhow::ensure!(
        bytes <= tensor.tensor().as_bytes().len(),
        "Native component '{component}' output '{port}' backing is shorter than its declared shape; correct the provider output layout"
    );
    anyhow::ensure!(
        dtype != DataType::Bool
            || tensor.tensor().as_bytes()[..bytes]
                .iter()
                .all(|&value| value <= 1),
        "Native component '{component}' output '{port}' has invalid Bool bits; correct the provider's canonical zero/one output contract"
    );
    #[cfg(test)]
    observe_host_tensor("returned-owned-output", component, port, tensor.tensor());
    let pointer = tensor.tensor().as_bytes().as_ptr().cast_mut().cast();
    let memory = onnx_genai_model_io::MemoryPlacement::cpu();
    // SAFETY: the validated contiguous Host tensor owns at least `bytes`
    // initialized uniquely writable bytes at pointer. Value retains this tensor
    // (and its original funding) until its final alias is dropped. Native
    // input loans end at the synchronous run boundary; borrowed/shared outputs
    // have detached above, so later input refills or executions cannot mutate
    // this retained output owner.
    match publication {
        None => unsafe { Value::from_external_memory_with_owner(pointer, bytes, &shape, dtype, &memory, Box::new(tensor.publish())) }
            .with_context(|| format!("retain Native component '{component}' output '{port}' with its original Host allocation owner")),
        Some(publication) => {
            let payload = crate::native_file_publication::NativeFilePayload::new(tensor.publish(), Some(publication));
            unsafe { Value::from_external_memory_with_owner(pointer, bytes, &shape, dtype, &memory, Box::new(payload)) }
                .with_context(|| format!("retain imported Native component '{component}' output '{port}' with its original pending file owner"))
        }
    }
}

/// The scoped variant carries its actual Host/process authority; it is not a
/// boolean exemption from input admission or a promise of persistent backing.
enum NativeHostInputBinding {
    Ordinary,
    Scoped(crate::ProcessorAllocationScope),
}
/// Backing mechanism for an admitted fixed-capacity in-place KV pair.
enum InPlaceKvKind {
    /// Compiled plugin partition (`TensorScatter` / `ScatterElements` along
    /// axis 2), backed by a plugin-allocated shared buffer.
    PluginPartition {
        producer: onnx_runtime_ir::NodeId,
        positions: String,
    },
    /// Top-level host `TensorScatter` node in a Native CPU session, backed by
    /// a governed contiguous `HostTensorAllocator` buffer.
    DirectHostTensorScatter,
}

/// An admitted fixed-capacity in-place KV `(past, present)` port pair,
/// eligible for zero-copy `ExternalTensorBinding::alias_host`.
struct InPlaceKvPair {
    past: String,
    present: String,
    kind: InPlaceKvKind,
    output_slot: usize,
}

/// One native component graph plus the output port names it publishes.
struct NativeComponent {
    session: InferenceSession,
    trace: Option<onnx_runtime_tracer::TraceContext>,
    trace_session_id: onnx_runtime_tracer::TraceSessionId,
    host_allocator: onnx_runtime_session::HostTensorAllocator,
    // Preserves the exact compiled plugin provider instance when cloning a
    // runtime graph into an additional workflow program (`prepare_program_sources`).
    compiled_provider: Option<Arc<dyn onnx_runtime_ep_api::ExecutionProvider>>,
    // Optional plugin shared-tensor allocator enabling zero-copy in-place KV aliasing.
    shared_kv_allocator:
        Option<Arc<onnx_runtime_ep_api::abi::shared_tensor::PluginSharedTensorAllocator>>,
    // Admitted fixed-capacity in-place KV `(past, present)` pairs on compiled
    // plugin partitions.
    in_place_kv_pairs: Vec<InPlaceKvPair>,
    // Retained page-aligned shared KV buffers keyed by `past` port name.
    // Reused in place across loop steps whenever `Arc::strong_count <= 2`.
    shared_kv_buffers: HashMap<String, Arc<std::sync::Mutex<Tensor>>>,
    // Some only for the actual governed ordinary Host payload authority.
    // Explicit unmanaged low-level graphs retain their existing SystemHost path.
    private_host_funding: Option<onnx_runtime_ep_api::resources::ResourceFunding>,
    output_names: Vec<String>,
    host_input_lifetime: NativeHostInputBinding,
}

/// CPU bridge ownership is selected by the actual invocation protocol.
/// Ordinary completed workflows may reuse executor-owned fallback storage; proposer
/// copies are private scratch and never become a published proposal payload.
#[derive(Clone, Copy)]
pub(super) enum NativeHostInvocationStorage {
    CompletedReusable,
    PrivateScratch,
}
/// Every declared ONNX component of a workflow package, loaded as a native
/// [`InferenceSession`] bound to the engine's resolved native device/EP. Held
/// for the life of the [`WorkflowRuntime`], so a component invoked once per loop
/// iteration reuses one session.
pub(crate) struct NativeComponentSet {
    reload: crate::native_model_source::NativeExecutorContext,
    execution_state_origin: Arc<()>,
    pub(super) portable_identity: Option<[u8; 32]>,
    semantic_owners: state::ComponentSemanticOwners,
    semantic_payload_scope: Option<crate::ProcessorAllocationScope>,
    components: HashMap<String, NativeComponent>,
    device_label: String,
    /// CUDA device ordinal when the resolved native device is CUDA; `None` for
    /// CPU (or any build without `native-cuda`). Selects the device-resident
    /// execution path over the host-bytes path in [`Self::run_component`].
    cuda_ordinal: Option<u32>,
    run_count: u64,
    /// Number of device-resident inputs bound **zero-copy** into a component
    /// (an intermediate or recurring/state tensor that entered a component still
    /// resident on the device, with no host round-trip). Non-zero after a
    /// multi-component CUDA run proves the device-resident edge is real.
    device_input_bindings: u64,
    /// Number of device-resident outputs a component produced and published as
    /// an owning device `Value` (kept on the device for the next component).
    device_outputs: u64,
}

/// Actual prepared component graph and original admitted keyed containers.
/// No generated ONNX path or decoder ABI is needed for a stateless component.
/// Immutable graph and the same original loaded initializer backing. Mutable
/// executors are always freshly constructed for a different program.
pub(crate) struct NativeBoundComponentGraph {
    graph: onnx_runtime_ir::Graph,
    weights: Arc<onnx_runtime_loader::WeightStore>,
    compiled_provider: Option<Arc<dyn onnx_runtime_ep_api::ExecutionProvider>>,
    shared_kv_allocator:
        Option<Arc<onnx_runtime_ep_api::abi::shared_tensor::PluginSharedTensorAllocator>>,
}
pub(crate) struct NativeComponentGraph {
    pub(crate) graph: onnx_runtime_ir::Graph,
    pub(crate) weights: Vec<onnx_runtime_session::KeyedWeightFile>,
}

/// File packages and prepared graphs use the same configured Native executor.
pub(crate) enum NativeComponentSources<'a> {
    Files {
        models: &'a BTreeMap<String, PathBuf>,
        weights: &'a crate::keyed_weights::GraphWeightFiles,
    },
    KeyedGraphs(&'a BTreeMap<String, NativeComponentGraph>),
    BoundGraphs(&'a BTreeMap<String, NativeBoundComponentGraph>),
}

impl NativeComponentSet {
    /// Move independent mutable executors under the same workflow owner. The
    /// caller built these from the physical decoder's actual CPU load context,
    /// sharing immutable initializer backing rather than reopening its source.
    pub(crate) fn include_owned(&mut self, other: Self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.device_label == other.device_label && self.cuda_ordinal == other.cuda_ordinal,
            "cannot combine Native component owners on different devices ('{}' versus '{}'); retain the original CPU load context",
            self.device_label,
            other.device_label
        );
        let scope = self.semantic_payload_scope.as_ref().context(
            "hosted Native component merge requires its actual semantic Host/process owner",
        )?;
        for (name, component) in &other.components {
            anyhow::ensure!(
                !self.components.contains_key(name),
                "Native workflow component '{name}' is already loaded; retain exactly one structured executor for each declared component"
            );
            scope
                .ensure_matching_host_allocator(&component.host_allocator)
                .with_context(|| {
                    format!(
                        "retain actual Host/process allocation owner for hosted component '{name}'"
                    )
                })?;
        }
        self.components.extend(other.components);
        Ok(())
    }
    pub(crate) fn bind_semantic_payload_scope(
        &mut self,
        scope: crate::ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.semantic_payload_scope.is_none(),
            "workflow semantic payload scope is already bound; retain its actual Host/process owner"
        );
        self.semantic_payload_scope = Some(scope);
        Ok(())
    }
    pub(super) fn semantic_payload_scope(
        &self,
    ) -> anyhow::Result<&crate::ProcessorAllocationScope> {
        anyhow::ensure!(
            self.semantic_owners.enabled,
            "workflow semantic payload ownership is not supported by this provider profile; select Native CPU or supply explicit device participants"
        );
        self.semantic_payload_scope.as_ref().context("Native workflow semantic state requires its actual Host/process allocation scope; bind the component governor before snapshot or owner switching")
    }
    /// Prefer an actual component domain matching the caller's physical Host
    /// books and process manager. A foreign domain is left explicit so the
    /// caller can apply its existing externally-funded Host staging policy.
    pub(crate) fn host_tensor_allocator(
        &self,
        authority: onnx_runtime_memory_governor::MemoryAuthorityId,
        manager: &onnx_runtime_memory_governor::ProcessMemoryManager,
    ) -> anyhow::Result<Option<onnx_runtime_session::HostTensorAllocator>> {
        let mut foreign = None;
        for component in self.components.values() {
            let allocator = component.host_allocator.clone();
            if allocator
                .host_payload_funding()
                .is_some_and(|funding| funding.matches(authority, manager))
            {
                return Ok(Some(allocator));
            }
            if foreign.is_none() {
                foreign = Some(allocator);
            }
        }
        Ok(foreign)
    }

    /// Load each declared graph with the selected Native provider and the same
    /// Host resource, mapping and state policies for file and in-memory sources.
    pub(crate) fn load(
        sources: NativeComponentSources<'_>,
        device: &NativeDecodeDevice,
        cpu_resources: onnx_runtime_ep_cpu::CpuMemoryResources,
        mapping_admission: Option<
            Arc<dyn onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission>,
        >,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
    ) -> anyhow::Result<Self> {
        let mut components = HashMap::new();
        let mut admit =
            |component: &str,
             source: crate::native_model_source::NativeModelSource,
             weights: &[onnx_runtime_session::KeyedWeightFile],
             compiled_provider: Option<Arc<dyn onnx_runtime_ep_api::ExecutionProvider>>,
             shared_kv_allocator: Option<
                Arc<onnx_runtime_ep_api::abi::shared_tensor::PluginSharedTensorAllocator>,
            >,
             shared_external_mappings: Option<
                Arc<std::sync::Mutex<onnx_runtime_loader::WeightStore>>,
            >|
             -> anyhow::Result<()> {
                let native = load_native_component(
                    component,
                    source,
                    weights,
                    compiled_provider,
                    shared_kv_allocator,
                    shared_external_mappings,
                    device,
                    cpu_resources.clone(),
                    mapping_admission.clone(),
                    limits,
                )?;
                components.insert(component.to_owned(), native);
                Ok(())
            };
        match sources {
            NativeComponentSources::Files { models, weights } => {
                let shared_external_mappings = mapping_admission
                    .as_ref()
                    .filter(|_| models.len() > 1)
                    .map(|admission| {
                        Arc::new(std::sync::Mutex::new(
                            onnx_runtime_loader::WeightStore::with_mapping_admission(Arc::clone(
                                admission,
                            )),
                        ))
                    });
                for (component, path) in models {
                    let files = weights.for_graph(path)?;
                    admit(
                        component,
                        crate::native_model_source::NativeModelSource::File(path.clone()),
                        files.map_or(&[][..], |files| files.containers.as_slice()),
                        None,
                        None,
                        shared_external_mappings.clone(),
                    )?;
                }
            }
            NativeComponentSources::BoundGraphs(graphs) => {
                for (component, model) in graphs {
                    admit(
                        component,
                        crate::native_model_source::NativeModelSource::BoundGraph {
                            graph: Box::new(model.graph.clone()),
                            weights: Arc::clone(&model.weights),
                        },
                        &[],
                        model.compiled_provider.clone(),
                        model.shared_kv_allocator.clone(),
                        None,
                    )?;
                }
            }
            NativeComponentSources::KeyedGraphs(graphs) => {
                for (component, model) in graphs {
                    admit(
                        component,
                        crate::native_model_source::NativeModelSource::KeyedGraph(Box::new(
                            model.graph.clone(),
                        )),
                        &model.weights,
                        None,
                        None,
                        None,
                    )?;
                }
            }
        }
        Ok(Self {
            reload: crate::native_model_source::NativeExecutorContext {
                device: device.clone(),
                cpu_resources,
                limits: *limits,
            },
            execution_state_origin: Arc::new(()),
            portable_identity: None,
            semantic_owners: state::ComponentSemanticOwners::new(matches!(
                device,
                NativeDecodeDevice::Cpu
            )),
            components,
            semantic_payload_scope: None,
            device_label: native_device_label(device),
            cuda_ordinal: native_cuda_ordinal(device),
            run_count: 0,
            device_input_bindings: 0,
            device_outputs: 0,
        })
    }

    /// Diagnostic label of the native device these sessions run on, used by
    /// `execution_provider_status` so a Native engine reports its real device.
    pub(crate) fn device_label(&self) -> &str {
        &self.device_label
    }

    /// Reject inefficient growing-shape KV cache workflows on Native plugin EPs
    /// by default so autoregressive workloads use fixed-capacity in-place KV
    /// (`recurrence: invariant`, `aliasing: permitted`, `ScatterElements`).
    pub(super) fn validate_workflow_kv_policy(
        &self,
        workflow: &onnx_genai_metadata::WorkflowSpec,
    ) -> anyhow::Result<()> {
        if !matches!(
            self.reload.device,
            NativeDecodeDevice::Plugin { .. } | NativeDecodeDevice::TrustedDevicePlugin(_)
        ) {
            return Ok(());
        }
        if std::env::var_os("ONNX_GENAI_ALLOW_DYNAMIC_KV").as_deref()
            == Some(std::ffi::OsStr::new("1"))
        {
            return Ok(());
        }
        for (cell, state) in &workflow.state {
            let is_kv_shaped = state.contract.shape.len() == 4
                && matches!(
                    state.contract.dtype.to_ascii_lowercase().as_str(),
                    "float32"
                        | "fp32"
                        | "float16"
                        | "fp16"
                        | "bfloat16"
                        | "bf16"
                        | "float8e4m3fn"
                        | "float8e5m2"
                );
            if state.scope == onnx_genai_metadata::WorkflowStateScope::Invocation
                && is_kv_shaped
                && matches!(
                    state.recurrence,
                    onnx_genai_metadata::ShapeRecurrence::Growing { .. }
                )
            {
                anyhow::bail!(
                    "workflow KV cache state '{cell}' declares growing dynamic recurrence on Native plugin EP '{}'. \
                     Export fixed-capacity in-place KV (recurrence: invariant, ScatterElements along axis 2 with a LessOrEqual position mask) \
                     to avoid per-step graph recompilation and full-cache copies; set ONNX_GENAI_ALLOW_DYNAMIC_KV=1 only to debug legacy dynamic KV packages.",
                    self.device_label
                );
            }
        }
        Ok(())
    }

    /// CUDA device ordinal these sessions run on, or `None` on CPU.
    ///
    /// Where a component *will* execute is configured, not discovered, so an
    /// interpreter construct that has to build a tensor for it can build that
    /// tensor in the right memory the first time instead of assembling it on
    /// the host and letting the binding upload it.
    pub(crate) fn cuda_ordinal(&self) -> Option<u32> {
        self.cuda_ordinal
    }

    /// Number of native component invocations performed so far.
    ///
    /// Tests assert this is non-zero after a native run (proving the native
    /// sessions, not an ORT fallback, executed the workflow).
    pub(crate) fn run_count(&self) -> u64 {
        self.run_count
    }

    /// `(device_input_bindings, device_outputs)` accumulated so far.
    ///
    /// `device_input_bindings > 0` proves an intermediate or recurring/state
    /// tensor entered a component **still device-resident** (bound zero-copy,
    /// no host round-trip); `device_outputs > 0` proves a component's output
    /// stayed on the device for the next component. Both are always zero on the
    /// CPU native device. Tests read these to prove end-to-end device residency.
    pub(crate) fn device_residency_counts(&self) -> (u64, u64) {
        (self.device_input_bindings, self.device_outputs)
    }

    /// Cold readiness for actual stateless private graph invocations. This
    /// validates the original Host authority/capability without model work or
    /// creating an arena/ticket. Non-ONNX primitive components have no session.
    pub(crate) fn validate_private_host_components(
        &self,
        names: &std::collections::BTreeSet<String>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.cuda_ordinal.is_none(),
            "private tensor-workflow storage currently requires the explicit synchronous Host capability; select a supported Host placement rather than silently falling back from CUDA"
        );
        for name in names {
            if let Some(native) = self.components.get(name) {
                self.require_component_host_arena(name)?;
                let funding=native.private_host_funding.as_ref().with_context(||format!("Native component '{name}' has no governed ordinary Host funding for private invocation storage; load with the Engine Host/process authority"))?;
                native.session.validate_temporary_host_arena(funding).with_context(||format!("validate private working storage for Native component '{name}' before model execution"))?;
            }
        }
        Ok(())
    }

    fn require_component_host_arena(&self, component: &str) -> anyhow::Result<()> {
        anyhow::ensure!(
            !matches!(
                self.reload.device,
                NativeDecodeDevice::TrustedDevicePlugin(_)
            ),
            "trusted Device component '{component}' cannot use private Host arenas; select a Host plugin or reusable workflow storage"
        );
        Ok(())
    }

    /// Run one declared ONNX component over resolved input values, returning
    /// every declared graph output as a workflow value — the same
    /// `(name, Value)` contract the ORT plain-run path returns, so the caller's
    /// output routing is backend-independent.
    pub(super) fn run_component(
        &mut self,
        component: &str,
        resolved: &[(&str, &Value)],
        _selected_outputs: &BTreeMap<String, String>,
        output_shapes: &BTreeMap<String, Vec<usize>>,
        observation: Option<&super::execution_observation::ProviderObservation>,
        input_lifetime: NativeHostInvocationStorage,
    ) -> anyhow::Result<Vec<(String, Value)>> {
        if matches!(input_lifetime, NativeHostInvocationStorage::PrivateScratch) {
            self.require_component_host_arena(component)?;
        }
        let cuda_ordinal = self.cuda_ordinal;
        let semantic_scope = self.semantic_payload_scope.clone();
        let (produced, device_inputs, device_outputs) = {
            let native = self.components.get_mut(component).with_context(|| {
                format!(
                    "native workflow backend has no session for ONNX component '{component}'; it \
                     was not present in the package's component model files"
                )
            })?;
            let _span = native
                .trace
                .as_ref()
                .filter(|trace| trace.is_enabled())
                .map(|trace| {
                    trace.span("native.component", "workflow").with_args(
                        onnx_runtime_tracer::Args::new()
                            .with("component", component)
                            .with("component_session", native.trace_session_id.get()),
                    )
                });
            match cuda_ordinal {
                // A CUDA native device keeps intermediate and loop-carried/state
                // tensors device-resident across the component boundary.
                #[cfg(feature = "native-cuda")]
                Some(ordinal) => {
                    let outcome = run_native_component_cuda(
                        component,
                        native,
                        resolved,
                        output_shapes,
                        ordinal,
                        observation,
                    )?;
                    (
                        outcome.produced,
                        outcome.device_input_bindings,
                        outcome.device_outputs,
                    )
                }
                #[cfg(not(feature = "native-cuda"))]
                Some(_) => unreachable!("cuda_ordinal is only set under the native-cuda feature"),
                // A CPU native device bridges each boundary through host bytes.
                None => {
                    let _ = output_shapes;
                    let private_host_funding = match input_lifetime {
                        NativeHostInvocationStorage::PrivateScratch => {
                            native.private_host_funding.clone()
                        }
                        NativeHostInvocationStorage::CompletedReusable => None,
                    };
                    (
                        run_native_component_host(
                            component,
                            native,
                            resolved,
                            observation,
                            input_lifetime,
                            private_host_funding.as_ref(),
                            semantic_scope.as_ref(),
                        )?,
                        0,
                        0,
                    )
                }
            }
        };
        self.run_count += 1;
        self.device_input_bindings += device_inputs;
        self.device_outputs += device_outputs;
        Ok(produced)
    }
}

/// CPU path: lend eligible ordinary inputs for the synchronous run, preserving
/// private input copies and independently writable output owners.
fn run_native_component_host(
    component: &str,
    native: &mut NativeComponent,
    resolved: &[(&str, &Value)],
    observation: Option<&super::execution_observation::ProviderObservation>,
    input_lifetime: NativeHostInvocationStorage,
    private_host_funding: Option<&onnx_runtime_ep_api::resources::ResourceFunding>,
    semantic_payload_scope: Option<&crate::ProcessorAllocationScope>,
) -> anyhow::Result<Vec<(String, Value)>> {
    let borrow_inputs = matches!(
        input_lifetime,
        NativeHostInvocationStorage::CompletedReusable
    ) && matches!(
        &native.host_input_lifetime,
        NativeHostInputBinding::Ordinary
    ) && private_host_funding.is_none()
        && native.session.device_id().is_host_accessible()
        && native.session.heterogeneous_placement_report().is_none();
    if borrow_inputs
        && !native.in_place_kv_pairs.is_empty()
        && let Some(produced) = try_run_native_component_host_in_place_kv(
            component,
            native,
            resolved,
            observation,
            semantic_payload_scope,
        )?
    {
        return Ok(produced);
    }
    let trace = native.trace.as_ref().filter(|trace| trace.is_enabled());
    let input_span = trace
        .as_ref()
        .map(|trace| trace.span("native.input_bridge", "workflow"));
    let shapes = if borrow_inputs {
        resolved
            .iter()
            .map(|(port, value)| native_shape(component, port, value.shape()))
            .collect::<anyhow::Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let borrowed = resolved
        .iter()
        .zip(&shapes)
        .map(|((port, value), shape)| {
            ensure_host_input(component, port, value)?;
            let bytes = value.as_raw_bytes().with_context(|| {
                format!("native workflow component '{component}' could not read input '{port}' bytes")
            })?;
            Ok((
                *port,
                onnx_runtime_session::HostTensorRef::new(value.dtype(), shape, bytes).with_context(
                    || format!("native workflow component '{component}' could not borrow input '{port}'; supply contiguous fixed-width Host tensor bytes matching its shape"),
                )?,
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let allocator = &native.host_allocator;
    let inputs = if borrow_inputs {
        Vec::new()
    } else {
        resolved
            .iter()
            .map(|(port, value)| {
                Ok(((*port).to_string(), {
                    let tensor = value_to_native_tensor(component, port, value, allocator)?;
                    #[cfg(test)]
                    observe_host_tensor("copied-input", component, port, &tensor);
                    onnx_runtime_session::PendingHostTensor::new(tensor)
                }))
            })
            .collect::<anyhow::Result<Vec<_>>>()?
    };
    drop(input_span);
    // Synchronous caller wall, including binding/arena setup and retirement;
    // nested op spans are inclusive dispatch intervals, not worker CPU time.
    let session_span = trace
        .as_ref()
        .map(|trace| trace.span("native.session", "workflow"));
    let active = observation.map(super::execution_observation::ProviderObservation::start);
    let outputs = match private_host_funding {
        None => (match &native.host_input_lifetime {
        NativeHostInputBinding::Ordinary if borrow_inputs => {
            native.session.run_scoped_host_inputs(&borrowed)
        }
        NativeHostInputBinding::Ordinary => {
            let input_refs: Vec<(&str,&Tensor)> = inputs.iter().map(|(port,tensor)|(port.as_str(),tensor.tensor())).collect();
            native.session.run(&input_refs)
        }
        NativeHostInputBinding::Scoped(scope) => {
            let bytes=inputs.len().checked_mul(std::mem::size_of::<(&str,onnx_runtime_session::HostTensorRef<'_>)>())
                .context("Native proposer scoped Host input descriptor count overflows; reduce its declared ports")?;
            let mut admission=scope.reserve_external(u64::try_from(bytes)?,crate::ProcessorAllocationRole::Scratch)
                .context("admit invocation-scoped Native proposer Host input references before lending any backing")?;
            let mut loans=Vec::new();loans.try_reserve_exact(inputs.len())?;
            for (name,tensor) in &inputs {
                let tensor = tensor.tensor();
                loans.push((name.as_str(),onnx_runtime_session::HostTensorRef::new(tensor.dtype,&tensor.shape,tensor.as_bytes())?));
            }
            let actual=loans.capacity().checked_mul(std::mem::size_of::<(&str,onnx_runtime_session::HostTensorRef<'_>)>()).context("Native proposer Host input capacity overflows")?;
            anyhow::ensure!(u64::try_from(actual)?<=admission.bytes(),"Native proposer scoped Host input capacity exceeds its original admission");
            admission.shrink_to(u64::try_from(actual)?);
            // inputs retains the actual allocator-owned copies until all output
            // Values have detached below. The session ends every loan on error
            // and unwind. Eligible loans exclude owned input staging; graph
            // input/output or misaligned fallbacks keep their owned policy.
            native.session.run_scoped_host_inputs(&loans)
        }
    }).map_err(anyhow::Error::new),
        Some(funding) => {
            // Only this invocation's working storage is private. The complete
            // original arena stays parked; semantic graph state is still owned
            // by the proposal's existing capture/restore protocol.
            let loan_bytes = inputs.len().checked_mul(std::mem::size_of::<(&str, onnx_runtime_session::HostTensorRef<'_>)>())
                .context("private Native Host input descriptor count overflows; reduce declared ports")?;
            // This new call-site Vec is not part of Session's own arena. Its
            // actual ordinary Host authority admits it before any allocation.
            let loan_credit = funding.reserve(onnx_runtime_ep_api::resources::ResourceClass::StepWorkspace, u64::try_from(loan_bytes)?)
                .with_context(|| format!("admit private Host input loan descriptors for Native component '{component}'"))?;
            let mut borrowed = Vec::new();
            borrowed.try_reserve_exact(inputs.len()).context("reserve admitted private Native input descriptors")?;
            for (name, tensor) in &inputs {
                let tensor = tensor.tensor();
                borrowed.push((name.as_str(), onnx_runtime_session::HostTensorRef::new(
                    tensor.dtype, &tensor.shape, tensor.as_bytes(),
                )?));
            }
            let actual = borrowed.capacity().checked_mul(std::mem::size_of::<(&str, onnx_runtime_session::HostTensorRef<'_>)>())
                .context("private Native input descriptor capacity overflows")?;
            anyhow::ensure!(u64::try_from(actual)? <= loan_credit.bytes(),
                "private Native input descriptor capacity exceeds its original Host admission; preserve the original session and correct its inventory");
            let ticket = native.session.begin_temporary_host_arena(funding, 1)
                .with_context(|| format!("admit private working storage for Native component '{component}'"))?;
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                native.session.run_in_temporary_host_arena(&ticket, &borrowed)
                    .map_err(anyhow::Error::new)
            }));
            let cleanup = native.session.finish_temporary_host_arena(ticket);
            match outcome {
                Ok(result) => {
                    if let Err(error) = cleanup {
                        return Err(error).with_context(|| format!("retire private working storage for Native component '{component}'; provider cleanup permanently poisoned the original session; reload its model before another private invocation (run outcome: {})", match &result { Ok(_) => "completed".to_owned(), Err(error) => format!("{error:#}") }));
                    }
                    result
                }
                Err(payload) => {
                    if let Err(error) = cleanup {
                        let cause = payload.downcast_ref::<String>().map(String::as_str)
                            .or_else(|| payload.downcast_ref::<&str>().copied())
                            .unwrap_or("non-string panic payload");
                        return Err(error).with_context(|| format!("retire private Native component '{component}' after execution panic: {cause}; provider storage remains quarantined"));
                    }
                    std::panic::resume_unwind(payload)
                }
            }
        }
    }.with_context(|| format!("native workflow component '{component}' failed to run"))?;
    if let Some(active) = active {
        active.completed();
    }
    drop(session_span);
    let _output_span = trace
        .as_ref()
        .map(|trace| trace.span("native.output_bridge", "workflow"));

    anyhow::ensure!(
        outputs.len() == native.output_names.len(),
        "native workflow component '{component}' returned {} tensors but declares {} outputs",
        outputs.len(),
        native.output_names.len(),
    );

    let produced = native
        .output_names
        .iter()
        .zip(outputs)
        .map(|(name, tensor)| {
            Ok((
                name.clone(),
                native_tensor_to_value(component, name, tensor)?,
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    if let NativeHostInvocationStorage::CompletedReusable = input_lifetime {
        for (_, tensor) in inputs {
            drop(tensor.publish());
        }
    }
    Ok(produced)
}

/// CUDA device ordinal when `device` is a CUDA device (and this build can reach
/// it), else `None`. `None` selects the host-bytes path in `run_component`.
fn native_cuda_ordinal(device: &NativeDecodeDevice) -> Option<u32> {
    match device {
        #[cfg(feature = "native-cuda")]
        NativeDecodeDevice::Cuda { index } => Some(index.unwrap_or(0)),
        _ => None,
    }
}

/// CUDA path: keep tensors device-resident across the component boundary.
///
/// Device-resident inputs (a recurring/loop-carried/state tensor produced by an
/// earlier component on this device) are bound **zero-copy** into the session
/// through an external-memory [`DeviceIoBinding`]; genuinely host-resident
/// inputs (token ids and other host-origin tensors) are uploaded once through
/// the run's host-input slot. Every graph output is left unbound, so the session
/// returns it as a device-resident [`Tensor`] which is wrapped into a `Value`
/// that *owns* it — no host round-trip on any recurring edge.
///
/// Cross-session correctness: each component is its own session (and stream), so
/// before an output is handed to the next component this synchronizes the
/// producing stream (the conservative DLPack-export handshake). That is a
/// device-side barrier, not a host copy.
/// The outcome of one native CUDA component run: every declared output as a
/// workflow value, plus the device-residency counts this invocation contributed
/// (`device_input_bindings` device-resident inputs bound zero-copy, and
/// `device_outputs` device-resident outputs published).
#[cfg(feature = "native-cuda")]
struct CudaRunOutcome {
    produced: Vec<(String, Value)>,
    device_input_bindings: u64,
    device_outputs: u64,
}

#[cfg(feature = "native-cuda")]
fn run_native_component_cuda(
    component: &str,
    native: &mut NativeComponent,
    resolved: &[(&str, &Value)],
    output_shapes: &BTreeMap<String, Vec<usize>>,
    ordinal: u32,
    observation: Option<&super::execution_observation::ProviderObservation>,
) -> anyhow::Result<CudaRunOutcome> {
    use onnx_runtime_session::ExternalMemorySpec;

    let device_id = i32::try_from(ordinal).map_err(|_| {
        anyhow::anyhow!("native workflow CUDA device ordinal {ordinal} does not fit in an i32")
    })?;

    // Partition inputs by residency: host inputs feed the run's host slot;
    // device inputs are bound zero-copy so they never round-trip the host.
    let mut host_inputs: Vec<(String, Tensor)> = Vec::new();
    let mut device_specs: Vec<ExternalMemorySpec> = Vec::new();
    for (port, value) in resolved {
        let host_resident = value.is_host_resident().with_context(|| {
            format!(
                "native workflow component '{component}' could not classify input '{port}' \
                 residency"
            )
        })?;
        if host_resident {
            host_inputs.push((
                (*port).to_string(),
                host_value_to_tensor(component, port, value, &native.host_allocator)?,
            ));
            continue;
        }
        let value_device = value.device_id().with_context(|| {
            format!(
                "native workflow component '{component}' could not read device of input '{port}'"
            )
        })?;
        anyhow::ensure!(
            value_device == device_id,
            "native workflow component '{component}' input '{port}' is resident on device \
             {value_device}, but this component runs on CUDA device {device_id}; cross-device \
             workflow edges are not supported (route both components to the same native device)"
        );
        let dtype = value.dtype();
        let shape = native_shape(component, port, value.shape())?;
        let numel: usize = shape.iter().product();
        let len_bytes = numel
            .checked_mul(value.dtype().byte_size())
            .ok_or_else(|| anyhow::anyhow!("input '{port}' byte size overflows usize"))?;
        let ptr = value.data_ptr_addr().with_context(|| {
            format!(
                "native workflow component '{component}' could not read device pointer of '{port}'"
            )
        })? as *mut std::ffi::c_void;
        device_specs.push(ExternalMemorySpec::input(
            (*port).to_string(),
            None::<String>,
            dtype,
            shape.clone(),
            shape,
            ptr,
            len_bytes,
        ));
    }

    let mut bindings = Vec::with_capacity(device_specs.len());
    for spec in device_specs {
        let port = spec.input_name.clone();
        // SAFETY: `spec.ptr` names device memory on this session's device
        // (validated equal to `device_id`) and covers `spec.len_bytes` (>=
        // physical_shape). The source `Value` is borrowed for this whole call,
        // so it outlives the run; the output sync below drains this stream
        // before we return, so no kernel reads the borrowed input afterwards.
        let binding = unsafe { native.session.device_binding_from_external_memory(spec) }
            .with_context(|| {
                format!(
                    "native workflow component '{component}' could not bind device input '{port}'"
                )
            })?;
        bindings.push(binding);
    }
    let device_input_bindings = bindings.len() as u64;

    // Bind a device output buffer for every output whose concrete shape the
    // interpreter already resolved from the bound input symbols. Its bytes then
    // stay on the device (returned as `None` from the run) instead of being
    // host-materialized, so a recurring/state output hands its device buffer to
    // the next component with no host round-trip. Outputs with a genuinely
    // dynamic shape are left unbound and host-materialized (the correct fallback
    // — we cannot size a device buffer we cannot yet shape).
    let output_dtypes: HashMap<&str, IrDataType> = native
        .session
        .outputs()
        .iter()
        .map(|io| (io.name.as_str(), io.dtype))
        .collect();
    let input_binding_count = bindings.len();
    let mut output_binding_ports: Vec<String> = Vec::new();
    for name in &native.output_names {
        let Some(shape) = output_shapes.get(name) else {
            continue;
        };
        let Some(&dtype) = output_dtypes.get(name.as_str()) else {
            continue;
        };
        let binding = native
            .session
            .allocate_device_output_binding(name.clone(), dtype, shape.clone(), shape.clone())
            .with_context(|| {
                format!(
                    "native workflow component '{component}' could not allocate device output \
                     buffer for '{name}'"
                )
            })?;
        bindings.push(binding);
        output_binding_ports.push(name.clone());
    }

    let host_refs: Vec<(&str, &Tensor)> = host_inputs
        .iter()
        .map(|(port, tensor)| (port.as_str(), tensor))
        .collect();
    let active =
        observation.map(|_| super::execution_observation::ProviderObservation::Unknown.start());
    let outputs = native
        .session
        .run_with_device_bindings(&host_refs, &mut bindings)
        .with_context(|| {
            format!("native workflow component '{component}' failed to run on CUDA")
        })?;
    if let Some(active) = active {
        active.completed();
    }

    anyhow::ensure!(
        outputs.len() == native.output_names.len(),
        "native workflow component '{component}' returned {} tensors but declares {} outputs",
        outputs.len(),
        native.output_names.len(),
    );

    // The device output bindings are the tail of `bindings`; move them out and
    // key them by port. The remaining (input) bindings borrow external memory
    // and free nothing when dropped at the end of this function.
    let output_bindings = bindings.split_off(input_binding_count);
    let mut output_binding_map: HashMap<String, onnx_runtime_session::DeviceIoBinding> =
        output_binding_ports
            .into_iter()
            .zip(output_bindings)
            .collect();

    let mut produced = Vec::with_capacity(outputs.len());
    let mut device_outputs = 0u64;
    for (name, output) in native.output_names.iter().zip(outputs) {
        if let Some(binding) = output_binding_map.remove(name) {
            // Device-resident bound output: its bytes stayed in our buffer.
            anyhow::ensure!(
                output.is_none(),
                "native workflow component '{component}' bound output '{name}' but the run also \
                 returned a tensor for it"
            );
            produced.push((
                name.clone(),
                value_from_output_binding(component, name, binding, device_id)?,
            ));
            device_outputs += 1;
            continue;
        }
        // Unbound output (dynamic shape): host-materialized by the run. Bridge
        // it through the shared helper, which keeps a device tensor resident if
        // one ever surfaces here.
        let tensor = output.ok_or_else(|| {
            anyhow::anyhow!(
                "native workflow component '{component}' output '{name}' was neither bound nor \
                 returned by the run"
            )
        })?;
        tensor.sync().with_context(|| {
            format!("native workflow component '{component}' could not synchronize output '{name}'")
        })?;
        if !tensor.device().is_host_accessible() {
            device_outputs += 1;
        }
        produced.push((
            name.clone(),
            device_tensor_to_value(component, name, tensor, device_id)?,
        ));
    }
    Ok(CudaRunOutcome {
        produced,
        device_input_bindings,
        device_outputs,
    })
}

/// Publish a device output binding's buffer as an owning device-resident value.
///
/// The returned `Value` takes ownership of the whole [`DeviceIoBinding`]; the
/// binding's `Drop` frees its device allocation, and (through
/// `Value::from_external_memory_with_owner`) that happens only after ORT
/// releases the `OrtValue`, so the buffer outlives every ORT use of it with no
/// leak. The producing stream is drained first so the next component reads
/// completed bytes.
#[cfg(feature = "native-cuda")]
fn value_from_output_binding(
    component: &str,
    port: &str,
    binding: onnx_runtime_session::DeviceIoBinding,
    device_id: i32,
) -> anyhow::Result<Value> {
    use onnx_genai_model_io::MemoryPlacement;

    // Device-side barrier: drain the stream that wrote this output.
    binding.allocator().sync().with_context(|| {
        format!("native workflow component '{component}' could not synchronize output '{port}'")
    })?;
    let dtype = workflow_output_dtype(component, port, binding.dtype)?;
    let shape_usize = binding.physical_shape().to_vec();
    let shape: Vec<i64> = shape_usize.iter().map(|&dim| dim as i64).collect();
    let numel: usize = shape_usize.iter().product();
    // A zero-element output has no allocation to alias; publish it host-empty.
    if numel == 0 {
        return Value::from_raw_bytes(Vec::new(), &shape, dtype).with_context(|| {
            format!(
                "native workflow component '{component}' could not publish empty output '{port}'"
            )
        });
    }
    let len_bytes = numel
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| anyhow::anyhow!("output '{port}' byte size overflows usize"))?;
    let ptr = binding.device_ptr() as *mut std::ffi::c_void;
    let memory_info = MemoryPlacement::cuda(device_id);
    // SAFETY: `ptr` is `binding`'s own device allocation on `device_id`, valid
    // for `len_bytes` (numel * dtype size). The returned `Value` takes ownership
    // of the whole binding, so the allocation outlives the `Value` and every ORT
    // use of it; shape/dtype are the binding's own. The stream was synchronized
    // above, so the bytes are valid.
    let value = unsafe {
        Value::from_external_memory_with_owner(
            ptr,
            len_bytes,
            &shape,
            dtype,
            &memory_info,
            Box::new(binding),
        )
    }
    .with_context(|| {
        format!(
            "native workflow component '{component}' could not wrap device output '{port}' into a \
             workflow value"
        )
    })?;
    Ok(value)
}

/// Wrap a native output tensor into a workflow value, keeping a device tensor
/// device-resident.
///
/// A host-accessible tensor uses the host-bytes bridge. A device-resident tensor
/// is wrapped **zero-copy** into a `Value` that takes ownership of the tensor
/// (`Value::from_external_memory_with_owner`): the tensor's device allocation is
/// freed only when the `Value` (and every alias derived from it) drops, after
/// ORT releases the `OrtValue`, so a loop-carried/recurring edge can hold the
/// device buffer across iterations with no leak and no use-after-free.
#[cfg(feature = "native-cuda")]
fn device_tensor_to_value(
    component: &str,
    port: &str,
    tensor: Tensor,
    device_id: i32,
) -> anyhow::Result<Value> {
    use onnx_genai_model_io::MemoryPlacement;

    if tensor.device().is_host_accessible() {
        return native_tensor_to_value(component, port, tensor);
    }
    let dtype = workflow_output_dtype(component, port, tensor.dtype)?;
    let shape: Vec<i64> = tensor.shape.iter().map(|&dim| dim as i64).collect();
    let numel = tensor.numel();
    // A zero-element device tensor has no allocation to alias (its device
    // pointer is null), so publish it as an empty host value of the right type.
    if numel == 0 {
        return Value::from_raw_bytes(Vec::new(), &shape, dtype).with_context(|| {
            format!(
                "native workflow component '{component}' could not publish empty output '{port}'"
            )
        });
    }
    let len_bytes = numel
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| anyhow::anyhow!("output '{port}' byte size overflows usize"))?;
    let ptr = tensor.device_ptr() as *mut std::ffi::c_void;
    let memory_info = MemoryPlacement::cuda(device_id);
    // SAFETY: `ptr` is `tensor`'s own device allocation on `device_id`, valid for
    // `len_bytes` (numel * dtype size). The returned `Value` takes ownership of
    // `tensor` via the guard box, so the allocation outlives the `Value` and
    // every ORT use of it; shape/dtype are the tensor's own. The stream was
    // synchronized by the caller, so the bytes are valid.
    let value = unsafe {
        Value::from_external_memory_with_owner(
            ptr,
            len_bytes,
            &shape,
            dtype,
            &memory_info,
            Box::new(tensor),
        )
    }
    .with_context(|| {
        format!(
            "native workflow component '{component}' could not wrap device output '{port}' into a \
             workflow value"
        )
    })?;
    Ok(value)
}

/// Human-readable label of a resolved native device, for EP-status reporting.
fn native_device_label(device: &NativeDecodeDevice) -> String {
    match device {
        NativeDecodeDevice::Cpu => "native-cpu".to_string(),
        NativeDecodeDevice::Cuda { index } => format!("native-cuda:{}", index.unwrap_or(0)),
        NativeDecodeDevice::Plugin { provider_name, .. } => {
            format!("native-plugin:{provider_name}")
        }
        NativeDecodeDevice::TrustedDevicePlugin(plugin) => {
            format!("native-plugin:{}", plugin.spec().provider_name())
        }
        NativeDecodeDevice::HybridExperts {
            provider_name,
            device_label,
            ..
        } => {
            format!("native-cpu+experts:{provider_name}:{device_label}")
        }
    }
}

/// Discover fixed-capacity in-place KV `(past, present)` pairs eligible for
/// zero-copy `ExternalTensorBinding::alias_host`, covering both compiled plugin
/// partitions (`TensorScatter` / `ScatterElements` along axis 2) and direct
/// host `TensorScatter` nodes on Native CPU sessions.
fn discover_in_place_kv_pairs(
    graph: &onnx_runtime_ir::Graph,
    output_names: &[String],
    has_shared_plugin_allocator: bool,
) -> Vec<InPlaceKvPair> {
    let mut pairs = Vec::new();
    let input_by_name: HashMap<&str, onnx_runtime_ir::ValueId> = graph
        .inputs()
        .iter()
        .filter_map(|&id| graph.value(id).name.as_deref().map(|n| (n, id)))
        .collect();
    let output_slot_by_name: HashMap<&str, usize> = output_names
        .iter()
        .enumerate()
        .map(|(slot, name)| (name.as_str(), slot))
        .collect();
    let mut past_counts: HashMap<String, usize> = HashMap::new();
    let mut seen_outputs: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let outer_captured: std::collections::HashSet<onnx_runtime_ir::ValueId> = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();

    for producer in graph.nodes().values() {
        // 1. Direct host `TensorScatter` on Native CPU sessions.
        if producer.is_default_domain()
            && producer.op_type == "TensorScatter"
            && producer.overload.is_empty()
            && !producer.has_runtime_artifact()
            && producer
                .attr("mode")
                .and_then(|v| v.as_str())
                .is_none_or(|m| matches!(m, "linear" | "circular"))
            && let [Some(data_id), Some(update_id)] | [Some(data_id), Some(update_id), _] =
                producer.inputs()
            && let [Some(out_id)] = producer.outputs()
            && let (Some(past_name), Some(present_name)) = (
                graph.value(*data_id).name.as_deref(),
                graph.value(*out_id).name.as_deref(),
            )
            && input_by_name.get(past_name) == Some(data_id)
            && let Some(&output_slot) = output_slot_by_name.get(present_name)
            && !seen_outputs.contains(&output_slot)
            && !graph.outputs().contains(data_id)
            && !outer_captured.contains(data_id)
            && graph.uses(*data_id).as_slice() == [(producer.id(), 0)]
            && graph.value(*data_id).dtype() == graph.value(*update_id).dtype()
            && graph.value(*data_id).dtype() == graph.value(*out_id).dtype()
        {
            seen_outputs.insert(output_slot);
            *past_counts.entry(past_name.to_owned()).or_insert(0) += 1;
            pairs.push(InPlaceKvPair {
                past: past_name.to_owned(),
                present: present_name.to_owned(),
                kind: InPlaceKvKind::DirectHostTensorScatter,
                output_slot,
            });
            continue;
        }
        if !has_shared_plugin_allocator {
            continue;
        }
        // 2. Compiled plugin partitions (e.g. ML Drift Metal).
        let Some(body) = onnx_runtime_session::plugin_interop::plugin_shape_graph(producer) else {
            continue;
        };
        let body_captured: std::collections::HashSet<onnx_runtime_ir::ValueId> = body
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        for &body_out in body.outputs() {
            let Some(present_name) = body.value(body_out).name.as_deref() else {
                continue;
            };
            let Some(&output_slot) = output_slot_by_name.get(present_name) else {
                continue;
            };
            let Some(scatter_id) = body.value(body_out).producer() else {
                continue;
            };
            let scatter = body.node(scatter_id);
            let (data_id, indices_id, is_tensor_scatter) = match scatter.op_type.as_str() {
                "TensorScatter" => {
                    let [Some(data_id), Some(_updates_id), Some(write_indices_id)] =
                        scatter.inputs()
                    else {
                        continue;
                    };
                    (*data_id, *write_indices_id, true)
                }
                "ScatterElements" => {
                    let [Some(data_id), Some(indices_id), Some(_updates_id)] = scatter.inputs()
                    else {
                        continue;
                    };
                    (*data_id, *indices_id, false)
                }
                _ => continue,
            };
            let Some(past_name) = body.value(data_id).name.as_deref() else {
                continue;
            };
            let Some(&outer_past_id) = input_by_name.get(past_name) else {
                continue;
            };
            // Ensure `outer_past_id` is consumed exclusively at slot 0 of this
            // scatter inside this single partition, is not directly returned as
            // a graph output, and is not lexically captured by any subgraph.
            if graph.outputs().contains(&outer_past_id)
                || outer_captured.contains(&outer_past_id)
                || body_captured.contains(&data_id)
                || graph.consumers(outer_past_id).as_slice() != [producer.id()]
                || body.uses(data_id).as_slice() != [(scatter_id, 0)]
            {
                continue;
            }
            let positions_name = if is_tensor_scatter {
                let mut cur = indices_id;
                for _ in 0..6 {
                    if body
                        .value(cur)
                        .name
                        .as_deref()
                        .is_some_and(|n| input_by_name.contains_key(n))
                    {
                        break;
                    }
                    let Some(pid) = body.value(cur).producer() else {
                        break;
                    };
                    let pn = body.node(pid);
                    if pn.is_default_domain()
                        && matches!(
                            pn.op_type.as_str(),
                            "Expand" | "Unsqueeze" | "Squeeze" | "Reshape" | "Slice" | "Gather"
                        )
                        && let Some(Some(src)) = pn.inputs().first()
                    {
                        cur = *src;
                    } else {
                        break;
                    }
                }
                let Some(name) = body.value(cur).name.as_deref() else {
                    continue;
                };
                name
            } else {
                let Some(expand_id) = body.value(indices_id).producer() else {
                    continue;
                };
                let expand = body.node(expand_id);
                let Some(Some(unsq_id)) = expand.inputs().first() else {
                    continue;
                };
                let Some(unsq_node_id) = body.value(*unsq_id).producer() else {
                    continue;
                };
                let unsq = body.node(unsq_node_id);
                let Some(Some(pos_id)) = unsq.inputs().first() else {
                    continue;
                };
                let Some(name) = body.value(*pos_id).name.as_deref() else {
                    continue;
                };
                name
            };
            if !input_by_name.contains_key(positions_name) {
                continue;
            }
            if seen_outputs.contains(&output_slot) {
                continue;
            }
            if onnx_runtime_session::plugin_interop::plugin_supports_host_alias(
                producer,
                past_name,
                present_name,
                positions_name,
                2,
                1,
            ) {
                seen_outputs.insert(output_slot);
                *past_counts.entry(past_name.to_owned()).or_insert(0) += 1;
                pairs.push(InPlaceKvPair {
                    past: past_name.to_owned(),
                    present: present_name.to_owned(),
                    kind: InPlaceKvKind::PluginPartition {
                        producer: producer.id(),
                        positions: positions_name.to_owned(),
                    },
                    output_slot,
                });
            }
        }
    }
    // Decline any past port that appears in more than one alias pair to prevent
    // duplicate input bindings or double-locking the same shared buffer mutex.
    pairs.retain(|pair| past_counts.get(&pair.past).copied() == Some(1));
    pairs
}

/// Zero-copy single-copy in-place KV execution via `ExternalTensorBinding::alias_host`
/// (using `PluginSharedTensorAllocator` for compiled plugin partitions and
/// `HostTensorAllocator` for direct Native CPU `TensorScatter` nodes).
fn try_run_native_component_host_in_place_kv(
    component: &str,
    native: &mut NativeComponent,
    resolved: &[(&str, &Value)],
    observation: Option<&super::execution_observation::ProviderObservation>,
    semantic_payload_scope: Option<&crate::ProcessorAllocationScope>,
) -> anyhow::Result<Option<Vec<(String, Value)>>> {
    use onnx_runtime_ep_api::ExternalDeviceAllocation;

    let shared_allocator = native.shared_kv_allocator.as_ref().cloned();
    let trace = native
        .trace
        .as_ref()
        .filter(|trace| trace.is_enabled())
        .cloned();
    let input_span = trace
        .as_ref()
        .map(|trace| trace.span("native.input_bridge", "workflow"));
    let resolved_map: HashMap<&str, &Value> = resolved.iter().copied().collect();
    for pair in &native.in_place_kv_pairs {
        if !resolved_map.contains_key(pair.past.as_str()) {
            return Ok(None);
        }
        match &pair.kind {
            InPlaceKvKind::PluginPartition {
                producer,
                positions,
            } => {
                if shared_allocator.is_none() {
                    return Ok(None);
                }
                let Some(&pos_val) = resolved_map.get(positions.as_str()) else {
                    return Ok(None);
                };
                let Some(seq_rows) = pos_val
                    .shape()
                    .last()
                    .and_then(|&d| u32::try_from(d).ok())
                    .filter(|&d| d > 0)
                else {
                    return Ok(None);
                };
                let producer_node = native.session.graph().node(*producer);
                if !onnx_runtime_session::plugin_interop::plugin_supports_host_alias(
                    producer_node,
                    &pair.past,
                    &pair.present,
                    positions,
                    2,
                    seq_rows,
                ) {
                    return Ok(None);
                }
            }
            InPlaceKvKind::DirectHostTensorScatter => {}
        }
    }

    let aliased_past_ports: std::collections::HashSet<&str> = native
        .in_place_kv_pairs
        .iter()
        .map(|p| p.past.as_str())
        .collect();
    // Bail out to the ordinary host path for empty caches (0-byte external
    // bindings are rejected by DeviceBindingSpec::validate_geometry), String
    // tensors, or any non-KV input whose memory range overlaps a writable KV
    // input buffer.
    let mut kv_ranges: Vec<(usize, usize)> = Vec::with_capacity(native.in_place_kv_pairs.len());
    for pair in &native.in_place_kv_pairs {
        let value = resolved_map[pair.past.as_str()];
        if value.dtype() == onnx_runtime_ir::DataType::String {
            return Ok(None);
        }
        ensure_host_input(component, &pair.past, value)?;
        let bytes = value.as_raw_bytes().with_context(|| {
            format!(
                "native workflow component '{component}' could not read in-place KV input '{}' bytes",
                pair.past
            )
        })?;
        if bytes.is_empty() {
            return Ok(None);
        }
        let start = bytes.as_ptr() as usize;
        kv_ranges.push((start, start.saturating_add(bytes.len())));
    }
    for (port, value) in resolved {
        if aliased_past_ports.contains(*port) || value.dtype() == onnx_runtime_ir::DataType::String
        {
            continue;
        }
        if let Ok(bytes) = value.as_raw_bytes()
            && !bytes.is_empty()
        {
            let start = bytes.as_ptr() as usize;
            let end = start.saturating_add(bytes.len());
            if kv_ranges.iter().any(|&(ks, ke)| start < ke && ks < end) {
                return Ok(None);
            }
        }
    }

    let mut kv_arcs: Vec<Arc<std::sync::Mutex<Tensor>>> =
        Vec::with_capacity(native.in_place_kv_pairs.len());
    for pair in &native.in_place_kv_pairs {
        let value = resolved_map[pair.past.as_str()];
        ensure_host_input(component, &pair.past, value)?;
        let dtype = value.dtype();
        let shape = native_shape(component, &pair.past, value.shape())?;
        let in_bytes = value.as_raw_bytes().with_context(|| {
            format!(
                "native workflow component '{component}' could not read in-place KV input '{}' bytes",
                pair.past
            )
        })?;
        let reuse = native.shared_kv_buffers.get(&pair.past).and_then(|arc| {
            let guard = arc.lock().ok()?;
            if guard.dtype != dtype
                || guard.shape != shape
                || guard.as_bytes().len() != in_bytes.len()
            {
                return None;
            }
            let strong = Arc::strong_count(arc);
            let same_backing = guard.as_bytes().as_ptr() == in_bytes.as_ptr();
            // Soundness:
            // - strong == 1: nobody outside `shared_kv_buffers` holds this buffer
            //   (fresh invocation seed); safe to overwrite with `in_bytes`.
            // - strong == 2 && same_backing && value.is_exclusively_owned_external():
            //   the ONLY external reference is this exact unaliased incoming `Value`
            //   (no `Value::try_alias_clone` outer-Arc clones exist).
            let exclusive = strong == 1
                || (strong == 2 && same_backing && value.is_exclusively_owned_external());
            exclusive.then(|| Arc::clone(arc))
        });
        let arc = if let Some(arc) = reuse {
            {
                let mut guard = arc.lock().map_err(|_| {
                    anyhow::anyhow!(
                        "native workflow component '{component}' shared KV buffer lock for '{}' is poisoned",
                        pair.past
                    )
                })?;
                if guard.as_bytes().as_ptr() != in_bytes.as_ptr() {
                    guard
                        .unique_host_bytes_mut()
                        .with_context(|| {
                            format!(
                                "native workflow component '{component}' shared KV buffer '{}' is not uniquely writable",
                                pair.past
                            )
                        })?
                        .copy_from_slice(in_bytes);
                }
            }
            arc
        } else {
            let tensor = match &pair.kind {
                InPlaceKvKind::PluginPartition { .. } => {
                    let shared_allocator = shared_allocator
                        .as_ref()
                        .expect("verified shared_allocator for plugin partition");
                    let funding = semantic_payload_scope
                        .map(|scope| {
                            scope.reserve_external(
                                u64::try_from(in_bytes.len())?,
                                crate::ProcessorAllocationRole::SemanticState,
                            )
                        })
                        .transpose()
                        .with_context(|| {
                            format!(
                                "native workflow component '{component}' could not reserve governor capacity for shared KV buffer '{}'",
                                pair.past
                            )
                        })?;
                    let buffer = shared_allocator.allocate(dtype, &shape).with_context(|| {
                        format!(
                            "native workflow component '{component}' could not allocate shared KV buffer for '{}'",
                            pair.past
                        )
                    })?;
                    anyhow::ensure!(
                        buffer.byte_len() >= in_bytes.len(),
                        "shared KV buffer for '{}' is {} bytes, smaller than required {} bytes",
                        pair.past,
                        buffer.byte_len(),
                        in_bytes.len()
                    );
                    // SAFETY: `buffer` is uniquely owned and covers at least `in_bytes.len()` bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            in_bytes.as_ptr(),
                            buffer.address().as_ptr().cast::<u8>(),
                            in_bytes.len(),
                        );
                    }
                    // SAFETY: all `in_bytes.len()` bytes of `buffer` were initialized above;
                    // `funding` retains the governor reservation for the lifetime of `tensor`.
                    unsafe {
                        native
                            .host_allocator
                            .adopt_plugin_output(dtype, shape, buffer, funding)
                    }
                    .with_context(|| {
                        format!(
                            "native workflow component '{component}' could not adopt shared KV buffer for '{}'",
                            pair.past
                        )
                    })?
                }
                InPlaceKvKind::DirectHostTensorScatter => native
                    .host_allocator
                    .from_raw(dtype, shape, in_bytes)
                    .with_context(|| {
                        format!(
                            "native workflow component '{component}' could not allocate host KV buffer for '{}'",
                            pair.past
                        )
                    })?,
            };
            let arc = Arc::new(std::sync::Mutex::new(tensor));
            native
                .shared_kv_buffers
                .insert(pair.past.clone(), Arc::clone(&arc));
            arc
        };
        kv_arcs.push(arc);
    }

    let non_kv_inputs: Vec<(String, Tensor)> = resolved
        .iter()
        .filter(|(port, _)| !aliased_past_ports.contains(*port))
        .map(|(port, value)| {
            Ok((
                (*port).to_owned(),
                value_to_native_tensor(component, port, value, &native.host_allocator)?,
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let non_kv_refs: Vec<(&str, &Tensor)> = non_kv_inputs
        .iter()
        .map(|(port, tensor)| (port.as_str(), tensor))
        .collect();
    drop(input_span);

    let session_span = trace
        .as_ref()
        .map(|trace| trace.span("native.session", "workflow"));
    let active = observation.map(super::execution_observation::ProviderObservation::start);

    let run_result = {
        let mut guards: Vec<std::sync::MutexGuard<'_, Tensor>> = kv_arcs
            .iter()
            .map(|arc| {
                arc.lock().map_err(|_| {
                    anyhow::anyhow!(
                        "native workflow component '{component}' shared KV buffer lock is poisoned"
                    )
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let mut external: Vec<onnx_runtime_session::ExternalTensorBinding<'_>> = native
            .in_place_kv_pairs
            .iter()
            .zip(guards.iter_mut())
            .map(|(pair, guard)| {
                onnx_runtime_session::ExternalTensorBinding::alias_host(
                    &pair.past,
                    &pair.present,
                    guard,
                )
            })
            .collect();
        // SAFETY: every aliased KV buffer is exclusively locked for the full
        // synchronous plugin execution and backed by a plugin-allocated
        // page-aligned shared buffer.
        unsafe {
            native
                .session
                .run_with_external_tensor_bindings(&non_kv_refs, &mut external)
        }
        .with_context(|| {
            format!("native workflow component '{component}' failed in-place KV execution")
        })
    };
    let (outputs, _) = match run_result {
        Ok(res) => res,
        Err(err) => {
            // Failed in-place execution may have partially modified aliased KV
            // bytes; evict them so no subsequent call reuses corrupt state.
            for pair in &native.in_place_kv_pairs {
                native.shared_kv_buffers.remove(&pair.past);
            }
            return Err(err);
        }
    };

    if let Some(active) = active {
        active.completed();
    }
    drop(session_span);
    let _output_span = trace
        .as_ref()
        .map(|trace| trace.span("native.output_bridge", "workflow"));

    anyhow::ensure!(
        outputs.len() == native.output_names.len(),
        "native workflow component '{component}' returned {} tensors but declares {} outputs",
        outputs.len(),
        native.output_names.len(),
    );

    let aliased_by_slot: HashMap<usize, usize> = native
        .in_place_kv_pairs
        .iter()
        .enumerate()
        .map(|(idx, pair)| (pair.output_slot, idx))
        .collect();

    let mut produced = Vec::with_capacity(native.output_names.len());
    for (slot, (name, maybe_tensor)) in native.output_names.iter().zip(outputs).enumerate() {
        if let Some(&kv_idx) = aliased_by_slot.get(&slot) {
            let arc = Arc::clone(&kv_arcs[kv_idx]);
            let (ptr, bytes, shape, wf_dtype) = {
                let guard = arc.lock().map_err(|_| {
                    anyhow::anyhow!(
                        "native workflow component '{component}' shared KV buffer lock is poisoned"
                    )
                })?;
                let wf_dtype = workflow_output_dtype(component, name, guard.dtype)?;
                let shape: Vec<i64> = guard
                    .shape
                    .iter()
                    .map(|&d| i64::try_from(d))
                    .collect::<Result<Vec<_>, _>>()?;
                let raw = guard.as_bytes();
                (raw.as_ptr().cast_mut().cast(), raw.len(), shape, wf_dtype)
            };
            let memory = onnx_genai_model_io::MemoryPlacement::cpu();
            // SAFETY: `arc` retains the live shared KV backing at `ptr` for
            // `bytes` contiguous initialized bytes; in-place reuse verifies
            // `Arc::strong_count <= 2` before any future write.
            let value = unsafe {
                Value::from_external_memory_with_owner(
                    ptr,
                    bytes,
                    &shape,
                    wf_dtype,
                    &memory,
                    Box::new(arc),
                )
            }
            .with_context(|| {
                format!(
                    "retain shared in-place KV output '{name}' for native component '{component}'"
                )
            })?;
            produced.push((name.clone(), value));
        } else {
            let tensor = maybe_tensor.with_context(|| {
                format!(
                    "native workflow component '{component}' non-aliased output '{name}' returned None"
                )
            })?;
            produced.push((
                name.clone(),
                native_tensor_to_value(component, name, tensor)?,
            ));
        }
    }
    Ok(Some(produced))
}

/// Build a native `InferenceSession` for one component bound to `device`'s
/// **explicit** execution provider — never ORT and never an auto-detected CPU
/// EP (which would silently ignore a requested CUDA device). Mirrors the
/// device→EP selection the native decode path uses in `native_decode/load.rs`.
#[allow(clippy::too_many_arguments)]
fn load_native_component(
    component: &str,
    source: crate::native_model_source::NativeModelSource,
    keyed_weight_files: &[onnx_runtime_session::KeyedWeightFile],
    compiled_provider: Option<Arc<dyn onnx_runtime_ep_api::ExecutionProvider>>,
    mut shared_kv_allocator: Option<
        Arc<onnx_runtime_ep_api::abi::shared_tensor::PluginSharedTensorAllocator>,
    >,
    shared_external_mappings: Option<Arc<std::sync::Mutex<onnx_runtime_loader::WeightStore>>>,
    device: &NativeDecodeDevice,
    cpu_resources: onnx_runtime_ep_cpu::CpuMemoryResources,
    mapping_admission: Option<
        Arc<dyn onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission>,
    >,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<NativeComponent> {
    if let NativeDecodeDevice::TrustedDevicePlugin(plugin) = device {
        anyhow::ensure!(
            !plugin.spec().profile().uses_symbolic_geometry(),
            "trusted Device workflow component '{component}' requires Strict Device with Static geometry; use symbolic geometry only for an authored buffered decoder"
        );
    }
    let governed_host = cpu_resources.buffer_memory().is_some();
    let host = Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(cpu_resources)
            .with_context(|| {
                format!("initialize CPU fallback resources for workflow component '{component}'")
            })?,
    );
    let cpu: Arc<dyn onnx_runtime_ep_api::ExecutionProvider> = host.clone();
    let sibling_storage =
        onnx_runtime_session::SiblingStoragePolicy::from_host_provider(cpu.as_ref()).with_context(
            || format!("prepare actual Host header storage for workflow component '{component}'"),
        )?;
    anyhow::ensure!(
        !governed_host
            || matches!(
                &sibling_storage,
                onnx_runtime_session::SiblingStoragePolicy::HostFunding(_)
            ),
        "workflow component '{component}' has governed Host buffers but no admitted Host header policy; bind its actual Host capability instead of falling back to system metadata"
    );
    let private_host_funding = match cpu.host_payload_funding() {
        Some(proof) => {
            let domain = cpu.resource_domain().with_context(|| format!(
                "Native component '{component}' ordinary Host payloads have no cold funding domain; bind their actual Host/process resources before loading"
            ))?;
            let funding = domain.funding(onnx_runtime_memory_api::DeviceKey::HOST)
                .with_context(|| format!("resolve actual ordinary Host funding for Native component '{component}' private storage"))?;
            anyhow::ensure!(
                funding.matches_host_payload(&proof),
                "Native component '{component}' ordinary Host payload and private storage funding have different authorities or process managers; bind the same actual Host resources"
            );
            Some(funding)
        }
        None => None,
    };
    let host_allocator = onnx_runtime_session::HostTensorAllocator::new(Arc::clone(&cpu))?;
    let optimization = source.optimization_for("none");
    let mut builder = source
        .configure(
            InferenceSession::builder().sibling_executor_storage(sibling_storage),
            keyed_weight_files,
        )
        .load_limits(*limits)
        .option("optimization", optimization)
        .cpu_fallback_provider(Arc::clone(&cpu));
    if let Some(admission) = mapping_admission {
        builder = builder.external_weight_mapping_admission(admission);
    }
    if let Some(shared) = shared_external_mappings {
        builder = builder.shared_external_mappings(shared);
    }
    let mut active_plugin_provider: Option<Arc<dyn onnx_runtime_ep_api::ExecutionProvider>> = None;
    match device {
        NativeDecodeDevice::Cpu => {
            if let Some(domain) = cpu.resource_domain() {
                builder = builder.execution_resources(Arc::new(
                    onnx_runtime_ep_api::resources::ExecutionResources::new(
                        domain.clone(),
                        vec![],
                    )?,
                ));
            }
            builder = builder
                .device(DevicePreference::Cpu)
                .execution_provider(Arc::clone(&cpu));
        }
        NativeDecodeDevice::HybridExperts { .. } => {
            let (provider, resources) =
                crate::native_decode_device::hybrid_expert_execution_provider(device, host)?;
            builder = builder
                .device(DevicePreference::Cpu)
                .execution_provider(provider)
                .execution_resources(resources);
        }
        #[cfg(feature = "native-cuda")]
        NativeDecodeDevice::Cuda { index } => {
            let ordinal = index.unwrap_or(0);
            let ep = onnx_runtime_ep_cuda::CudaExecutionProvider::initialized(ordinal)
                .with_context(|| {
                    format!(
                        "initialize native CUDA execution provider (device {ordinal}) for \
                         workflow component '{component}'"
                    )
                })?;
            builder = builder
                .device(DevicePreference::Gpu {
                    index: Some(ordinal),
                })
                .execution_provider(Arc::new(ep));
        }
        #[cfg(not(feature = "native-cuda"))]
        NativeDecodeDevice::Cuda { .. } => {
            anyhow::bail!(
                "native workflow component '{component}' requested a CUDA device, but this build \
                 lacks the `native-cuda` feature. Rebuild with --features native-cuda, or select \
                 the CPU native device / the ORT backend."
            );
        }
        NativeDecodeDevice::TrustedDevicePlugin(plugin) => {
            let provider: Arc<dyn onnx_runtime_ep_api::ExecutionProvider> = match compiled_provider
            {
                Some(ep) => ep,
                None => {
                    let ep = onnx_runtime_session::PluginExecutionProvider::new(
                        plugin.clone(),
                        Arc::clone(&cpu),
                    )
                    .map(|ep| {
                        ep.with_fusion_min_net_score(
                            onnx_genai_runtime_config::runtime_config().plugin_fusion_min_net_score,
                        )
                    })
                    .with_context(|| {
                        format!("initialize the trusted Device plugin for component '{component}'")
                    })?;
                    if shared_kv_allocator.is_none() {
                        shared_kv_allocator = ep
                            .shared_tensor_allocator()?
                            .filter(|allocator| allocator.is_host_accessible());
                    }
                    Arc::new(ep)
                }
            };
            active_plugin_provider = Some(Arc::clone(&provider));
            builder = builder
                .device(DevicePreference::Cpu)
                .execution_provider(provider);
        }
        NativeDecodeDevice::Plugin {
            library,
            registration_name,
            session_options,
            provider_name,
            require_full_graph,
            plugin_host_resources,
            ..
        } => {
            if let Some(resources) = crate::native_decode_device::prepare_plugin_host_resources(
                cpu.as_ref(),
                library,
                *plugin_host_resources,
            )? {
                builder = builder.execution_resources(Arc::new(resources));
            }
            let provider: Arc<dyn onnx_runtime_ep_api::ExecutionProvider> = match compiled_provider
            {
                Some(ep) => ep,
                None => {
                    let ep = crate::native_decode_device::plugin_execution_provider(
                        library.clone(),
                        registration_name.clone(),
                        provider_name.clone(),
                        *require_full_graph,
                        Arc::clone(&cpu),
                        session_options.clone(),
                    )
                    .with_context(|| {
                        format!(
                            "initialize the selected native plugin provider for component '{component}'"
                        )
                    })?;
                    if shared_kv_allocator.is_none() {
                        shared_kv_allocator = ep
                            .shared_tensor_allocator()?
                            .filter(|allocator| allocator.is_host_accessible());
                    }
                    Arc::new(ep)
                }
            };
            active_plugin_provider = Some(Arc::clone(&provider));
            builder = builder
                .device(DevicePreference::Cpu)
                .execution_provider(provider);
        }
    }
    builder = builder.runtime_policy(crate::native_decode_device::session_runtime_policy());
    let mut session = builder.build().with_context(|| {
        format!(
            "Native workflow component '{component}' failed to build its admitted graph; inspect the causal graph/input/source error and select an execution provider supporting its declared operators"
        )
    })?;
    let trace = crate::runtime_trace::context();
    if let Some(trace) = &trace {
        session.set_trace_context(trace.clone());
    }
    let output_names: Vec<String> = session.outputs().iter().map(|io| io.name.clone()).collect();
    let in_place_kv_pairs = discover_in_place_kv_pairs(
        session.graph(),
        &output_names,
        shared_kv_allocator.is_some(),
    );
    Ok(NativeComponent {
        trace,
        trace_session_id: onnx_runtime_tracer::TraceSessionId::next(),
        host_input_lifetime: NativeHostInputBinding::Ordinary,
        session,
        host_allocator,
        compiled_provider: active_plugin_provider,
        shared_kv_allocator,
        in_place_kv_pairs,
        shared_kv_buffers: HashMap::new(),
        private_host_funding,
        output_names,
    })
}

/// Explicit source, placement and allocation domains for one admitted graph.
pub(crate) struct NativeProposerGraphLoad<'a> {
    pub(crate) onnx_load_limits: &'a onnx_runtime_loader::OnnxLoadLimits,
    pub(crate) component_name: &'a str,
    pub(crate) path: &'a Path,
    pub(crate) package_root: &'a Path,
    pub(crate) graph_weights: &'a crate::keyed_weights::GraphWeightFiles,
    pub(crate) device: &'a NativeDecodeDevice,
    pub(crate) resources: onnx_runtime_ep_cpu::CpuMemoryResources,
    pub(crate) mapping_admission:
        Option<Arc<dyn onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission>>,
    pub(crate) portable_files: bool,
}

/// One admitted native proposer graph. Decode/KV state belongs to each proposer;
/// the shared executor serializes access to its workspace caches.
pub(crate) struct NativeProposerGraph {
    components: std::sync::Mutex<NativeProposerPhysical>,
    initial_state: std::sync::OnceLock<NativeGraphExecutionState>,
    io: onnx_genai_model_io::GraphIoMetadata,
    component_name: String,
    cuda_ordinal: Option<u32>,
    portable_identity: Option<[u8; 32]>,
}
struct NativeProposerPhysical {
    components: NativeComponentSet,
    at_declared_initial: bool,
    completed_executions: u64,
    // Last: live kernels and component owners drop before imported metadata grants.
    portable_funding: Option<Arc<execution_state::GraphPortableFunding>>,
}
impl std::ops::Deref for NativeProposerPhysical {
    type Target = NativeComponentSet;
    fn deref(&self) -> &Self::Target {
        &self.components
    }
}
impl std::ops::DerefMut for NativeProposerPhysical {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.components
    }
}
impl NativeProposerGraph {
    /// MTP proposals own immutable cache/carry boundaries. Lending the already
    /// copied Host inputs for one synchronous invocation avoids retaining a
    /// failed branch's unrelated owned input-slot growth in the executor.
    pub(crate) fn bind_scoped_host_inputs(&self) -> anyhow::Result<()> {
        let mut physical = self.locked_components()?;
        if physical.cuda_ordinal().is_some() {
            return Ok(());
        }
        let scope = physical.semantic_payload_scope()?.clone();
        for component in physical.components.components.values_mut() {
            match &component.host_input_lifetime {
                NativeHostInputBinding::Ordinary => {
                    component.host_input_lifetime = NativeHostInputBinding::Scoped(scope.clone())
                }
                NativeHostInputBinding::Scoped(existing) => anyhow::ensure!(
                    existing.same_scope(&scope),
                    "Native proposer input lifetime has a different Host/process authority; retain its original bound scope instead of rebinding"
                ),
            }
        }
        Ok(())
    }
    pub(crate) fn require_cpu_snapshot_outputs(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.cuda_ordinal.is_none(),
            "Native EAGLE complete cache ownership requires the CPU graph's copying input bridge and detached Host outputs; select the explicit CPU profile until an equally owned device cache participant is admitted"
        );
        Ok(())
    }

    pub(crate) fn load(load: NativeProposerGraphLoad<'_>) -> anyhow::Result<Arc<Self>> {
        let NativeProposerGraphLoad {
            onnx_load_limits,
            component_name,
            path,
            package_root,
            graph_weights,
            device,
            resources,
            mapping_admission,
            portable_files,
        } = load;
        let mut components = NativeComponentSet::load(
            crate::pipeline::native_component::NativeComponentSources::Files {
                models: &BTreeMap::from([(component_name.into(), path.to_owned())]),
                weights: graph_weights,
            },
            device,
            resources,
            mapping_admission,
            onnx_load_limits,
        )?;
        let compiled = &components
            .components
            .get(component_name)
            .context("Native proposer graph head session was not admitted; reload the head graph")?
            .session;
        let convert = |ports: &[onnx_runtime_session::IoMeta]| -> anyhow::Result<Vec<onnx_genai_model_io::TensorInfo>> {
            ports.iter().map(|port| Ok(onnx_genai_model_io::TensorInfo {
                name: port.name.clone(),
                dtype: workflow_output_dtype(component_name, &port.name, port.dtype)?,
                shape: port.shape.iter().map(|dim| match dim {
                    onnx_runtime_ir::Dim::Static(n) => i64::try_from(*n).with_context(|| format!("Native proposer graph port '{}' has a dimension beyond i64; reduce the graph dimension", port.name)),
                    onnx_runtime_ir::Dim::Symbolic(_) => Ok(-1),
                }).collect::<anyhow::Result<_>>()?,
            })).collect()
        };
        let io = onnx_genai_model_io::GraphIoMetadata::new(
            convert(compiled.inputs())?,
            convert(compiled.outputs())?,
        );
        // Fix the actual head graph and external/keyed artifacts at load, never
        // re-read mutable package paths when exporting an execution boundary.
        let portable_identity = if portable_files {
            use sha2::{Digest, Sha256};
            let mut hash = Sha256::new();
            crate::state_identity::part(
                &mut hash,
                b"nxrt.native-proposer-graph-state.v1/model-precision",
            );
            crate::state_identity::hash_model_artifacts(
                &mut hash,
                path,
                package_root,
                compiled.graph(),
                graph_weights,
            onnx_load_limits)
            .context(
                "fix Native proposer graph portable identity from its loaded graph and weight artifacts",
            )?;
            Some(hash.finalize().into())
        } else {
            None
        };
        components.portable_identity = portable_identity;
        Ok(Arc::new(Self {
            portable_identity,
            component_name: component_name.into(),
            cuda_ordinal: components.cuda_ordinal(),
            components: std::sync::Mutex::new(NativeProposerPhysical {
                components,
                at_declared_initial: true,
                completed_executions: 0,
                portable_funding: None,
            }),
            initial_state: std::sync::OnceLock::new(),
            io,
        }))
    }
    fn locked_components(
        &self,
    ) -> anyhow::Result<std::sync::MutexGuard<'_, NativeProposerPhysical>> {
        self.components.lock().map_err(|_| anyhow::anyhow!(
            "Native proposer graph component lock was poisoned; reload the owning model before snapshot or generation"
        ))
    }

    /// Bind the actual Engine books and preserve one funded, immutable declared
    /// initial boundary. In particular, stateless heads need no per-turn cache
    /// allocation merely to prove their empty semantic inventory.
    pub(crate) fn bind_semantic_payload_scope(
        &self,
        scope: crate::ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        let mut components = self.locked_components()?;
        components.bind_semantic_payload_scope(scope)?;
        if components.semantic_owners.enabled {
            let initial = components.initial_execution_state()?;
            self.initial_state.set(initial).map_err(|_| anyhow::anyhow!(
                "Native proposer graph initial boundary is already bound; retain the original provider and Host authority instead of rebinding this head"
            ))?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn assert_semantic_host_authority(
        &self,
        memory: &dyn onnx_runtime_memory_governor::MemoryGovernor,
    ) -> anyhow::Result<()> {
        let components = self.locked_components()?;
        let actual = components
            .semantic_payload_scope()?
            .memory_governor()
            .authority_id(onnx_runtime_memory_api::Tier::Host);
        let expected = memory.authority_id(onnx_runtime_memory_api::Tier::Host);
        anyhow::ensure!(
            actual == expected,
            "MTP semantic participant uses Host authority {actual:?}, but pressure is applied to {expected:?}; use the actual allocation domain"
        );
        Ok(())
    }

    pub(crate) fn poison_execution_state(&self, reason: String) -> anyhow::Result<()> {
        let mut physical = self.locked_components()?;
        physical.at_declared_initial = false;
        physical.semantic_owners.poisoned = Some(reason);
        Ok(())
    }

    pub(crate) fn supports_execution_state(&self) -> bool {
        self.initial_state.get().is_some()
    }

    pub(crate) fn has_semantic_execution_state(&self) -> anyhow::Result<bool> {
        self.locked_components()?.has_semantic_execution_state()
    }

    pub(crate) fn initial_execution_state(&self) -> anyhow::Result<NativeGraphExecutionState> {
        self.initial_state.get().cloned().context(
            "Native proposer graph has no admitted complete Host initial boundary; select a supported provider and bind the owning Engine allocation scope before restoring a logical proposer"
        )
    }

    pub(crate) fn capture_execution_state(&self) -> anyhow::Result<NativeGraphExecutionState> {
        let mut components = self.locked_components()?;
        components.require_execution_boundary()?;
        if components.portable_funding.is_none()
            && (components.at_declared_initial || !components.has_semantic_execution_state()?)
        {
            self.initial_execution_state()
        } else {
            let funding = components.portable_funding.clone();
            let mut saved = components.capture_execution_state()?;
            saved.retain_portable_funding(funding)?;
            Ok(saved)
        }
    }

    pub(crate) fn validate_execution_state(
        &self,
        state: &NativeGraphExecutionState,
    ) -> anyhow::Result<()> {
        self.locked_components()?.validate_execution_state(state)
    }

    pub(crate) fn restore_execution_state(
        &self,
        state: &NativeGraphExecutionState,
    ) -> anyhow::Result<()> {
        let mut physical = self.locked_components()?;
        physical.at_declared_initial = false;
        physical.restore_execution_state(state)?;
        physical.portable_funding = state.portable_funding();
        physical.at_declared_initial = self
            .initial_state
            .get()
            .is_some_and(|initial| initial.shares_execution_boundary(state));
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn visit_primary_managed_buffers(
        &self,
        mut visitor: impl FnMut(&str, onnx_runtime_session::SessionBufferAllocation<'_>),
    ) -> anyhow::Result<()> {
        let physical = self.locked_components()?;
        for (component, native) in &physical.components.components {
            native
                .session
                .visit_primary_managed_buffers(|row| visitor(component, row));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn completed_executions(&self) -> anyhow::Result<u64> {
        Ok(self.locked_components()?.completed_executions)
    }

    pub(crate) fn semantic_allocation_scope(
        &self,
    ) -> anyhow::Result<crate::ProcessorAllocationScope> {
        Ok(self.locked_components()?.semantic_payload_scope()?.clone())
    }

    pub(crate) fn executor(
        self: &Arc<Self>,
    ) -> Box<dyn onnx_genai_model_io::interop::ProposerGraphExecution> {
        Box::new(NativeProposerExecution {
            head: Arc::clone(self),
        })
    }
}
struct NativeProposerExecution {
    head: Arc<NativeProposerGraph>,
}
impl onnx_genai_model_io::GraphIo for NativeProposerExecution {
    fn inputs(&self) -> &[onnx_genai_model_io::TensorInfo] {
        onnx_genai_model_io::GraphIo::inputs(&self.head.io)
    }
    fn outputs(&self) -> &[onnx_genai_model_io::TensorInfo] {
        onnx_genai_model_io::GraphIo::outputs(&self.head.io)
    }
    fn input_names(&self) -> &[String] {
        onnx_genai_model_io::GraphIo::input_names(&self.head.io)
    }
    fn output_names(&self) -> &[String] {
        onnx_genai_model_io::GraphIo::output_names(&self.head.io)
    }
}
fn proposer_backend_error(
    component: &str,
    operation: &str,
    error: anyhow::Error,
) -> onnx_genai_model_io::ModelIoError {
    onnx_genai_model_io::ModelIoError::BackendExecution {
        backend: "Native",
        operation: format!("proposer component '{component}' {operation}"),
        source: error.into_boxed_dyn_error(),
    }
}
impl onnx_genai_model_io::interop::ProposerGraphExecution for NativeProposerExecution {
    fn run(&mut self, inputs: &[(&str, &Value)]) -> onnx_genai_model_io::Result<Vec<Value>> {
        use onnx_genai_model_io::GraphIo;
        let component = &self.head.component_name;
        let mut components = self.head.components.lock().map_err(|_| {
            onnx_genai_model_io::ModelIoError::InvalidArgument(format!(
                "Native component '{component}' workspace lock was poisoned; rebuild its head session"
            ))
        })?;
        if let Some(reason) = &components.semantic_owners.poisoned {
            return Err(onnx_genai_model_io::ModelIoError::InvalidArgument(format!(
                "Native component '{component}' physical state is poisoned after rollback failure: {reason}; reload the model before executing another proposal"
            )));
        }
        components.at_declared_initial = false;
        let next_execution = components.completed_executions.checked_add(1)
            .ok_or_else(|| proposer_backend_error(component, "execute graph", anyhow::anyhow!("Native proposer graph execution counter exhausted; reload the head before another proposal")))?;
        let produced = components
            .run_component(
                component,
                inputs,
                &BTreeMap::new(),
                &BTreeMap::new(),
                None,
                NativeHostInvocationStorage::PrivateScratch,
            )
            .map_err(|error| proposer_backend_error(component, "execute graph", error))?;
        components.completed_executions = next_execution;
        let mut by_name: HashMap<_, _> = produced.into_iter().collect();
        self.output_names().iter().map(|name| by_name.remove(name).ok_or_else(|| onnx_genai_model_io::ModelIoError::InvalidArgument(format!("Native component '{component}' did not produce declared output '{name}'; repair the graph output mapping")))).collect()
    }
    fn materialize_f32_on_host(&self, value: &Value) -> onnx_genai_model_io::Result<Vec<f32>> {
        let component = &self.head.component_name;
        if value.is_host_resident().map_err(|error| {
            proposer_backend_error(
                component,
                "inspect hidden/state tensor residency",
                error.into(),
            )
        })? {
            return value.to_vec_f32_lossy().map_err(|error| {
                proposer_backend_error(
                    component,
                    "materialize Host hidden/state vector",
                    error.into(),
                )
            });
        }
        #[cfg(feature = "native-cuda")]
        if let Some(ordinal) = self.head.cuda_ordinal {
            let device = i32::try_from(ordinal).map_err(|_| {
                onnx_genai_model_io::ModelIoError::InvalidArgument(format!(
                    "Native component '{component}' CUDA ordinal {ordinal} exceeds i32; select a valid device"
                ))
            })?;
            return value
                .to_host_from_cuda(device)
                .and_then(|host| host.to_vec_f32_lossy())
                .map_err(|error| {
                    proposer_backend_error(
                        component,
                        "transfer CUDA hidden/state vector to Host",
                        error.into(),
                    )
                });
        }
        Err(onnx_genai_model_io::ModelIoError::InvalidArgument(format!(
            "Native component '{component}' requested a Host hidden/state vector from a device tensor on {:?}, but no matching host-transfer adapter is available; use its declared native device",
            self.head.cuda_ordinal
        )))
    }
}

impl NativeProposerGraph {
    pub(crate) fn require_portable_execution_state(&self) -> anyhow::Result<()> {
        self.locked_components()?.require_portable_provider()
    }
    pub(crate) fn portable_artifact_identity(&self) -> Option<[u8; 32]> {
        self.portable_identity
    }
    pub(crate) fn read_owned_host_tensor(
        &self,
        dtype: onnx_genai_model_io::DataType,
        shape: Vec<usize>,
        reader: &mut impl std::io::Read,
        publication: crate::native_file_publication::NativeFileReadLease,
    ) -> anyhow::Result<Value> {
        anyhow::ensure!(
            self.cuda_ordinal.is_none(),
            "Native complete Eagle cache import requires its admitted CPU Host allocator; load a supported provider before restoring this frame"
        );
        let (allocator, scope) = {
            let physical = self.locked_components()?;
            let allocator = physical.components.components.values().next()
                .context("Native proposer graph has no actual component allocator; reload the complete graph")?
                .host_allocator.clone();
            (allocator, physical.semantic_payload_scope()?.clone())
        };
        publication.verify_scope(&scope)?;
        let tensor = allocator.fill(dtype, shape, |bytes| {
            reader.read_exact(bytes).map_err(|error| Box::new(error) as Box<dyn std::error::Error + Send + Sync>)
        }).context("read the exact Native Eagle cache tensor through its original governed Host allocator; restore an intact frame or release Host headroom")?;
        native_tensor_to_value_inner("eagle_head", "portable_cache", tensor, Some(publication))
    }
}

impl NativeComponentSet {
    pub(crate) fn prepare_program_sources(
        &self,
        names: &std::collections::BTreeSet<String>,
    ) -> anyhow::Result<NativeProgramSources> {
        let mut graphs = BTreeMap::new();
        for name in names {
            if let Some(component) = self.components.get(name) {
                graphs.insert(
                    name.clone(),
                    NativeBoundComponentGraph {
                        graph: component.session.graph().clone(),
                        weights: Arc::clone(component.session.initializer_store()),
                        compiled_provider: component.compiled_provider.clone(),
                        shared_kv_allocator: component.shared_kv_allocator.clone(),
                    },
                );
            }
        }
        Ok(NativeProgramSources {
            graphs,
            reload: self.reload.clone(),
            scope: self.semantic_payload_scope.clone(),
        })
    }
    pub(crate) fn loaded_graph_io(
        &self,
    ) -> anyhow::Result<BTreeMap<String, onnx_genai_model_io::GraphIoMetadata>> {
        self.components
            .iter()
            .map(|(name, component)| {
                Ok((
                    name.clone(),
                    onnx_genai_model_io::graph_io_from_ir(component.session.graph())?,
                ))
            })
            .collect()
    }
    #[cfg(test)]
    pub(crate) fn shares_program_weights(&self, other: &Self, name: &str) -> bool {
        match (self.components.get(name), other.components.get(name)) {
            (Some(a), Some(b)) => {
                Arc::ptr_eq(a.session.initializer_store(), b.session.initializer_store())
            }
            _ => false,
        }
    }
}

/// Cold owned sources: release the originating Set's RefCell borrow BEFORE
/// provider factories/allocators can reenter while constructing new executors.
pub(crate) struct NativeProgramSources {
    graphs: BTreeMap<String, NativeBoundComponentGraph>,
    reload: crate::native_model_source::NativeExecutorContext,
    scope: Option<crate::ProcessorAllocationScope>,
}
impl NativeProgramSources {
    pub(crate) fn include(&mut self, other: Self) -> anyhow::Result<()> {
        for (name, graph) in other.graphs {
            anyhow::ensure!(
                !self.graphs.contains_key(&name),
                "hosted workflow source '{name}' is declared twice; keep one actual executor per component"
            );
            self.graphs.insert(name, graph);
        }
        Ok(())
    }

    pub(crate) fn build(self) -> anyhow::Result<NativeComponentSet> {
        let mut sibling = NativeComponentSet::load(
            NativeComponentSources::BoundGraphs(&self.graphs),
            &self.reload.device,
            self.reload.cpu_resources,
            None,
            &self.reload.limits,
        )?;
        if let Some(scope) = self.scope {
            sibling.bind_semantic_payload_scope(scope)?;
        }
        Ok(sibling)
    }
}

impl NativeProgramSources {
    pub(crate) fn from_loaded_session(
        name: &str,
        session: &InferenceSession,
        reload: crate::native_model_source::NativeExecutorContext,
        scope: Option<crate::ProcessorAllocationScope>,
    ) -> Self {
        Self {
            graphs: BTreeMap::from([(
                name.to_owned(),
                NativeBoundComponentGraph {
                    graph: session.graph().clone(),
                    weights: Arc::clone(session.initializer_store()),
                    compiled_provider: None,
                    shared_kv_allocator: None,
                },
            )]),
            reload,
            scope,
        }
    }
    pub(crate) fn subset(&self, names: &std::collections::BTreeSet<String>) -> Self {
        Self {
            graphs: self
                .graphs
                .iter()
                .filter(|(name, _)| names.contains(*name))
                .map(|(name, model)| {
                    (
                        name.clone(),
                        NativeBoundComponentGraph {
                            graph: model.graph.clone(),
                            weights: Arc::clone(&model.weights),
                            compiled_provider: model.compiled_provider.clone(),
                            shared_kv_allocator: model.shared_kv_allocator.clone(),
                        },
                    )
                })
                .collect(),
            reload: self.reload.clone(),
            scope: self.scope.clone(),
        }
    }
    #[cfg(test)]
    pub(crate) fn shares_loaded_weights(&self, set: &NativeComponentSet, name: &str) -> bool {
        match (self.graphs.get(name), set.components.get(name)) {
            (Some(source), Some(component)) => {
                Arc::ptr_eq(&source.weights, component.session.initializer_store())
            }
            _ => false,
        }
    }
    pub(crate) fn contains(&self, name: &str) -> bool {
        self.graphs.contains_key(name)
    }
}

#[cfg(test)]
mod mtp_execution_tests {
    use super::*;
    use onnx_genai_ort::{
        Environment, MtpDecodeOptions, MtpDecodeSession, Session, SessionOptions,
    };

    #[test]
    fn native_managed_private_graph_uses_actual_host_funding_without_snapshot_service()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor;
        let root = tempfile::tempdir()?;
        let path = root.path().join("managed.onnx.textproto");
        std::fs::write(
            &path,
            r#"
            ir_version: 10
            opset_import { domain: "" version: 13 }
            graph {
                name: "actual-managed-host-graph"
                node { input: "x" output: "y" op_type: "Relu" }
                input { name: "x" type { tensor_type { elem_type: 1 shape { dim { dim_param: "n" } } } } }
                output { name: "y" type { tensor_type { elem_type: 1 shape { dim { dim_param: "n" } } } } }
            }
        "#,
        )?;
        let governor = crate::engine::EngineResourceGovernor::new(
            crate::ResourceLimits {
                host_ram_limit: crate::ResourceLimit::Bytes(16 * 1024 * 1024),
                vram_limit: crate::ResourceLimit::Bytes(1024),
                ..Default::default()
            },
            false,
            onnx_genai_scheduler::ModelKvConfig::known(1, 1),
            0,
        )?;
        let books = governor.memory().clone();
        let manager = governor.process_memory_manager();
        let memory =
            onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, Arc::new(books.clone()))?;
        let head = NativeProposerGraph::load(NativeProposerGraphLoad {
            onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
            component_name: "managed_head",
            path: &path,
            package_root: root.path(),
            graph_weights: &crate::keyed_weights::GraphWeightFiles::default(),
            device: &NativeDecodeDevice::Cpu,
            resources: governor
                .cpu_memory_resources(onnx_runtime_ep_cpu::CpuCacheRetention::new(false))
                .with_buffer_memory(memory.clone())?,
            mapping_admission: None,
            portable_files: false,
        })?;
        {
            let physical = head.locked_components()?;
            assert!(
                physical.semantic_payload_scope.is_none(),
                "this direct graph never bound a snapshot service"
            );
            assert!(
                physical.components.components["managed_head"]
                    .private_host_funding
                    .is_some()
            );
        }
        let baseline = (books.used(Tier::Host), manager.process_used(Tier::Host));
        let input = Value::from_f32_slice_as(&[-2., 3.], &[2], DataType::Float32)?;
        let mut execution = head.executor();
        let outputs = execution.run(&[("x", &input)])?;
        assert_eq!(outputs[0].to_vec_f32_lossy()?, [0., 3.]);
        assert_eq!(head.completed_executions()?, 1);
        drop(outputs);
        assert_eq!(
            (books.used(Tier::Host), manager.process_used(Tier::Host)),
            baseline,
            "completed private working storage cannot retain new governed owners"
        );
        assert_eq!(memory.retained_bytes(), 0);
        Ok(())
    }

    #[test]
    fn native_mtp_graph_failure_names_actual_component_and_preserves_cause() -> anyhow::Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-qwen35-mtp/model.onnx.textproto");
        let head = NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
            onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
            component_name: "mtp_head",
            path: &path,
            package_root: path
                .parent()
                .context("MTP diagnostic fixture package root")?,
            graph_weights: &crate::keyed_weights::GraphWeightFiles::default(),
            device: &NativeDecodeDevice::Cpu,
            resources: onnx_runtime_ep_cpu::CpuMemoryResources::default(),
            mapping_admission: None,
            portable_files: false,
        })?;
        let mut execution = head.executor();
        let error = execution
            .run(&[])
            .err()
            .expect("actual MTP graph requires its declared inputs");
        let error = anyhow::Error::new(error);
        let message = format!("{error:#}");
        assert!(error.to_string().contains("mtp_head"), "{message}");
        assert!(!message.contains("eagle_head"), "{message}");
        assert!(
            error.chain().any(|cause| cause
                .downcast_ref::<onnx_runtime_session::SessionError>()
                .is_some()),
            "original Session cause must survive: {message}"
        );
        Ok(())
    }

    #[test]
    fn native_mtp_head_mapping_admits_before_load_and_survives_head_handle_drop()
    -> anyhow::Result<()> {
        use onnx_runtime_loader::proto::onnx;
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor;
        use prost::Message;
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-qwen35-mtp/model.onnx.textproto");
        let root = tempfile::tempdir()?;
        let mut model = onnx::ModelProto::decode(
            onnx_runtime_loader::read_model_binary(
                &source,
                &onnx_runtime_loader::OnnxLoadLimits::default(),
            )?
            .as_slice(),
        )?;
        let tensor = model
            .graph
            .as_mut()
            .context("MTP fixture graph")?
            .initializer
            .iter_mut()
            .find(|tensor| {
                tensor.data_type == 1 && !tensor.raw_data.is_empty() && !tensor.dims.is_empty()
            })
            .context("MTP fixture float initializer")?;
        let mut payload = std::mem::take(&mut tensor.raw_data);
        let referenced = payload.len();
        payload.extend_from_slice(&[0_u8; 31]);
        let mapped = u64::try_from(payload.len())?;
        tensor.data_location = onnx::tensor_proto::DataLocation::External as i32;
        tensor.external_data = [
            ("location", "head.weights.bin".to_string()),
            ("offset", "0".to_string()),
            ("length", referenced.to_string()),
        ]
        .into_iter()
        .map(|(key, value)| onnx::StringStringEntryProto {
            key: key.into(),
            value,
        })
        .collect();
        let path = root.path().join("head.onnx");
        std::fs::write(root.path().join("head.weights.bin"), payload)?;
        std::fs::write(&path, model.encode_to_vec())?;
        let governor = crate::engine::EngineResourceGovernor::new(
            crate::ResourceLimits {
                host_ram_limit: crate::ResourceLimit::Bytes(16 * 1024 * 1024),
                vram_limit: crate::ResourceLimit::Bytes(1024),
                ..Default::default()
            },
            false,
            onnx_genai_scheduler::ModelKvConfig::known(1, 1),
            0,
        )?;
        let books = governor.memory().clone();
        let manager = governor.process_memory_manager();
        let resources =
            governor.cpu_memory_resources(onnx_runtime_ep_cpu::CpuCacheRetention::new(false));
        let admission = governor.mapping_admission();
        manager.set_process_limit(Tier::Host, mapped - 1)?;
        let failure = match NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
            onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
            component_name: "mtp_head",
            path: &path,
            package_root: path.parent().context("fixture graph package root")?,
            graph_weights: &crate::keyed_weights::GraphWeightFiles::default(),
            device: &NativeDecodeDevice::Cpu,
            resources: resources.clone(),
            mapping_admission: Some(Arc::clone(&admission)),
            portable_files: false,
        }) {
            Ok(_) => {
                anyhow::bail!("MTP head mapping must pay its full backing capacity before load")
            }
            Err(error) => error,
        };
        assert!(
            failure.chain().any(|cause| matches!(
                cause.downcast_ref::<onnx_runtime_session::SessionError>(),
                Some(onnx_runtime_session::SessionError::Load(
                    onnx_runtime_loader::LoaderError::ExternalMappingAdmission { .. }
                ))
            )),
            "{failure:#}"
        );
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot()?.external_capacities.is_empty());
        manager.set_process_limit(Tier::Host, 16 * 1024 * 1024)?;
        let head = NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
            onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
            component_name: "mtp_head",
            path: &path,
            package_root: path.parent().context("fixture graph package root")?,
            graph_weights: &crate::keyed_weights::GraphWeightFiles::default(),
            device: &NativeDecodeDevice::Cpu,
            resources,
            mapping_admission: Some(admission),
            portable_files: false,
        })?;
        let weak = Arc::downgrade(&head);
        let mut native =
            MtpDecodeSession::from_executor(head.executor(), MtpDecodeOptions::default())?;
        let reference_head = NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),component_name:"mtp_head",path:&source,package_root:source.parent().context("fixture graph package root")?,graph_weights:&crate::keyed_weights::GraphWeightFiles::default(),device:&NativeDecodeDevice::Cpu,resources:// Compare storage policies under the same numerical execution
            // policy: retained prepacking may select a different GEMM route.
            onnx_runtime_ep_cpu::CpuMemoryResources::default()
                .with_cache_retention(onnx_runtime_ep_cpu::CpuCacheRetention::new(false)),mapping_admission:None,portable_files:false})?;
        let mut reference = MtpDecodeSession::from_executor(
            reference_head.executor(),
            MtpDecodeOptions::default(),
        )?;
        drop(head);
        drop(governor);
        assert!(
            weak.upgrade().is_some(),
            "real executor must retain the admitted head"
        );
        let snapshot = manager.snapshot()?;
        assert_eq!(snapshot.external_capacities.len(), 1);
        assert_eq!(
            snapshot.external_capacities[0].bytes, mapped,
            "unreferenced tail still occupies admitted mapped capacity"
        );
        assert!(books.used(Tier::Host) >= mapped);
        let h = native.signature().hidden_size;
        assert!(h > 0);
        let mut states = [vec![0.1; h], vec![0.1; h]];
        for position in 0..3 {
            let expected = reference.step_with_state(&vec![0.25; h], &states[0], position)?;
            let actual = native.step_with_state(&vec![0.25; h], &states[1], position)?;
            assert_eq!(actual.hidden.len(), h);
            assert!(actual.hidden.iter().all(|value| value.is_finite()));
            assert_eq!(
                actual.hidden, expected.hidden,
                "external mapping must preserve actual head execution at {position}"
            );
            assert_eq!(actual.state, expected.state);
            states = [expected.state, actual.state];
        }
        drop(native);
        assert!(weak.upgrade().is_none());
        assert!(manager.snapshot()?.external_capacities.is_empty());
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        Ok(())
    }

    #[test]
    fn keyed_containers_execute_mtp_head_graphs() -> anyhow::Result<()> {
        use prost::Message;
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-qwen35-mtp/model.onnx.textproto");
        for format in ["gguf", "safetensors"] {
            let root = tempfile::tempdir()?;
            let mut model = onnx_runtime_loader::proto::onnx::ModelProto::decode(
                onnx_runtime_loader::read_model_binary(
                    &source,
                    &onnx_runtime_loader::OnnxLoadLimits::default(),
                )?
                .as_slice(),
            )?;
            let tensor = model
                .graph
                .as_mut()
                .context("MTP fixture graph")?
                .initializer
                .iter_mut()
                .find(|tensor| {
                    tensor.data_type == 1 && !tensor.raw_data.is_empty() && !tensor.dims.is_empty()
                })
                .context("MTP fixture float weight")?;
            let (bytes, _) =
                crate::keyed_weights_tests::container(format, &tensor.dims, &tensor.raw_data);
            let name = tensor.name.clone();
            tensor.raw_data.clear();
            tensor.data_location =
                onnx_runtime_loader::proto::onnx::tensor_proto::DataLocation::External as i32;
            let path = root.path().join("head.onnx");
            std::fs::write(&path, model.encode_to_vec())?;
            let file = format!("weights.{format}");
            std::fs::write(root.path().join(&file), bytes)?;
            let metadata = onnx_genai_metadata::parse_metadata_json(&serde_json::json!({
                "schema_version":"v1.17", "graph_weights":{"head.onnx":[{
                    "path":file,"format":format,"renames":{"container.parameter":name}
                }]}
            }))?;
            let weights = crate::keyed_weights::GraphWeightFiles::resolve(root.path(), &metadata)?;
            let mut sessions = Vec::new();
            for (path, bindings) in [
                (&source, crate::keyed_weights::GraphWeightFiles::default()),
                (&path, weights),
            ] {
                let head = NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
                    onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
                    component_name: "mtp_head",
                    path,
                    package_root: path.parent().context("fixture graph package root")?,
                    graph_weights: &bindings,
                    device: &NativeDecodeDevice::Cpu,
                    resources: onnx_runtime_ep_cpu::CpuMemoryResources::default(),
                    mapping_admission: None,
                    portable_files: false,
                })?;
                sessions.push(MtpDecodeSession::from_executor(
                    head.executor(),
                    MtpDecodeOptions::default(),
                )?);
            }
            let h = sessions[0].signature().hidden_size;
            let mut states = [vec![0.1; h], vec![0.1; h]];
            for position in 0..3 {
                let expected = sessions[0].step_with_state(&vec![0.25; h], &states[0], position)?;
                let actual = sessions[1].step_with_state(&vec![0.25; h], &states[1], position)?;
                assert_eq!(
                    actual.hidden, expected.hidden,
                    "{format}: hidden at {position}"
                );
                assert_eq!(
                    actual.state, expected.state,
                    "{format}: state at {position}"
                );
                states = [expected.state, actual.state];
            }
        }
        Ok(())
    }

    #[test]
    fn native_mtp_head_matches_reference_and_runs_without_ort() -> anyhow::Result<()> {
        const CHILD: &str = "NXRT_NATIVE_MTP_HEAD_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "pipeline::native_component::mtp_execution_tests::native_mtp_head_matches_reference_and_runs_without_ort", "--nocapture"])
                .env(CHILD, "1").env("ONNX_GENAI_ORT_LIB", "/missing/nxrt-native-mtp-head/onnxruntime")
                .output()?;
            anyhow::ensure!(
                output.status.success(),
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            anyhow::ensure!(
                String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "missing-library subprocess did not select its MTP test"
            );
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        for (path, options) in [
            (
                root.join("../../tests/fixtures/tiny-qwen35-mtp/model.onnx.textproto"),
                MtpDecodeOptions::default(),
            ),
            (
                root.join("tests/fixtures/tiny-hc-mtp/model.onnx.textproto"),
                MtpDecodeOptions {
                    hc_mult: 2,
                    hidden_state_rank4: true,
                    state_output: Some("mtp_state".into()),
                    ..Default::default()
                },
            ),
            (
                root.join("tests/fixtures/tiny-growing-mtp/model.onnx.textproto"),
                MtpDecodeOptions {
                    kv_mode: onnx_genai_ort::MtpDraftKvMode::GrowCache,
                    ..Default::default()
                },
            ),
        ] {
            let head = NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
                onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
                component_name: "mtp_head",
                path: &path,
                package_root: path.parent().context("fixture graph package root")?,
                graph_weights: &crate::keyed_weights::GraphWeightFiles::default(),
                device: &NativeDecodeDevice::Cpu,
                resources: onnx_runtime_ep_cpu::CpuMemoryResources::default(),
                mapping_admission: None,
                portable_files: false,
            })?;
            let mut native = MtpDecodeSession::from_executor(head.executor(), options.clone())?;
            let h = native.signature().hidden_size;
            let mut state = vec![0.1; h * options.hc_mult];
            let embeds = vec![0.25; h];
            let environment = if std::env::var_os(CHILD).is_none() {
                Some(Environment::new("mtp-native-reference-test")?)
            } else {
                None
            };
            let mut reference = None;
            let mut reference_state = state.clone();
            if let Some(environment) = &environment {
                let session = Arc::new(Session::new(
                    environment,
                    &path,
                    SessionOptions::default().with_intra_op_threads(1),
                )?);
                reference = Some(MtpDecodeSession::new_owned(session, options.clone())?);
            }
            for position in 0..3 {
                let actual = native.step_with_state(&embeds, &state, position)?;
                anyhow::ensure!(
                    actual.hidden.len() == h && actual.hidden.iter().all(|n| n.is_finite()),
                    "native MTP hidden output is not a finite width-{h} vector"
                );
                if let Some(reference) = &mut reference {
                    let expected =
                        reference.step_with_state(&embeds, &reference_state, position)?;
                    for (a, b) in actual.hidden.iter().zip(&expected.hidden) {
                        anyhow::ensure!(
                            (a - b).abs() <= 1e-4,
                            "native MTP/reference mismatch at step {position}: {a} vs {b}"
                        );
                    }
                    anyhow::ensure!(
                        actual.state.len() == expected.state.len(),
                        "native MTP recurrent state width differs from reference"
                    );
                    for (a, b) in actual.state.iter().zip(&expected.state) {
                        anyhow::ensure!(
                            (a - b).abs() <= 1e-4,
                            "native MTP recurrent state mismatch at step {position}: {a} vs {b}"
                        );
                    }
                    reference_state = expected.state;
                }
                state = actual.state;
            }
            let count = head
                .components
                .lock()
                .map_err(|_| anyhow::anyhow!("native MTP test workspace poisoned"))?
                .run_count();
            anyhow::ensure!(
                count == 3,
                "expected three actual native head graph runs, got {count}"
            );
            if options.kv_mode == onnx_genai_ort::MtpDraftKvMode::GrowCache {
                anyhow::ensure!(native.past_len() == 3, "native MTP cache did not grow");
                native.rewind(2)?;
                anyhow::ensure!(
                    native.past_len() == 2,
                    "native MTP rewind did not retain prefix"
                );
                let replay = native.step_with_state(&embeds, &state, 2)?;
                anyhow::ensure!(
                    replay.hidden.len() == h,
                    "native MTP replay lost hidden output"
                );
                native.reset();
                anyhow::ensure!(native.past_len() == 0, "native MTP reset retained cache");
            }
        }
        Ok(())
    }

    #[test]
    fn native_mtp_engine_uses_declared_head_without_ort() -> anyhow::Result<()> {
        const CHILD: &str = "NXRT_NATIVE_MTP_ENGINE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "pipeline::native_component::mtp_execution_tests::native_mtp_engine_uses_declared_head_without_ort", "--nocapture"])
                .env(CHILD, "1").env_remove("ONNX_GENAI_BACKEND").env("ONNX_GENAI_ORT_LIB", "/missing/nxrt-native-mtp-engine/onnxruntime")
                .output()?;
            anyhow::ensure!(
                output.status.success(),
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            anyhow::ensure!(
                String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "missing-library subprocess did not select its MTP engine test"
            );
            return Ok(());
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full");
        let metadata = onnx_genai_metadata::load_metadata(&root.join("inference_metadata.yaml"))?;
        let resolved = crate::config::ResolvedMtpConfig::from_canonical_metadata(
            &metadata,
            &root,
            metadata.model.as_ref().unwrap().vocab_size.unwrap(),
            3,
        )?;
        let mut engine = crate::Engine::from_dir(
            &root,
            crate::EngineConfig {
                speculative_mode: crate::SpeculativeMode::Mtp(resolved.public_config),
                num_speculative_tokens: 3,
                ..Default::default()
            },
        )?;
        anyhow::ensure!(
            engine._environment.is_none(),
            "Native MTP created an ORT environment"
        );
        let request = crate::GenerateRequest {
            prompt: crate::GeneratePrompt::TokenIds(vec![2, 5]),
            options: crate::GenerateOptions {
                greedy: true,
                max_new_tokens: 6,
                stop_on_eos: false,
                ..Default::default()
            },
        };
        let progress = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = progress.clone();
        let control = crate::GenerationControl::new().with_prompt_progress(move |update| {
            sink.lock().unwrap().push(update);
            Ok(())
        });
        let mut tokens = Vec::new();
        let result = engine.generate_with_control_callbacks(
            request.clone(),
            control,
            None,
            Some(&mut |token| {
                tokens.push(token);
                Ok(())
            }),
        )?;
        let timing = result.timings.context("Native MTP timing report")?;
        assert_eq!(timing.prompt_tokens, 2);
        assert_eq!(timing.cached_prompt_tokens, 0);
        assert_eq!(timing.generated_tokens, 6);
        assert!(!timing.prompt_elapsed.is_zero());
        assert!(!timing.generation_elapsed.is_zero());
        assert_eq!(tokens.last().unwrap().timings, result.timings);
        for (index, token) in tokens.iter().enumerate() {
            assert_eq!(token.timings.unwrap().generated_tokens, index + 1);
        }
        let progress = progress.lock().unwrap();
        assert_eq!(progress.len(), 2);
        assert_eq!(progress[0].processed, 0);
        assert_eq!(progress[1].processed, 2);
        assert_eq!(progress[1].elapsed, timing.prompt_elapsed);
        let mut baseline = crate::Engine::from_dir(&root, crate::EngineConfig::default())?;
        let ordinary = baseline.generate(request.clone())?;
        anyhow::ensure!(
            result.token_ids == ordinary.token_ids,
            "Native MTP changed greedy target tokens: {:?} vs {:?}",
            result.token_ids,
            ordinary.token_ids
        );
        anyhow::ensure!(
            result.token_ids.len() == 6,
            "Native MTP did not produce the requested token budget"
        );
        let stats = engine.last_speculative_stats();
        assert_eq!(timing.speculative, Some(stats));
        for token in &tokens {
            let snapshot = token
                .timings
                .unwrap()
                .speculative
                .expect("Native MTP counter snapshot");
            assert!(snapshot.proposed_tokens > 0);
            assert!(snapshot.accepted_tokens <= snapshot.proposed_tokens);
            assert!(snapshot.proposed_tokens <= stats.proposed_tokens);
        }
        anyhow::ensure!(
            stats.proposed_tokens > 0 && stats.verification_steps > 0,
            "Native MTP did not actually propose and verify: {stats:?}"
        );
        for boundary in [
            crate::GenerationBoundary::AfterProposer,
            crate::GenerationBoundary::AfterVerifier,
        ] {
            let authority = crate::GenerationControl::new();
            let cancel = authority.clone();
            let control = authority.with_checkpoint(move |observed| {
                if observed == boundary {
                    cancel.cancel();
                }
                Ok(())
            });
            let mut output = Vec::new();
            let error = engine
                .generate_with_control_callbacks(
                    request.clone(),
                    control,
                    None,
                    Some(&mut |token| {
                        output.push(token);
                        Ok(())
                    }),
                )
                .unwrap_err();
            assert!(
                error.downcast_ref::<crate::GenerationCancelled>().is_some(),
                "{error:#}"
            );
            assert!(output.is_empty());
            assert_eq!(
                engine.generate(request.clone())?.token_ids,
                ordinary.token_ids,
                "Native MTP retry after {boundary:?}"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod kv_policy_tests {
    use super::*;

    fn empty_set(device: NativeDecodeDevice) -> NativeComponentSet {
        NativeComponentSet {
            reload: crate::native_model_source::NativeExecutorContext {
                device: device.clone(),
                cpu_resources: Default::default(),
                limits: Default::default(),
            },
            execution_state_origin: Arc::new(()),
            portable_identity: None,
            semantic_owners: state::ComponentSemanticOwners::new(false),
            components: HashMap::new(),
            semantic_payload_scope: None,
            device_label: native_device_label(&device),
            cuda_ordinal: None,
            run_count: 0,
            device_input_bindings: 0,
            device_outputs: 0,
        }
    }

    fn workflow_with_state(
        recurrence: onnx_genai_metadata::ShapeRecurrence,
    ) -> onnx_genai_metadata::WorkflowSpec {
        let mut wf: onnx_genai_metadata::WorkflowSpec = serde_json::from_value(serde_json::json!({
            "manifest": {},
            "publication_mode": "commit_only",
            "components": {},
            "inputs": {},
            "outputs": {},
            "state": {
                "r_kv_0_k": {
                    "contract": { "dtype": "float16", "shape": [1, 8, 4096, 128] },
                    "scope": "invocation",
                    "initializer": "prefill.r_kv_0_k",
                    "recurrence": { "kind": "invariant" }
                }
            },
            "steps": []
        }))
        .unwrap();
        wf.state.get_mut("r_kv_0_k").unwrap().recurrence = recurrence;
        wf
    }

    #[test]
    fn plugin_ep_rejects_growing_dynamic_kv_by_default_and_accepts_fixed_invariant_kv() {
        let plugin_set = empty_set(NativeDecodeDevice::Plugin {
            library: PathBuf::from("/tmp/fake.dylib"),
            registration_name: Some("test-plugin".into()),
            session_options: Default::default(),
            provider_name: "plugin".into(),
            require_full_graph: false,
            dimension_overrides: vec![],
            plugin_host_resources: Some(crate::NativePluginHostResources::MappedWeights),
        });
        let growing = workflow_with_state(onnx_genai_metadata::ShapeRecurrence::Growing {
            axis: 2,
            increment: "package.kv_increment".into(),
            max: "package.kv_max_seq".into(),
        });
        let err = plugin_set
            .validate_workflow_kv_policy(&growing)
            .expect_err("growing dynamic KV must be rejected on plugin EP by default");
        let msg = format!("{err:#}");
        assert!(msg.contains("growing dynamic recurrence"), "{msg}");
        assert!(msg.contains("ScatterElements"), "{msg}");
        assert!(msg.contains("ONNX_GENAI_ALLOW_DYNAMIC_KV=1"), "{msg}");

        let invariant = workflow_with_state(onnx_genai_metadata::ShapeRecurrence::Invariant);
        plugin_set
            .validate_workflow_kv_policy(&invariant)
            .expect("fixed-capacity invariant KV must be admitted on plugin EP");

        // Unrelated non-KV 1D growing workflow state (e.g. token history) remains allowed.
        let mut non_kv = workflow_with_state(onnx_genai_metadata::ShapeRecurrence::Growing {
            axis: 0,
            increment: "package.inc".into(),
            max: "package.max".into(),
        });
        let non_kv_contract = &mut non_kv.state.get_mut("r_kv_0_k").unwrap().contract;
        non_kv_contract.dtype = "int64".into();
        non_kv_contract.shape = vec![onnx_genai_metadata::TensorDimension::Symbol(
            "tokens".into(),
        )];
        plugin_set
            .validate_workflow_kv_policy(&non_kv)
            .expect("non-KV growing state must remain allowed on plugin EP");

        let cpu_set = empty_set(NativeDecodeDevice::Cpu);
        cpu_set
            .validate_workflow_kv_policy(&growing)
            .expect("CPU backend remains unaffected by plugin growing-KV policy");
    }

    #[test]
    fn direct_cpu_tensor_scatter_discovers_and_reuses_in_place_kv_buffer() -> anyhow::Result<()> {
        use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, static_shape};

        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 24);
        let seq = graph.intern_symbol("seq");
        let past =
            graph.create_named_value("past_k", DataType::Float32, static_shape([1, 1, 8, 2]));
        let upd = graph.create_named_value(
            "upd_k",
            DataType::Float32,
            vec![
                Dim::Static(1),
                Dim::Static(1),
                Dim::Symbolic(seq),
                Dim::Static(2),
            ],
        );
        let idx = graph.create_named_value("write_idx", DataType::Int64, static_shape([1]));
        let present =
            graph.create_named_value("present_k", DataType::Float32, static_shape([1, 1, 8, 2]));
        let sum_out =
            graph.create_named_value("sum_k", DataType::Float32, static_shape([1, 1, 8, 2]));
        for id in [past, upd, idx] {
            graph.add_input(id);
        }
        graph.set_outputs(vec![present, sum_out]);
        let mut ts = Node::new(
            NodeId(0),
            "TensorScatter",
            vec![Some(past), Some(upd), Some(idx)],
            vec![present],
        );
        ts.attributes.insert("axis".into(), Attribute::Int(2));
        graph.insert_node(ts);
        graph.insert_node(Node::new(
            NodeId(1),
            "Add",
            vec![Some(present), Some(present)],
            vec![sum_out],
        ));

        let mut native = load_native_component(
            "cpu_kv",
            crate::native_model_source::NativeModelSource::BoundGraph {
                graph: Box::new(graph),
                weights: Arc::new(onnx_runtime_loader::WeightStore::new()),
            },
            &[],
            None,
            None,
            None,
            &NativeDecodeDevice::Cpu,
            onnx_runtime_ep_cpu::CpuMemoryResources::default(),
            None,
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )?;
        assert_eq!(native.in_place_kv_pairs.len(), 1);
        assert!(matches!(
            native.in_place_kv_pairs[0].kind,
            InPlaceKvKind::DirectHostTensorScatter
        ));

        // Step 0: prefill 2 rows at write_idx = 0.
        let seed = Value::from_slice_f32(&[0.0; 16], &[1, 1, 8, 2])?;
        let u0 = Value::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2])?;
        let i0 = Value::from_slice_i64(&[0], &[1])?;
        let out0 = run_native_component_host(
            "cpu_kv",
            &mut native,
            &[("past_k", &seed), ("upd_k", &u0), ("write_idx", &i0)],
            None,
            NativeHostInvocationStorage::CompletedReusable,
            None,
            None,
        )?;
        let kv0 = &out0[0].1;
        let ptr0 = kv0.as_raw_bytes()?.as_ptr() as usize;
        assert!(kv0.is_exclusively_owned_external());

        // Step 1: decode 1 row at write_idx = 2, passing `kv0` directly as `past_k`.
        let u1 = Value::from_slice_f32(&[5.0, 6.0], &[1, 1, 1, 2])?;
        let i1 = Value::from_slice_i64(&[2], &[1])?;
        let out1 = run_native_component_host(
            "cpu_kv",
            &mut native,
            &[("past_k", kv0), ("upd_k", &u1), ("write_idx", &i1)],
            None,
            NativeHostInvocationStorage::CompletedReusable,
            None,
            None,
        )?;
        let kv1 = &out1[0].1;
        let ptr1 = kv1.as_raw_bytes()?.as_ptr() as usize;
        assert_eq!(
            ptr0, ptr1,
            "CPU TensorScatter must reuse the exact same backing in place"
        );
        let got = kv1.to_vec_f32()?;
        assert_eq!(&got[0..6], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(&got[6..16], &[0.0; 10]);
        let sum1 = out1[1].1.to_vec_f32()?;
        assert_eq!(&sum1[0..6], &[2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
#[path = "native_plugin_arena_tests.rs"]
mod native_plugin_arena_tests;
