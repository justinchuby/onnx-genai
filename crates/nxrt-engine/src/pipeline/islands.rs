use nxrt_ort::OrtValueExt as _;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{Context, bail};
use nxrt_metadata::{
    ComponentImplementation, StateAliasing, StatePortAccess, WorkflowComponent, WorkflowNode,
    WorkflowSpec,
};
use nxrt_model_io::Value;
use nxrt_ort::{Allocator, IoBinding, Session};

use super::runtime_state::{GraphCaptureId, GraphCaptureIdAllocator, PassId};
use nxrt_loader::proto::onnx::{
    GraphProto, ModelProto, TensorProto, TensorShapeProto, TypeProto, ValueInfoProto, tensor_proto,
    tensor_shape_proto, type_proto,
};
use prost::Message;

use super::{PipelineTensors, WorkflowRuntime};
use crate::decode::clone_value;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionIslandDiagnostic {
    pub id: usize,
    pub components: Vec<String>,
    pub device: String,
    pub capture_eligible: bool,
    pub linked_node_count: usize,
    pub component_boundaries_elided: usize,
    pub runs: u64,
    pub session_runs: u64,
    pub eager_runs: u64,
    pub stable_binding_runs: u64,
    pub captures: u64,
    pub replays: u64,
    pub device_synchronizations: u64,
    pub host_to_host_copies: u64,
    pub host_to_device_copies: u64,
    pub device_to_host_copies: u64,
    pub device_to_device_copies: u64,
    pub host_to_host_bytes: u64,
    pub host_to_device_bytes: u64,
    pub device_to_host_bytes: u64,
    pub device_to_device_bytes: u64,
    pub stable_binding_bytes: u64,
    pub external_initializer_bytes: u64,
    pub device_memory_total_bytes: Option<u64>,
    pub device_memory_baseline_free_bytes: Option<u64>,
    pub device_memory_min_free_bytes: Option<u64>,
    pub observed_device_memory_high_watermark_bytes: Option<u64>,
    pub total_run_ns: u128,
    pub fallback_reason: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct IslandInvocation {
    pub component: String,
    pub inputs: BTreeMap<String, String>,
    pub outputs: BTreeMap<String, String>,
}

type IslandBindingKey = Vec<(String, Vec<i64>)>;

pub(crate) struct ExecutionIsland {
    pub id: usize,
    pub components: Vec<String>,
    pub inputs: BTreeMap<String, String>,
    pub outputs: BTreeMap<String, String>,
    aliasable_output_values: HashSet<String>,
    shared_buffer_inputs: HashMap<String, String>,
    requires_shared_buffers: bool,
    immutable_inputs: HashSet<String>,
    fallback: WorkflowNode,
    /// The island's ORT session, co-owned with everything derived from it.
    ///
    /// ORT frees an `IoBinding`'s bound state and a `CreateAllocator`
    /// allocator's memory through the session that produced them, so
    /// `ReleaseSession` must come last. Field declaration order alone cannot
    /// promise that — it silently reverses the moment a field is moved during a
    /// refactor — so `bindings` and `device_allocator` below each hold their own
    /// `Arc<Session>` and the refcount, not the field list, decides.
    session: Arc<Session>,
    capture_eligible: bool,
    capture_disabled: Cell<bool>,
    device: String,
    bindings: RefCell<HashMap<IslandBindingKey, StableIslandBinding>>,
    device_allocator: Option<Allocator<'static>>,
    linked_node_count: usize,
    external_initializer_bytes: u64,
    initializer_bytes: u64,
    /// Capture ids for this island's own session, minted on the thread that
    /// owns it.
    graph_capture_ids: GraphCaptureIdAllocator,
    runs: Cell<u64>,
    session_runs: Cell<u64>,
    eager_runs: Cell<u64>,
    stable_binding_runs: Cell<u64>,
    captures: Cell<u64>,
    replays: Cell<u64>,
    device_synchronizations: Cell<u64>,
    host_to_host_copies: Cell<u64>,
    host_to_device_copies: Cell<u64>,
    device_to_host_copies: Cell<u64>,
    device_to_device_copies: Cell<u64>,
    host_to_host_bytes: Cell<u64>,
    host_to_device_bytes: Cell<u64>,
    device_to_host_bytes: Cell<u64>,
    device_to_device_bytes: Cell<u64>,
    stable_binding_bytes: Cell<u64>,
    device_memory_total_bytes: Cell<Option<u64>>,
    device_memory_baseline_free_bytes: Cell<Option<u64>>,
    device_memory_min_free_bytes: Cell<Option<u64>>,
    total_run_ns: Cell<u128>,
    fallback_reason: RefCell<Option<String>>,
    /// The interpreter pass this island is executing, set when the pass opens.
    execution_generation: Cell<PassId>,
}

struct StableIslandBinding {
    /// Co-owns the session it was created from (see [`ExecutionIsland::session`]).
    binding: IoBinding<'static>,
    inputs: Vec<(String, Value)>,
    outputs: Vec<(String, Value)>,
    captured: bool,
    graph_id: GraphCaptureId,
    /// The pass this binding's shared service inputs were last written for.
    service_generation: PassId,
    source_ptrs: Vec<usize>,
    /// Stable inputs whose buffer a shared service output is actually bound to.
    ///
    /// Only these may skip the per-run copy from the caller's value: the graph
    /// wrote this run's state into that exact buffer, so copying would put back
    /// the value the caller held before the write. Declaring the aliasing legal
    /// is not enough - the binding either happened or it did not, and the two
    /// have to be the same decision or the state silently stops advancing.
    aliased_service_inputs: HashSet<String>,
}
fn retain_shared_island_input(bound_in_place: bool, reset_services: bool) -> bool {
    bound_in_place && !reset_services
}

impl ExecutionIsland {
    pub(crate) fn begin_execution(&self, pass: PassId) {
        self.execution_generation.set(pass);
    }

    pub(crate) fn clear_bindings(&mut self) {
        self.bindings.get_mut().clear();
    }

    pub(crate) fn component_count(&self) -> usize {
        self.components.len()
    }

    pub(crate) fn components(&self) -> &[String] {
        &self.components
    }

    #[cfg(all(test, feature = "ort-cuda"))]
    pub(crate) fn session(&self) -> &Session {
        &self.session
    }

    pub(crate) fn cuda_device_id(&self) -> Option<i32> {
        self.session.cuda_device_id()
    }

    pub(crate) fn materialize_host(&self, value: &Value) -> anyhow::Result<Value> {
        if value.is_host_resident()? {
            return clone_value(value);
        }

        let device_id = self.session.cuda_device_id().with_context(|| {
            format!(
                "execution island {} cannot materialize a non-host value without a CUDA device",
                self.id
            )
        })?;
        let host = Value::empty(value.shape(), value.dtype())?;
        self.record_copy(value, &host)?;
        // SAFETY: the island's completed binding stays alive for the download.
        unsafe { super::device_transfer::copy_cuda(&host, value, device_id)? };
        Ok(host)
    }

    pub(crate) fn uses_override(&self, overrides: &HashMap<String, String>) -> bool {
        self.components
            .iter()
            .any(|component| overrides.contains_key(component))
    }

    pub(crate) fn fallback(&self) -> &WorkflowNode {
        &self.fallback
    }

    fn publish_stable_outputs(
        &self,
        values: &mut PipelineTensors,
        outputs: &[(String, Value)],
    ) -> anyhow::Result<()> {
        let device_id = self.session.cuda_device_id();
        let mut prepared = Vec::with_capacity(outputs.len());
        for (port, output) in outputs {
            let value_ref = &self.outputs[port];
            let (stored, copy_source) = if let Some(device_id) = device_id {
                if self.aliasable_output_values.contains(value_ref)
                    && output.cuda_device_id()? == Some(device_id)
                    && let Some(alias) = output.try_alias_clone()
                {
                    (alias?, None)
                } else {
                    let allocator = self.device_allocator.as_ref().with_context(|| {
                        format!("execution island {} has no CUDA output allocator", self.id)
                    })?;
                    let stored = Value::empty_in(output.shape(), output.dtype(), allocator)?;
                    self.record_copy(output, &stored)?;
                    (stored, Some(output))
                }
            } else {
                self.record_host_copy(output);
                (
                    Value::from_raw_bytes(output.to_raw_bytes()?, output.shape(), output.dtype())?,
                    None,
                )
            };
            prepared.push((value_ref, stored, copy_source));
        }
        if let Some(device_id) = device_id
            && prepared.iter().any(|(_, _, source)| source.is_some())
        {
            self.record_device_synchronization();
            // SAFETY: sources are completed island outputs. Every destination
            // remains owned by `prepared` through the batch's completion.
            unsafe {
                super::device_transfer::copy_cuda_batch(
                    prepared
                        .iter()
                        .filter_map(|(_, stored, source)| source.map(|source| (stored, source))),
                    device_id,
                    true,
                )
            }
            .with_context(|| format!("execution island {} could not retain outputs", self.id))?;
        }
        for (value_ref, stored, _) in prepared {
            values.insert(value_ref.clone(), stored);
        }
        Ok(())
    }

    fn diagnostic(&self) -> ExecutionIslandDiagnostic {
        ExecutionIslandDiagnostic {
            id: self.id,
            components: self.components.clone(),
            device: self.device.clone(),
            capture_eligible: self.capture_eligible,
            linked_node_count: self.linked_node_count,
            component_boundaries_elided: self.components.len().saturating_sub(1),
            runs: self.runs.get(),
            session_runs: self.session_runs.get(),
            eager_runs: self.eager_runs.get(),
            stable_binding_runs: self.stable_binding_runs.get(),
            captures: self.captures.get(),
            replays: self.replays.get(),
            device_synchronizations: self.device_synchronizations.get(),
            host_to_host_copies: self.host_to_host_copies.get(),
            host_to_device_copies: self.host_to_device_copies.get(),
            device_to_host_copies: self.device_to_host_copies.get(),
            device_to_device_copies: self.device_to_device_copies.get(),
            host_to_host_bytes: self.host_to_host_bytes.get(),
            host_to_device_bytes: self.host_to_device_bytes.get(),
            device_to_host_bytes: self.device_to_host_bytes.get(),
            device_to_device_bytes: self.device_to_device_bytes.get(),
            stable_binding_bytes: self.stable_binding_bytes.get(),
            external_initializer_bytes: self.external_initializer_bytes,
            device_memory_total_bytes: self.device_memory_total_bytes.get(),
            device_memory_baseline_free_bytes: self.device_memory_baseline_free_bytes.get(),
            device_memory_min_free_bytes: self.device_memory_min_free_bytes.get(),
            observed_device_memory_high_watermark_bytes: self
                .device_memory_baseline_free_bytes
                .get()
                .zip(self.device_memory_min_free_bytes.get())
                .map(|(baseline, minimum)| baseline.saturating_sub(minimum)),
            total_run_ns: self.total_run_ns.get(),
            fallback_reason: self.fallback_reason.borrow().clone(),
        }
    }

    pub(crate) fn run(
        &self,
        values: &mut PipelineTensors,
        component_overrides: &HashMap<String, String>,
    ) -> anyhow::Result<()> {
        let started = Instant::now();
        self.record_device_memory_if_due();
        if self.uses_override(component_overrides) {
            bail!(
                "execution island {} contains an application-overridden component; \
                 the caller must execute its unfused fallback",
                self.id
            );
        }
        let resolved = self
            .inputs
            .iter()
            .map(|(port, value)| {
                values
                    .get(value)
                    .with_context(|| {
                        format!(
                            "execution island {} input '{port}' references unavailable \
                             workflow value '{value}'",
                            self.id
                        )
                    })
                    .map(|tensor| (port.as_str(), tensor))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let source_ptrs = resolved
            .iter()
            .map(|(name, value)| {
                if value.numel() == 0 {
                    return Ok(0);
                }
                value.data_ptr_addr().with_context(|| {
                    format!(
                        "execution island {} input '{name}' has no tensor data",
                        self.id
                    )
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let signature = resolved
            .iter()
            .map(|(_, value)| (format!("{:?}", value.dtype()), value.shape().to_vec()))
            .collect::<Vec<_>>();
        self.runs.set(self.runs.get() + 1);

        let mut bindings = self.bindings.borrow_mut();
        if let Some(stable) = bindings.get_mut(&signature) {
            self.stable_binding_runs
                .set(self.stable_binding_runs.get() + 1);
            let reset_services = stable.service_generation != self.execution_generation.get();
            let mut refresh = Vec::new();
            for (index, ((name, source), (_, destination))) in
                resolved.iter().zip(&stable.inputs).enumerate()
            {
                let source_ptr = source_ptrs[index];
                if source.numel() == 0 {
                    continue;
                }
                let shared_service = stable.aliased_service_inputs.contains(*name);
                if retain_shared_island_input(shared_service, reset_services) {
                    continue;
                }
                let same_placement = if let Some(device_id) = self.session.cuda_device_id() {
                    source.cuda_device_id()? == Some(device_id)
                } else {
                    source.is_host_resident()?
                };
                let aliases_destination = same_placement
                    && source_ptr
                        == destination.data_ptr_addr().with_context(|| {
                            format!(
                                "execution island {} stable input '{name}' lost its tensor data",
                                self.id
                            )
                        })?;
                let unchanged_immutable = !reset_services
                    && self.immutable_inputs.contains(*name)
                    && source_ptr == stable.source_ptrs[index]
                    && (same_placement || source.is_host_resident()?);
                if !shared_service && (aliases_destination || unchanged_immutable) {
                    continue;
                }
                self.record_copy(source, destination).with_context(|| {
                    format!(
                        "execution island {} could not classify input '{name}'",
                        self.id
                    )
                })?;
                if self.session.cuda_device_id().is_some() {
                    refresh.push((index, destination, *source));
                } else {
                    destination.copy_from_host(source)?;
                    stable.source_ptrs[index] = source_ptr;
                }
            }
            if let Some(device_id) = self.session.cuda_device_id()
                && !refresh.is_empty()
            {
                self.record_device_synchronization();
                // SAFETY: both sides of each transfer remain live through the
                // batch fence before the provider reads the bindings.
                unsafe {
                    super::device_transfer::copy_cuda_batch(
                        refresh
                            .iter()
                            .map(|(_, destination, source)| (*destination, *source)),
                        device_id,
                        false,
                    )
                }
                .with_context(|| {
                    format!("execution island {} could not refresh inputs", self.id)
                })?;
                for (index, _, _) in &refresh {
                    stable.source_ptrs[*index] = source_ptrs[*index];
                }
            }
            stable.service_generation = self.execution_generation.get();
            let replay = stable.captured;
            let capture_enabled = self.capture_eligible
                && self.session.graph_capture()
                && !self.capture_disabled.get();
            let mut result = if capture_enabled {
                if !replay && refresh.is_empty() {
                    self.record_device_synchronization();
                    self.session.synchronize_device()?;
                }
                self.session_runs.set(self.session_runs.get() + 1);
                self.session
                    .run_with_binding_graph(&stable.binding, stable.graph_id.get())
            } else {
                self.session_runs.set(self.session_runs.get() + 1);
                self.session.run_with_binding(&stable.binding)
            };
            if capture_enabled && let Err(capture_error) = result {
                *self.fallback_reason.borrow_mut() = Some(format!(
                    "island graph capture/replay failed; continuing with stable binding: \
                     {capture_error}"
                ));
                self.capture_disabled.set(true);
                self.session_runs.set(self.session_runs.get() + 1);
                result = self.session.run_with_binding(&stable.binding);
            }
            if let Err(error) = result {
                *self.fallback_reason.borrow_mut() = Some(format!(
                    "stable island binding failed; executing eagerly: {error}"
                ));
                self.capture_disabled.set(true);
                self.eager_runs.set(self.eager_runs.get() + 1);
                self.session_runs.set(self.session_runs.get() + 1);
                let produced = self.session.run(&resolved)?;
                self.store_outputs(values, produced)?;
                self.record_elapsed(started);
                return Ok(());
            }
            if capture_enabled {
                if replay {
                    self.replays.set(self.replays.get() + 1);
                } else {
                    self.captures.set(self.captures.get() + 1);
                    stable.captured = true;
                }
            }
            self.publish_stable_outputs(values, &stable.outputs)?;
            self.record_elapsed(started);
            return Ok(());
        }

        // Warmup resolves any artifact-inferred dynamic output extents. The next
        // equal-shape run uses stable buffers and becomes capture/replay eligible.
        if self.device_allocator.is_some() {
            let allocator = self.device_allocator.as_ref().with_context(|| {
                format!(
                    "execution island {} is capture eligible but has no device allocator",
                    self.id
                )
            })?;
            let device_id = self.session.cuda_device_id().with_context(|| {
                format!(
                    "execution island {} is capture eligible but has no CUDA device",
                    self.id
                )
            })?;
            let mut binding = IoBinding::for_shared_session(Arc::clone(&self.session))?;
            let mut stable_inputs = Vec::new();
            let mut refresh = Vec::new();
            for (index, (name, source)) in resolved.iter().enumerate() {
                let stable = if source.numel() == 0 {
                    Value::empty_in(source.shape(), source.dtype(), allocator)?
                } else if source.cuda_device_id()? == Some(device_id)
                    && let Some(alias) = source.try_alias_clone()
                {
                    alias?
                } else {
                    let stable = Value::empty_in(source.shape(), source.dtype(), allocator)?;
                    refresh.push(index);
                    stable
                };
                stable_inputs.push(((*name).to_string(), stable));
            }
            if !self.session.inputs_match_binding_placement(
                stable_inputs
                    .iter()
                    .map(|(name, value)| (name.as_str(), value)),
            )? {
                anyhow::ensure!(
                    !self.requires_shared_buffers,
                    "execution island {} cannot preserve shared state: ORT would stage an input; \
                     use matching provider input placement or disable the in-place state service",
                    self.id
                );
                *self.fallback_reason.borrow_mut() = Some(
                    "ORT input placement requires staging; using eager execution instead of a stable binding"
                        .into(),
                );
                self.eager_runs.set(self.eager_runs.get() + 1);
                self.session_runs.set(self.session_runs.get() + 1);
                let produced = self.session.run(&resolved)?;
                self.store_outputs(values, produced)?;
                self.record_elapsed(started);
                return Ok(());
            }
            for name in self.session.output_names() {
                if !self
                    .session
                    .bind_output_to_execution_device(&mut binding, name)?
                {
                    bail!(
                        "execution island {} cannot bind output '{name}' to its CUDA device",
                        self.id
                    );
                }
            }
            self.record_device_synchronization();
            if refresh.is_empty() {
                self.session.synchronize_device()?;
            } else {
                for &index in &refresh {
                    self.record_copy(resolved[index].1, &stable_inputs[index].1)?;
                }
                // SAFETY: all buffers are retained and bound before any writes,
                // and the batch fences before the discovery run consumes them.
                unsafe {
                    super::device_transfer::copy_cuda_batch(
                        refresh
                            .into_iter()
                            .map(|i| (&stable_inputs[i].1, resolved[i].1)),
                        device_id,
                        false,
                    )?
                };
            }
            for (name, stable) in &stable_inputs {
                binding.bind_input(name, stable)?;
            }
            self.eager_runs.set(self.eager_runs.get() + 1);
            self.session_runs.set(self.session_runs.get() + 1);
            if self.session.graph_capture() {
                // Populate ORT's non-arena constants and discover output extents
                // without consuming a graph id. The stable binding is captured
                // only on its next run, after every OrtValue address is fixed.
                self.session
                    .run_with_binding_graph(&binding, GraphCaptureId::UNCAPTURED.get())?;
            } else {
                self.session.run_with_binding(&binding)?;
            }
            let produced = binding.output_values().with_context(|| {
                format!(
                    "execution island {} could not extract warmup outputs",
                    self.id
                )
            })?;
            binding.clear()?;
            for (name, input) in &stable_inputs {
                binding.bind_input(name, input)?;
            }
            let mut stable_outputs = Vec::new();
            let mut aliased_service_inputs = HashSet::new();
            for (name, output) in self.session.output_names().iter().zip(produced) {
                if self.session.supports_fixed_capacity_present_binding()
                    && let Some(input_name) = self
                        .shared_buffer_inputs
                        .iter()
                        .find_map(|(input, shared)| (shared == name).then_some(input))
                {
                    let input = stable_inputs
                        .iter()
                        .find_map(|(stable_name, value)| {
                            (stable_name == input_name).then_some(value)
                        })
                        .with_context(|| {
                            format!(
                                "execution island {} shared output '{name}' has no stable input \
                                 '{input_name}'",
                                self.id
                            )
                        })?;
                    // Alias only after warmup proves that present preserves the
                    // full physical KV capacity. Dynamic Concat outputs remain
                    // distinct even when metadata requests shared storage.
                    if input.shape() == output.shape() && input.dtype() == output.dtype() {
                        binding.bind_output(name, input)?;
                        aliased_service_inputs.insert(input_name.clone());
                        continue;
                    }
                }
                let shape = output.shape().to_vec();
                let output = Value::into_alias_with_shape(output, &shape).with_context(|| {
                    format!(
                        "execution island {} output '{name}' could not retain its warmup buffer",
                        self.id
                    )
                })?;
                binding.bind_output(name, &output)?;
                stable_outputs.push((name.clone(), output));
            }
            // The discovery run used distinct present buffers so it could prove
            // their concrete extents without risking a too-small in-place bind.
            // Re-run the original inputs with the now-proven aliases: shared-KV
            // kernels may select a different path when past and present share an
            // address, so discovery output is not a semantic substitute.
            self.session_runs.set(self.session_runs.get() + 1);
            if self.session.graph_capture() {
                self.session
                    .run_with_binding_graph(&binding, GraphCaptureId::UNCAPTURED.get())?;
            } else {
                self.session.run_with_binding(&binding)?;
            }
            let graph_id = self.graph_capture_ids.mint()?;
            self.publish_stable_outputs(values, &stable_outputs)?;
            self.record_stable_binding_bytes(&stable_inputs, &stable_outputs);
            bindings.insert(
                signature,
                StableIslandBinding {
                    binding,
                    inputs: stable_inputs,
                    outputs: stable_outputs,
                    captured: false,
                    graph_id,
                    service_generation: self.execution_generation.get(),
                    source_ptrs,
                    aliased_service_inputs,
                },
            );
            self.record_elapsed(started);
            return Ok(());
        }

        self.eager_runs.set(self.eager_runs.get() + 1);
        self.session_runs.set(self.session_runs.get() + 1);
        let produced = self.session.run(&resolved)?;
        let mut binding = IoBinding::for_shared_session(Arc::clone(&self.session))?;
        let mut stable_inputs = Vec::new();
        for (name, source) in &resolved {
            let stable =
                Value::from_raw_bytes(source.to_raw_bytes()?, source.shape(), source.dtype())?;
            self.record_host_copy(source);
            binding.bind_input(name, &stable)?;
            stable_inputs.push(((*name).to_string(), stable));
        }
        let mut stable_outputs = Vec::new();
        for (name, output) in self.session.output_names().iter().zip(&produced) {
            let stable = Value::into_alias_with_shape(
                Value::empty(output.shape(), output.dtype())?,
                output.shape(),
            )?;
            self.record_host_copy(output);
            binding.bind_output(name, &stable)?;
            stable_outputs.push((name.clone(), stable));
        }
        let graph_id = self.graph_capture_ids.mint()?;
        self.record_stable_binding_bytes(&stable_inputs, &stable_outputs);
        bindings.insert(
            signature,
            StableIslandBinding {
                binding,
                inputs: stable_inputs,
                outputs: stable_outputs,
                captured: false,
                graph_id,
                service_generation: self.execution_generation.get(),
                source_ptrs,
                aliased_service_inputs: HashSet::new(),
            },
        );
        self.store_outputs(values, produced)?;
        self.record_elapsed(started);
        Ok(())
    }

    fn record_elapsed(&self, started: Instant) {
        self.record_device_memory_if_due();
        self.total_run_ns
            .set(self.total_run_ns.get() + started.elapsed().as_nanos());
    }

    fn record_device_memory_if_due(&self) {
        let runs = self.runs.get();
        if runs == 0 || runs.is_multiple_of(128) {
            self.record_device_memory();
        }
    }

    fn record_device_memory(&self) {
        // `cuda_rt` comes from `nxrt-ort/cuda`, which `ort-cuda` enables and
        // `native-cuda` enables transitively, so this one gate covers both paths.
        #[cfg(not(feature = "ort-cuda"))]
        return;

        #[cfg(feature = "ort-cuda")]
        {
            let Some(device_id) = self.session.cuda_device_id() else {
                return;
            };
            let Ok(memory) = nxrt_cuda_memory::cudart::device_memory_info(device_id) else {
                return;
            };
            let free = memory.free_bytes as u64;
            self.device_memory_total_bytes
                .set(Some(memory.total_bytes as u64));
            if self.device_memory_baseline_free_bytes.get().is_none() {
                self.device_memory_baseline_free_bytes.set(Some(free));
            }
            self.device_memory_min_free_bytes.set(Some(
                self.device_memory_min_free_bytes
                    .get()
                    .map_or(free, |minimum| minimum.min(free)),
            ));
        }
    }

    fn record_device_synchronization(&self) {
        self.device_synchronizations
            .set(self.device_synchronizations.get() + 1);
    }

    fn record_host_copy(&self, value: &Value) {
        self.host_to_host_copies
            .set(self.host_to_host_copies.get() + 1);
        self.host_to_host_bytes.set(
            self.host_to_host_bytes.get() + (value.numel() * value.dtype().byte_size()) as u64,
        );
    }

    fn record_copy(&self, source: &Value, destination: &Value) -> anyhow::Result<()> {
        let bytes = (source.numel() * source.dtype().byte_size()) as u64;
        match (source.is_host_resident()?, destination.is_host_resident()?) {
            (true, true) => {
                self.host_to_host_copies
                    .set(self.host_to_host_copies.get() + 1);
                self.host_to_host_bytes
                    .set(self.host_to_host_bytes.get() + bytes);
            }
            (true, false) => {
                self.record_device_synchronization();
                self.host_to_device_copies
                    .set(self.host_to_device_copies.get() + 1);
                self.host_to_device_bytes
                    .set(self.host_to_device_bytes.get() + bytes);
            }
            (false, true) => {
                self.record_device_synchronization();
                self.device_to_host_copies
                    .set(self.device_to_host_copies.get() + 1);
                self.device_to_host_bytes
                    .set(self.device_to_host_bytes.get() + bytes);
            }
            (false, false) => {
                self.device_to_device_copies
                    .set(self.device_to_device_copies.get() + 1);
                self.device_to_device_bytes
                    .set(self.device_to_device_bytes.get() + bytes);
            }
        }
        Ok(())
    }

    fn record_stable_binding_bytes(&self, inputs: &[(String, Value)], outputs: &[(String, Value)]) {
        let bytes = inputs
            .iter()
            .chain(outputs)
            .map(|(_, value)| value.numel() * value.dtype().byte_size())
            .sum::<usize>() as u64;
        self.stable_binding_bytes
            .set(self.stable_binding_bytes.get() + bytes);
    }

    fn store_outputs(
        &self,
        values: &mut PipelineTensors,
        produced: Vec<Value>,
    ) -> anyhow::Result<()> {
        for (port, tensor) in self.session.output_names().iter().zip(produced) {
            let value_ref = self.outputs.get(port).with_context(|| {
                format!(
                    "execution island {} produced undeclared boundary output '{port}'",
                    self.id
                )
            })?;
            values.insert(value_ref.clone(), tensor);
        }
        Ok(())
    }
}

impl Drop for ExecutionIsland {
    fn drop(&mut self) {
        self.bindings.get_mut().clear();
    }
}

impl WorkflowRuntime {
    pub fn execution_island_diagnostics(&self) -> Vec<ExecutionIslandDiagnostic> {
        self.backend
            .execution_islands
            .iter()
            .map(ExecutionIsland::diagnostic)
            .collect()
    }
}

pub(crate) fn plan_execution_islands(
    graph: &mut WorkflowNode,
    workflow: &WorkflowSpec,
    models: &nxrt_ort::PipelineModels,
    aliasable_output_values: &HashSet<String>,
    externally_used_values: &HashSet<String>,
) -> anyhow::Result<Vec<ExecutionIsland>> {
    let mut uses = HashMap::<String, usize>::new();
    collect_value_uses(graph, &mut uses);
    external_uses(externally_used_values, &mut uses);
    let mut islands = Vec::new();
    lower_node(
        graph,
        workflow,
        models,
        &uses,
        aliasable_output_values,
        &mut islands,
    )?;
    Ok(islands)
}

pub(crate) fn maximum_execution_island_initializer_bytes(
    graph: &WorkflowNode,
    workflow: &WorkflowSpec,
    models: &nxrt_ort::PipelineModels,
    externally_used_values: &HashSet<String>,
) -> anyhow::Result<u64> {
    let mut uses = HashMap::<String, usize>::new();
    collect_value_uses(graph, &mut uses);
    external_uses(externally_used_values, &mut uses);
    let mut next_island_id = 0;
    maximum_node_initializer_bytes(graph, workflow, models, &uses, &mut next_island_id)
}

fn maximum_node_initializer_bytes(
    node: &WorkflowNode,
    workflow: &WorkflowSpec,
    models: &nxrt_ort::PipelineModels,
    uses: &HashMap<String, usize>,
    next_island_id: &mut usize,
) -> anyhow::Result<u64> {
    match node {
        WorkflowNode::Sequence { nodes } => {
            let mut total = 0_u64;
            for child in nodes {
                total = total
                    .checked_add(maximum_node_initializer_bytes(
                        child,
                        workflow,
                        models,
                        uses,
                        next_island_id,
                    )?)
                    .context("workflow execution-island initializer size overflow")?;
            }
            let mut index = 0;
            while index < nodes.len() {
                let Some(device) = pure_onnx_device(&nodes[index], workflow, models) else {
                    index += 1;
                    continue;
                };
                let start = index;
                index += 1;
                while index < nodes.len()
                    && pure_onnx_device(&nodes[index], workflow, models).as_deref()
                        == Some(device.as_str())
                {
                    index += 1;
                }
                if index - start < 2 {
                    continue;
                }
                let invocations = nodes[start..index]
                    .iter()
                    .map(island_invocation)
                    .collect::<anyhow::Result<Vec<_>>>()?;
                let Ok(linked) = link_execution_island_model(
                    *next_island_id,
                    &device,
                    &invocations,
                    models,
                    uses,
                ) else {
                    continue;
                };
                *next_island_id += 1;
                total = total
                    .checked_add(linked.initializer_bytes)
                    .context("workflow execution-island initializer size overflow")?;
            }
            Ok(total)
        }
        WorkflowNode::Loop { setup, body, .. } => {
            maximum_node_initializer_bytes(setup, workflow, models, uses, next_island_id)?
                .checked_add(maximum_node_initializer_bytes(
                    body,
                    workflow,
                    models,
                    uses,
                    next_island_id,
                )?)
                .context("workflow execution-island initializer size overflow")
        }
        WorkflowNode::Branch { cases, default, .. } => {
            let mut total = 0_u64;
            for case in cases.values() {
                total = total
                    .checked_add(maximum_node_initializer_bytes(
                        case,
                        workflow,
                        models,
                        uses,
                        next_island_id,
                    )?)
                    .context("workflow execution-island initializer size overflow")?;
            }
            if let Some(default) = default {
                total = total
                    .checked_add(maximum_node_initializer_bytes(
                        default,
                        workflow,
                        models,
                        uses,
                        next_island_id,
                    )?)
                    .context("workflow execution-island initializer size overflow")?;
            }
            Ok(total)
        }
        WorkflowNode::Invoke { .. }
        | WorkflowNode::Emit { .. }
        | WorkflowNode::Transfer { .. }
        | WorkflowNode::ExecutionIsland { .. } => Ok(0),
    }
}

pub(crate) fn execution_island_initializer_bytes(
    islands: &[ExecutionIsland],
) -> anyhow::Result<u64> {
    islands.iter().try_fold(0_u64, |total, island| {
        total
            .checked_add(island.initializer_bytes)
            .context("workflow execution-island initializer size overflow")
    })
}

fn lower_node(
    node: &mut WorkflowNode,
    workflow: &WorkflowSpec,
    models: &nxrt_ort::PipelineModels,
    uses: &HashMap<String, usize>,
    aliasable_output_values: &HashSet<String>,
    islands: &mut Vec<ExecutionIsland>,
) -> anyhow::Result<()> {
    match node {
        WorkflowNode::Sequence { nodes } => {
            for child in nodes.iter_mut() {
                lower_node(
                    child,
                    workflow,
                    models,
                    uses,
                    aliasable_output_values,
                    islands,
                )?;
            }
            let mut lowered = Vec::new();
            let mut index = 0;
            while index < nodes.len() {
                let Some(device) = pure_onnx_device(&nodes[index], workflow, models) else {
                    lowered.push(nodes[index].clone());
                    index += 1;
                    continue;
                };
                let start = index;
                index += 1;
                while index < nodes.len()
                    && pure_onnx_device(&nodes[index], workflow, models).as_deref()
                        == Some(device.as_str())
                {
                    index += 1;
                }
                if index - start < 2 {
                    lowered.push(nodes[start].clone());
                    continue;
                }
                let invocations = nodes[start..index]
                    .iter()
                    .map(island_invocation)
                    .collect::<anyhow::Result<Vec<_>>>()?;
                match build_execution_island(
                    islands.len(),
                    &device,
                    invocations,
                    workflow,
                    models,
                    uses,
                    aliasable_output_values,
                ) {
                    Ok(island) => {
                        let id = island.id;
                        islands.push(island);
                        lowered.push(WorkflowNode::ExecutionIsland { id });
                    }
                    Err(error) => {
                        tracing::warn!(
                            components = ?nodes[start..index]
                                .iter()
                                .filter_map(|node| match node {
                                    WorkflowNode::Invoke { component, .. } => Some(component),
                                    _ => None,
                                })
                                .collect::<Vec<_>>(),
                            "workflow execution-island fusion declined: {error}"
                        );
                        lowered.extend(nodes[start..index].iter().cloned());
                    }
                }
            }
            *nodes = lowered;
        }
        WorkflowNode::Loop { setup, body, .. } => {
            lower_node(
                setup,
                workflow,
                models,
                uses,
                aliasable_output_values,
                islands,
            )?;
            lower_node(
                body,
                workflow,
                models,
                uses,
                aliasable_output_values,
                islands,
            )?;
        }
        WorkflowNode::Branch { cases, default, .. } => {
            for case in cases.values_mut() {
                lower_node(
                    case,
                    workflow,
                    models,
                    uses,
                    aliasable_output_values,
                    islands,
                )?;
            }
            if let Some(default) = default {
                lower_node(
                    default,
                    workflow,
                    models,
                    uses,
                    aliasable_output_values,
                    islands,
                )?;
            }
        }
        WorkflowNode::Invoke { .. }
        | WorkflowNode::Emit { .. }
        | WorkflowNode::Transfer { .. }
        | WorkflowNode::ExecutionIsland { .. } => {}
    }
    Ok(())
}

fn pure_onnx_device(
    node: &WorkflowNode,
    workflow: &WorkflowSpec,
    models: &nxrt_ort::PipelineModels,
) -> Option<String> {
    let WorkflowNode::Invoke {
        component, effects, ..
    } = node
    else {
        return None;
    };
    if !effects.is_empty() {
        return None;
    }
    let declaration = workflow.components.get(component)?;
    let session = models.session(component)?;
    let resolved = component_with_inferred_ports(declaration, session.inputs(), session.outputs())?;
    if !is_fusible_component(&resolved) {
        return None;
    }
    if requires_batch_admission_boundary(&resolved) {
        return None;
    }
    // A component that scatters into a fixed-capacity buffer keeps its own
    // invocation. Fusion would move the destinations to a value the island
    // computes internally, and the runtime cannot bounds-check a write whose
    // destinations it never sees. An unchecked scatter is undefined behaviour,
    // which is not a trade fusion is allowed to make.
    if receives_fixed_capacity_destinations(workflow, component) {
        return None;
    }
    Some(match session.cuda_device_id() {
        Some(device) => format!("cuda:{device}"),
        None => "cpu".to_string(),
    })
}

fn component_with_inferred_ports(
    declaration: &WorkflowComponent,
    inputs: &[nxrt_model_io::TensorInfo],
    outputs: &[nxrt_model_io::TensorInfo],
) -> Option<WorkflowComponent> {
    let mut resolved = declaration.clone();
    if resolved.ports.inputs.is_empty() && resolved.ports.outputs.is_empty() {
        resolved.ports.inputs = inputs
            .iter()
            .map(|tensor| Some((tensor.name.clone(), session_tensor_contract(tensor)?)))
            .collect::<Option<_>>()?;
        resolved.ports.outputs = outputs
            .iter()
            .map(|tensor| Some((tensor.name.clone(), session_tensor_contract(tensor)?)))
            .collect::<Option<_>>()?;
    }
    Some(resolved)
}

fn requires_batch_admission_boundary(component: &WorkflowComponent) -> bool {
    component.batch_capacity.is_some()
        || component
            .ports
            .inputs
            .values()
            .chain(component.ports.outputs.values())
            .any(|contract| {
                matches!(
                    contract.batch_layout,
                    nxrt_metadata::BatchLayout::RequestAligned { .. }
                        | nxrt_metadata::BatchLayout::TokenPacked { .. }
                        | nxrt_metadata::BatchLayout::RequestExpanded { .. }
                )
            })
}

fn receives_fixed_capacity_destinations(workflow: &WorkflowSpec, component: &str) -> bool {
    workflow.serving.as_ref().is_some_and(|serving| {
        serving.state_service.groups.values().any(|group| {
            matches!(
                &group.update,
                Some(nxrt_metadata::StateUpdate::IndexedScatter {
                    write_indices_ports,
                    ..
                }) if write_indices_ports.contains_key(component)
            )
        })
    })
}

/// Describe a session tensor as a metadata contract.
///
/// The dtype spellings are the metadata vocabulary's, not the component ABI's:
/// the result is compared against declared [`TensorContract`]s, so a value that
/// spelled FP8 the component way would never match a package that spelled it the
/// schema way. `None` means shape alone cannot prove a safe layout, so the
/// component must remain outside an execution island.
fn session_tensor_contract(
    tensor: &nxrt_model_io::TensorInfo,
) -> Option<nxrt_metadata::TensorContract> {
    use nxrt_model_io::DataType;
    nxrt_model_io::dtype::require_workflow_dtype(tensor.dtype).ok()?;
    let dtype = match tensor.dtype {
        DataType::Float32 => "float32",
        DataType::Float16 => "float16",
        DataType::BFloat16 => "bfloat16",
        DataType::Float8E4M3FN => "float8_e4m3fn",
        DataType::Float8E5M2 => "float8_e5m2",
        DataType::Int8 => "int8",
        DataType::Int16 => "int16",
        DataType::Int32 => "int32",
        DataType::Int64 => "int64",
        DataType::Uint8 => "uint8",
        DataType::Uint16 => "uint16",
        DataType::Uint32 => "uint32",
        DataType::Uint64 => "uint64",
        DataType::Bool => "bool",
        // A canonical IR dtype outside the workflow contract cannot form an island.
        _ => return None,
    };
    let batch_layout = match tensor.shape.first().copied() {
        None => nxrt_metadata::BatchLayout::Shared,
        Some(dimension) if dimension < 0 => nxrt_metadata::BatchLayout::RequestAligned { axis: 0 },
        Some(0 | 1) if tensor.shape.iter().all(|dimension| *dimension >= 0) => {
            nxrt_metadata::BatchLayout::Shared
        }
        // Without a declared layout, a fixed multi-row leading axis or a
        // symbolic inner axis is semantically ambiguous. It may be request
        // scoped, so fusion must fail closed instead of inventing Shared.
        Some(_) => return None,
    };
    let shape = tensor
        .shape
        .iter()
        .enumerate()
        .map(|(axis, dimension)| {
            if *dimension < 0 {
                if axis == 0 {
                    nxrt_metadata::TensorDimension::Symbol("batch".into())
                } else {
                    nxrt_metadata::TensorDimension::Any
                }
            } else {
                nxrt_metadata::TensorDimension::Fixed(*dimension)
            }
        })
        .collect();
    Some(nxrt_metadata::TensorContract {
        dtype: dtype.into(),
        shape,
        optional: false,
        batch_layout,
        padding: Vec::new(),
    })
}

fn is_fusible_component(component: &WorkflowComponent) -> bool {
    component.effects.is_empty()
        && matches!(
            component.implementation,
            ComponentImplementation::Onnx { .. }
        )
        && batching_safe_policy_contract(component)
}

fn batching_safe_policy_contract(component: &WorkflowComponent) -> bool {
    let Some(contract) = &component.contract else {
        return true;
    };
    let (input_roles, output_roles): (&[&str], &[&str]) = match contract.id.as_str() {
        "onnx-genai.token-sampler" => (
            &[
                "logits",
                "temperature",
                "top_k",
                "top_p",
                "min_p",
                "active",
                "done",
                "seed",
                "counter",
            ],
            &["token", "next_counter"],
        ),
        "onnx-genai.termination-predicate" => (
            &[
                "tokens",
                "active",
                "eos_ids",
                "eos_lengths",
                "iteration",
                "max_iterations",
            ],
            &["done", "next_active", "continue"],
        ),
        "onnx-genai.state-update" => (&["current", "update", "active", "done"], &["next"]),
        _ => return true,
    };
    let mut bound_ports = HashSet::new();
    contract.version == "2"
        && contract.bindings.len() == input_roles.len() + output_roles.len()
        && input_roles
            .iter()
            .all(|role| batching_role_port(component, contract, role, true, &mut bound_ports))
        && output_roles
            .iter()
            .all(|role| batching_role_port(component, contract, role, false, &mut bound_ports))
        && matches!(
            contract.parameters.get("batching"),
            Some(nxrt_metadata::ScalarValue::String(value)) if value == "per_row"
        )
        && matches!(
            contract.parameters.get("inactive_rows"),
            Some(nxrt_metadata::ScalarValue::String(value)) if value == "preserve"
        )
        && state_update_contracts_match(component, contract)
}

fn state_update_contracts_match(
    component: &WorkflowComponent,
    contract: &nxrt_metadata::ComponentContract,
) -> bool {
    if contract.id != "onnx-genai.state-update" {
        return true;
    }
    let tensor = |role: &str, input: bool| {
        contract.bindings.get(role).and_then(|port| {
            if input {
                component.ports.inputs.get(port)
            } else {
                component.ports.outputs.get(port)
            }
        })
    };
    let (Some(current), Some(update), Some(next)) = (
        tensor("current", true),
        tensor("update", true),
        tensor("next", false),
    ) else {
        return false;
    };
    current.dtype == "int64"
        && update.dtype == "int64"
        && next.dtype == "int64"
        && current.rank() == 2
        && update.rank() == 2
        && next.rank() == 2
        && current.shape == update.shape
        && current.shape == next.shape
}

fn batching_role_port(
    component: &WorkflowComponent,
    contract: &nxrt_metadata::ComponentContract,
    role: &str,
    input: bool,
    bound_ports: &mut HashSet<String>,
) -> bool {
    let Some(port) = contract.bindings.get(role) else {
        return false;
    };
    if !bound_ports.insert(port.clone()) {
        return false;
    }
    let tensor = if input {
        component.ports.inputs.get(port)
    } else {
        component.ports.outputs.get(port)
    };
    let Some(tensor) = tensor else {
        return false;
    };
    let integer = tensor.dtype.starts_with("int") || tensor.dtype.starts_with("uint");
    let first = tensor.shape.first();
    if role == "continue" {
        return tensor.dtype == "bool"
            && tensor.rank() == 1
            && matches!(first, Some(nxrt_metadata::TensorDimension::Fixed(1)));
    }
    if role == "iteration" {
        return integer
            && tensor.rank() == 1
            && matches!(first, Some(nxrt_metadata::TensorDimension::Fixed(1)));
    }
    if tensor.rank() == 0
        || !matches!(
            first,
            Some(nxrt_metadata::TensorDimension::Symbol(symbol))
                if symbol == "batch"
        )
    {
        return false;
    }
    match role {
        "active" | "done" | "next_active" => tensor.dtype == "bool" && tensor.rank() == 1,
        "logits" => {
            matches!(tensor.dtype.as_str(), "float32" | "float16" | "bfloat16")
                && matches!(tensor.rank(), 2 | 3)
        }
        "temperature" | "top_p" | "min_p" => {
            matches!(tensor.dtype.as_str(), "float32" | "float16" | "bfloat16")
                && tensor.rank() == 1
        }
        "eos_ids" => {
            (tensor.dtype.starts_with("int") || tensor.dtype.starts_with("uint"))
                && tensor.rank() == 2
        }
        "top_k" | "seed" | "counter" | "next_counter" | "tokens" | "token" | "eos_lengths"
        | "max_iterations" => integer && tensor.rank() == 1,
        "current" | "update" | "next" => true,
        _ => false,
    }
}

fn island_invocation(node: &WorkflowNode) -> anyhow::Result<IslandInvocation> {
    match node {
        WorkflowNode::Invoke {
            component,
            inputs,
            outputs,
            ..
        } => Ok(IslandInvocation {
            component: component.clone(),
            inputs: inputs.clone(),
            outputs: outputs.clone(),
        }),
        _ => bail!("execution island contains a non-invoke node"),
    }
}

/// Count values consumed *outside* the step graph as live.
///
/// Island fusion elides a value no later node reads. That is correct for the
/// step list alone, but an interpreter construct driven from a completed pass —
/// the chained speculative proposal reading its `folded_carry_seed`, the
/// proposer's own bindings, and the value the owner of each read-only borrowed
/// state cell published — is a real consumer the graph does not spell. Counting
/// those uses here is what keeps a fused island from swallowing the tensors a
/// proposal needs, instead of the driver having to reconstruct them.
fn external_uses(values: &HashSet<String>, uses: &mut HashMap<String, usize>) {
    for value in values {
        *uses.entry(value.clone()).or_default() += 1;
    }
}

fn collect_value_uses(node: &WorkflowNode, uses: &mut HashMap<String, usize>) {
    let mut use_value = |value: &str| *uses.entry(value.to_string()).or_default() += 1;
    match node {
        WorkflowNode::Sequence { nodes } => {
            for node in nodes {
                collect_value_uses(node, uses);
            }
        }
        WorkflowNode::Invoke { inputs, .. } => {
            for value in inputs.values() {
                use_value(value);
            }
        }
        WorkflowNode::Loop {
            setup,
            body,
            continue_when,
            max_iterations,
            carried,
            ..
        } => {
            use_value(continue_when);
            use_value(max_iterations);
            for carry in carried {
                use_value(&carry.current);
                use_value(&carry.body_output);
            }
            collect_value_uses(setup, uses);
            collect_value_uses(body, uses);
        }
        WorkflowNode::Branch {
            predicate,
            cases,
            default,
            outputs,
            ..
        } => {
            use_value(predicate);
            for output in outputs.values() {
                for value in output.cases.values() {
                    use_value(value);
                }
                if let Some(value) = &output.default {
                    use_value(value);
                }
            }
            for case in cases.values() {
                collect_value_uses(case, uses);
            }
            if let Some(default) = default {
                collect_value_uses(default, uses);
            }
        }
        WorkflowNode::Emit {
            value,
            when,
            valid_length,
            ..
        } => {
            use_value(value);
            if let Some(when) = when {
                use_value(when);
            }
            if let Some(valid_length) = valid_length {
                use_value(valid_length);
            }
        }
        WorkflowNode::Transfer { input, .. } => use_value(input),
        WorkflowNode::ExecutionIsland { .. } => {}
    }
}

fn build_execution_island(
    id: usize,
    device: &str,
    invocations: Vec<IslandInvocation>,
    workflow: &WorkflowSpec,
    models: &nxrt_ort::PipelineModels,
    uses: &HashMap<String, usize>,
    aliasable_output_values: &HashSet<String>,
) -> anyhow::Result<ExecutionIsland> {
    let linked = link_execution_island_model(id, device, &invocations, models, uses)?;
    let mut options = models.session_options();
    let capture_requested = options.graph_capture;
    let mut shared_buffer_inputs = HashMap::new();
    let mut requires_shared_buffers = false;
    if let Some(serving) = &workflow.serving {
        // The package declares whether writing `present` into the `past`
        // buffer is legal; the runtime decides whether to actually do it.
        for group in serving
            .state_service
            .groups
            .values()
            .filter(|group| group.aliasing != StateAliasing::Forbidden)
        {
            for invocation in &invocations {
                let Some(aliases) = group.ports.get(&invocation.component) else {
                    continue;
                };
                for alias in aliases.values() {
                    if alias.access == StatePortAccess::ReadOnly {
                        continue;
                    }
                    let Some(output_port) = &alias.output else {
                        continue;
                    };
                    let Some(input_value) = invocation.inputs.get(&alias.input) else {
                        continue;
                    };
                    let Some(output_value) = invocation.outputs.get(output_port) else {
                        continue;
                    };
                    let input_name = linked
                        .inputs
                        .iter()
                        .find_map(|(name, value)| (value == input_value).then_some(name.clone()))
                        .with_context(|| {
                            format!(
                                "execution island {id} cannot bind shared KV input '{}.{}'",
                                invocation.component, alias.input
                            )
                        })?;
                    let output_name = linked
                        .outputs
                        .iter()
                        .find_map(|(name, value)| (value == output_value).then_some(name.clone()))
                        .with_context(|| {
                            format!(
                                "execution island {id} cannot bind shared KV output '{}.{}'",
                                invocation.component, output_port
                            )
                        })?;
                    shared_buffer_inputs.insert(input_name, output_name);
                    requires_shared_buffers |= group.aliasing == StateAliasing::Required;
                }
            }
        }
    }
    let structurally_capture_eligible =
        device.starts_with("cuda:") && capture_requested && linked.capture_declines.is_empty();
    let linked_path = (!linked.external_files.is_empty())
        .then(|| materialize_linked_model(&linked))
        .transpose()?;
    let environment = models.environment()?;
    let create_session = |options| {
        if let Some(path) = &linked_path {
            Session::new(environment, path, options)
        } else {
            Session::from_model_bytes(
                environment,
                format!("workflow-island-{id}"),
                &linked.bytes,
                options,
            )
        }
    };
    let (session, capture_session_failure) = match create_session(options.clone()) {
        Ok(session) => (session, None),
        Err(error) if capture_requested => {
            options.graph_capture = false;
            let reason = format!(
                "ORT rejected CUDA graph capture for this island; using stable binding: {error}"
            );
            let session = create_session(options)?;
            (session, Some(reason))
        }
        Err(error) => return Err(error.into()),
    };
    // The allocator co-owns the session so it cannot outlive it, whatever the
    // island's field order ends up being.
    let session = Arc::new(session);
    let device_allocator = if device.starts_with("cuda:") {
        Session::shared_device_allocator(&session)
            .with_context(|| format!("execution island {id} could not acquire CUDA allocator"))?
    } else {
        None
    };
    let capture_eligible = structurally_capture_eligible
        && capture_session_failure.is_none()
        && device_allocator.is_some();
    let external_initializer_bytes =
        linked
            .external_files
            .iter()
            .try_fold(0_u64, |total, file| {
                total
                    .checked_add(file.len)
                    .context("linked external initializer size overflow")
            })?;
    let components = invocations
        .iter()
        .map(|invoke| invoke.component.clone())
        .collect();
    let immutable_inputs = linked
        .inputs
        .iter()
        .filter_map(|(name, value)| {
            (value.starts_with("package.")
                || value.starts_with("request.")
                || value.starts_with("vision."))
            .then_some(name.clone())
        })
        .collect();
    let _ = workflow;
    Ok(ExecutionIsland {
        id,
        components,
        inputs: linked.inputs,
        outputs: linked.outputs,
        aliasable_output_values: aliasable_output_values.clone(),
        shared_buffer_inputs,
        requires_shared_buffers,
        immutable_inputs,
        fallback: WorkflowNode::Sequence {
            nodes: invocations
                .iter()
                .map(|invocation| WorkflowNode::Invoke {
                    component: invocation.component.clone(),
                    inputs: invocation.inputs.clone(),
                    outputs: invocation.outputs.clone(),
                    effects: BTreeMap::new(),
                })
                .collect(),
        },
        session,
        capture_eligible,
        capture_disabled: Cell::new(false),
        device: device.to_string(),
        bindings: RefCell::new(HashMap::new()),
        device_allocator,
        linked_node_count: linked.node_count,
        external_initializer_bytes,
        initializer_bytes: linked.initializer_bytes,
        graph_capture_ids: GraphCaptureIdAllocator::for_island(id),
        runs: Cell::new(0),
        session_runs: Cell::new(0),
        eager_runs: Cell::new(0),
        stable_binding_runs: Cell::new(0),
        captures: Cell::new(0),
        replays: Cell::new(0),
        device_synchronizations: Cell::new(0),
        host_to_host_copies: Cell::new(0),
        host_to_device_copies: Cell::new(0),
        device_to_host_copies: Cell::new(0),
        device_to_device_copies: Cell::new(0),
        host_to_host_bytes: Cell::new(0),
        host_to_device_bytes: Cell::new(0),
        device_to_host_bytes: Cell::new(0),
        device_to_device_bytes: Cell::new(0),
        stable_binding_bytes: Cell::new(0),
        device_memory_total_bytes: Cell::new(None),
        device_memory_baseline_free_bytes: Cell::new(None),
        device_memory_min_free_bytes: Cell::new(None),
        total_run_ns: Cell::new(0),
        fallback_reason: RefCell::new(if let Some(reason) = capture_session_failure {
            Some(reason)
        } else if !device.starts_with("cuda:") {
            Some("island is not placed on CUDA".to_string())
        } else if !linked.capture_declines.is_empty() {
            Some(linked.capture_declines.join("; "))
        } else if !capture_requested {
            Some("CUDA graph capture is disabled by session options".to_string())
        } else if !capture_eligible {
            Some("CUDA execution-island device allocator is unavailable".to_string())
        } else {
            None
        }),
        execution_generation: Cell::new(PassId::NONE),
    })
}

fn link_execution_island_model(
    id: usize,
    device: &str,
    invocations: &[IslandInvocation],
    models: &nxrt_ort::PipelineModels,
    uses: &HashMap<String, usize>,
) -> anyhow::Result<LinkedModel> {
    let internal_uses = invocations
        .iter()
        .flat_map(|invoke| invoke.inputs.values())
        .fold(HashMap::<String, usize>::new(), |mut uses, value| {
            *uses.entry(value.clone()).or_default() += 1;
            uses
        });
    let produced = invocations
        .iter()
        .flat_map(|invoke| invoke.outputs.values().cloned())
        .collect::<HashSet<_>>();
    let boundary_outputs = produced
        .iter()
        .filter(|value| {
            uses.get(*value).copied().unwrap_or_default()
                > internal_uses.get(*value).copied().unwrap_or_default()
        })
        .cloned()
        .collect::<HashSet<_>>();
    let linked = link_models(
        id,
        invocations,
        models,
        &boundary_outputs,
        device.starts_with("cuda:"),
    )?;
    let capture_requested = models.session_options().graph_capture;
    if !linked.external_files.is_empty() && !(device.starts_with("cuda:") && capture_requested) {
        bail!("file-backed external-data fusion requires ORT-managed CUDA graph capture");
    }
    Ok(linked)
}

struct LinkedModel {
    bytes: Vec<u8>,
    inputs: BTreeMap<String, String>,
    outputs: BTreeMap<String, String>,
    capture_declines: Vec<String>,
    external_files: Vec<LinkedExternalFile>,
    node_count: usize,
    initializer_bytes: u64,
}

struct LinkedExternalFile {
    virtual_name: String,
    source_path: std::path::PathBuf,
    len: u64,
}

static LINKED_MODEL_STAGING_ID: AtomicU64 = AtomicU64::new(0);

fn materialize_linked_model(linked: &LinkedModel) -> anyhow::Result<std::path::PathBuf> {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    linked.bytes.hash(&mut hasher);
    for file in &linked.external_files {
        file.virtual_name.hash(&mut hasher);
        file.source_path.hash(&mut hasher);
        file.len.hash(&mut hasher);
        hash_file_identity(&file.source_path, &mut hasher)?;
    }
    let cache_root = std::env::var_os("ONNX_GENAI_LINKED_MODEL_CACHE")
        .map(std::path::PathBuf::from)
        .unwrap_or(std::env::current_dir()?.join("target/onnx-genai-linked"));
    let directory = cache_root.join(format!("{:016x}", hasher.finish()));
    if directory.exists() {
        validate_linked_model_directory(linked, &directory)?;
        return Ok(directory.join("model.onnx"));
    }
    std::fs::create_dir_all(&cache_root)?;
    let staging = create_linked_model_staging_directory(&cache_root)?;
    let materialize_result = materialize_linked_model_directory(linked, &staging);
    if let Err(error) = materialize_result {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(error);
    }
    match std::fs::rename(&staging, &directory) {
        Ok(()) => {}
        Err(_) if directory.exists() => {
            std::fs::remove_dir_all(&staging)?;
            validate_linked_model_directory(linked, &directory)?;
        }
        Err(error) => {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(error.into());
        }
    }
    Ok(directory.join("model.onnx"))
}

fn create_linked_model_staging_directory(cache_root: &Path) -> anyhow::Result<std::path::PathBuf> {
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    for _ in 0..1024 {
        let staging = cache_root.join(format!(
            ".staging-{}-{timestamp}-{}",
            std::process::id(),
            LINKED_MODEL_STAGING_ID.fetch_add(1, Ordering::Relaxed)
        ));
        match std::fs::create_dir(&staging) {
            Ok(()) => return Ok(staging),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    }
    bail!(
        "could not allocate a linked-model staging directory under {}",
        cache_root.display()
    )
}

fn materialize_linked_model_directory(
    linked: &LinkedModel,
    directory: &Path,
) -> anyhow::Result<()> {
    for file in &linked.external_files {
        let destination = directory.join(&file.virtual_name);
        link_external_file(&file.source_path, &destination)?;
    }
    std::fs::write(directory.join("model.onnx"), &linked.bytes)?;
    Ok(())
}

fn validate_linked_model_directory(linked: &LinkedModel, directory: &Path) -> anyhow::Result<()> {
    for file in &linked.external_files {
        let destination = directory.join(&file.virtual_name);
        anyhow::ensure!(
            destination.metadata()?.len() == file.len,
            "linked external initializer '{}' changed size",
            file.source_path.display()
        );
    }
    let model_path = directory.join("model.onnx");
    anyhow::ensure!(
        std::fs::read(&model_path)? == linked.bytes,
        "linked model cache collision at {}",
        model_path.display()
    );
    Ok(())
}

fn link_external_file(source: &Path, destination: &Path) -> std::io::Result<()> {
    std::fs::hard_link(source, destination).or_else(|_| {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(source, destination)
        }
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_file(source, destination)
        }
    })
}

fn hash_file_identity(path: &Path, hasher: &mut impl Hasher) -> anyhow::Result<()> {
    // Query identity and timestamp through one open file. A replacement with
    // the same length and modification time is still a different weight bank.
    let file = std::fs::File::open(path).with_context(|| format!(
        "could not open external initializer '{}' for linked-model cache identity; ensure the file exists and is readable", path.display()
    ))?;
    let modified = file.metadata().and_then(|metadata| metadata.modified())
        .with_context(|| format!("could not inspect external initializer '{}' for linked-model caching; ensure its metadata is readable", path.display()))?;
    let identity = same_file::Handle::from_file(file).with_context(|| format!(
        "could not resolve physical file identity for external initializer '{}'; use a filesystem supporting file identity queries", path.display()
    ))?;
    identity.hash(hasher);
    modified.hash(hasher);
    Ok(())
}

/// Select the standard-ONNX lowering for a wide last-axis arg-reduction.
///
/// Direct execution is valid only on CUDA runtimes known to include the
/// upstream parallel reduction. All other and unknown runtimes use the
/// portable tiled graph.
fn wide_arg_reduce_lowering(
    cuda: bool,
    runtime_supports_direct: bool,
) -> super::arg_reduce::WideArgReduceLowering {
    use super::arg_reduce::WideArgReduceLowering;
    if cuda && runtime_supports_direct {
        return WideArgReduceLowering::Direct;
    }
    WideArgReduceLowering::Tiled
}

fn link_models(
    id: usize,
    invocations: &[IslandInvocation],
    models: &nxrt_ort::PipelineModels,
    boundary_outputs: &HashSet<String>,
    cuda: bool,
) -> anyhow::Result<LinkedModel> {
    let mut model = ModelProto {
        ir_version: 8,
        producer_name: "onnx-genai-execution-island".to_string(),
        graph: Some(GraphProto {
            name: "workflow_execution_island".to_string(),
            ..Default::default()
        }),
        ..Default::default()
    };
    let graph = model.graph.as_mut().context("linked graph missing")?;
    let mut opsets = BTreeMap::<String, i64>::new();
    let mut ssa_values = HashMap::<String, String>::new();
    let mut fused_inputs = BTreeMap::new();
    let mut fused_outputs = BTreeMap::new();
    let mut graph_inputs = BTreeMap::<String, ValueInfoProto>::new();
    let mut boundary_input_names = HashMap::<String, String>::new();
    let mut capture_declines = Vec::new();
    let mut external_files = BTreeMap::<String, LinkedExternalFile>::new();
    let mut external_names = BTreeMap::<std::path::PathBuf, String>::new();

    for (index, invocation) in invocations.iter().enumerate() {
        let path = models
            .directory
            .model_paths
            .get(&invocation.component)
            .with_context(|| format!("component '{}' has no model path", invocation.component))?;
        let bytes =
            nxrt_loader::read_model_binary(path, &models.session_options().onnx_load_limits)?;
        let mut source = nxrt_loader::proto::decode_model(
            bytes.as_slice(),
            &models.session_options().onnx_load_limits,
        )?;
        merge_local_functions(&mut model.functions, &mut source, id, index);
        model.ir_version = model.ir_version.max(source.ir_version);
        for import in source.opset_import.drain(..) {
            // A node serialized against an older schema is not automatically valid under a newer
            // import (for example ReduceSum moved `axes` from an attribute to an input at opset
            // 13). Linking therefore requires conversion, not merely taking the maximum version.
            if let Some(version) = opsets.get(&import.domain)
                && *version != import.version
            {
                bail!(
                    "component '{}' imports opset domain '{}' at version {}, but the island \
                     already uses version {}; convert artifacts to one opset before fusion",
                    invocation.component,
                    import.domain,
                    import.version,
                    version
                );
            }
            opsets.insert(import.domain, import.version);
        }
        let mut source_graph = source
            .graph
            .take()
            .with_context(|| format!("component '{}' has no graph", invocation.component))?;
        if !source_graph.sparse_initializer.is_empty()
            || source_graph
                .node
                .iter()
                .flat_map(|node| &node.attribute)
                .any(|attribute| attribute.g.is_some() || !attribute.graphs.is_empty())
        {
            bail!(
                "component '{}' uses sparse initializers or nested graph attributes",
                invocation.component
            );
        }
        let prefix = format!("island{id}_c{index}_");
        alpha_rename_graph_dim_params(&mut source_graph, &prefix);
        collect_external_initializers(
            &mut source_graph.initializer,
            path,
            &prefix,
            &mut external_files,
            &mut external_names,
        )?;
        let initializer_names = source_graph
            .initializer
            .iter()
            .map(|initializer| initializer.name.clone())
            .collect::<HashSet<_>>();
        let mut names = HashMap::<String, String>::new();
        for input in &source_graph.input {
            if let Some(value_ref) = invocation.inputs.get(&input.name) {
                let fused_name = if let Some(produced) = ssa_values.get(value_ref) {
                    produced.clone()
                } else {
                    let next_index = boundary_input_names.len();
                    let name = boundary_input_names
                        .entry(value_ref.clone())
                        .or_insert_with(|| format!("in__{next_index}_{}", safe_name(value_ref)))
                        .clone();
                    let mut info = input.clone();
                    info.name = name.clone();
                    graph_inputs.entry(name.clone()).or_insert(info);
                    fused_inputs.insert(name.clone(), value_ref.clone());
                    name
                };
                names.insert(input.name.clone(), fused_name);
            } else if initializer_names.contains(&input.name) {
                names.insert(input.name.clone(), format!("{prefix}{}", input.name));
            } else {
                bail!(
                    "component '{}' required input '{}' is not bound by the workflow invoke",
                    invocation.component,
                    input.name
                );
            }
        }
        for initializer in &source_graph.initializer {
            names
                .entry(initializer.name.clone())
                .or_insert_with(|| format!("{prefix}{}", initializer.name));
        }
        for node in &source_graph.node {
            for output in &node.output {
                if !output.is_empty() {
                    names
                        .entry(output.clone())
                        .or_insert_with(|| format!("{prefix}{output}"));
                }
            }
        }
        for output in &source_graph.output {
            names
                .entry(output.name.clone())
                .or_insert_with(|| format!("{prefix}{}", output.name));
        }
        for initializer in &mut source_graph.initializer {
            initializer.name = names[&initializer.name].clone();
        }
        for value_info in source_graph.value_info.iter_mut() {
            if let Some(name) = names.get(&value_info.name) {
                value_info.name = name.clone();
            }
        }
        for (node_index, node) in source_graph.node.iter_mut().enumerate() {
            if matches!(
                node.op_type.as_str(),
                "NonZero"
                    | "Unique"
                    | "Compress"
                    | "Loop"
                    | "If"
                    | "Scan"
                    | "SequenceConstruct"
                    | "SequenceInsert"
                    | "SequenceErase"
            ) {
                capture_declines.push(format!(
                    "{} contains host/data-dependent allocation or control op {}",
                    invocation.component, node.op_type
                ));
            }
            if matches!(
                node.op_type.as_str(),
                "RandomNormal"
                    | "RandomNormalLike"
                    | "RandomUniform"
                    | "RandomUniformLike"
                    | "Multinomial"
            ) {
                capture_declines.push(format!(
                    "{} uses implicit ONNX RNG op {}; use explicit counter RNG tensor state",
                    invocation.component, node.op_type
                ));
            }
            node.name = format!("{prefix}n{node_index}_{}", node.name);
            for input in &mut node.input {
                if !input.is_empty() {
                    *input = names
                        .get(input)
                        .cloned()
                        .unwrap_or_else(|| format!("{prefix}{input}"));
                }
            }
            for output in &mut node.output {
                if !output.is_empty() {
                    *output = names[output].clone();
                }
            }
        }
        let graph_output_names = source_graph
            .output
            .iter()
            .map(|output| output.name.as_str())
            .collect::<HashSet<_>>();
        for port in invocation.outputs.keys() {
            anyhow::ensure!(
                graph_output_names.contains(port.as_str()),
                "component '{}' workflow output port '{port}' is not a graph output",
                invocation.component
            );
        }
        for output in &source_graph.output {
            let port = &output.name;
            let Some(value_ref) = invocation.outputs.get(port) else {
                continue;
            };
            let internal = &names[port];
            ssa_values.insert(value_ref.clone(), internal.clone());
            if boundary_outputs.contains(value_ref) {
                let mut info = output.clone();
                // Component-local values are already uniquely prefixed. Export the producer
                // value directly so a logical component boundary adds no executable ONNX node.
                info.name = internal.clone();
                graph.output.push(info);
                fused_outputs.insert(internal.clone(), value_ref.clone());
            }
        }
        graph.node.extend(source_graph.node);
        graph.initializer.extend(source_graph.initializer);
        graph.value_info.extend(source_graph.value_info);
    }
    graph.input.extend(graph_inputs.into_values());
    let lowering = wide_arg_reduce_lowering(
        cuda,
        nxrt_ort::runtime_capability::reduces_wide_last_axis_on_cuda(),
    );
    let arg_reductions = super::arg_reduce::lower_degenerate_arg_reductions(graph, lowering);
    if arg_reductions.total() > 0 || arg_reductions.direct > 0 {
        tracing::debug!(
            island = id,
            ?lowering,
            tiled = arg_reductions.tiled,
            direct = arg_reductions.direct,
            "planned degenerate last-axis arg-reductions inside execution island"
        );
    }
    model.opset_import = opsets
        .into_iter()
        .map(|(domain, version)| nxrt_loader::proto::onnx::OperatorSetIdProto { domain, version })
        .collect();
    if fused_outputs.is_empty() {
        bail!("execution island has no externally used outputs");
    }
    let node_count = graph.node.len();
    let initializer_bytes = linked_initializer_bytes(&model)?;
    let limits = &models.session_options().onnx_load_limits;
    let requested = model.encoded_len();
    if requested > limits.binary_bytes.get() {
        return Err(nxrt_loader::LoaderError::LoadLimit {
            limit: "binary_bytes",
            requested,
            maximum: limits.binary_bytes.get(),
        }
        .into());
    }
    let bytes = model.encode_to_vec();
    nxrt_loader::proto::admit_model(&bytes, limits)
        .context("admit linked execution-island ONNX before materialization")?;
    Ok(LinkedModel {
        bytes,
        inputs: fused_inputs,
        outputs: fused_outputs,
        capture_declines,
        external_files: external_files.into_values().collect(),
        node_count,
        initializer_bytes,
    })
}

fn linked_initializer_bytes(model: &ModelProto) -> anyhow::Result<u64> {
    let initializer_bytes = nxrt_loader::weights::referenced_weight_bytes(model);
    initializer_bytes
        .inline
        .checked_add(initializer_bytes.external)
        .context("linked execution-island initializer size overflow")
}

/// Namespace artifact-local symbolic dimensions before models share one graph.
///
/// ONNX `dim_param` equality is graph-scoped. Component artifacts commonly use
/// generic names such as `batch` and `sequence`, but those names are independent
/// until the linker combines their `ValueInfoProto`s. Prefixing each artifact's
/// symbols preserves equality within that artifact without asserting equality
/// between unrelated component axes.
fn alpha_rename_graph_dim_params(graph: &mut GraphProto, prefix: &str) {
    let mut symbols = BTreeMap::<String, String>::new();
    for value_info in graph
        .input
        .iter_mut()
        .chain(&mut graph.output)
        .chain(&mut graph.value_info)
    {
        if let Some(value_type) = &mut value_info.r#type {
            alpha_rename_type_dim_params(value_type, prefix, &mut symbols);
        }
    }
}

fn merge_local_functions(
    target: &mut Vec<nxrt_loader::proto::onnx::FunctionProto>,
    source: &mut ModelProto,
    island_id: usize,
    component_index: usize,
) {
    let mut functions_to_add = Vec::new();
    let mut function_names = HashMap::new();
    for mut function in source.functions.drain(..) {
        let key = (
            function.domain.clone(),
            function.name.clone(),
            function.overload.clone(),
        );
        let existing = target.iter().find(|existing| {
            existing.domain == function.domain
                && existing.name == function.name
                && existing.overload == function.overload
        });
        let selected_name = match existing {
            Some(existing) if existing.encode_to_vec() == function.encode_to_vec() => {
                function.name.clone()
            }
            Some(_) => format!(
                "island{island_id}_component{component_index}__{}",
                function.name
            ),
            None => function.name.clone(),
        };
        if existing.is_none() || selected_name != function.name {
            function.name = selected_name.clone();
            functions_to_add.push(function);
        }
        function_names.insert(key, selected_name);
    }
    if function_names.is_empty() {
        return;
    }
    if let Some(graph) = source.graph.as_mut() {
        rename_function_calls(&mut graph.node, &function_names);
    }
    for function in &mut functions_to_add {
        rename_function_calls(&mut function.node, &function_names);
    }
    target.extend(functions_to_add);
}

fn rename_function_calls(
    nodes: &mut [nxrt_loader::proto::onnx::NodeProto],
    names: &HashMap<(String, String, String), String>,
) {
    for node in nodes {
        if let Some(name) = names.get(&(
            node.domain.clone(),
            node.op_type.clone(),
            node.overload.clone(),
        )) {
            node.op_type = name.clone();
        }
        for attribute in &mut node.attribute {
            if let Some(graph) = attribute.g.as_mut() {
                rename_function_calls(&mut graph.node, names);
            }
            for graph in &mut attribute.graphs {
                rename_function_calls(&mut graph.node, names);
            }
        }
    }
}

fn alpha_rename_type_dim_params(
    value_type: &mut TypeProto,
    prefix: &str,
    symbols: &mut BTreeMap<String, String>,
) {
    match value_type.value.as_mut() {
        Some(type_proto::Value::TensorType(tensor)) => {
            if let Some(shape) = &mut tensor.shape {
                alpha_rename_shape_dim_params(shape, prefix, symbols);
            }
        }
        Some(type_proto::Value::SparseTensorType(tensor)) => {
            if let Some(shape) = &mut tensor.shape {
                alpha_rename_shape_dim_params(shape, prefix, symbols);
            }
        }
        Some(type_proto::Value::SequenceType(sequence)) => {
            if let Some(element_type) = &mut sequence.elem_type {
                alpha_rename_type_dim_params(element_type, prefix, symbols);
            }
        }
        Some(type_proto::Value::MapType(map)) => {
            if let Some(mapped_type) = &mut map.value_type {
                alpha_rename_type_dim_params(mapped_type, prefix, symbols);
            }
        }
        Some(type_proto::Value::OptionalType(optional)) => {
            if let Some(element_type) = &mut optional.elem_type {
                alpha_rename_type_dim_params(element_type, prefix, symbols);
            }
        }
        Some(type_proto::Value::OpaqueType(_)) | None => {}
    }
}

fn alpha_rename_shape_dim_params(
    shape: &mut TensorShapeProto,
    prefix: &str,
    symbols: &mut BTreeMap<String, String>,
) {
    for dimension in &mut shape.dim {
        let Some(tensor_shape_proto::dimension::Value::DimParam(symbol)) = dimension.value.as_mut()
        else {
            continue;
        };
        let renamed = symbols
            .entry(symbol.clone())
            .or_insert_with(|| format!("{prefix}dim__{symbol}"));
        symbol.clone_from(renamed);
    }
}

fn collect_external_initializers(
    initializers: &mut [TensorProto],
    model_path: &Path,
    prefix: &str,
    external_files: &mut BTreeMap<String, LinkedExternalFile>,
    external_names: &mut BTreeMap<std::path::PathBuf, String>,
) -> anyhow::Result<()> {
    for (initializer_index, initializer) in initializers.iter_mut().enumerate() {
        if initializer.data_location != tensor_proto::DataLocation::External as i32 {
            continue;
        }
        let entries = initializer
            .external_data
            .iter()
            .map(|entry| (entry.key.as_str(), entry.value.as_str()))
            .collect::<HashMap<_, _>>();
        let location = entries.get("location").with_context(|| {
            format!(
                "external initializer '{}' has no location",
                initializer.name
            )
        })?;
        let path = model_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(location);
        let path = path
            .canonicalize()
            .with_context(|| format!("failed to resolve external weights {}", path.display()))?;
        let virtual_name = if let Some(name) = external_names.get(&path) {
            name.clone()
        } else {
            let name = format!("{prefix}external_{initializer_index}");
            let len = path.metadata()?.len();
            external_files.insert(
                name.clone(),
                LinkedExternalFile {
                    virtual_name: name.clone(),
                    source_path: path.clone(),
                    len,
                },
            );
            external_names.insert(path, name.clone());
            name
        };
        initializer
            .external_data
            .iter_mut()
            .find(|entry| entry.key == "location")
            .expect("external initializer location was checked above")
            .value = virtual_name;
    }
    Ok(())
}

fn safe_name(value: &str) -> String {
    value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_metadata::ComponentPorts;

    #[test]
    fn shared_island_input_keeps_in_place_updates_until_the_next_pass() {
        let host_seed = Value::from_slice_i64(&[5], &[1]).unwrap();
        let binding = Value::empty(&[1], nxrt_model_io::DataType::Int64).unwrap();
        for (new_pass, expected) in [(true, 6), (false, 7), (true, 6)] {
            if !retain_shared_island_input(true, new_pass) {
                binding.copy_from_host(&host_seed).unwrap();
            }
            let updated = binding.to_vec_i64().unwrap()[0] + 1;
            binding.write_i64_prefix(&[updated]).unwrap();
            assert_eq!(binding.to_vec_i64().unwrap(), [expected]);
        }
        assert_eq!(host_seed.to_vec_i64().unwrap(), [5]);
    }

    #[test]
    fn cuda_runtime_capability_selects_direct_wide_argmax() {
        assert_eq!(
            wide_arg_reduce_lowering(true, true),
            super::super::arg_reduce::WideArgReduceLowering::Direct
        );
    }

    #[test]
    fn unknown_or_non_cuda_runtime_selects_portable_tiling() {
        use super::super::arg_reduce::WideArgReduceLowering;
        assert_eq!(
            wide_arg_reduce_lowering(true, false),
            WideArgReduceLowering::Tiled
        );
        assert_eq!(
            wide_arg_reduce_lowering(false, true),
            WideArgReduceLowering::Tiled
        );
    }

    fn symbolic_tensor(name: &str, symbol: &str) -> ValueInfoProto {
        ValueInfoProto {
            name: name.to_string(),
            r#type: Some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: 1,
                    shape: Some(TensorShapeProto {
                        dim: vec![
                            tensor_shape_proto::Dimension {
                                value: Some(tensor_shape_proto::dimension::Value::DimValue(1)),
                                ..Default::default()
                            },
                            tensor_shape_proto::Dimension {
                                value: Some(tensor_shape_proto::dimension::Value::DimParam(
                                    symbol.to_string(),
                                )),
                                ..Default::default()
                            },
                        ],
                    }),
                })),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn symbol(value_info: &ValueInfoProto) -> &str {
        let Some(TypeProto {
            value: Some(type_proto::Value::TensorType(tensor)),
            ..
        }) = &value_info.r#type
        else {
            panic!("expected tensor type");
        };
        let Some(tensor_shape_proto::Dimension {
            value: Some(tensor_shape_proto::dimension::Value::DimParam(symbol)),
            ..
        }) = tensor.shape.as_ref().and_then(|shape| shape.dim.get(1))
        else {
            panic!("expected symbolic second dimension");
        };
        symbol
    }

    fn component(implementation: ComponentImplementation) -> WorkflowComponent {
        WorkflowComponent {
            implementation,
            ports: ComponentPorts::default(),
            contract: None,
            application_overridable: false,
            effects: Vec::new(),
            row_scope: None,
            cache_affects_state: Default::default(),
            batch_capacity: None,
            extensions: Default::default(),
        }
    }

    fn batch_tensor(dtype: &str, rank: usize) -> nxrt_metadata::TensorContract {
        nxrt_metadata::TensorContract {
            dtype: dtype.into(),
            shape: std::iter::once(nxrt_metadata::TensorDimension::Symbol("batch".into()))
                .chain((1..rank).map(|_| nxrt_metadata::TensorDimension::Any))
                .collect(),
            optional: false,
            batch_layout: nxrt_metadata::BatchLayout::RequestAligned { axis: 0 },
            padding: Vec::new(),
        }
    }

    fn singleton_tensor(dtype: &str) -> nxrt_metadata::TensorContract {
        nxrt_metadata::TensorContract {
            dtype: dtype.into(),
            shape: vec![nxrt_metadata::TensorDimension::Fixed(1)],
            optional: false,
            batch_layout: nxrt_metadata::BatchLayout::Shared,
            padding: Vec::new(),
        }
    }

    #[test]
    fn batching_sensitive_components_are_never_hidden_inside_execution_islands() {
        let mut budgeted = component(ComponentImplementation::Onnx {
            artifact: "encoder.onnx".into(),
        });
        budgeted.batch_capacity = Some(nxrt_metadata::ComponentBatchCapacity::default());
        assert!(requires_batch_admission_boundary(&budgeted));

        let mut packed = component(ComponentImplementation::Onnx {
            artifact: "encoder.onnx".into(),
        });
        packed.ports.inputs.insert(
            "items".into(),
            serde_yaml::from_str(
                r#"
dtype: float32
shape: [items, hidden]
batch_layout:
  kind: token_packed
  axis: 0
  levels:
    - { offsets: offsets, owner: owner }
"#,
            )
            .unwrap(),
        );
        assert!(requires_batch_admission_boundary(&packed));

        let mut request_aligned = component(ComponentImplementation::Onnx {
            artifact: "decoder.onnx".into(),
        });
        request_aligned
            .ports
            .inputs
            .insert("tokens".into(), batch_tensor("int64", 2));
        assert!(requires_batch_admission_boundary(&request_aligned));

        let mut ordinary = component(ComponentImplementation::Onnx {
            artifact: "decoder.onnx".into(),
        });
        ordinary
            .ports
            .inputs
            .insert("constant".into(), singleton_tensor("int64"));
        assert!(!requires_batch_admission_boundary(&ordinary));
    }

    #[test]
    fn inferred_dynamic_axis_zero_fails_before_island_or_backend_execution() {
        const IDENTITY: &str = r#"
ir_version: 8
graph {
  node { input: "input" output: "output" op_type: "Identity" }
  name: "dynamic_identity"
  input { name: "input" type { tensor_type { elem_type: 1 shape {
    dim { dim_param: "batch" } dim { dim_value: 4 }
  }}}}
  output { name: "output" type { tensor_type { elem_type: 1 shape {
    dim { dim_param: "batch" } dim { dim_value: 4 }
  }}}}
}
opset_import { domain: "" version: 13 }
"#;
        const METADATA: &str = r#"
pipeline:
  workflow:
    manifest:
      adapter_abis: {}
    inputs:
      rows:
        contract:
          dtype: float32
          shape: [batch, 4]
          batch_layout: { kind: request_aligned, axis: 0 }
        role: { kind: opaque }
        source: { kind: application, name: rows }
        required: true
    outputs:
      result:
        contract:
          dtype: float32
          shape: [batch, 4]
          batch_layout: { kind: request_aligned, axis: 0 }
        role: tensor
        stage: pre_adapter
    components:
      first:
        implementation: { kind: onnx, artifact: first.onnx.textproto }
        contract: { id: test.backend-sentinel, version: "1" }
      second:
        implementation: { kind: onnx, artifact: second.onnx.textproto }
        contract: { id: test.backend-sentinel, version: "1" }
    steps:
      - kind: invoke
        component: first
        inputs: { input: rows }
        outputs: { output: middle }
      - kind: invoke
        component: second
        inputs: { input: middle }
        outputs: { output: result_value }
      - kind: emit
        value: result_value
        output: result
        mode: replace
"#;

        struct BackendSentinel {
            invocations: usize,
        }

        impl super::super::workflow::WorkflowNodeHost for BackendSentinel {
            fn hosted_contracts(&self) -> &'static [&'static str] {
                &["test.backend-sentinel"]
            }

            fn execute_contract_node(
                &mut self,
                _request: super::super::workflow::WorkflowNodeRequest<'_>,
            ) -> anyhow::Result<bool> {
                self.invocations += 1;
                anyhow::bail!("backend sentinel was invoked before admission")
            }
        }

        let root = std::env::current_dir()
            .unwrap()
            .join("target/test-fixtures/inferred-island-admission");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("inference_metadata.yaml"), METADATA).unwrap();
        std::fs::write(root.join("first.onnx.textproto"), IDENTITY).unwrap();
        std::fs::write(root.join("second.onnx.textproto"), IDENTITY).unwrap();

        let models = nxrt_ort::PipelineModels::load(&root).unwrap();
        let workflow = models.directory.spec.workflow.clone();
        let mut graph = nxrt_metadata::lowering::compile_workflow(workflow.view())
            .unwrap()
            .graph()
            .clone();
        let islands = plan_execution_islands(
            &mut graph,
            &workflow,
            &models,
            &HashSet::new(),
            &HashSet::new(),
        )
        .unwrap();
        assert!(
            islands.is_empty(),
            "dynamic axis-zero empty-port components must not be hidden in an island"
        );

        let runtime = WorkflowRuntime::hosted(
            root.clone(),
            workflow,
            crate::EngineDecodeBackend::Ort,
            crate::MemoryStrategyPlan::unknown(0, None, "inferred island admission test"),
            models,
            None,
            crate::ProcessorAllocationScope::standalone(16 * 1024 * 1024),
        )
        .unwrap();
        let request = crate::pipeline::PipelineGenerateRequest::new(crate::GenerateRequest::new(
            crate::GeneratePrompt::TokenIds(Vec::new()),
        ))
        .with_input("rows", Value::from_slice_f32(&[0.0; 8], &[2, 4]).unwrap());
        let mut plan = super::super::workflow::WorkflowExecutionPlan::new_hosted(
            &runtime,
            request,
            &["test.backend-sentinel"],
        )
        .unwrap();
        let mut sentinel = BackendSentinel { invocations: 0 };
        let error = {
            let mut host: Option<&mut dyn super::super::workflow::WorkflowNodeHost> =
                Some(&mut sentinel);
            match plan.execute_retained_with_host(&mut host) {
                Ok(_) => panic!("W=2 without batch_capacity reached backend execution"),
                Err(error) => error,
            }
        };
        assert!(matches!(
            error.downcast_ref::<super::super::batching::BatchContractError>(),
            Some(
                super::super::batching::BatchContractError::UndeclaredCapacity {
                    request_count: 2,
                    ..
                }
            )
        ));
        assert_eq!(
            sentinel.invocations, 0,
            "admission must reject before the backend sentinel can execute"
        );

        drop(plan);
        drop(runtime);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn inferred_island_contract_refuses_unsupported_workflow_dtype() {
        for dtype in [
            nxrt_model_io::DataType::String,
            nxrt_model_io::DataType::Float64,
            nxrt_model_io::DataType::Uint4,
        ] {
            let inferred = nxrt_model_io::TensorInfo {
                name: "unsupported".into(),
                dtype,
                shape: vec![1, 4],
            };
            assert!(session_tensor_contract(&inferred).is_none());
            assert!(
                component_with_inferred_ports(
                    &component(ComponentImplementation::Onnx {
                        artifact: "unsupported.onnx".into(),
                    }),
                    &[inferred],
                    &[],
                )
                .is_none()
            );
        }
    }

    #[test]
    fn inferred_shared_layout_requires_static_singleton_or_scalar_shape() {
        for shape in [vec![], vec![1], vec![1, 4]] {
            let inferred = nxrt_model_io::TensorInfo {
                name: "constant".into(),
                dtype: nxrt_model_io::DataType::Int64,
                shape,
            };
            assert!(matches!(
                session_tensor_contract(&inferred).map(|contract| contract.batch_layout),
                Some(nxrt_metadata::BatchLayout::Shared)
            ));
            let resolved = component_with_inferred_ports(
                &component(ComponentImplementation::Onnx {
                    artifact: "static.onnx".into(),
                }),
                &[inferred],
                &[],
            )
            .expect("static singleton shape has a known shared layout");
            assert!(!requires_batch_admission_boundary(&resolved));
        }

        for shape in [vec![2, 4], vec![1, -1]] {
            let inferred = nxrt_model_io::TensorInfo {
                name: "ambiguous".into(),
                dtype: nxrt_model_io::DataType::Float32,
                shape,
            };
            assert!(session_tensor_contract(&inferred).is_none());
            assert!(
                component_with_inferred_ports(
                    &component(ComponentImplementation::Onnx {
                        artifact: "ambiguous.onnx".into(),
                    }),
                    &[inferred],
                    &[],
                )
                .is_none()
            );
        }
    }

    #[test]
    fn external_initializers_are_linked_by_path_without_copying_bytes() {
        let test_root = std::env::current_dir()
            .unwrap()
            .join("target")
            .join(format!("island-external-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&test_root);
        std::fs::create_dir_all(&test_root).unwrap();
        let model_path = test_root.join("source.onnx");
        std::fs::write(&model_path, []).unwrap();
        let weights_path = test_root.join("weights.bin");
        std::fs::write(&weights_path, b"0123456789abcdef").unwrap();
        let mut initializer = TensorProto {
            name: "weight".to_string(),
            data_location: tensor_proto::DataLocation::External as i32,
            external_data: vec![
                nxrt_loader::proto::onnx::StringStringEntryProto {
                    key: "location".to_string(),
                    value: "weights.bin".to_string(),
                },
                nxrt_loader::proto::onnx::StringStringEntryProto {
                    key: "offset".to_string(),
                    value: "4".to_string(),
                },
                nxrt_loader::proto::onnx::StringStringEntryProto {
                    key: "length".to_string(),
                    value: "8".to_string(),
                },
                nxrt_loader::proto::onnx::StringStringEntryProto {
                    key: "checksum".to_string(),
                    value: "unchanged".to_string(),
                },
            ],
            ..Default::default()
        };
        let mut files = BTreeMap::new();
        let mut names = BTreeMap::new();
        collect_external_initializers(
            std::slice::from_mut(&mut initializer),
            &model_path,
            "island0_c0_",
            &mut files,
            &mut names,
        )
        .unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files.values().next().unwrap().len, 16);
        assert_eq!(
            initializer
                .external_data
                .iter()
                .find(|entry| entry.key == "offset")
                .unwrap()
                .value,
            "4"
        );
        assert_eq!(
            initializer
                .external_data
                .iter()
                .find(|entry| entry.key == "length")
                .unwrap()
                .value,
            "8"
        );
        assert_eq!(
            initializer
                .external_data
                .iter()
                .find(|entry| entry.key == "checksum")
                .unwrap()
                .value,
            "unchanged"
        );

        let linked = std::sync::Arc::new(LinkedModel {
            bytes: b"linked-model".to_vec(),
            inputs: BTreeMap::new(),
            outputs: BTreeMap::new(),
            capture_declines: Vec::new(),
            external_files: files.into_values().collect(),
            node_count: 0,
            initializer_bytes: 16,
        });
        let linked_paths = (0..4)
            .map(|_| {
                let linked = std::sync::Arc::clone(&linked);
                std::thread::spawn(move || materialize_linked_model(&linked).unwrap())
            })
            .map(|thread| thread.join().unwrap())
            .collect::<Vec<_>>();
        assert!(linked_paths.windows(2).all(|paths| paths[0] == paths[1]));
        let linked_path = linked_paths[0].clone();
        let linked_weights = linked_path.parent().unwrap().join("island0_c0_external_0");
        assert_eq!(std::fs::read(&linked_weights).unwrap(), b"0123456789abcdef");
        assert_eq!(std::fs::read(&linked_path).unwrap(), b"linked-model");
        let linked_directory = linked_path.parent().unwrap().to_path_buf();

        let replacement = test_root.join("replacement.bin");
        std::fs::write(&replacement, b"fedcba9876543210").unwrap();
        // Construct the timestamp collision: replacing a bank must invalidate
        // the cache even on filesystems where fast writes share a timestamp.
        let original_modified = std::fs::metadata(&weights_path)
            .unwrap()
            .modified()
            .unwrap();
        std::fs::File::options()
            .write(true)
            .open(&replacement)
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(original_modified))
            .unwrap();
        assert_eq!(
            std::fs::metadata(&replacement).unwrap().modified().unwrap(),
            original_modified
        );
        assert_eq!(
            std::fs::metadata(&replacement).unwrap().len(),
            std::fs::metadata(&weights_path).unwrap().len()
        );
        std::fs::rename(replacement, &weights_path).unwrap();
        let replacement_linked_path = materialize_linked_model(&linked).unwrap();
        assert_ne!(replacement_linked_path, linked_path);
        assert_eq!(
            std::fs::read(
                replacement_linked_path
                    .parent()
                    .unwrap()
                    .join("island0_c0_external_0")
            )
            .unwrap(),
            b"fedcba9876543210"
        );
        let replacement_linked_directory = replacement_linked_path.parent().unwrap().to_path_buf();
        std::fs::remove_dir_all(test_root).unwrap();
        std::fs::remove_dir_all(linked_directory).unwrap();
        std::fs::remove_dir_all(replacement_linked_directory).unwrap();
    }

    #[test]
    fn fused_session_residency_counts_each_linked_initializer_copy() {
        let initializer = || TensorProto {
            data_type: 1,
            dims: vec![1],
            raw_data: vec![0; 4],
            ..Default::default()
        };
        let linked = ModelProto {
            graph: Some(GraphProto {
                initializer: vec![initializer(), initializer()],
                ..Default::default()
            }),
            ..Default::default()
        };

        assert_eq!(linked_initializer_bytes(&linked).unwrap(), 8);
    }

    #[test]
    fn only_pure_fixed_onnx_components_are_fusible() {
        let mut onnx = component(ComponentImplementation::Onnx {
            artifact: "policy.onnx".into(),
        });
        assert!(is_fusible_component(&onnx));

        onnx.effects.push("stream".into());
        assert!(!is_fusible_component(&onnx));
        onnx.effects.clear();
        onnx.application_overridable = true;
        assert!(is_fusible_component(&onnx));

        let adapter = component(ComponentImplementation::Adapter {
            abi: "onnx-genai.grammar-guidance".into(),
            version: "1".into(),
            artifact: None,
        });
        assert!(!is_fusible_component(&adapter));
    }

    #[test]
    fn sampler_fusion_requires_the_per_row_batching_abi() {
        let mut sampler = component(ComponentImplementation::Onnx {
            artifact: "sampler.onnx".into(),
        });
        sampler.contract = Some(nxrt_metadata::ComponentContract {
            id: "onnx-genai.token-sampler".into(),
            version: "1".into(),
            bindings: BTreeMap::from([
                ("logits".into(), "logits".into()),
                ("token".into(), "token".into()),
            ]),
            parameters: BTreeMap::new(),
            equivalence: Default::default(),
        });
        assert!(!is_fusible_component(&sampler));

        for (role, dtype, rank) in [
            ("logits", "float32", 2),
            ("active", "bool", 1),
            ("done", "bool", 1),
            ("temperature", "float32", 1),
            ("top_k", "int64", 1),
            ("top_p", "float32", 1),
            ("min_p", "float32", 1),
            ("seed", "int64", 1),
            ("counter", "int64", 1),
        ] {
            sampler
                .ports
                .inputs
                .insert(role.into(), batch_tensor(dtype, rank));
        }
        for (role, dtype) in [("token", "int64"), ("next_counter", "int64")] {
            sampler
                .ports
                .outputs
                .insert(role.into(), batch_tensor(dtype, 1));
        }
        {
            let contract = sampler.contract.as_mut().unwrap();
            contract.version = "2".into();
            for role in [
                "logits",
                "active",
                "done",
                "temperature",
                "top_k",
                "top_p",
                "min_p",
                "seed",
                "counter",
            ] {
                contract.bindings.insert(role.into(), role.into());
            }
            for role in ["token", "next_counter"] {
                contract.bindings.insert(role.into(), role.into());
            }
            contract.parameters.insert(
                "batching".into(),
                nxrt_metadata::ScalarValue::String("per_row".into()),
            );
            contract.parameters.insert(
                "inactive_rows".into(),
                nxrt_metadata::ScalarValue::String("preserve".into()),
            );
        }
        assert!(is_fusible_component(&sampler));

        sampler.ports.outputs.get_mut("token").unwrap().shape = Vec::new();
        assert!(!is_fusible_component(&sampler));
        sampler
            .ports
            .outputs
            .insert("token".into(), batch_tensor("int64", 1));
        sampler.ports.inputs.get_mut("logits").unwrap().shape[0] =
            nxrt_metadata::TensorDimension::Symbol("policy.token_sampler.batch".into());
        assert!(!is_fusible_component(&sampler));
        sampler
            .ports
            .inputs
            .insert("logits".into(), batch_tensor("float32", 2));
        assert!(is_fusible_component(&sampler));
        sampler
            .ports
            .inputs
            .insert("grammar_mask".into(), batch_tensor("bool", 2));
        sampler
            .contract
            .as_mut()
            .unwrap()
            .bindings
            .insert("grammar_mask".into(), "grammar_mask".into());
        assert!(!is_fusible_component(&sampler));
        sampler.ports.inputs.remove("grammar_mask");
        sampler
            .contract
            .as_mut()
            .unwrap()
            .bindings
            .remove("grammar_mask");

        sampler
            .contract
            .as_mut()
            .unwrap()
            .bindings
            .insert("active".into(), "logits".into());
        assert!(!is_fusible_component(&sampler));
        sampler
            .contract
            .as_mut()
            .unwrap()
            .bindings
            .insert("active".into(), "active".into());
        sampler
            .contract
            .as_mut()
            .unwrap()
            .bindings
            .remove("counter");
        assert!(!is_fusible_component(&sampler));

        sampler
            .contract
            .as_mut()
            .unwrap()
            .bindings
            .insert("counter".into(), "counter".into());
        sampler
            .ports
            .inputs
            .insert("temperature".into(), batch_tensor("float32", 2));
        assert!(!is_fusible_component(&sampler));
    }

    #[test]
    fn termination_and_state_fusion_require_heterogeneous_batch_contracts() {
        let parameters = BTreeMap::from([
            (
                "batching".into(),
                nxrt_metadata::ScalarValue::String("per_row".into()),
            ),
            (
                "inactive_rows".into(),
                nxrt_metadata::ScalarValue::String("preserve".into()),
            ),
        ]);
        let mut termination = component(ComponentImplementation::Onnx {
            artifact: "termination.onnx".into(),
        });
        for (role, dtype, rank) in [
            ("tokens", "int64", 1),
            ("active", "bool", 1),
            ("eos_ids", "int64", 2),
            ("eos_lengths", "int64", 1),
            ("max_iterations", "int64", 1),
        ] {
            termination
                .ports
                .inputs
                .insert(role.into(), batch_tensor(dtype, rank));
        }
        for role in ["done", "next_active"] {
            termination
                .ports
                .outputs
                .insert(role.into(), batch_tensor("bool", 1));
        }
        termination
            .ports
            .outputs
            .insert("continue".into(), singleton_tensor("bool"));
        termination.contract = Some(nxrt_metadata::ComponentContract {
            id: "onnx-genai.termination-predicate".into(),
            version: "2".into(),
            bindings: [
                "tokens",
                "active",
                "eos_ids",
                "eos_lengths",
                "iteration",
                "max_iterations",
                "done",
                "next_active",
                "continue",
            ]
            .into_iter()
            .map(|role| (role.into(), role.into()))
            .collect(),
            parameters: parameters.clone(),
            equivalence: Default::default(),
        });
        termination
            .ports
            .inputs
            .insert("iteration".into(), singleton_tensor("int64"));
        assert!(is_fusible_component(&termination));
        termination
            .contract
            .as_mut()
            .unwrap()
            .bindings
            .insert("request_scalar".into(), "request_scalar".into());
        assert!(!is_fusible_component(&termination));
        termination
            .contract
            .as_mut()
            .unwrap()
            .bindings
            .remove("request_scalar");
        let next_active = termination
            .contract
            .as_mut()
            .unwrap()
            .bindings
            .remove("next_active")
            .unwrap();
        assert!(!is_fusible_component(&termination));
        termination
            .contract
            .as_mut()
            .unwrap()
            .bindings
            .insert("next_active".into(), next_active);
        termination
            .ports
            .outputs
            .insert("continue".into(), batch_tensor("bool", 1));
        assert!(!is_fusible_component(&termination));
        termination
            .ports
            .outputs
            .insert("continue".into(), singleton_tensor("bool"));
        termination
            .ports
            .inputs
            .insert("max_iterations".into(), batch_tensor("int64", 1));
        assert!(is_fusible_component(&termination));
        termination
            .ports
            .inputs
            .insert("eos_ids".into(), batch_tensor("int64", 1));
        assert!(!is_fusible_component(&termination));

        let mut state = component(ComponentImplementation::Onnx {
            artifact: "state.onnx".into(),
        });
        state
            .ports
            .inputs
            .insert("current".into(), batch_tensor("int64", 2));
        state
            .ports
            .inputs
            .insert("update".into(), batch_tensor("int64", 2));
        state
            .ports
            .inputs
            .insert("active".into(), batch_tensor("bool", 1));
        state
            .ports
            .inputs
            .insert("done".into(), batch_tensor("bool", 1));
        state
            .ports
            .outputs
            .insert("next".into(), batch_tensor("int64", 2));
        state.contract = Some(nxrt_metadata::ComponentContract {
            id: "onnx-genai.state-update".into(),
            version: "2".into(),
            bindings: ["current", "update", "active", "done", "next"]
                .into_iter()
                .map(|role| (role.into(), role.into()))
                .collect(),
            parameters,
            equivalence: Default::default(),
        });
        assert!(is_fusible_component(&state));
        state
            .ports
            .outputs
            .insert("next".into(), batch_tensor("float32", 2));
        assert!(!is_fusible_component(&state));
    }

    #[test]
    fn linker_alpha_renames_artifact_local_symbols_with_different_runtime_extents() {
        // Both source artifacts call their independent dynamic axis `sequence`.
        // The first invocation binds it to 2 while the second binds it to 5.
        // Once linked, preserving the original spelling would falsely make
        // those axes equal in the combined ONNX graph.
        let mut first = GraphProto {
            input: vec![symbolic_tensor("first_input", "sequence")],
            output: vec![symbolic_tensor("first_output", "sequence")],
            value_info: vec![symbolic_tensor("first_internal", "sequence")],
            ..Default::default()
        };
        let mut second = GraphProto {
            input: vec![symbolic_tensor("second_input", "sequence")],
            output: vec![symbolic_tensor("second_output", "sequence")],
            value_info: vec![symbolic_tensor("second_internal", "sequence")],
            ..Default::default()
        };

        alpha_rename_graph_dim_params(&mut first, "island0_c0_");
        alpha_rename_graph_dim_params(&mut second, "island0_c1_");

        assert_eq!(symbol(&first.input[0]), symbol(&first.output[0]));
        assert_eq!(symbol(&first.input[0]), symbol(&first.value_info[0]));
        assert_eq!(symbol(&second.input[0]), symbol(&second.output[0]));
        assert_eq!(symbol(&second.input[0]), symbol(&second.value_info[0]));
        assert_ne!(symbol(&first.input[0]), symbol(&second.input[0]));

        let runtime_extents = BTreeMap::from([
            (symbol(&first.input[0]).to_string(), 2_i64),
            (symbol(&second.input[0]).to_string(), 5_i64),
        ]);
        assert_eq!(runtime_extents.len(), 2);
    }

    #[test]
    fn linker_preserves_unique_local_function_identity_and_renames_collisions() {
        fn source(op_type: &str) -> ModelProto {
            ModelProto {
                graph: Some(GraphProto {
                    node: vec![nxrt_loader::proto::onnx::NodeProto {
                        domain: "com.microsoft".into(),
                        op_type: "SkipNorm".into(),
                        ..Default::default()
                    }],
                    ..Default::default()
                }),
                functions: vec![nxrt_loader::proto::onnx::FunctionProto {
                    domain: "com.microsoft".into(),
                    name: "SkipNorm".into(),
                    node: vec![nxrt_loader::proto::onnx::NodeProto {
                        op_type: op_type.into(),
                        ..Default::default()
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            }
        }

        let mut linked = ModelProto::default();
        let mut first = source("Add");
        merge_local_functions(&mut linked.functions, &mut first, 0, 0);
        assert_eq!(linked.functions[0].name, "SkipNorm");
        assert_eq!(first.graph.unwrap().node[0].op_type, "SkipNorm");

        let mut identical = source("Add");
        merge_local_functions(&mut linked.functions, &mut identical, 0, 1);
        assert_eq!(linked.functions.len(), 1);
        assert_eq!(identical.graph.unwrap().node[0].op_type, "SkipNorm");

        let mut collision = source("Mul");
        merge_local_functions(&mut linked.functions, &mut collision, 0, 2);
        assert_eq!(linked.functions.len(), 2);
        assert_eq!(linked.functions[1].name, "island0_component2__SkipNorm");
        assert_eq!(
            collision.graph.unwrap().node[0].op_type,
            "island0_component2__SkipNorm"
        );
    }
}
