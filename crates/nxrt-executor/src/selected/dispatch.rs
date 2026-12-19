use super::*;
use nxrt_ep_api::{
    ExecutionProviderCapabilities, ExternalMmapRegion, MmapRegionSource, WeightHandleError,
};
use smallvec::SmallVec;

/// Validate a metadata-only graph-kernel response while output storage is still
/// unallocated. The kernel reports positional slots; execution stores present
/// outputs compactly. A rejection publishes no partial shape facts.
pub(super) fn validate_graph_metadata_output_shapes(
    graph: &Graph,
    node: &Node,
    inputs: &[Option<ValueId>],
    shapes: Vec<Vec<usize>>,
    resolved: &FastMap<ValueId, Vec<usize>>,
    provider: &str,
) -> Result<Vec<Vec<usize>>> {
    let fail = |detail: String| {
        RuntimeError::Ep(EpError::KernelFailed(format!(
            "provider '{provider}' graph node #{} ('{}') metadata output shapes: {detail}",
            node.id().0,
            node.op_type,
        )))
    };
    if shapes.len() != node.outputs().len() {
        return Err(fail(format!(
            "kernel returned {} output slots, expected {}; preserve every positional output slot, including omitted outputs",
            shapes.len(),
            node.outputs().len(),
        )));
    }
    // Keep already declared symbolic equalities local to this boundary. The
    // unresolved output may bind new symbols, but cannot disagree with an
    // actual input or another axis/output bearing the same symbol.
    let mut symbols = HashMap::<SymbolId, usize>::new();
    let mut bind = |fact: &Dim,
                    actual: usize,
                    kind: &str,
                    index: usize,
                    axis: usize|
     -> Result<()> {
        if let Dim::Symbolic(symbol) = fact {
            if let Some(expected) = symbols.get(symbol)
                && *expected != actual
            {
                return Err(fail(format!(
                    "{kind} {index} axis {axis} returned {actual}, but symbolic dimension {symbol:?} already resolves to {expected}; preserve declared dimension equalities",
                )));
            }
            symbols.insert(*symbol, actual);
        }
        Ok(())
    };
    for &input in inputs.iter().flatten() {
        if let Some(actual) = resolved.get(&input)
            && let Some(declared) = graph.value(input).tensor_shape()
        {
            for (axis, (fact, &extent)) in declared.iter().zip(actual).enumerate() {
                bind(fact, extent, "input value", input.0 as usize, axis)?;
            }
        }
    }
    let mut present = Vec::with_capacity(node.outputs().len());
    for (slot, (output, shape)) in node.outputs().iter().zip(shapes).enumerate() {
        let Some(output) = output else {
            continue;
        };
        let value = graph.value(*output);
        if let Some(declared) = value.tensor_shape() {
            if declared.len() != shape.len() {
                return Err(fail(format!(
                    "output slot {slot} value#{} {:?} returned rank {} shape {shape:?}, but the graph declares rank {}; preserve declared rank",
                    output.0,
                    value.name,
                    shape.len(),
                    declared.len(),
                )));
            }
            for (axis, (fact, &actual)) in declared.iter().zip(&shape).enumerate() {
                bind(fact, actual, "output slot", slot, axis)?;
                if let Some(expected) = fact.as_static()
                    && expected != actual
                {
                    return Err(fail(format!(
                        "output slot {slot} value#{} {:?} axis {axis} returned {actual}, but the graph declares static extent {expected}; preserve the source's static shape facts",
                        output.0, value.name,
                    )));
                }
            }
        }
        if let Some(expected) = resolved.get(output)
            && expected != &shape
        {
            return Err(fail(format!(
                "output slot {slot} value#{} {:?} returned {shape:?}, but this execution resolved {expected:?}; return shapes consistent with the actual input/boundary facts",
                output.0, value.name,
            )));
        }
        let dtype = value.tensor_dtype().ok_or_else(|| fail(format!(
            "output slot {slot} value#{} has no tensor dtype; declare a concrete raw tensor boundary", output.0,
        )))?;
        if dtype.bit_size() == 0 {
            return Err(fail(format!(
                "output slot {slot} value#{} has unsupported variable-width or undefined dtype {dtype:?}; declare a raw tensor output",
                output.0,
            )));
        }
        if shape.iter().any(|&extent| extent > i64::MAX as usize) {
            return Err(fail(format!(
                "output slot {slot} value#{} shape {shape:?} exceeds representable tensor dimensions; return extents at most INT64_MAX",
                output.0,
            )));
        }
        let bytes = nxrt_ir::checked_numel(&shape)
            .and_then(|elements| dtype.checked_storage_bytes(elements))
            .ok_or_else(|| fail(format!(
                "output slot {slot} value#{} {dtype:?} shape {shape:?} exceeds addressable storage; return checked concrete output geometry", output.0,
            )))?;
        std::alloc::Layout::array::<u8>(bytes).map_err(|_| fail(format!(
            "output slot {slot} value#{} {dtype:?} shape {shape:?} ({bytes} bytes) exceeds addressable allocation layout; reduce the output extent", output.0,
        )))?;
        present.push(shape);
    }
    Ok(present)
}

/// Bindings retain actual source borrows or page owners until compute settles.
enum LazyInputBinding<'a> {
    Paged {
        _page: nxrt_ep_api::PagedWeight,
    },
    Mapped {
        _mapping: nxrt_ep_api::MappedWeight<'a>,
    },
}

/// Residency and execution consume the same completed routing snapshot. This
/// borrows existing provider/catalog ownership and retains the guard through
/// the operation's successful return, failure, worker joining and unwinding.
struct SnapshotResidencyDriver<'a> {
    provider: &'a dyn ExecutionProvider,
    executor: nxrt_ep_api::executor_artifacts::ExecutorInstanceId,
    inputs: &'a [Option<ValueId>],
    catalogs: &'a HashMap<ValueId, nxrt_ir::weight_layout::WeightRegionCatalog>,
    handles: &'a HashMap<ValueId, WeightHandle>,
}
impl nxrt_ep_api::routed_execution::RoutedDriver for SnapshotResidencyDriver<'_> {
    fn execute(
        &mut self,
        operation: nxrt_ep_api::routed_execution::RoutedOperation<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let mut guard = None;
        for value in self.inputs.iter().flatten() {
            // Cold metadata is not a runtime residency request. Only the
            // existing capability-negotiated lazy delivery protocol opts in.
            if !matches!(self.handles.get(value), Some(WeightHandle::Lazy(_))) {
                continue;
            }
            let Some(catalog) = self.catalogs.get(value) else {
                continue;
            };
            guard = self.provider.acquire_routed_residency_for_executor(
                self.executor,
                value.0 as u64,
                nxrt_ep_api::RoutedResidencyRequirement::HostKnownExperts {
                    experts: operation.routes().selected_experts(),
                },
                catalog,
            )?;
            if guard.is_some() {
                break;
            }
        }
        let _guard = guard;
        operation.run()
    }
}

/// Per-input-slot result of the strided-input materialization gate: `Some` with
/// the gathered contiguous bytes and their strides when a private temp was
/// needed for that slot, `None` when the input was used in place.
type MaterializedInputs = Vec<Option<(Vec<u8>, Vec<i64>)>>;

pub(super) fn workspace_input_metadata<'a>(
    inputs: &[Option<ValueId>],
    views: &[TensorView<'a>],
    weights: &'a HashMap<ValueId, WeightHandle>,
) -> SmallVec<[TensorMetadata<'a>; 16]> {
    views
        .iter()
        .enumerate()
        .map(|(index, view)| {
            // A lazy initializer is present even while its device view is absent.
            if view.is_absent()
                && let Some(handle) = inputs
                    .get(index)
                    .copied()
                    .flatten()
                    .and_then(|value| weights.get(&value))
            {
                let (dtype, shape) = match handle {
                    WeightHandle::Resident(weight) => (weight.dtype, weight.shape.as_slice()),
                    WeightHandle::Lazy(weight) => (weight.dtype, weight.shape.as_slice()),
                };
                return TensorMetadata::new(dtype, shape, true);
            }
            TensorMetadata::new(view.dtype, view.shape, !view.is_absent())
        })
        .collect()
}

pub(super) fn refill_contiguous_strides(strides: &mut Vec<i64>, shape: &[usize]) -> Result<()> {
    let plan = nxrt_ir::ContiguousStridePlan::new(shape)?;
    strides.resize(shape.len(), 0);
    plan.write(strides)?;
    Ok(())
}

fn refill_contiguous_strides_inline(
    strides: &mut SmallVec<[i64; 6]>,
    shape: &[usize],
) -> Result<()> {
    let plan = nxrt_ir::ContiguousStridePlan::new(shape)?;
    strides.resize(shape.len(), 0);
    plan.write(strides)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn refill_in_info(
    info: &mut InInfo,
    present: bool,
    dtype: DataType,
    shape: &[usize],
    strides: Option<&[i64]>,
    byte_offset: usize,
    base_ptr: *const std::ffi::c_void,
    device: nxrt_ir::DeviceId,
    backing: TensorBacking,
    root_len: usize,
    lazy_unresolved: bool,
    prepared_unresolved: bool,
) -> Result<()> {
    // Complete fallible layout preparation before publishing descriptor fields.
    match strides {
        Some(s) if s.len() != shape.len() => {
            return Err(nxrt_ir::IrError::InvalidLayout {
                shape: shape.to_vec(),
                reason: format!(
                    "input strides rank {} differs from shape rank {}",
                    s.len(),
                    shape.len()
                ),
            }
            .into());
        }
        Some(s) => {
            info.strides.clear();
            info.strides.extend_from_slice(s);
        }
        None => refill_contiguous_strides(&mut info.strides, shape)?,
    }
    info.backing_source_value = None;
    info.present = present;
    info.dtype = dtype;
    info.shape.clear();
    info.shape.extend_from_slice(shape);
    info.byte_offset = byte_offset;
    info.base_ptr = base_ptr as usize;
    info.device = device;
    info.backing = backing;
    info.root_len = root_len;
    info.lazy_unresolved = lazy_unresolved;
    info.prepared_unresolved = prepared_unresolved;
    Ok(())
}

struct WeightStoreRegionSource<'a>(&'a nxrt_loader::weights::WeightStore);

impl MmapRegionSource for WeightStoreRegionSource<'_> {
    fn region_bytes(
        &self,
        region: &ExternalMmapRegion,
    ) -> std::result::Result<&[u8], WeightHandleError> {
        self.0
            .mmap_region_bytes(region.mapping_id, region.offset, region.len)
            .ok_or_else(|| {
                WeightHandleError::InvalidResident(format!(
                    "external mmap region id={} offset={} len={} is no longer available",
                    region.mapping_id, region.offset, region.len
                ))
            })
    }

    fn full_mapping_bytes(&self, mapping_id: usize) -> Option<&[u8]> {
        self.0.mmap_full_bytes(mapping_id)
    }
}

impl Executor {
    /// Dispatch one plan node to its execution path (control-flow, sequence, or
    /// leaf kernel). Shared by the eager loop and the segmented runner.
    ///
    /// When tracing is enabled, opens one span per op so the dispatched kernel
    /// can attach kernel-variant and capture-rejection reasons via
    /// [`annotate_current_span_with`]; `capture` records the node's device-graph
    /// disposition onto that span. When tracing is disabled this costs a single
    /// relaxed atomic load and never allocates.
    pub(super) fn exec_plan_node(
        &mut self,
        pi: usize,
        resolved: &mut FastMap<ValueId, Vec<usize>>,
        outer_scope: &HashMap<String, Tensor>,
        external: &ExternalBindings<'_>,
        capture: OpCaptureTrace<'_>,
    ) -> Result<()> {
        // Dispatch by op-type/domain borrowed straight from the node, so a
        // steady-state decode step compares `&str`s and never clones the
        // op-type/domain `String`s per node. The immutable borrow of
        // `self.graph` is confined to this block and dropped before the
        // `&mut self` dispatch below; the span guard it yields owns its name
        // (and a cheap `Arc`-clone of the trace context), so it borrows nothing
        // from `self` and can stay live across the dispatch.
        let (is_control_flow, is_sequence, _span) = {
            let node = self.graph.node(self.plan[pi].node_id);
            let is_control_flow =
                !self.plan[pi].graph_kernel && is_control_flow_op(&node.op_type, node.domain());
            let is_sequence = is_sequence_op(&node.op_type, node.domain());
            // Open the span only when tracing is live so an untraced decode step
            // never allocates a span name or touches the thread-local span stack.
            // Everything that clones a node field lives inside this closure for
            // the same reason: an untraced step must not pay for identity it is
            // never going to record.
            let span = self.trace.is_enabled().then(|| {
                // Every op span comes from this one line, so its source location
                // would be the same string on all of them; the node args below
                // identify each span far better. Keeping it cost 22% of a trace.
                let span = self.trace.span(node.op_type.clone(), "op").without_source();
                // Identify *which* node this is. The span name stays the bare op
                // type so Perfetto still aggregates all `MatMul`s together; the
                // identity rides along as args. A model has hundreds of
                // same-typed nodes, and without this a slow one cannot be told
                // from a fast one.
                //
                // Device is stamped here rather than by each kernel. Kernels have
                // to opt in to annotating themselves and in practice most never
                // do -- the CPU provider annotates 11 of its 122 kernels, the
                // CUDA provider annotated none -- so a per-kernel convention
                // leaves most of a trace unlabelled. The node's placement is
                // known here for every node on every provider, which makes the
                // coverage structural instead of something each kernel must
                // remember.
                annotate_current_span_with(|| {
                    let mut args = Args::new().with("node_id", node.id().0 as u64);
                    if !node.name.is_empty() {
                        args = args.with("node", node.name.clone());
                    }
                    // Only non-default domains are worth the bytes: `Attention`
                    // and `MatMulNBits` exist in both the default and
                    // `com.microsoft` domains, so the op type alone is ambiguous
                    // for custom ops.
                    if !node.domain().is_empty() {
                        args = args.with("domain", node.domain());
                    }
                    if let Some(device) = node.device {
                        args = args.with(
                            nxrt_ep_api::tracing_helpers::ARG_DEVICE,
                            device.device_type.trace_name().into_owned(),
                        );
                    }
                    args
                });
                // Span is now active on this thread; stamp the capture disposition
                // (and let the kernel below stamp its selected variant).
                capture.annotate();
                span
            });
            (is_control_flow, is_sequence, span)
        };
        if is_control_flow {
            self.exec_control_flow(pi, resolved, outer_scope, external)
        } else if optional_ops::is_optional_op(
            &self.graph.node(self.plan[pi].node_id).op_type,
            self.graph.node(self.plan[pi].node_id).domain(),
        ) {
            self.exec_optional_node(pi, resolved, external)
        } else if is_sequence {
            self.exec_sequence_node(pi, resolved, external)
        } else {
            self.exec_kernel_node(pi, resolved, external, capture)
        }
    }

    /// Execute every plan node eagerly on the stream (no capture).
    ///
    /// F5 Stage 2: when `elided` is `Some`, the plan-node indices it contains are
    /// pure invariant view nodes whose zero-copy output aliases have already been
    /// reinstated into `self.views` for this step, so their re-dispatch is skipped.
    /// The set is empty (or `None`) on every non-Stage-2 run, so ordinary steps
    /// pay only one `HashSet::is_empty`/`contains` check per node.
    pub(super) fn run_plan_eager(
        &mut self,
        resolved: &mut FastMap<ValueId, Vec<usize>>,
        outer_scope: &HashMap<String, Tensor>,
        external: &ExternalBindings<'_>,
        elided: Option<&HashSet<usize>>,
    ) -> Result<()> {
        let elided = elided.filter(|set| !set.is_empty());
        if profile_ops_enabled() {
            let sync = profile_ops_sync();
            let by_shape = profile_ops_by_shape();
            let run_start = Instant::now();
            let mut timings: HashMap<String, (Duration, usize)> = HashMap::new();
            for pi in 0..self.plan.len() {
                if elided.is_some_and(|set| set.contains(&pi)) {
                    continue;
                }
                self.prefetch_lazy_weights_after(pi)?;
                if sync {
                    // Drain look-ahead transfers queued for later nodes before
                    // timing, so they are not charged to this node.
                    self.ep.sync()?;
                }
                let node = self.graph.node(self.plan[pi].node_id);
                let mut key = node.op_type.clone();
                let first_output = node.outputs().first().copied().flatten();
                let start = Instant::now();
                let mut result =
                    self.exec_plan_node(pi, resolved, outer_scope, external, OpCaptureTrace::Eager);
                if sync && result.is_ok() {
                    result = self.ep.sync().map_err(Into::into);
                }
                let elapsed = start.elapsed();
                if by_shape && let Some(shape) = first_output.and_then(|value| resolved.get(&value))
                {
                    key = format!("{key} {shape:?}");
                }
                let entry = timings.entry(key).or_insert((Duration::ZERO, 0));
                entry.0 += elapsed;
                entry.1 += 1;
                result?;
                self.release_dead_values(pi, external);
            }
            print_op_profile(run_start.elapsed(), timings);
        } else {
            for pi in 0..self.plan.len() {
                if elided.is_some_and(|set| set.contains(&pi)) {
                    continue;
                }
                self.prefetch_lazy_weights_after(pi)?;
                self.exec_plan_node(pi, resolved, outer_scope, external, OpCaptureTrace::Eager)?;
                self.release_dead_values(pi, external);
            }
        }
        Ok(())
    }

    /// Release the buffers of values whose last consumer was plan node `pi`.
    ///
    /// The guards mirror the in-place-overwrite path: anything the caller owns,
    /// anything aliased by a view, and anything a sequence or shared buffer still
    /// refers to is left alone. A value that fails a guard simply stays resident,
    /// which is the pre-existing behaviour for every value.
    /// Free the buffers of values whose last consumer was node `pi`.
    ///
    /// The guard list is deliberately the same one `inplace_input` applies,
    /// because both are asking the same question: may this buffer be taken away
    /// from the value that currently holds it? Any guard added there belongs
    /// here too.
    ///
    /// A value that is aliased -- by a view, by a sequence's shared storage --
    /// is never released, even after every alias has died. `pinned` records
    /// that a value was ever an alias source and is only cleared between runs,
    /// so it is a deliberately conservative over-approximation. Releasing on
    /// the exact liveness test (`views` no longer names it as a source) would
    /// be wrong for the decode memo, which restores a step's view table from
    /// `retained_views` on the *next* run and expects the source buffer to
    /// still be resident. Measured cost of the conservative choice on the
    /// vision encoder is 36 MiB out of ~12 GB reclaimed, which does not buy an
    /// aliasing analysis that has to be right across runs.
    fn try_release_dead_buffer(&mut self, vid: ValueId, external: &ExternalBindings<'_>) {
        if external.inputs.contains_key(&vid)
            || external.outputs.contains_key(&vid)
            || self.graph_output_set.contains(&vid)
            || self.shared_buffers.contains_key(&vid)
            || self.seq_elem_values.contains_key(&vid)
        {
            return;
        }
        // Only free values produced by a node in this graph (never graph inputs
        // or initializers), and never free outputs of a memoized `If`.
        let Some(producer) = self.graph.try_value(vid).and_then(|value| value.producer()) else {
            return;
        };
        if self.if_last_predicate.contains_key(&producer) {
            return;
        }
        if self.buffers.get(&vid).is_some_and(|b| b.is_borrowed()) {
            return;
        }
        if let Some(buffer) = self.buffers.remove(&vid) {
            self.buffer_shapes.remove(&vid);
            self.buffer_logical_lens.remove(&vid);
            // During a streaming transient run, dead intermediate buffers are
            // strictly stream-ordered on the EP stream; recycling them into a
            // bounded in-run free pool avoids repeated device allocation and
            // deferred-release churn across identical transformer layers.
            const MAX_STREAMING_POOL_ENTRIES: usize = 64;
            if self.streaming_transient_run
                && !self.in_private_host_arena()
                && !buffer.is_borrowed()
                && self.streaming_free_pool.len() < MAX_STREAMING_POOL_ENTRIES
            {
                self.streaming_free_pool.push(buffer);
            } else {
                let _ = self.ep.deallocate(buffer);
            }
        }
    }

    fn release_dead_values(&mut self, pi: usize, external: &ExternalBindings<'_>) {
        if !self.release_dead_values_enabled && !self.streaming_transient_run {
            return;
        }
        let dead = std::mem::take(&mut self.plan[pi].dead_after);
        if self.streaming_transient_run {
            for &vid in &dead {
                self.string_values.remove(&vid);
                if let Some(view) = self.views.remove(&vid) {
                    let root = view.source;
                    let remaining =
                        if let Some(count) = self.streaming_view_refcounts.get_mut(&root) {
                            *count = count.saturating_sub(1);
                            *count
                        } else {
                            0
                        };
                    if remaining == 0 {
                        self.streaming_view_refcounts.remove(&root);
                        self.pinned.remove(&root);
                        if self.streaming_dead_view_roots.remove(&root) {
                            self.try_release_dead_buffer(root, external);
                        }
                    }
                    continue;
                }
                if self
                    .streaming_view_refcounts
                    .get(&vid)
                    .copied()
                    .unwrap_or(0)
                    > 0
                {
                    self.streaming_dead_view_roots.insert(vid);
                    continue;
                }
                self.pinned.remove(&vid);
                self.try_release_dead_buffer(vid, external);
            }
            self.plan[pi].dead_after = dead;
            return;
        }
        for &vid in &dead {
            self.string_values.remove(&vid);
            if external.inputs.contains_key(&vid)
                || external.outputs.contains_key(&vid)
                || self.pinned.contains(&vid)
                || self.shared_buffers.contains_key(&vid)
                || self.seq_elem_values.contains_key(&vid)
                || self.views.contains_key(&vid)
            {
                continue;
            }
            self.try_release_dead_buffer(vid, external);
        }
        self.plan[pi].dead_after = dead;
    }

    fn prefetch_lazy_weights_after(&self, pi: usize) -> Result<()> {
        if self.prefetch_lookahead_nodes == 0 {
            return Ok(());
        }
        let Some(lookahead) = pi.checked_add(self.prefetch_lookahead_nodes) else {
            return Ok(());
        };
        let Some(next) = self.plan.get(lookahead) else {
            return Ok(());
        };
        for vid in &next.lazy_weight_inputs {
            if self.plan[pi].lazy_weight_inputs.contains(vid) {
                continue;
            }
            if let Some(lazy) = self
                .weight_handles
                .get(vid)
                .and_then(|handle| handle.as_lazy())
                && self.ep.prefetch_lazy_weight_for_executor(
                    self.instance_id,
                    vid.0 as u64,
                    lazy,
                    &WeightStoreRegionSource(self.graph.weights().as_ref()),
                )?
            {
                self.prefetch_issue_nodes.lock().unwrap().insert(*vid, pi);
            }
        }
        Ok(())
    }

    /// Capture is cold: pin each actual owned lane once per segment. Inherited
    /// raw views cannot manufacture an independent capture ownership capability.
    pub(super) fn workspace_capture_resources(
        &mut self,
    ) -> Result<Vec<nxrt_ep_api::DeviceGraphResource>> {
        if self.parent_workspace_policy.is_some() {
            return Err(EpError::KernelFailed(
                "independent capture cannot pin a loaned enclosing workspace; capture through the parent executor that owns its backing".into()
            ).into());
        }
        let owners = self.workspaces.active_mut();
        [&owners.persistent, &owners.step]
            .into_iter()
            .flatten()
            .filter(|prepared| !prepared.buffer.is_empty())
            .map(|prepared| {
                prepared.buffer.device_graph_resource()?.ok_or_else(|| EpError::KernelFailed(
                    "device graph capture requires binding-owned workspace; allocate the lane through a provider that supplies generation-checked ownership before capture".into()
                ))
            })
            .collect::<nxrt_ep_api::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Run the plan against a [`CaptureSchedule`], interleaving captured device
    /// graphs with eager seam nodes.
    ///
    /// * [`RunMode::Capture`] records each captured segment into its own device
    ///   graph, then immediately replays it so the following eager seam node
    ///   reads real bytes from the stable seam buffers. Eager seam nodes execute
    ///   normally on the stream (not recorded).
    /// * [`RunMode::Replay`] launches each captured segment's installed graph in
    ///   order and re-runs only the eager seam nodes.
    ///
    /// Seam correctness relies on the executor's per-value buffer reuse: for a
    /// fixed decode shape, intermediate buffers keep the same device address
    /// every step, so a captured segment and the eager node on either side of a
    /// seam always read and write the same stable buffers.
    pub(super) fn run_plan_segmented(
        &mut self,
        schedule: &mut CaptureSchedule,
        mode: RunMode,
        resolved: &mut FastMap<ValueId, Vec<usize>>,
        outer_scope: &HashMap<String, Tensor>,
        external: &ExternalBindings<'_>,
    ) -> Result<bool> {
        let ep = Arc::clone(&self.ep);
        // Set once a control-flow branch flip retires the installed graph mid
        // replay: every remaining node then runs eagerly (its captured segment's
        // baked device pointers are stale) so the step still produces a correct
        // token. Only ever set in `RunMode::Replay`.
        let mut invalidated = false;
        for seg in &mut schedule.segments {
            if invalidated {
                // Graph retired earlier this step: run this segment's nodes
                // eagerly instead of replaying a stale installed graph.
                for pi in seg.start..seg.end {
                    self.exec_plan_node(
                        pi,
                        resolved,
                        outer_scope,
                        external,
                        OpCaptureTrace::Eager,
                    )?;
                }
                continue;
            }
            if seg.captured {
                match mode {
                    RunMode::Capture => {
                        let token = {
                            let resources = self.workspace_capture_resources()?;
                            let kernels = self.collect_segment_kernels(seg, resolved)?;
                            ep.begin_owned_device_graph_capture(
                                self.graph_owner,
                                self.graph_slot,
                                self.cap().device_graph_token,
                                &kernels,
                                resources,
                            )?
                        };
                        self.cap_mut().device_graph_token = Some(token);
                        // Any early return (`?`) while recording this segment
                        // must end the stream capture before it propagates —
                        // otherwise the stream stays wedged in capture mode and
                        // the caller's `reset_device_graph()` is a no-op (reset
                        // is rejected while capturing). The guard aborts the
                        // capture on drop; `disarm()` hands off to the normal
                        // `end_device_graph_capture()` on the success path.
                        let mut capture_guard = SegmentCaptureGuard::arm(ep.as_ref(), token);
                        for pi in seg.start..seg.end {
                            let node_id = self.plan[pi].node_id;
                            if let Err(error) = self.exec_plan_node(
                                pi,
                                resolved,
                                outer_scope,
                                external,
                                OpCaptureTrace::Captured,
                            ) {
                                // Record which node aborted recording so the
                                // capture retry loop can quarantine its op-type.
                                // Drop `capture_guard` explicitly to close the
                                // wedged stream capture before draining parked
                                // view-owner buffers and propagating the error.
                                self.last_capture_failed_node = Some(node_id);
                                drop(capture_guard);
                                let _ = self.drain_capture_deferred_frees();
                                return Err(error);
                            }
                        }
                        capture_guard.disarm();
                        ep.end_owned_device_graph_capture(token)?;
                        // Capture is closed: syncs are legal again. Free any
                        // view-owner buffers that `install_view_outputs` parked
                        // while recording (freeing mid-capture is rejected).
                        self.drain_capture_deferred_frees()?;
                        // Snapshot every zero-copy view installed inside this
                        // captured segment so `RunMode::Replay` can restore them
                        // for downstream eager seam nodes without re-running
                        // captured view ops.
                        seg.captured_views.clear();
                        seg.captured_bound_present_shapes.clear();
                        for pi in seg.start..seg.end {
                            for &ovid in &self.plan[pi].outputs {
                                if let Some(view) = self.views.get(&ovid) {
                                    seg.captured_views.push((ovid, view.clone()));
                                }
                                if let Some(shape) = self.bound_present_input_shapes.get(&ovid) {
                                    seg.captured_bound_present_shapes
                                        .push((ovid, shape.clone()));
                                }
                            }
                        }
                        ep.replay_owned_device_graph_segment(token, seg.graph_index)?;
                    }
                    RunMode::Replay => {
                        let token = self.cap().device_graph_token.ok_or_else(|| {
                            RuntimeError::Internal(
                                "segmented replay has no executor-owned graph token".into(),
                            )
                        })?;
                        ep.replay_owned_device_graph_segment(token, seg.graph_index)?;
                        for (vid, view) in &seg.captured_views {
                            self.pinned.insert(view.source);
                            resolved.insert(*vid, view.shape.clone());
                            self.views.insert(*vid, view.clone());
                        }
                        for (vid, shape) in &seg.captured_bound_present_shapes {
                            self.bound_present_input_shapes.insert(*vid, shape.clone());
                        }
                    }
                    RunMode::Eager => {
                        unreachable!("eager runs never build a segment schedule")
                    }
                }
            } else {
                for pi in seg.start..seg.end {
                    // Seam node: eager because some kernel/predicate declined
                    // capture. Surface that reason on the node's span.
                    let node_id = self.plan[pi].node_id.0;
                    let reason = schedule
                        .boundaries
                        .iter()
                        .find(|decline| decline.node_id == Some(node_id))
                        .map(|decline| decline.reason.as_str())
                        .unwrap_or("non-capturable seam node (no recorded reason)");
                    self.exec_plan_node(
                        pi,
                        resolved,
                        outer_scope,
                        external,
                        OpCaptureTrace::Rejected(reason),
                    )?;
                    // A control-flow seam (e.g. LongRoPE's `If`) that now selects
                    // a different-shaped branch than capture assumed reallocated
                    // an output a later captured segment reads: retire the graph
                    // and finish this step eagerly.
                    if mode == RunMode::Replay && self.control_flow_seam_invalidated(pi, resolved) {
                        invalidated = true;
                    }
                }
            }
        }
        Ok(!invalidated)
    }

    /// Refill [`Self::scratch_input_shapes`] with the resolved shapes of plan
    /// node `pi`'s inputs, so the dispatch path reads shapes from a reused buffer
    /// instead of allocating a fresh `Vec<Vec<usize>>` per node per token.
    ///
    /// The scratch is truncated to the node's arity and each inner `Vec` is
    /// cleared and refilled in place (retaining its heap capacity), so a
    /// steady-state decode step — a fixed sequence of fixed-arity nodes — does
    /// zero shape-vector allocation after warmup. An omitted optional input
    /// (`None` slot) yields an empty inner shape, exactly as the previous
    /// `.unwrap_or_default()` collect did. `self.plan` and
    /// `self.scratch_input_shapes` are disjoint fields, so the shared read of the
    /// former coexists with the `&mut` refill of the latter.
    pub(super) fn refill_input_shapes(
        &mut self,
        pi: usize,
        resolved: &FastMap<ValueId, Vec<usize>>,
    ) -> usize {
        let inputs = &self.plan[pi].inputs;
        let scratch = &mut self.scratch_input_shapes;
        let bound = &self.bound_present_input_shapes;
        if scratch.len() < inputs.len() {
            scratch.resize_with(inputs.len(), Vec::new);
        }
        for (dst, slot) in scratch.iter_mut().zip(inputs.iter()) {
            dst.clear();
            if let Some(vid) = slot {
                let shape = if bound.is_empty() {
                    &resolved[vid]
                } else {
                    bound.get(vid).unwrap_or(&resolved[vid])
                };
                dst.extend_from_slice(shape);
            }
        }
        inputs.len()
    }

    /// Execute one ordinary (leaf-kernel) plan node: resolve any data-dependent
    /// output shapes, size buffers, build the input/output views (with Holden's
    /// bounds gate), resolve the shape-keyed kernel, and dispatch it.
    pub(super) fn exec_kernel_node(
        &mut self,
        pi: usize,
        resolved: &mut FastMap<ValueId, Vec<usize>>,
        external: &ExternalBindings<'_>,
        capture: OpCaptureTrace<'_>,
    ) -> Result<()> {
        // Whole-node dispatch span: its lifetime minus `exec_kernel.compute` is
        // the serial per-node dispatch glue (shape resolve, input/output view
        // build, kernel-cache lookup) the F5 Stage 3 record would elide.
        let _node_span = phase_span!("exec_kernel.node");
        // Borrow the plan facts in place rather than cloning them per node per
        // token: `self.plan` is a distinct field from the buffer/view/cache
        // fields mutated below, so these shared borrows coexist with the
        // disjoint `&mut self.<field>` borrows the compute path takes (the
        // dispatch never goes through a `&mut self` method while they are held).
        let node_id = self.plan[pi].node_id;
        if self.plan[pi].managed_strings {
            return self.exec_host_string_node(pi, resolved, external);
        }
        let graph_kernel = self.plan[pi].graph_kernel;
        let workspace_planning = self.plan[pi].workspace_planning;
        // Refill the reusable per-executor input-shape scratch first (before the
        // shared borrows below), so a steady-state decode step allocates no
        // fresh `Vec<Vec<usize>>` for shape lookup -- see `refill_input_shapes`.
        let n_inputs = self.refill_input_shapes(pi, resolved);
        let inputs = &self.plan[pi].inputs;
        let outputs = &self.plan[pi].outputs;
        let inplace_dead_inputs = &self.plan[pi].inplace_dead_inputs;
        let input_dtypes = &self.plan[pi].input_dtypes;
        let output_dtypes = &self.plan[pi].output_dtypes;
        let input_shapes = &self.scratch_input_shapes[..n_inputs];

        let node = self.graph.node(node_id);

        // Resolve every output's concrete shape: static elementwise broadcast,
        // then data-dependent just-in-time sizing, then the Attention present-KV
        // capacity widening. Mutates `resolved`; returns the final shapes.
        let output_shape_scratch = std::mem::take(&mut self.scratch_output_shapes);
        let mut output_shapes = if graph_kernel {
            let mut shapes = output_shape_scratch;
            shapes.clear();
            if outputs.iter().all(|value| resolved.contains_key(value)) {
                shapes.extend(outputs.iter().map(|value| resolved[value].clone()));
            }
            shapes
        } else {
            self.resolve_node_outputs(
                output_shape_scratch,
                node_id,
                inputs,
                outputs,
                input_dtypes,
                input_shapes,
                resolved,
                external,
            )?
        };
        record_bound_present_input_shapes(
            &self.graph,
            node,
            outputs,
            &output_shapes,
            resolved,
            &mut self.bound_present_input_shapes,
        );

        let capabilities = self.ep.capabilities();

        // Resolve each input's real geometry (root buffer + strides/offset) and
        // bounds-check it while only shared borrows of `self` are live. Lazy
        // mapped Host contracts borrow the original source, paged contracts
        // bind provider-owned device views, and declined pages stay unresolved.
        let input_info_scratch = std::mem::take(&mut self.scratch_input_infos);
        let mapping_source = WeightStoreRegionSource(self.graph.weights().as_ref());
        let (in_infos_all, _weight_bindings) = self.build_input_bindings(
            input_info_scratch,
            pi,
            inputs,
            input_dtypes,
            input_shapes,
            external,
            self.plan[pi].has_lazy_bindings,
            &capabilities,
            &mapping_source,
        )?;
        let in_infos = &in_infos_all[..inputs.len()];

        // Only inputs the EP could NOT page remain "lazy" for kernel dispatch;
        // paged weights now have concrete views and take the normal compute path.
        let has_lazy_inputs = in_infos.iter().any(|info| info.lazy_unresolved);

        // Eager seam variants are not baked into the installed executable, so
        // evicting one must not reset an otherwise valid segmented graph.
        let graph_tokens = self.captured_graph_tokens_for_plan_index(pi);

        // Bind the mutated fields as disjoint borrows so `self` is never borrowed
        // whole while the kernel (from `cache`) and the buffers/views are held.
        // `cache` and `kernel_bindings` are kept as separate locals because the
        // resolved kernel reference borrows `cache` for the rest of the dispatch.
        let workspace_replacement = self.workspace_replacement();
        let owns_workspace_lane = self.parent_workspace_policy.is_none();
        let shape_facts = self.kernel_shape_facts[pi];
        let private_host_arena = self.in_private_host_arena();
        let ep = &self.ep;
        let cache = &mut self.cache;
        let kernel_bindings = &mut self.kernel_bindings;
        let provider_artifacts = &mut self.provider_artifacts;
        let finalized_expert_banks = &self.finalized_expert_banks;
        let weights = self.graph.weights();
        let workspace_owners = self.workspaces.active_mut();
        let mut ctx = KernelDispatchContext {
            private_host_arena,
            execution_resources: self.execution_resources.as_ref(),
            retirement_scope: self
                .workspace_collection_memo
                .as_deref()
                .filter(|_| self.workspace_refresh.is_current()),
            executor: self.instance_id,
            ep,
            graph: &self.graph,
            external,
            weight_handles: &self.weight_handles,
            expert_region_candidates: &self.expert_region_candidates,
            buffers: &mut self.buffers,
            buffer_shapes: &mut self.buffer_shapes,
            buffer_logical_lens: &mut self.buffer_logical_lens,
            shared_buffers: &mut self.shared_buffers,
            views_meta: &mut self.views,
            pinned: &mut self.pinned,
            streaming_transient_run: self.streaming_transient_run,
            streaming_view_refcounts: &mut self.streaming_view_refcounts,
            streaming_free_pool: &mut self.streaming_free_pool,
            capture_deferred_frees: &mut self.capture_deferred_frees,
            capturing: matches!(capture, OpCaptureTrace::Captured),
            persistent_workspace: &mut workspace_owners.persistent,
            step_workspace: &mut workspace_owners.step,
            workspace_replacement,
            owns_workspace_lane,
            inherited_floors: self.parent_workspace_policy.map(|policy| policy.floors),
            persistent_workspace_upgrades: &mut self.persistent_workspace_upgrades,
            step_workspace_upgrades: &mut self.step_workspace_upgrades,
        };

        // Build the (possibly strided) input views once into the executor's
        // reused view buffer; they feed both the view-output probe and, on the
        // compute path, the kernel itself without per-step SmallVec reallocs.
        let mut views: Vec<TensorView<'_>> = self.scratch_input_views.take_for();
        views.reserve(in_infos.len());
        for info in in_infos {
            if !info.present {
                views.push(TensorView::absent(info.dtype));
                continue;
            }
            views.push(
                TensorView::new(
                    DevicePtr(info.base_ptr as *const std::ffi::c_void),
                    info.dtype,
                    &info.shape,
                    &info.strides,
                    info.device,
                )
                .with_byte_offset(info.byte_offset)
                .with_backing(info.backing)
                .with_retained_backing(
                    info.backing_source_value
                        .and_then(|value| external.input_backing(value)),
                ),
            );
        }

        let opset = effective_opset(ctx.graph, node);
        let compiled: &super::kernel_cache::CachedKernel = {
            let _s = phase_span!("exec_kernel.get_kernel");
            // Single-lookup prebound fast path: check `get_prebound` once and
            // fall through to `get_or_create` only on a genuine miss/eviction.
            let hit_ptr: Option<*const super::kernel_cache::CachedKernel> = kernel_bindings[pi]
                .as_ref()
                .and_then(|binding| cache.get_prebound(binding, input_shapes, shape_facts))
                .map(|compiled| compiled as *const super::kernel_cache::CachedKernel);
            if let Some(ptr) = hit_ptr {
                // SAFETY: `cache` is not mutated on this branch and remains
                // pinned for the rest of `exec_kernel_node`.
                unsafe { &*ptr }
            } else {
                let constant_inputs: Vec<bool> = inputs
                    .iter()
                    .map(|input| {
                        input.is_some_and(|vid| {
                            is_immutable_initializer(ctx.graph, vid)
                                || ctx.views_meta.get(&vid).is_some_and(|view| {
                                    is_immutable_initializer(ctx.graph, view.source)
                                })
                        })
                    })
                    .collect();
                let constant_values = if graph_kernel {
                    Vec::new()
                } else {
                    resolve_kernel_constant_inputs(ctx.graph, weights, inputs, input_shapes)?
                };
                let (compiled, key) = cache.get_or_create(
                    node_id,
                    node,
                    input_shapes,
                    input_dtypes,
                    &constant_inputs,
                    &constant_values,
                    opset,
                    shape_facts,
                    provider_artifacts,
                    ep.as_ref(),
                    graph_tokens,
                    graph_kernel.then_some(crate::SelectedGraphRequest {
                        source: &self.graph,
                        execution_resources: ctx.execution_resources,
                        inputs,
                    }),
                )?;
                kernel_bindings[pi] = Some(key);
                compiled
            }
        };
        let kernel = compiled.kernel();
        // Preflight cannot compile a node whose inputs become concrete only
        // during runtime shape resolution. If lookup above created that
        // specialization, the cache publication chokepoint invalidated the
        // authority. Finalize it now, while no kernel work has been enqueued.
        provider_artifacts.finalize_if_needed(ctx.graph, finalized_expert_banks)?;
        for (index, (view, info)) in views.iter_mut().zip(in_infos).enumerate() {
            if let Some(sealed) = kernel.constant_input_override(index) {
                *view = sealed;
            } else if info.prepared_unresolved {
                return Err(RuntimeError::Internal(format!(
                    "{}:{} kernel did not supply promised immutable override for input {index}",
                    node.domain(),
                    node.op_type
                )));
            }
        }
        // An admitted graph kernel may discover its boundary output extents
        // while executing. Keep this opt-in path out of ordinary kernel dispatch.
        if graph_kernel && kernel.has_kernel_sized_outputs() {
            use nxrt_ep_api::{KernelSizedOutputPolicy, kernel::validate_kernel_sized_outputs};
            if kernel.kernel_sized_output_policy() != KernelSizedOutputPolicy::HostOwned {
                return Err(EpError::KernelFailed(format!(
                    "provider '{}' graph node #{} ('{}') requests device-workspace dynamic outputs, which the native graph-kernel adapter cannot prepare; use static device outputs or host-owned dynamic outputs",
                    ep.name(), node_id.0, node.op_type,
                )).into());
            }
            if in_infos
                .iter()
                .any(|info| info.present && !info.device.is_host_accessible())
            {
                return Err(EpError::KernelFailed(format!(
                    "provider '{}' graph node #{} ('{}') requests host-owned dynamic outputs with device-only inputs; implement a device output path before claiming this graph",
                    ep.name(), node_id.0, node.op_type,
                )).into());
            }
            self.scratch_input_views.park(views);
            let (materialized, _) = materialize_strided_inputs(
                kernel,
                in_infos,
                node,
                std::mem::take(&mut self.scratch_materialized_inputs),
            )?;
            let views = kernel_input_views(kernel, in_infos, &materialized, node, external)?;
            let requested = node
                .outputs()
                .iter()
                .map(Option::is_some)
                .collect::<Vec<_>>();
            let declared = node
                .outputs()
                .iter()
                .map(|slot| {
                    slot.map(|value| {
                        ctx.graph
                            .value(value)
                            .tensor_dtype()
                            .unwrap_or(DataType::Undefined)
                    })
                    .unwrap_or(DataType::Undefined)
                })
                .collect::<Vec<_>>();
            let output_metadata = unresolved_output_metadata(node, ctx.graph);
            let workspace = ctx.prepare_kernel_workspace(
                compiled,
                inputs,
                &views,
                (&output_metadata, &[]),
                node,
                workspace_planning,
            )?;
            let execution = nxrt_ep_api::resources::KernelExecutionContext::new(
                workspace.view(),
                ctx.execution_resources.map(Arc::as_ref),
            );
            let mut owned = requested.clone();
            let bound_outputs: Vec<_> =
                node.outputs()
                    .iter()
                    .map(|slot| {
                        let binding = external.outputs.get(&(*slot)?)?;
                        if external.lifetime != RunBindingLifetime::Scoped
                            || !kernel.supports_bound_kernel_sized_outputs()
                            || !binding.device.is_host_accessible()
                            || binding.accepts_subshape
                            || binding.strides.as_ref().is_some_and(|strides| {
                                !nxrt_ir::is_contiguous(&binding.shape, strides)
                            })
                        {
                            return None;
                        }
                        Some((
                            binding,
                            nxrt_ir::compute_contiguous_strides(&binding.shape).ok()?,
                        ))
                    })
                    .collect();
            let result = if bound_outputs.iter().any(Option::is_some) {
                let mut bound: Vec<_> = bound_outputs
                    .iter()
                    .zip(&mut owned)
                    .map(|(entry, owned)| {
                        entry.as_ref().map(|(binding, strides)| {
                            *owned = false;
                            TensorMut::new(
                                DevicePtrMut(binding.ptr as *mut std::ffi::c_void),
                                binding.dtype,
                                &binding.shape,
                                strides,
                                binding.device,
                            )
                        })
                    })
                    .collect();
                kernel.execute_bound_kernel_sized(&views, &requested, &mut bound, execution)?
            } else {
                kernel.execute_kernel_sized(&views, &requested, execution)?
            };
            validate_kernel_sized_outputs(
                &result,
                &owned,
                &declared,
                &format!(
                    "provider '{}' graph node #{} ('{}')",
                    ep.name(),
                    node_id.0,
                    node.op_type
                ),
            )
            .map_err(EpError::KernelFailed)?;
            let output_ids = node.outputs().to_vec();
            for (value, output) in output_ids.iter().zip(&result) {
                if let (Some(value), Some(output)) = (value, output)
                    && let Some(binding) = external.outputs.get(value)
                {
                    if !binding.accepts_output(
                        output.dtype,
                        &output.shape,
                        output.bytes.len().max(1),
                    ) {
                        return Err(EpError::KernelFailed(format!("graph node #{} output value#{} {:?} {:?} ({} bytes) does not fit external binding {:?} {:?} ({} bytes); bind storage matching the runtime output", node_id.0, value.0, output.dtype, output.shape, output.bytes.len(), binding.dtype, binding.shape, binding.len)).into());
                    }
                    if binding
                        .strides
                        .as_ref()
                        .is_some_and(|strides| !nxrt_ir::is_contiguous(&output.shape, strides))
                    {
                        return Err(EpError::KernelFailed(format!("graph node #{} dynamic output value#{} requires contiguous external storage for shape {:?}; bind a contiguous output instead of strides {:?}", node_id.0, value.0, output.shape, binding.strides)).into());
                    }
                }
            }
            // Kernel-sized payloads now own their output bytes. Finish the
            // admission scope after all validation and before publishing them
            // mutably through the executor/cache again.
            drop(workspace);
            drop(views);
            drop(_weight_bindings);
            self.scratch_input_infos = in_infos_all;
            self.scratch_materialized_inputs = materialized;
            self.scratch_output_shapes = output_shapes;
            for (value, binding) in output_ids.iter().zip(&bound_outputs) {
                if let (Some(value), Some((binding, _))) = (value, binding) {
                    resolved.insert(*value, binding.shape.clone());
                }
            }
            for (&value, output) in output_ids.iter().zip(result) {
                if let (Some(value), Some(output)) = (value, output) {
                    self.store_output_bytes(
                        value,
                        output.dtype,
                        output.shape,
                        &output.bytes,
                        resolved,
                        external,
                    )?;
                }
            }
            return Ok(());
        }
        if graph_kernel && output_shapes.len() != outputs.len() {
            let metadata: SmallVec<[TensorMetadata<'_>; 16]> = in_infos
                .iter()
                .map(|info| {
                    TensorMetadata::new(
                        info.dtype,
                        &info.shape,
                        info.present || info.lazy_unresolved,
                    )
                })
                .collect();
            let shapes = kernel.resolve_output_shapes(&metadata).map_err(|error| {
                EpError::KernelFailed(format!(
                    "provider '{}' graph node #{} ('{}') metadata-only output shape resolution failed: {error}",
                    ep.name(), node_id.0, node.op_type,
                ))
            })?;
            if let Some(shapes) = shapes {
                output_shapes = validate_graph_metadata_output_shapes(
                    ctx.graph,
                    node,
                    inputs,
                    shapes,
                    resolved,
                    ep.name(),
                )?;
                // Validate the entire response before publishing any shape fact
                // or admitting output/workspace storage. Omitted slots are not
                // part of the executor's compact output list.
                for (&output, shape) in outputs.iter().zip(&output_shapes) {
                    resolved.insert(output, shape.clone());
                }
            } else {
                return Err(EpError::KernelFailed(format!("provider '{}' graph node #{} ('{}') has unresolved output shapes; implement metadata-only resolve_output_shapes, kernel-sized outputs, or provide static graph output metadata", ep.name(), node_id.0, node.op_type)).into());
            }
        }

        if !external.compact_tail_full_shapes.is_empty() {
            for (&output, shape) in outputs.iter().zip(&mut output_shapes) {
                if let Some(full) = external.compact_tail_full_shapes.get(&output) {
                    if shape.as_slice() != full {
                        return Err(RuntimeError::Internal(format!(
                            "certified KV output value#{} resolves to {shape:?}, incompatible with its full history shape {full:?}; bind ordinary full output",
                            output.0
                        )));
                    }
                    // Only the invocation's mutable output view is compact. The
                    // graph value keeps the ordinary shape used for metadata.
                    shape.clone_from(&external.outputs[&output].shape);
                }
            }
        }

        // --- Zero-copy view fast path ---------------------------------------
        // Ask the kernel whether its outputs are strided views over its inputs
        // (a layout/movement op such as Slice/Reshape/Identity). If any output
        // is bound to caller-owned external storage, skip aliasing and fall
        // through to the compute path so the kernel materializes into the
        // bound destination buffer.
        let writes_external_output = !external.outputs.is_empty()
            && outputs
                .iter()
                .any(|output| external.outputs.contains_key(output));
        if !has_lazy_inputs
            && !writes_external_output
            && let Some(specs) = kernel.view_outputs(&views, &output_shapes, outputs.len())
            && ctx.view_sources_backed(inputs, &specs)
        {
            self.scratch_input_views.park(views);
            ctx.install_view_outputs(node, inputs, outputs, output_dtypes, resolved, specs)?;
            self.scratch_input_infos = in_infos_all;
            self.scratch_output_shapes = output_shapes;
            return Ok(());
        }

        // --- Compute path ----------------------------------------------------
        // A replayed view can already pin the output's backing before this node
        // runs. Moving a dead input into the output would replace that backing.
        let inplace_input = if self.compute_in_place_enabled
            && outputs.len() == 1
            && !ctx.pinned.contains(&outputs[0])
            && !has_lazy_inputs
            && (external.outputs.is_empty() || !external.outputs.contains_key(&outputs[0]))
        {
            inplace_dead_inputs
                .iter()
                .enumerate()
                .find_map(|(index, &dead)| {
                    if !dead || !kernel.can_run_in_place(index) {
                        return None;
                    }
                    let vid = inputs[index]?;
                    let info = &in_infos[index];
                    if info.byte_offset != 0
                        || info.dtype != output_dtypes[0]
                        || info.shape.as_slice() != output_shapes[0].as_slice()
                        || !nxrt_ir::is_contiguous(&info.shape, &info.strides)
                    {
                        return None;
                    }
                    let owner = if !ctx.views_meta.is_empty()
                        && let Some(view) = ctx.views_meta.get(&vid)
                    {
                        // Only streaming runs track exact view liveness and retire
                        // replay plans. The normal dead-value sweep will remove
                        // this final view and its pin after the kernel returns.
                        let root = view.source;
                        if !ctx.streaming_transient_run
                            || !self.streaming_dead_view_roots.contains(&root)
                            || ctx.streaming_view_refcounts.get(&root) != Some(&1)
                            || self.value_dtypes.get(&root) != Some(&info.dtype)
                            || inputs.iter().filter(|&&v| v == Some(vid)).count() != 1
                            || nxrt_ir::checked_numel(resolved.get(&root)?)?
                                != nxrt_ir::checked_numel(&info.shape)?
                            || self
                                .if_last_predicate
                                .contains_key(&ctx.graph.value(root).producer()?)
                        {
                            return None;
                        }
                        root
                    } else {
                        if !ctx.pinned.is_empty() && ctx.pinned.contains(&vid) {
                            return None;
                        }
                        vid
                    };
                    // A borrowed buffer aliases the caller's input. Check the
                    // actual owner, including when the kernel sees a view.
                    ((external.inputs.is_empty() || !external.inputs.contains_key(&owner))
                        && (external.outputs.is_empty() || !external.outputs.contains_key(&owner))
                        && (ctx.shared_buffers.is_empty()
                            || !ctx.shared_buffers.contains_key(&owner))
                        && (self.seq_elem_values.is_empty()
                            || !self.seq_elem_values.contains_key(&owner))
                        && !self.graph_output_set.contains(&owner)
                        && ctx.buffers.get(&owner).is_some_and(|b| !b.is_borrowed()))
                    .then_some(owner)
                })
        } else {
            None
        };
        if let Some(input) = inplace_input {
            ctx.alias_input_as_output(input, outputs[0], &output_shapes[0])?;
            self.compute_in_place_alias_count += 1;
        } else {
            ctx.ensure_output_backings(outputs, &output_shapes, output_dtypes, external)?;
        }

        // Auto-materialization gate: strided (view) inputs feeding a kernel that
        // does not accept them on that slot are gathered into private contiguous
        // temps. Temps must outlive the views that borrow them.
        let materialized_scratch = std::mem::take(&mut self.scratch_materialized_inputs);
        let (mat, any_materialized) =
            materialize_strided_inputs(kernel, in_infos, node, materialized_scratch)?;

        // Only rebuild input views when a strided input was materialized; in
        // the common contiguous case `views` already carries the exact views
        // (including `constant_input_override`).
        let rebuilt_views = if any_materialized {
            Some(kernel_input_views(kernel, in_infos, &mat, node, external)?)
        } else {
            None
        };
        let active_views: &[TensorView<'_>] = rebuilt_views.as_deref().unwrap_or(&views);

        // Build non-owning output views while their backing stays in the
        // executor. SSA/in-place validation establishes the aliasing contract;
        // planning failures and unwinding must never orphan a DeviceBuffer.
        let mut out_strides = std::mem::take(&mut self.scratch_output_strides);
        out_strides.resize_with(output_shapes.len(), SmallVec::new);
        out_strides.truncate(output_shapes.len());
        let has_ext_outputs = !external.outputs.is_empty();
        for ((strides, shape), output) in out_strides.iter_mut().zip(&output_shapes).zip(outputs) {
            if has_ext_outputs
                && let Some(fixed) = external
                    .outputs
                    .get(output)
                    .and_then(|value| value.strides.as_deref())
            {
                strides.clear();
                strides.extend_from_slice(fixed);
            } else {
                refill_contiguous_strides_inline(strides, shape)?;
            }
        }
        let output_views_scratch = self.scratch_output_views.take_for();
        let mut outs = build_output_bindings_into(
            ctx.buffers,
            ctx.buffer_logical_lens,
            outputs,
            &output_shapes,
            &out_strides,
            output_dtypes,
            external,
            output_views_scratch,
        )?;

        ctx.execute_kernel(
            workspace_planning,
            compiled,
            inputs,
            outputs,
            node,
            &capabilities,
            has_lazy_inputs,
            self.plan[pi].routed_residency,
            active_views,
            &mut outs,
        )?;
        self.scratch_output_views.park(outs);
        drop(rebuilt_views);
        self.scratch_input_views.park(views);
        self.scratch_input_infos = in_infos_all;
        self.scratch_output_shapes = output_shapes;
        self.scratch_output_strides = out_strides;
        self.scratch_materialized_inputs = mat;
        Ok(())
    }

    /// Resolve every output value's concrete shape for this node.
    ///
    /// Runs, in order: the static elementwise broadcast rule, then (only if any
    /// output is still unresolved) data-dependent just-in-time sizing from the
    /// runtime integer/float values of shape inputs, then the default-domain
    /// Attention present-KV physical-capacity widening. Inserts each resolved
    /// shape into `resolved` and returns the per-output shapes in output order.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_node_outputs(
        &self,
        mut output_shapes: Vec<Vec<usize>>,
        node_id: NodeId,
        inputs: &[Option<ValueId>],
        outputs: &[ValueId],
        input_dtypes: &[DataType],
        input_shapes: &[Vec<usize>],
        resolved: &mut FastMap<ValueId, Vec<usize>>,
        external: &ExternalBindings<'_>,
    ) -> Result<Vec<Vec<usize>>> {
        let node = self.graph.node(node_id);
        let mut elem_shape: SmallVec<[usize; 6]> = SmallVec::new();
        if let Some(res) = resolve_runtime_elementwise_into(node, input_shapes, &mut elem_shape) {
            res.map_err(|_| {
                let node_name = if node.name.is_empty() {
                    format!("<unnamed node #{}>", node_id.0)
                } else {
                    format!("{:?}", node.name)
                };
                RuntimeError::RuntimeBroadcastIncompatible {
                    node: node_name,
                    domain: canonical_domain(node),
                    op_type: node.op_type.clone(),
                    input_shapes: input_shapes.to_vec(),
                }
            })?;
            if outputs.len() != 1 {
                return Err(RuntimeError::OutputShapeCountMismatch {
                    op: node.op_type.clone(),
                    expected: outputs.len(),
                    got: 1,
                });
            }
            if let Some(existing) = resolved.get_mut(&outputs[0]) {
                if existing.as_slice() != elem_shape.as_slice() {
                    existing.clear();
                    existing.extend_from_slice(&elem_shape);
                }
            } else {
                resolved.insert(outputs[0], elem_shape.to_vec());
            }
        }

        // The live control is authoritative even when model annotations or
        // earlier inference supplied a concrete output shape.
        if node.is_default_domain() && node.op_type == "MaxUnpool" {
            use nxrt_ir::max_unpool::{self as rules, Geometry};
            let invalid = EpError::KernelFailed;
            rules::validate_claim(node, effective_opset(&self.graph, node), input_dtypes)
                .map_err(invalid)?;
            let x = &input_shapes[0];
            rules::validate_indices_shape(x, &input_shapes[1]).map_err(invalid)?;
            let geometry = Geometry::from_node(node, x.len()).map_err(invalid)?;
            let explicit = inputs.get(2).copied().flatten().map(|value| {
                rules::validate_control_shape(x.len(), &input_shapes[2]).map_err(invalid)?;
                self.shape_input_i64(value, &input_shapes[2], input_dtypes[2], external).ok_or_else(|| {
                    invalid("MaxUnpool: cannot read output_shape; supply an accessible rank-1 Int64 shape tensor".into())
                })
            }).transpose()?;
            let shape = geometry
                .output_shape(x, explicit.as_deref())
                .map_err(invalid)?;
            rules::checked_bytes("output", &shape, input_dtypes[0].byte_size()).map_err(invalid)?;
            resolved.insert(outputs[0], shape);
        }

        // Data-dependent shapes: if any output's shape is still unresolved,
        // compute it now from the concrete input shapes + the runtime *values*
        // of this node's integer inputs. Buffers are NOT sized here — a view
        // output needs none, and the compute path sizes them just below.
        if outputs.iter().any(|v| !resolved.contains_key(v)) {
            let opset = effective_opset(&self.graph, node);
            // GroupQueryAttention's present-KV output shape is the physical cache
            // capacity (see `kernel_input_uses_physical_capacity`): the native EP
            // binds present aliased in-place to the fixed-capacity past-KV, so the
            // present sequence extent equals `past_key[2]` — known on host from the
            // input *shape*. Reading its integer shape inputs (`seqlens_k`,
            // `total_sequence_length`) back to host per layer is therefore
            // unnecessary and, in eager decode, the dominant blocking-D2H launch
            // cost. Skip materializing them; `dynamic_output_shapes` sizes present
            // from the past-KV capacity when the total value is absent.
            let is_gqa = node.domain() == "com.microsoft" && node.op_type == "GroupQueryAttention";
            // Only skip the shape-input read-backs when the present-KV outputs are
            // externally (persistently) bound: their bound buffer shape is the
            // authoritative fixed physical capacity, aliased in-place to past-KV,
            // so `present_sequence == past_key[2]` (host-known) and reading
            // `seqlens_k`/`total_sequence_length` back to host is redundant. A
            // GQA node whose present outputs are NOT capacity-bound (e.g. a
            // growing `past ⧺ current` cache) still reads `total_sequence_length`.
            let gqa_present_capacity_bound = is_gqa
                && !external.outputs.is_empty()
                && outputs
                    .get(1)
                    .is_some_and(|vid| external.outputs.contains_key(vid));
            let skip_all_i64 = node.is_default_domain()
                && matches!(
                    node.op_type.as_str(),
                    "Concat"
                        | "Transpose"
                        | "Gather"
                        | "Shape"
                        | "Where"
                        | "Cast"
                        | "Sigmoid"
                        | "Relu"
                        | "Neg"
                        | "Abs"
                        | "Sqrt"
                        | "Exp"
                        | "Log"
                        | "Tanh"
                        | "Softplus"
                        | "Floor"
                        | "Ceil"
                        | "Not"
                        | "Identity"
                        | "Softmax"
                        | "Reciprocal"
                        | "Sin"
                        | "Cos"
                        | "Erf"
                        | "Gelu"
                        | "Silu"
                        | "Add"
                        | "Sub"
                        | "Mul"
                        | "Div"
                        | "Pow"
                        | "Mod"
                        | "Equal"
                        | "Less"
                        | "LessOrEqual"
                        | "Greater"
                        | "GreaterOrEqual"
                        | "And"
                        | "Or"
                        | "Xor"
                        | "BitwiseAnd"
                        | "BitwiseOr"
                        | "BitwiseXor"
                );
            let skip_data_input0 = node.is_default_domain()
                && matches!(
                    node.op_type.as_str(),
                    "Reshape" | "Slice" | "Unsqueeze" | "Squeeze" | "Expand" | "Tile"
                );
            let input_values: SmallVec<[Option<Vec<i64>>; 6]> = if gqa_present_capacity_bound
                || skip_all_i64
            {
                SmallVec::new()
            } else {
                inputs
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        if skip_data_input0 && i == 0 {
                            return None;
                        }
                        v.and_then(|vid| {
                            if node.is_default_domain() && node.op_type == "Compress" && i == 1 {
                                self.compress_condition_i64(
                                    vid,
                                    &input_shapes[i],
                                    input_dtypes[i],
                                    external,
                                )
                            } else {
                                self.shape_input_i64(
                                    vid,
                                    &input_shapes[i],
                                    input_dtypes[i],
                                    external,
                                )
                            }
                        })
                    })
                    .collect()
            };
            let input_float_values: SmallVec<[Option<Vec<f64>>; 6]> = inputs
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    if !reads_float_shape_input(node, i, opset) {
                        return None;
                    }
                    v.and_then(|vid| {
                        if node.is_default_domain() && node.op_type == "NonMaxSuppression" {
                            self.nms_input_f64(vid, &input_shapes[i], input_dtypes[i], external)
                        } else {
                            self.shape_input_f64(vid, &input_shapes[i], input_dtypes[i], external)
                        }
                    })
                })
                .collect();
            let out_shapes = dynamic_output_shapes(
                node,
                input_shapes,
                input_dtypes,
                &input_values,
                &input_float_values,
                opset,
            )
            .ok_or_else(|| {
                let vid = outputs
                    .iter()
                    .find(|v| !resolved.contains_key(v))
                    .copied()
                    .unwrap_or(outputs[0]);
                let value = self.graph.value(vid);
                RuntimeError::UnresolvedShape {
                    value: value
                        .name
                        .clone()
                        .unwrap_or_else(|| format!("value#{}", vid.0)),
                    op: node.op_type.clone(),
                }
            })?;
            if out_shapes.len() != outputs.len() {
                return Err(RuntimeError::OutputShapeCountMismatch {
                    op: self.graph.node(node_id).op_type.clone(),
                    expected: outputs.len(),
                    got: out_shapes.len(),
                });
            }
            for (&ovid, shape) in outputs.iter().zip(out_shapes) {
                resolved.insert(ovid, shape);
            }
        }
        output_shapes.resize_with(outputs.len(), Vec::new);
        output_shapes.truncate(outputs.len());
        for (shape, output) in output_shapes.iter_mut().zip(outputs) {
            shape.clear();
            shape.extend_from_slice(&resolved[output]);
        }
        // Fixed-capacity KV for the default-domain Attention op, and for a
        // decomposed attention's plain-`Concat` KV-cache append (see
        // `geometry::is_boundary_state_append`). Both present outputs are
        // consumer-less graph outputs bound to a growing device cache; the two
        // branches below correct for that binding, but via different targets
        // (`output_shapes` for `Attention`, `resolved` for the `Concat` case —
        // see the `Concat` branch's comment for why) since only `Attention`'s
        // own kernel needs the widened shape to place the new token correctly.
        // Either way, the valid attended length is still derived from the
        // logical past+current extent, so this only widens the *storage*
        // stride/tracked shape and never changes what is attended over. Only
        // present values bound sub-shape (logical != physical) capacity buffers
        // are corrected; a dense/unbound present keeps its inferred shape.
        {
            let node = self.graph.node(node_id);
            if node.is_default_domain() && node.op_type == "Attention" {
                // When the past K/V inputs are themselves bound at physical
                // capacity (fixed-capacity decode, capture path), the standard
                // `present = past + current` shape rule sees the *physical* past
                // extent and over-counts the present seq axis beyond the bound
                // buffer. In that case the present buffer's true shape is simply
                // its physical capacity (mirroring GroupQueryAttention, whose
                // present rule takes `past_capacity.max(total)`); the valid
                // length lives on-device and context-overflow is caught earlier
                // in the decoder (`total_len > max_len`). Otherwise keep the
                // conservative `physical >= logical` guard.
                for (oi, &ovid) in outputs.iter().enumerate() {
                    if let Some(physical) =
                        bound_kernel_output_shape(node, oi, ovid, &output_shapes[oi], external)
                    {
                        output_shapes[oi].clear();
                        output_shapes[oi].extend_from_slice(physical);
                    }
                }
            } else if is_boundary_state_append(&self.graph, node)
                && let Some(axis) = node.attr("axis").and_then(Attribute::as_int)
            {
                // Decomposed attention grows its KV cache with a plain `Concat`
                // (`present.* = Concat(past.*, current, axis)`) instead of an
                // in-op cache. `is_boundary_state_append` recognizes this by
                // input/output role alone (see its doc comment) — the same
                // predicate `geometry::classify_mask_consumer` uses to decide
                // whether a mask combined with a value derived from this append
                // can also be frozen to physical width; the two are two sides
                // of one invariant.
                //
                // Unlike `Attention`, whose kernel is *designed* to receive a
                // physical-capacity output shape (it derives the true attended
                // length from the mask/cache extent instead, so widening tells
                // it where to place the new token without repacking), a plain
                // `Concat` kernel independently validates that its declared
                // output shape equals `past.shape[axis] + current.shape[axis]`
                // and correctly writes only that (small) delta — relying on the
                // present==past device aliasing for the append to land in
                // place. Widening `output_shapes` here would make the node's
                // *own* dispatch shape lie about that arithmetic and the kernel
                // would (rightly) reject it. So only `resolved` is corrected —
                // it is what a same-step downstream consumer (a decomposed
                // attention's `Shape(present.*)` / `Unsqueeze` chain) reads via
                // `refill_input_shapes`, and it is what was stale before this
                // fix (the original crash). This node's own `output_shapes`
                // stays the naive, arithmetically-correct value below.
                let rank = output_shapes[0].len();
                let axis = if axis < 0 { axis + rank as i64 } else { axis };
                if let Ok(axis) = usize::try_from(axis)
                    && axis < rank
                {
                    let ovid = outputs[0];
                    if let Some(value) = external.outputs.get(&ovid)
                        && value.accepts_subshape
                        && value.shape.len() == output_shapes[0].len()
                        && value
                            .shape
                            .iter()
                            .zip(&output_shapes[0])
                            .enumerate()
                            .all(|(a, (&physical, &logical))| a == axis || physical == logical)
                        && value
                            .shape
                            .get(axis)
                            .zip(output_shapes[0].get(axis))
                            .is_some_and(|(&physical, &logical)| physical >= logical)
                    {
                        resolved.insert(ovid, value.shape.clone());
                    }
                }
            }
        }
        Ok(output_shapes)
    }

    /// Resolve each input's real geometry (root buffer + strides/offset) and
    /// bounds-check it, producing one [`InInfo`] per positional input slot.
    /// View inputs read through their recorded strides; omitted optional inputs
    /// become absent placeholders. Runs while only shared borrows of `self` are
    /// live, so the returned owned vector can outlive the disjoint `&mut`
    /// borrows the compute path takes afterwards.
    #[allow(clippy::too_many_arguments)]
    fn build_input_bindings<'source>(
        &self,
        mut in_infos: Vec<InInfo>,
        pi: usize,
        inputs: &[Option<ValueId>],
        input_dtypes: &[DataType],
        input_shapes: &[Vec<usize>],
        external: &ExternalBindings<'_>,
        has_lazy_bindings: bool,
        capabilities: &ExecutionProviderCapabilities,
        mapping_source: &'source dyn MmapRegionSource,
    ) -> Result<(Vec<InInfo>, SmallVec<[LazyInputBinding<'source>; 16]>)> {
        let mut weight_bindings = SmallVec::new();
        if in_infos.len() < inputs.len() {
            in_infos.resize_with(inputs.len(), || InInfo {
                backing_source_value: None,
                present: false,
                dtype: DataType::Float32,
                shape: Vec::new(),
                strides: Vec::new(),
                byte_offset: 0,
                base_ptr: 0,
                device: self.ep.device_id(),
                backing: TensorBacking::Opaque,
                root_len: 0,
                lazy_unresolved: false,
                prepared_unresolved: false,
            });
        }
        let _build_inputs_span = phase_span!("exec_kernel.build_inputs");
        for (i, slot) in inputs.iter().enumerate() {
            let info = &mut in_infos[i];
            let Some(vid) = *slot else {
                refill_in_info(
                    info,
                    false,
                    input_dtypes[i],
                    &[],
                    Some(&[]),
                    0,
                    std::ptr::null(),
                    self.ep.device_id(),
                    TensorBacking::Opaque,
                    0,
                    false,
                    false,
                )?;
                continue;
            };
            let ext_val = if !external.inputs.is_empty() {
                external.inputs.get(&vid)
            } else {
                None
            }
            .or_else(|| {
                if !external.outputs.is_empty() {
                    external.outputs.get(&vid)
                } else {
                    None
                }
            });
            if let Some(value) = ext_val {
                refill_in_info(
                    info,
                    true,
                    value.dtype,
                    &value.shape,
                    value.strides.as_deref(),
                    0,
                    value.ptr as *const std::ffi::c_void,
                    value.device,
                    TensorBacking::Opaque,
                    value.len,
                    false,
                    false,
                )?;
                info.backing_source_value = Some(vid);
                view_bounds(&info.shape, &info.strides, 0, value.dtype, value.len)?;
                continue;
            }
            // A tensor input backed by a shared sequence element (SequenceAt
            // output) owns no DeviceBuffer: read its possibly-strided view
            // directly over the immutable shared allocation.
            if !self.seq_elem_values.is_empty()
                && let Some(elem) = self.seq_elem_values.get(&vid)
            {
                let shape = &input_shapes[i];
                let strides = elem.layout().resolved_strides(shape)?;
                let root_len = elem.root_len();
                let base_ptr = elem.as_ptr();
                view_bounds(
                    shape,
                    &strides,
                    elem.byte_offset(),
                    input_dtypes[i],
                    root_len,
                )?;
                refill_in_info(
                    info,
                    true,
                    input_dtypes[i],
                    shape,
                    Some(&strides),
                    elem.byte_offset(),
                    base_ptr,
                    elem.device(),
                    TensorBacking::Opaque,
                    root_len,
                    false,
                    false,
                )?;
                continue;
            }
            if has_lazy_bindings
                && let Some(lazy) = self
                    .weight_handles
                    .get(&vid)
                    .filter(|handle| handle.is_lazy_for(capabilities))
                    .and_then(|handle| handle.as_lazy())
            {
                let delivery = self.plan[pi].lazy_weight_delivery[i];
                if delivery.boundary().is_none() {
                    return Err(EpError::KernelFailed(format!("internal lazy binding contract violation at node {:?} input {i} value {vid:?}: resident slot received a lazy source; rebuild the executor with consistent selected-factory delivery", self.plan[pi].node_id)).into());
                }
                if delivery.borrows_host_mapping() {
                    if lazy.dtype != input_dtypes[i] || lazy.shape != input_shapes[i] {
                        return Err(EpError::KernelFailed(format!(
                            "node {:?} input {i} value {vid:?}: host mapping canonical {:?} {:?} differs from resolved {:?} {:?}; rebuild the plan with consistent initializer metadata",
                            self.plan[pi].node_id, lazy.dtype, lazy.shape, input_dtypes[i], input_shapes[i]
                        )).into());
                    }
                    let mapping = lazy.borrow_host_mapping(mapping_source).map_err(|source| {
                        EpError::KernelFailed(format!(
                            "bind host mapping for node {:?}, input {i}, value {vid:?}: {source}",
                            self.plan[pi].node_id
                        ))
                    })?;
                    refill_in_info(
                        info,
                        true,
                        input_dtypes[i],
                        &input_shapes[i],
                        None,
                        0,
                        mapping.bytes().as_ptr().cast(),
                        nxrt_ir::DeviceId::cpu(),
                        TensorBacking::ExternalMmap(mapping.region()),
                        mapping.bytes().len(),
                        false,
                        false,
                    )?;
                    view_bounds(
                        &info.shape,
                        &info.strides,
                        0,
                        info.dtype,
                        mapping.bytes().len(),
                    )?;
                    weight_bindings.push(LazyInputBinding::Mapped { _mapping: mapping });
                    continue;
                }
                // Ask the EP to page this lazy weight into device memory (or reuse
                // a resident page). On success we bind a normal device view over
                // the paged bytes and keep the page pinned for the kernel's
                // lifetime via `paged`. On `None` (EP can't page) the input stays
                // absent and is routed to the kernel as a lazy `KernelInput::Weight`.
                let issued_at = self.prefetch_issue_nodes.lock().unwrap().remove(&vid);
                let paged = self.ep.page_lazy_weight_for_executor(
                    self.instance_id,
                    vid.0 as u64,
                    lazy,
                    &WeightStoreRegionSource(self.graph.weights().as_ref()),
                )?;
                match paged {
                    Some(paged) => {
                        if let Some(issued_at) = issued_at {
                            let nodes_between = pi.saturating_sub(issued_at);
                            record_dense_prefetch_gap(nodes_between as u64);
                        }
                        let root_len = paged.len();
                        let base_ptr = paged.device_ptr();
                        let device = paged.device();
                        refill_in_info(
                            info,
                            true,
                            input_dtypes[i],
                            &input_shapes[i],
                            None,
                            0,
                            base_ptr,
                            device,
                            TensorBacking::Opaque,
                            root_len,
                            false,
                            false,
                        )?;
                        weight_bindings.push(LazyInputBinding::Paged { _page: paged });
                    }
                    None => {
                        refill_in_info(
                            info,
                            false,
                            input_dtypes[i],
                            &input_shapes[i],
                            None,
                            0,
                            std::ptr::null(),
                            self.ep.device_id(),
                            TensorBacking::Opaque,
                            0,
                            true,
                            false,
                        )?;
                    }
                }
                continue;
            }
            let view = if self.views.is_empty() {
                None
            } else {
                self.views.get(&vid)
            };
            let (root, external_root) = match view {
                None => (vid, None),
                Some(v) => {
                    let root = self.root_of(v.source);
                    let ext = if !external.inputs.is_empty() {
                        external.inputs.get(&root)
                    } else {
                        None
                    }
                    .or_else(|| {
                        if !external.outputs.is_empty() {
                            external.outputs.get(&root)
                        } else {
                            None
                        }
                    });
                    (root, ext)
                }
            };
            let (root_len, base_ptr, device, backing, root_strides) = if let Some(value) =
                external_root
            {
                (
                    value.len,
                    value.ptr as *const std::ffi::c_void,
                    value.device,
                    TensorBacking::Opaque,
                    value.strides.as_deref(),
                )
            } else if let Some(buf) = self.buffers.get(&root) {
                let backing = if buf.is_borrowed() {
                    // Mutable inputs and private-arena aliases of owned copies
                    // may also be borrowed. Only the exact original storage
                    // alias carries this immutable initializer's mapped provenance.
                    self.immutable_mmap_provenance
                        .get(&root)
                        .filter(|&&(ptr, len, _)| ptr == buf.as_ptr() as usize && len == buf.len())
                        .map(|&(_, _, region)| TensorBacking::ExternalMmap(region))
                        .unwrap_or(TensorBacking::Opaque)
                } else {
                    TensorBacking::Opaque
                };
                let logical_len = self
                    .buffer_logical_lens
                    .get(&root)
                    .copied()
                    .unwrap_or_else(|| buf.len());
                (logical_len, buf.as_ptr(), buf.device(), backing, None)
            } else if view.is_none()
                && self.graph.initializers().contains_key(&vid)
                && self
                    .ep
                    .prepares_immutable_constant(self.graph.node(self.plan[pi].node_id), i)
            {
                refill_in_info(
                    info,
                    true,
                    input_dtypes[i],
                    &input_shapes[i],
                    None,
                    0,
                    std::ptr::null(),
                    self.ep.device_id(),
                    TensorBacking::Opaque,
                    0,
                    false,
                    true,
                )?;
                continue;
            } else {
                return Err(RuntimeError::Internal(format!(
                    "missing buffer for input value#{}",
                    vid.0
                )));
            };
            let shape = view.map_or(input_shapes[i].as_slice(), |view| view.shape.as_slice());
            let strides = view.map(|view| view.strides.as_slice()).or(root_strides);
            let byte_offset = view.map_or(0, |view| view.byte_offset);
            refill_in_info(
                info,
                true,
                input_dtypes[i],
                shape,
                strides,
                byte_offset,
                base_ptr,
                device,
                backing,
                root_len,
                false,
                false,
            )?;
            if external_root.is_some() {
                info.backing_source_value = Some(root);
            }
            view_bounds(
                &info.shape,
                &info.strides,
                byte_offset,
                input_dtypes[i],
                root_len,
            )?;
        }
        drop(_build_inputs_span);
        Ok((in_infos, weight_bindings))
    }

    /// Read the integer *values* of input `vid` as `i64`, materializing a view
    /// first if needed. Used to resolve data-dependent output shapes (e.g. a
    /// `Slice` whose `ends` is produced at runtime). Returns `None` if the value
    /// has no readable buffer/view or its dtype is not an integer.
    pub(super) fn input_i64(
        &self,
        vid: ValueId,
        shape: &[usize],
        dtype: DataType,
    ) -> Option<Vec<i64>> {
        let bytes = self.contiguous_bytes(vid, shape, dtype).ok()?;
        bytes_as_i64(&bytes, dtype)
    }

    /// Bounded integer reader for dynamic shape propagation. Views and sequence
    /// elements can have a tiny logical shape backed by a much larger root
    /// allocation, so cap that allocation before `contiguous_bytes` can copy it.
    pub(super) fn shape_input_i64(
        &self,
        vid: ValueId,
        shape: &[usize],
        dtype: DataType,
        external: &ExternalBindings<'_>,
    ) -> Option<Vec<i64>> {
        if !bounded_shape_input(dtype, shape) {
            return None;
        }
        let max_bytes = MAX_SHAPE_DATA_ELEMS.checked_mul(dtype.byte_size())?;
        let bytes = self.shape_input_bytes(vid, shape, dtype, Some(max_bytes), external)?;
        bytes_as_i64(&bytes, dtype)
    }

    fn compress_condition_i64(
        &self,
        vid: ValueId,
        shape: &[usize],
        dtype: DataType,
        external: &ExternalBindings<'_>,
    ) -> Option<Vec<i64>> {
        if !bounded_compress_condition(dtype, shape) {
            return None;
        }
        let max_bytes = shape[0].checked_mul(dtype.byte_size())?;
        let bytes = self.shape_input_bytes(vid, shape, dtype, Some(max_bytes), external)?;
        bytes_as_i64(&bytes, dtype)
    }

    pub(super) fn shape_input_f64(
        &self,
        vid: ValueId,
        shape: &[usize],
        dtype: DataType,
        external: &ExternalBindings<'_>,
    ) -> Option<Vec<f64>> {
        if !matches!(dtype, DataType::Float32 | DataType::Float64)
            || shape.len() > 1
            || shape
                .iter()
                .try_fold(1usize, |count, &dim| count.checked_mul(dim))
                .is_none_or(|count| count > MAX_SHAPE_DATA_ELEMS)
        {
            return None;
        }
        let max_bytes = MAX_SHAPE_DATA_ELEMS.checked_mul(dtype.byte_size())?;
        let bytes = self.shape_input_bytes(vid, shape, dtype, Some(max_bytes), external)?;
        bytes_as_f64(&bytes, dtype)
    }

    /// `NonMaxSuppression` needs its boxes and scores to determine the exact
    /// data-dependent output extent. Unlike ordinary shape tensors these inputs
    /// are rank 3 and may exceed `MAX_SHAPE_DATA_ELEMS`; materialize them only
    /// for this operator, immediately before its output allocation.
    pub(super) fn nms_input_f64(
        &self,
        vid: ValueId,
        shape: &[usize],
        dtype: DataType,
        external: &ExternalBindings<'_>,
    ) -> Option<Vec<f64>> {
        if dtype != DataType::Float32 {
            return None;
        }
        let bytes = self.shape_input_bytes(vid, shape, dtype, None, external)?;
        bytes_as_f64(&bytes, dtype)
    }

    fn shape_input_bytes(
        &self,
        vid: ValueId,
        shape: &[usize],
        dtype: DataType,
        max_bytes: Option<usize>,
        external: &ExternalBindings<'_>,
    ) -> Option<Vec<u8>> {
        let binding = |value| {
            external
                .inputs
                .get(&value)
                .or_else(|| external.outputs.get(&value))
        };
        let source = binding(vid)
            .map(|source| (source, source.strides.as_deref(), 0))
            .or_else(|| {
                let view = self.views.get(&vid)?;
                Some((
                    binding(view.source)?,
                    Some(view.strides.as_slice()),
                    view.byte_offset,
                ))
            });
        if let Some((source, strides, offset)) = source {
            if max_bytes.is_some_and(|limit| source.len > limit) {
                return None;
            }
            // Scoped loans deliberately have no executor-owned staging. Read
            // the same live binding (and view geometry) that the kernel sees.
            let tensor = self
                .materialize_external_tensor(source, dtype, shape.to_vec(), strides, offset)
                .ok()?;
            return Some(tensor.as_bytes().to_vec());
        }
        if let Some(limit) = max_bytes {
            if let Some(view) = self.views.get(&vid) {
                let root_buf = self.buffers.get(&view.source)?;
                let root_len = self
                    .buffer_logical_lens
                    .get(&view.source)
                    .copied()
                    .unwrap_or_else(|| root_buf.len());
                if root_len > limit {
                    return None;
                }
            }
            if self
                .seq_elem_values
                .get(&vid)
                .is_some_and(|elem| elem.root_len() > limit)
            {
                return None;
            }
        }
        self.contiguous_bytes(vid, shape, dtype).ok()
    }
}

/// Borrow output origins without transferring their allocation ownership.
/// Internal backing remains in `buffers` through planning, admission and
/// execution, including errors and unwinding. External backing stays with
/// the caller. The returned views borrow shape/stride storage; SSA and the
/// checked in-place capability establish safe input/output aliasing.
#[cfg(test)]
fn build_output_bindings<'o>(
    buffers: &mut FastMap<ValueId, DeviceBuffer>,
    outputs: &[ValueId],
    output_shapes: &'o [Vec<usize>],
    out_strides: &'o [SmallVec<[i64; 6]>],
    output_dtypes: &[DataType],
    external: &ExternalBindings<'_>,
) -> Result<Vec<TensorMut<'o>>> {
    let empty_logical_lens = FastMap::default();
    build_output_bindings_into(
        buffers,
        &empty_logical_lens,
        outputs,
        output_shapes,
        out_strides,
        output_dtypes,
        external,
        Vec::new(),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_output_bindings_into<'o>(
    buffers: &mut FastMap<ValueId, DeviceBuffer>,
    buffer_logical_lens: &FastMap<ValueId, usize>,
    outputs: &[ValueId],
    output_shapes: &'o [Vec<usize>],
    out_strides: &'o [SmallVec<[i64; 6]>],
    output_dtypes: &[DataType],
    external: &ExternalBindings<'_>,
    mut outs: Vec<TensorMut<'o>>,
) -> Result<Vec<TensorMut<'o>>> {
    outs.clear();
    outs.reserve(outputs.len());
    let has_ext_outputs = !external.outputs.is_empty();
    let has_compact_tail = !external.compact_tail_full_shapes.is_empty();
    for (index, &vid) in outputs.iter().enumerate() {
        let (ptr, len, device) = if has_ext_outputs && let Some(value) = external.outputs.get(&vid)
        {
            (value.ptr as *mut std::ffi::c_void, value.len, value.device)
        } else {
            let buffer = buffers.get_mut(&vid).ok_or_else(|| {
                RuntimeError::Internal(format!("missing buffer for output value#{}; allocate its resolved output backing before binding kernel views", vid.0))
            })?;
            let logical_len = buffer_logical_lens
                .get(&vid)
                .copied()
                .unwrap_or_else(|| buffer.len());
            (buffer.as_mut_ptr(), logical_len, buffer.device())
        };
        view_bounds(
            &output_shapes[index],
            &out_strides[index],
            0,
            output_dtypes[index],
            len,
        ).map_err(|cause| RuntimeError::Internal(format!(
            "output value#{} {:?} {:?} with strides {:?} cannot borrow its {len}-byte backing: {cause}; bind storage covering the resolved output layout",
            vid.0, output_dtypes[index], output_shapes[index], out_strides[index]
        )))?;
        let output = TensorMut::new(
            DevicePtrMut(ptr),
            output_dtypes[index],
            &output_shapes[index],
            &out_strides[index],
            device,
        );
        let output = if has_compact_tail && external.compact_tail_full_shapes.contains_key(&vid) {
            output.mark_compact_kv_tail()
        } else {
            output
        };
        outs.push(output);
    }
    Ok(outs)
}

/// Auto-materialization gate: a strided (view) input feeding a kernel that does
/// not accept strided input on that slot is gathered into a private contiguous
/// temp so contiguous-assuming kernels stay correct. Returns, per input slot,
/// the gathered bytes and their contiguous strides when a temp was needed.
/// Temps must outlive the views that borrow them.
fn kernel_input_views<'a>(
    kernel: &'a dyn Kernel,
    in_infos: &'a [InInfo],
    mat: &'a MaterializedInputs,
    node: &Node,
    external: &'a ExternalBindings<'a>,
) -> Result<SmallVec<[TensorView<'a>; 16]>> {
    let mut views: SmallVec<[TensorView; 16]> = SmallVec::with_capacity(in_infos.len());
    for (i, info) in in_infos.iter().enumerate() {
        if !info.present {
            views.push(TensorView::absent(info.dtype));
            continue;
        }
        match &mat[i] {
            Some((buf, strides)) => views.push(TensorView::new(
                DevicePtr(buf.as_ptr() as *const std::ffi::c_void),
                info.dtype,
                &info.shape,
                strides,
                nxrt_ir::DeviceId::cpu(),
            )),
            None => views.push(
                TensorView::new(
                    DevicePtr(info.base_ptr as *const std::ffi::c_void),
                    info.dtype,
                    &info.shape,
                    &info.strides,
                    info.device,
                )
                .with_byte_offset(info.byte_offset)
                .with_backing(info.backing)
                .with_retained_backing(
                    info.backing_source_value
                        .and_then(|value| external.input_backing(value)),
                ),
            ),
        }
    }
    for (index, (view, info)) in views.iter_mut().zip(in_infos).enumerate() {
        if let Some(sealed) = kernel.constant_input_override(index) {
            *view = sealed;
        } else if info.prepared_unresolved {
            return Err(RuntimeError::Internal(format!(
                "{}:{} kernel did not supply promised immutable override for input {index}",
                node.domain(),
                node.op_type
            )));
        }
    }

    Ok(views)
}

fn materialize_strided_inputs(
    kernel: &dyn Kernel,
    in_infos: &[InInfo],
    node: &Node,
    mut mat: MaterializedInputs,
) -> Result<(MaterializedInputs, bool)> {
    mat.resize_with(in_infos.len(), || None);
    mat.truncate(in_infos.len());
    let mut any_materialized = false;
    for (i, info) in in_infos.iter().enumerate() {
        if !info.present {
            mat[i] = None;
            continue;
        }
        let contiguous = nxrt_ir::is_contiguous(&info.shape, &info.strides);
        if contiguous || kernel.supports_strided_input(i) {
            mat[i] = None;
            continue;
        }
        if !info.device.is_host_accessible() {
            return Err(RuntimeError::Internal(format!(
                "op '{}' requires host-only strided materialization for CUDA input {i}",
                node.op_type
            )));
        }
        let esize = info.dtype.byte_size();
        if esize == 0 {
            return Err(RuntimeError::from(
                nxrt_ep_api::EpError::InvalidTensorView {
                    reason: format!(
                        "cannot materialize sub-byte strided input {i} of op '{}'",
                        node.op_type
                    ),
                },
            ));
        }
        let src = unsafe { std::slice::from_raw_parts(info.base_ptr as *const u8, info.root_len) };
        let gathered = gather_view(src, &info.shape, &info.strides, info.byte_offset, esize);
        let strides = compute_contiguous_strides(&info.shape)?;
        mat[i] = Some((gathered, strides));
        any_materialized = true;
    }
    Ok((mat, any_materialized))
}

/// Disjoint borrows of the executor fields the per-node compute path mutates,
/// carried as a struct-of-borrows so the dispatch helpers can be called in
/// order without ever borrowing `self` whole (which would collide with the
/// resolved kernel's borrow of `self.cache`). No field is cloned.
struct KernelDispatchContext<'a> {
    private_host_arena: bool,
    execution_resources: Option<&'a Arc<nxrt_ep_api::resources::ExecutionResources>>,
    retirement_scope: Option<&'a WorkspaceCollectionMemo>,
    executor: ExecutorInstanceId,
    ep: &'a Arc<dyn ExecutionProvider>,
    graph: &'a Graph,
    external: &'a ExternalBindings<'a>,
    weight_handles: &'a HashMap<ValueId, WeightHandle>,
    expert_region_candidates: &'a HashMap<ValueId, nxrt_ir::weight_layout::WeightRegionCatalog>,
    buffers: &'a mut FastMap<ValueId, DeviceBuffer>,
    buffer_shapes: &'a mut FastMap<ValueId, Vec<usize>>,
    buffer_logical_lens: &'a mut FastMap<ValueId, usize>,
    shared_buffers: &'a mut FastMap<ValueId, Arc<TensorBackingOwner>>,
    views_meta: &'a mut FastMap<ValueId, ValueView>,
    pinned: &'a mut FastSet<ValueId>,
    streaming_transient_run: bool,
    streaming_view_refcounts: &'a mut FastMap<ValueId, usize>,
    streaming_free_pool: &'a mut Vec<DeviceBuffer>,
    /// Stale view-owner buffers parked here instead of freed while a captured
    /// segment is being recorded (freeing synchronizes, which stream capture
    /// forbids). Flushed by the caller once capture closes. See
    /// [`super::state`]`::capture_deferred_frees`.
    capture_deferred_frees: &'a mut Vec<DeviceBuffer>,
    /// True while this node is recorded into a device graph
    /// ([`OpCaptureTrace::Captured`]): buffer frees must be deferred, not issued.
    capturing: bool,
    persistent_workspace: &'a mut Option<PreparedWorkspace>,
    step_workspace: &'a mut Option<PreparedWorkspace>,
    workspace_replacement: WorkspaceReplacement,
    owns_workspace_lane: bool,
    inherited_floors: Option<WorkspaceScopeFloors>,
    persistent_workspace_upgrades: &'a mut nxrt_ep_api::WorkspaceUpgradeAttempts,
    step_workspace_upgrades: &'a mut nxrt_ep_api::WorkspaceUpgradeAttempts,
}

impl KernelDispatchContext<'_> {
    /// Transfer a dead, exclusively-owned input allocation to the output value.
    /// The input views were constructed before this move and retain its raw
    /// address; the kernel capability contract is what makes simultaneous read
    /// and write through that identical range safe.
    fn alias_input_as_output(
        &mut self,
        input: ValueId,
        output: ValueId,
        output_shape: &[usize],
    ) -> Result<()> {
        let buffer = self.buffers.remove(&input).ok_or_else(|| {
            RuntimeError::Internal(format!(
                "missing buffer for in-place input value#{}",
                input.0
            ))
        })?;
        self.buffer_shapes.remove(&input);
        let input_logical_len = self.buffer_logical_lens.remove(&input);
        if let Some(old) = self.buffers.remove(&output) {
            self.ep.deallocate(old)?;
        }
        self.shared_buffers.remove(&output);
        if let Some(len) = input_logical_len {
            self.buffer_logical_lens.insert(output, len);
        } else {
            self.buffer_logical_lens.remove(&output);
        }
        self.buffers.insert(output, buffer);
        self.buffer_shapes.insert(output, output_shape.to_vec());
        Ok(())
    }

    /// Whether every source a view would alias has a buffer the installer can
    /// pin (an ordinary buffer or an external binding). Sequence elements and
    /// other separately retained backings take the compute path instead.
    fn view_sources_backed(
        &self,
        inputs: &[Option<ValueId>],
        specs: &[nxrt_ep_api::ViewOutput],
    ) -> bool {
        specs.iter().all(|spec| {
            let Some(input) = inputs.get(spec.input_index).copied().flatten() else {
                return false;
            };
            let root = self
                .views_meta
                .get(&input)
                .map_or(input, |view| view.source);
            self.buffers.contains_key(&root)
                || self.external.inputs.contains_key(&root)
                || self.external.outputs.contains_key(&root)
        })
    }

    /// Install the kernel's zero-copy view outputs: bounds-gate each composed
    /// view against its source allocation, drop any buffer the output used to
    /// own, record the alias, and pin the source for the rest of the run.
    /// Called only on the fast path after the external-output guard.
    #[allow(clippy::too_many_arguments)]
    fn install_view_outputs(
        &mut self,
        node: &Node,
        inputs: &[Option<ValueId>],
        outputs: &[ValueId],
        output_dtypes: &[DataType],
        resolved: &mut FastMap<ValueId, Vec<usize>>,
        specs: Vec<nxrt_ep_api::ViewOutput>,
    ) -> Result<()> {
        if specs.len() != outputs.len() {
            return Err(RuntimeError::Internal(format!(
                "op '{}' returned {} view outputs for {} outputs",
                node.op_type,
                specs.len(),
                outputs.len()
            )));
        }
        for (oi, spec) in specs.into_iter().enumerate() {
            let ovid = outputs[oi];
            let Some(in_vid) = inputs.get(spec.input_index).copied().flatten() else {
                return Err(RuntimeError::Internal(format!(
                    "op '{}' view output {} references invalid input index {}",
                    node.op_type, oi, spec.input_index
                )));
            };
            let root = match self.views_meta.get(&in_vid) {
                Some(v) => v.source,
                None => in_vid,
            };
            let root_len = self
                .buffers
                .get(&root)
                .map(|buffer| {
                    self.buffer_logical_lens
                        .get(&root)
                        .copied()
                        .unwrap_or_else(|| buffer.len())
                })
                .or_else(|| {
                    self.external
                        .inputs
                        .get(&root)
                        .or_else(|| self.external.outputs.get(&root))
                        .map(|value| value.len)
                })
                .ok_or_else(|| {
                    RuntimeError::Internal(format!("view source value#{} has no buffer", root.0))
                })?;
            // Bounds-gate the composed view against the source allocation.
            view_bounds(
                &spec.shape,
                &spec.strides,
                spec.byte_offset,
                output_dtypes[oi],
                root_len,
            )?;
            // The output becomes a view: drop any buffer it used to own so a
            // later run re-sizes cleanly, then record the alias and pin the
            // source (conservative liveness — a source with any live view is
            // never reused/freed for the rest of the run; no use-after-free).
            // A freshly-produced output can never already be pinned (its
            // viewers run strictly after it under SSA topo order).
            debug_assert!(
                !self.pinned.contains(&ovid),
                "value#{} is pinned as a live view source yet is being reproduced",
                ovid.0
            );
            if let Some(existing) = self.views_meta.get_mut(&ovid) {
                let prev_root = existing.source;
                existing.source = root;
                existing.shape.clear();
                existing.shape.extend_from_slice(&spec.shape);
                existing.strides = spec.strides;
                existing.byte_offset = spec.byte_offset;
                if self.streaming_transient_run && prev_root != root {
                    if let Some(count) = self.streaming_view_refcounts.get_mut(&prev_root) {
                        *count = count.saturating_sub(1);
                    }
                    *self.streaming_view_refcounts.entry(root).or_insert(0) += 1;
                }
            } else {
                if let Some(old) = self.buffers.remove(&ovid) {
                    // Freeing synchronizes the copy stream (pooled unmap), which is
                    // illegal while a device graph is recording. During capture we
                    // park the now-orphaned buffer and let the caller free it once
                    // capture closes; outside capture we free immediately.
                    if self.capturing {
                        self.capture_deferred_frees.push(old);
                    } else {
                        self.ep.deallocate(old)?;
                    }
                }
                if !self.shared_buffers.is_empty() {
                    self.shared_buffers.remove(&ovid);
                }
                self.buffer_shapes.remove(&ovid);
                self.buffer_logical_lens.remove(&ovid);
                self.views_meta.insert(
                    ovid,
                    ValueView {
                        source: root,
                        shape: spec.shape.clone(),
                        strides: spec.strides,
                        byte_offset: spec.byte_offset,
                    },
                );
                if self.streaming_transient_run {
                    *self.streaming_view_refcounts.entry(root).or_insert(0) += 1;
                }
            }
            self.pinned.insert(root);
            if let Some(entry) = resolved.get_mut(&ovid) {
                if *entry != spec.shape {
                    *entry = spec.shape;
                }
            } else {
                resolved.insert(ovid, spec.shape);
            }
        }
        Ok(())
    }

    /// Size (allocate or reuse) each output's contiguous buffer, JIT-sizing
    /// data-dependent ones. A value that was a view on a prior run has no buffer
    /// here and is freshly allocated. External outputs are validated in place.
    fn ensure_output_backings(
        &mut self,
        outputs: &[ValueId],
        output_shapes: &[Vec<usize>],
        output_dtypes: &[DataType],
        external: &ExternalBindings<'_>,
    ) -> Result<()> {
        let has_ext_outputs = !external.outputs.is_empty();
        for (oi, &ovid) in outputs.iter().enumerate() {
            let dims = &output_shapes[oi];
            let numel = checked_numel(dims, || format!("value#{}", ovid.0))?;
            let need = checked_storage_bytes(
                output_dtypes[oi],
                numel,
                || format!("value#{}", ovid.0),
                dims,
            )?
            .max(1);
            if has_ext_outputs && let Some(value) = external.outputs.get(&ovid) {
                if !value.accepts_output(output_dtypes[oi], dims, need) {
                    let name = self
                        .graph
                        .value(ovid)
                        .name
                        .as_deref()
                        .unwrap_or("<unnamed>");
                    return Err(RuntimeError::Internal(format!(
                        "external output '{name}' has {:?} {:?} ({} bytes), kernel requires {:?} {:?} ({need} bytes)",
                        value.dtype, value.shape, value.len, output_dtypes[oi], dims
                    )));
                }
                continue;
            }
            let is_internal_host_bucketable = !self.private_host_arena
                && self.ep.device_id().is_host_accessible()
                && !self.graph.outputs().contains(&ovid)
                && (64 * 1024..=16 * 1024 * 1024).contains(&need);
            let alloc_bytes = if is_internal_host_bucketable {
                let quantum = if need <= 512 * 1024 {
                    64 * 1024
                } else if need <= 2 * 1024 * 1024 {
                    256 * 1024
                } else {
                    1024 * 1024
                };
                need.next_multiple_of(quantum)
            } else {
                need
            };
            let fits = self
                .buffers
                .get(&ovid)
                .map(|b| {
                    if self.streaming_transient_run {
                        b.len() >= alloc_bytes
                    } else {
                        b.len() == alloc_bytes
                    }
                })
                .unwrap_or(false);
            if !fits {
                // Never free a buffer that has a live view alias (would dangle
                // the viewer). Unreachable under SSA topo order, but enforced.
                debug_assert!(
                    !self.pinned.contains(&ovid),
                    "value#{} is pinned as a live view source yet is being resized",
                    ovid.0
                );
                if let Some(old) = self.buffers.remove(&ovid) {
                    self.ep.deallocate(old)?;
                }
                self.shared_buffers.remove(&ovid);
                let alignment = TensorLayout::contiguous().alignment;
                let pooled = if self.streaming_transient_run && !self.private_host_arena {
                    let max_fit = alloc_bytes
                        .saturating_mul(2)
                        .max(alloc_bytes.saturating_add(1024 * 1024));
                    self.streaming_free_pool
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| {
                            b.alignment() >= alignment
                                && b.len() >= alloc_bytes
                                && b.len() <= max_fit
                        })
                        .min_by_key(|(_, b)| b.len())
                        .map(|(idx, _)| idx)
                        .map(|idx| self.streaming_free_pool.swap_remove(idx))
                } else {
                    None
                };
                let mut buf = match pooled {
                    Some(buf) => buf,
                    None => self.ep.allocate(alloc_bytes, alignment)?,
                };
                if self.private_host_arena {
                    buf.require_backing_release();
                }
                self.buffers.insert(ovid, buf);
            }
            let buf_len = self
                .buffers
                .get(&ovid)
                .map_or(alloc_bytes, DeviceBuffer::len);
            if buf_len > need {
                self.buffer_logical_lens.insert(ovid, need);
            } else {
                self.buffer_logical_lens.remove(&ovid);
            }
        }
        Ok(())
    }

    /// Resolve and bind scratch once, regardless of whether outputs are sized
    /// before execution or discovered by the kernel. Returned views borrow the
    /// existing lifetime slot; no owner is returned to a pool during the call.
    fn prepare_kernel_workspace<'k>(
        &mut self,
        compiled: &'k CachedKernel,
        inputs: &[Option<ValueId>],
        views: &[TensorView],
        outputs: (&[OutputMetadata<'_>], &[TensorMut]),
        node: &Node,
        workspace_planning: nxrt_ep_api::WorkspacePlanning,
    ) -> Result<nxrt_ep_api::ResolvedWorkspace<'k>> {
        let kernel = compiled.kernel();
        let (output_metadata, output_views) = outputs;
        let metadata = workspace_input_metadata(inputs, views, self.weight_handles);
        let cached = if workspace_planning == nxrt_ep_api::WorkspacePlanning::Metadata {
            Some(compiled.workspace_preparation(
                self.ep.workspace_preparation_context().read(),
                &metadata,
                output_metadata,
            )?)
        } else {
            // Undeclared workspace still gets the original live contract and
            // nonzero-demand rejection, without adding geometry memo overhead.
            None
        };
        let preparation = kernel.workspace_requirement_for_execution(
            views,
            output_views,
            &metadata,
            output_metadata,
            cached,
        )?;
        let host = if !self.capturing
            && matches!(
                preparation,
                nxrt_ep_api::WorkspaceExecutionPreparation::HostAdmission(_)
            ) {
            self.ep
                .synchronous_host_workspace()
                .map(|service| service.execution_proof())
        } else {
            None
        };
        let floor = match preparation {
            nxrt_ep_api::WorkspaceExecutionPreparation::HostAdmission(minimum) => self
                .retirement_scope
                .and_then(|memo| {
                    memo.current_retirement(self.ep.workspace_preparation_context().read())
                })
                .map(|plan| plan.floor_for_root(node.id(), minimum.requirement().lifetime))
                .unwrap_or(nxrt_ep_api::WorkspaceTightFloor::Unresolved),
            _ => nxrt_ep_api::WorkspaceTightFloor::Unresolved,
        };
        let floor = if let (
            Some(parent),
            nxrt_ep_api::WorkspaceExecutionPreparation::HostAdmission(minimum),
        ) = (self.inherited_floors, preparation)
        {
            floor.within_borrowed_scope(parent.for_lifetime(minimum.requirement().lifetime))?
        } else {
            floor
        };
        let floor = if !self.owns_workspace_lane
            || self.capturing
            || matches!(
                self.workspace_replacement,
                WorkspaceReplacement::CapturePinned
            ) {
            floor.without_retirement()
        } else {
            floor
        };
        // A shared graph floor must come from the complete preparation scope;
        // the current kernel minimum alone cannot authorize retirement.
        preparation.resolve_execution(kernel, views, host, floor, |request| {
            self.admit_kernel_workspace(node, workspace_planning, request)
        })
    }

    fn admit_kernel_workspace(
        &mut self,
        node: &Node,
        workspace_planning: nxrt_ep_api::WorkspacePlanning,
        request: nxrt_ep_api::WorkspaceAdmissionRequest,
    ) -> Result<Option<WorkspaceView>> {
        let (requirement, tight, preferred) = match request {
            nxrt_ep_api::WorkspaceAdmissionRequest::Fit(requirement) => (requirement, None, None),
            nxrt_ep_api::WorkspaceAdmissionRequest::Tight(minimum) => {
                (minimum.requirement(), Some(minimum), None)
            }
            nxrt_ep_api::WorkspaceAdmissionRequest::Upgrade { minimum, preferred } => {
                (minimum.requirement(), None, Some(preferred))
            }
        };
        if tight.is_some()
            && (self.capturing
                || matches!(
                    self.workspace_replacement,
                    super::workspace_reuse::WorkspaceReplacement::CapturePinned
                ))
        {
            return Err(EpError::KernelFailed(format!("node #{} ('{}::{}') cannot retire workspace referenced by an active or installed device graph; reset every installed graph before cold Host replacement",node.id().0,node.domain(),node.op_type)).into());
        }
        if !requirement.capacity.is_empty()
            && workspace_planning == nxrt_ep_api::WorkspacePlanning::None
        {
            return Err(EpError::KernelFailed(format!(
            "provider '{}' declared no executor workspace for node #{} ('{}::{}') but execution declares workspace capacity {:?}; declare Metadata workspace planning for this selected implementation before preparing the session",
            self.ep.name(), node.id().0, node.domain(), node.op_type, requirement.capacity,
        )).into());
        }
        if !requirement.capacity.is_empty()
            && (requirement.alignment == 0 || !requirement.alignment.is_power_of_two())
        {
            return Err(EpError::KernelFailed(format!(
            "node #{} ('{}::{}') requested invalid workspace alignment {}; declare a nonzero power-of-two alignment",
            node.id().0, node.domain(), node.op_type, requirement.alignment,
        )).into());
        }
        let prepared = match requirement.lifetime {
            WorkspaceLifetime::SessionPersistent => &mut *self.persistent_workspace,
            WorkspaceLifetime::StepScoped => &mut *self.step_workspace,
        };
        let workspace = if requirement.capacity.is_empty() {
            None
        } else {
            let required = usize::try_from(requirement.capacity.minimum()).map_err(|_| {
                EpError::KernelFailed(format!(
                    "kernel workspace requirement {} does not fit usize",
                    requirement.capacity.minimum()
                ))
            })?;
            if let Some(preferred) = preferred
                && self.owns_workspace_lane
                && !self.capturing
                && matches!(self.workspace_replacement, WorkspaceReplacement::Allowed)
            {
                let attempts = match requirement.lifetime {
                    WorkspaceLifetime::SessionPersistent => {
                        &mut *self.persistent_workspace_upgrades
                    }
                    WorkspaceLifetime::StepScoped => &mut *self.step_workspace_upgrades,
                };
                Executor::upgrade_prepared_workspace(
                    self.ep.as_ref(),
                    prepared,
                    preferred,
                    attempts,
                )?;
            }
            if self.private_host_arena
                && let Some(owner) = prepared.as_mut()
            {
                owner.buffer.buffer_mut().require_backing_release();
            }
            let needs_replacement = prepared.as_ref().is_none_or(|workspace| {
                required > workspace.bytes || requirement.alignment > workspace.alignment
            });
            if let Some(minimum) = tight {
                Executor::reserve_tight_workspace(self.ep.as_ref(), prepared, minimum)?;
            } else if needs_replacement {
                self.workspace_replacement
                    .check(prepared.as_ref(), requirement)?;
            }
            if tight.is_none() && needs_replacement && self.capturing {
                return Err(EpError::KernelFailed(format!(
                    "node #{} ('{}::{}') cannot grow workspace while recording a device graph; eagerly warm the exact route and its workspace before capture",
                    node.id().0, node.domain(), node.op_type
                )).into());
            }
            if tight.is_none() && needs_replacement {
                // Provider replacement owns the cold preflight, completion
                // boundary and release transaction. It can refuse without
                // consuming the previous owner or synchronizing a capture.
                Executor::reserve_prepared_workspace(self.ep.as_ref(), prepared, requirement)?;
            }
            if self.private_host_arena
                && let Some(owner) = prepared.as_mut()
            {
                owner.buffer.buffer_mut().require_backing_release();
            }
            let prepared = prepared.as_mut().ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "node {} (op '{}::{}') reached execution without prepared {:?} workspace",
                    node.id().0,
                    node.domain(),
                    node.op_type,
                    requirement.lifetime
                ))
            })?;
            if required > prepared.bytes || requirement.alignment > prepared.alignment {
                Err(EpError::KernelFailed(format!(
                    "node {} (op '{}::{}') workspace invariant mismatch: execute requires {} bytes aligned to {}, prepared {} bytes aligned to {}",
                    node.id().0,
                    node.domain(),
                    node.op_type,
                    required,
                    requirement.alignment,
                    prepared.bytes,
                    prepared.alignment
                )))?;
            }
            let pointer = prepared.buffer.as_mut_ptr();
            let address = pointer as usize;
            let offered = prepared.buffer.len();
            if offered < required
                || address == 0
                || !address.is_multiple_of(requirement.alignment)
                || address.checked_add(offered).is_none()
            {
                return Err(EpError::KernelFailed(format!(
                    "node #{} ('{}::{}') workspace backing at {address:#x} cannot cover {required} bytes aligned to {}; prepare and lend a live, aligned enclosing workspace",
                    node.id().0, node.domain(), node.op_type, requirement.alignment
                )).into());
            }
            Some(WorkspaceView::new(
                DevicePtrMut(pointer),
                prepared.buffer.len(),
            ))
        };
        Ok(workspace)
    }

    /// Run the kernel over the bound input/output views (routing lazy-weight
    /// inputs through [`KernelInput`] when present), map any failure to a
    /// diagnostic naming the node and its input/output types and shapes.
    /// Internal output allocation owners stay in the buffer map throughout.
    #[allow(clippy::too_many_arguments)]
    fn execute_kernel(
        &mut self,
        workspace_planning: nxrt_ep_api::WorkspacePlanning,
        compiled: &CachedKernel,
        inputs: &[Option<ValueId>],
        outputs: &[ValueId],
        node: &Node,
        capabilities: &ExecutionProviderCapabilities,
        has_lazy_inputs: bool,
        routed_residency: bool,
        views: &[TensorView],
        outs: &mut [TensorMut],
    ) -> Result<()> {
        let kernel = compiled.kernel();
        let kernel_inputs = has_lazy_inputs.then(|| {
            inputs
                .iter()
                .zip(views.iter().copied())
                .map(|(value, view)| {
                    // A lazy weight the EP paged into device memory already has a
                    // concrete device view, so route it as a normal tensor. Only
                    // an unresolved lazy weight (absent view) is handed to the
                    // kernel as `KernelInput::Weight` for host-side materialization.
                    let lazy_handle = value
                        .and_then(|value| self.weight_handles.get(&value))
                        .filter(|handle| handle.is_lazy_for(capabilities));
                    match lazy_handle {
                        Some(handle) if view.is_absent() => KernelInput::Weight(handle),
                        _ => KernelInput::Tensor(view),
                    }
                })
                .collect::<Vec<_>>()
        });

        // Acquire a routed-residency guard for QMoE-family boundary nodes
        // (issue #82 slice 5). This is the one dispatch-time authority: no
        // parallel ad-hoc residency check exists elsewhere. Fused-routing
        // kernels without a scoped snapshot cannot name their routed set
        // before launch, so this fallback retains FusedRoutingUnknown. Scoped
        // programs acquire their exact request in SnapshotResidencyDriver after
        // selection, around the execution consuming that snapshot. The guard is
        // held exactly as long as `kernel_inputs`/the paged weight pins are
        // held below, and dropped at the same point, so the resize seam
        // cannot observe a safe point mid-dispatch. Capture: this call
        // itself does not gate on capture state; the guard's presence is
        // what makes `resize_safe_point` fail closed, and captured nodes
        // never call this residency's resize path while replaying, so a
        // guard acquired during capture recording remains valid for the
        // node's normal (non-captured) re-dispatch semantics without needing
        // separate capture-lifetime bookkeeping here.
        // The general weight-delivery seam owns its existing binding protocol.
        // Scoped routed programs currently declare resident tensor-view delivery.
        let routed_program = if kernel_inputs.is_none() {
            kernel.routed_program()
        } else {
            None
        };
        let _routed_residency_guard = if routed_program.is_none() && routed_residency {
            let mut guard = None;
            for value in inputs.iter().flatten() {
                if !matches!(self.weight_handles.get(value), Some(WeightHandle::Lazy(_))) {
                    continue;
                }
                let Some(catalog) = self.expert_region_candidates.get(value) else {
                    continue;
                };
                guard = self.ep.acquire_routed_residency_for_executor(
                    self.executor,
                    value.0 as u64,
                    nxrt_ep_api::RoutedResidencyRequirement::FusedRoutingUnknown,
                    catalog,
                )?;
                if guard.is_some() {
                    break;
                }
            }
            guard
        } else {
            None
        };

        let execution = {
            let _s = phase_span!("exec_kernel.compute");
            let workspace = if kernel.uses_workspace() {
                let output_metadata: SmallVec<[OutputMetadata<'_>; 8]> =
                    outs.iter().map(OutputMetadata::from_view).collect();
                Some(self.prepare_kernel_workspace(
                    compiled,
                    inputs,
                    views,
                    (&output_metadata, outs),
                    node,
                    workspace_planning,
                )?)
            } else {
                None
            };
            let workspace_view = workspace.as_ref().and_then(|w| w.view());
            match &kernel_inputs {
                Some(inputs) => kernel.execute_with_inputs(
                    inputs,
                    outs,
                    nxrt_ep_api::resources::KernelExecutionContext::new(
                        workspace_view,
                        self.execution_resources.map(Arc::as_ref),
                    ),
                ),
                None => match routed_program {
                    Some(program) => {
                        let mut local = nxrt_ep_api::routed_execution::ProviderLocalRoutedDriver;
                        let mut scoped = SnapshotResidencyDriver {
                            provider: self.ep.as_ref(),
                            executor: self.executor,
                            inputs,
                            catalogs: self.expert_region_candidates,
                            handles: self.weight_handles,
                        };
                        let driver: &mut dyn nxrt_ep_api::routed_execution::RoutedDriver =
                            if routed_residency {
                                &mut scoped
                            } else {
                                &mut local
                            };
                        program.execute_routed(
                            views,
                            outs,
                            nxrt_ep_api::resources::KernelExecutionContext::new(
                                workspace_view,
                                self.execution_resources.map(Arc::as_ref),
                            ),
                            driver,
                        )
                    }
                    None => kernel.execute_in_context(
                        views,
                        outs,
                        nxrt_ep_api::resources::KernelExecutionContext::new(
                            workspace_view,
                            self.execution_resources.map(Arc::as_ref),
                        ),
                    ),
                },
            }
        };
        execution.map_err(|error| {
                let input_types = views.iter().map(|view| view.dtype).collect::<Vec<_>>();
                let output_types = outs.iter().map(|output| output.dtype).collect::<Vec<_>>();
                let input_shapes = views
                    .iter()
                    .map(|view| view.shape.to_vec())
                    .collect::<Vec<_>>();
                let output_shapes = outs
                    .iter()
                    .map(|output| output.shape.to_vec())
                    .collect::<Vec<_>>();
                let input_names = inputs
                    .iter()
                    .map(|input| {
                        input
                            .map(|value| {
                                self.graph.value(value).name.as_deref().unwrap_or("<unnamed>")
                            })
                            .unwrap_or("<absent>")
                    })
                    .collect::<Vec<_>>();
                let output_names = outputs
                    .iter()
                    .map(|&value| {
                        self.graph.value(value).name.as_deref().unwrap_or("<unnamed>")
                    })
                    .collect::<Vec<_>>();
                RuntimeError::Internal(format!(
                    "node {} ({:?}, op '{}::{}', inputs {input_names:?} {input_types:?} {input_shapes:?}, outputs {output_names:?} {output_types:?} {output_shapes:?}) failed: {error}",
                    node.id().0, node.name, node.domain(), node.op_type,
                ))
            })?;

        drop(kernel_inputs);
        drop(_routed_residency_guard);
        Ok(())
    }
}

pub(super) fn bound_kernel_output_shape<'a>(
    node: &Node,
    index: usize,
    value: ValueId,
    logical: &[usize],
    external: &'a ExternalBindings<'a>,
) -> Option<&'a [usize]> {
    if !node.is_default_domain() || node.op_type != "Attention" || index == 0 {
        return None;
    }
    let bound = external.outputs.get(&value)?;
    let physical = &bound.shape;
    let capacity_inputs =
        attention_kv_cache_slots(node).is_some_and(|slots| slots.past_uses_physical_capacity(node));
    (bound.accepts_subshape
        && physical.len() == logical.len()
        && physical
            .iter()
            .zip(logical)
            .enumerate()
            .all(|(axis, (physical, logical))| axis == 2 || physical == logical)
        && (capacity_inputs
            || physical
                .get(2)
                .zip(logical.get(2))
                .is_some_and(|(physical, logical)| physical >= logical)))
    .then_some(physical.as_slice())
}

/// Record the physical shape of each capacity-bound Attention present output
/// that another node consumes, when the inferred `past + current` extent
/// over-counts the bound capacity buffer. Such a consumer (a KV-shared layer)
/// reads the bound buffer, so it must key and size on the physical extent.
/// Capture seeds that same shape, so the eager warmup and the capture compile
/// one kernel instance. A logical extent within the buffer stays authoritative.
pub(super) fn record_bound_present_input_shapes(
    graph: &Graph,
    node: &Node,
    outputs: &[ValueId],
    output_shapes: &[Vec<usize>],
    resolved: &FastMap<ValueId, Vec<usize>>,
    bound: &mut FastMap<ValueId, Vec<usize>>,
) {
    if !node.is_default_domain() || node.op_type != "Attention" {
        return;
    }
    for (&value, physical) in outputs.iter().zip(output_shapes).skip(1) {
        let over_counted = resolved.get(&value).is_some_and(|logical| {
            logical.len() == physical.len()
                && logical
                    .get(2)
                    .zip(physical.get(2))
                    .is_some_and(|(l, p)| l > p)
        });
        if over_counted && !graph.value(value).consumers().is_empty() {
            bound.insert(value, physical.clone());
        }
    }
}

pub(super) fn unresolved_output_metadata(
    node: &Node,
    graph: &Graph,
) -> SmallVec<[OutputMetadata<'static>; 8]> {
    node.outputs()
        .iter()
        .map(|slot| match slot {
            None => OutputMetadata::Absent,
            Some(value) => OutputMetadata::Unresolved {
                dtype: graph.value(*value).dtype(),
            },
        })
        .collect()
}

#[cfg(test)]
mod output_binding_tests {
    use super::*;
    use nxrt_ep_cpu::CpuExecutionProvider;

    #[test]
    fn output_binding_preserves_external_origin_stride_and_owner() {
        let mut backing = [9f32; 8];
        let origin = unsafe { backing.as_mut_ptr().add(1) };
        let value = ValueId(7);
        let mut external = ExternalBindings::default();
        external.outputs.insert(
            value,
            ExternalValue {
                backing_source: None,
                dtype: DataType::Float32,
                shape: vec![2],
                accepts_subshape: false,
                strides: Some(vec![2]),
                fixed_stride_shape: None,
                ptr: origin as usize,
                len: 7 * size_of::<f32>(),
                alignment: align_of::<f32>(),
                device: nxrt_ir::DeviceId::cpu(),
            },
        );
        let shapes = [vec![2]];
        let strides = [smallvec::smallvec![2]];
        let mut buffers = FastMap::default();
        let mut views = build_output_bindings(
            &mut buffers,
            &[value],
            &shapes,
            &strides,
            &[DataType::Float32],
            &external,
        )
        .unwrap();
        assert!(buffers.is_empty());
        assert_eq!(views[0].data_ptr_mut::<f32>(), origin);
        assert_eq!(views[0].strides, &[2]);
        unsafe {
            *views[0].data_ptr_mut::<f32>() = 1.;
            *views[0].data_ptr_mut::<f32>().add(2) = 2.;
        }
        drop(views);
        assert_eq!(external.outputs[&value].ptr, origin as usize);
        assert_eq!(backing, [9., 1., 9., 2., 9., 9., 9., 9.]);
    }

    #[test]
    fn partial_output_binding_failure_keeps_every_internal_owner() {
        let ep = CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap();
        for missing_second in [true, false] {
            let outputs = [ValueId(0), ValueId(1)];
            let mut buffers = FastMap::default();
            buffers.insert(outputs[0], ep.allocate(16, 64).unwrap());
            if !missing_second {
                buffers.insert(outputs[1], ep.allocate(16, 64).unwrap());
            }
            let origins = buffers
                .iter()
                .map(|(value, buffer)| (*value, buffer.as_ptr() as usize))
                .collect::<HashMap<_, _>>();
            let shapes = [vec![4], vec![8]];
            let strides = [smallvec::smallvec![1], smallvec::smallvec![1]];
            let error = build_output_bindings(
                &mut buffers,
                &outputs,
                &shapes,
                &strides,
                &[DataType::Float32; 2],
                &ExternalBindings::default(),
            )
            .err()
            .unwrap()
            .to_string();
            assert!(
                error.contains(if missing_second {
                    "missing buffer"
                } else {
                    "outside backing"
                }),
                "{error}"
            );
            assert_eq!(buffers.len(), origins.len());
            for (value, origin) in origins {
                assert_eq!(buffers[&value].as_ptr() as usize, origin);
            }
            for (_, buffer) in buffers.drain() {
                ep.deallocate(buffer).unwrap();
            }
        }
    }

    #[test]
    fn parked_view_vec_reuses_capacity_across_lifetimes() {
        let mut parked_in: ParkedViewVec<TensorView<'static>> = ParkedViewVec::default();
        let data = [1.0f32, 2.0, 3.0, 4.0];
        let shape = [4usize];
        let strides = [1i64];
        let mut views: Vec<TensorView<'_>> = parked_in.take_for();
        views.reserve(64);
        let original_cap = views.capacity();
        let original_ptr = views.as_ptr() as usize;
        views.push(TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            nxrt_ir::DeviceId::cpu(),
        ));
        parked_in.park(views);
        assert_eq!(parked_in.capacity(), original_cap);
        let reused: Vec<TensorView<'_>> = parked_in.take_for();
        assert!(reused.is_empty());
        assert_eq!(reused.capacity(), original_cap);
        assert_eq!(reused.as_ptr() as usize, original_ptr);

        let mut parked_out: ParkedViewVec<TensorMut<'static>> = ParkedViewVec::default();
        let mut out_data = [0.0f32; 4];
        let mut outs: Vec<TensorMut<'_>> = parked_out.take_for();
        outs.reserve(64);
        let out_cap = outs.capacity();
        let out_ptr = outs.as_ptr() as usize;
        outs.push(TensorMut::new(
            DevicePtrMut(out_data.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            nxrt_ir::DeviceId::cpu(),
        ));
        parked_out.park(outs);
        let reused_out: Vec<TensorMut<'_>> = parked_out.take_for();
        assert!(reused_out.is_empty());
        assert_eq!(reused_out.capacity(), out_cap);
        assert_eq!(reused_out.as_ptr() as usize, out_ptr);
    }

    #[test]
    fn bucketed_output_bindings_enforce_logical_len_not_capacity() {
        let ep = nxrt_ep_cpu::CpuExecutionProvider::new().unwrap();
        let vid = ValueId(7);
        let mut buffers = FastMap::default();
        // Backing allocation is bucketed to 128 KiB while logical extent is 65,537 bytes.
        buffers.insert(vid, ep.allocate(131_072, 64).unwrap());
        let mut logical_lens = FastMap::default();
        logical_lens.insert(vid, 65_537);
        let external = ExternalBindings::default();

        // Exact logical extent succeeds.
        let ok_shapes = [vec![65_537usize]];
        let ok_strides = [SmallVec::from_slice(&[1i64])];
        assert!(
            build_output_bindings_into(
                &mut buffers,
                &logical_lens,
                &[vid],
                &ok_shapes,
                &ok_strides,
                &[DataType::Bool],
                &external,
                Vec::new(),
            )
            .is_ok()
        );

        // Extending into the uninitialized bucket padding fails even though `buf.len() == 131_072`.
        let bad_shapes = [vec![65_538usize]];
        assert!(
            build_output_bindings_into(
                &mut buffers,
                &logical_lens,
                &[vid],
                &bad_shapes,
                &ok_strides,
                &[DataType::Bool],
                &external,
                Vec::new(),
            )
            .is_err()
        );

        for (_, buffer) in buffers.drain() {
            ep.deallocate(buffer).unwrap();
        }
    }
}

#[cfg(test)]
mod stride_refill_tests {
    use super::*;
    #[test]
    fn failed_refill_preserves_the_previous_descriptor_and_recovers() {
        let mut strides = Vec::with_capacity(16);
        strides.extend_from_slice(&[3, 1]);
        let pointer = strides.as_ptr();
        let capacity = strides.capacity();
        let bad = [0, i64::MAX as usize, i64::MAX as usize];
        assert!(
            refill_contiguous_strides(&mut strides, &bad)
                .unwrap_err()
                .to_string()
                .contains("axis 0")
        );
        assert_eq!(strides, [3, 1]);
        assert_eq!(strides.as_ptr(), pointer);
        assert_eq!(strides.capacity(), capacity);
        refill_contiguous_strides(&mut strides, &[2, 3, 4]).unwrap();
        assert_eq!(strides, [12, 4, 1]);
        assert_eq!(strides.as_ptr(), pointer);
        assert_eq!(strides.capacity(), capacity);
        let shape = vec![2; 12];
        refill_contiguous_strides(&mut strides, &shape).unwrap();
        assert_eq!(strides, compute_contiguous_strides(&shape).unwrap());
        assert_eq!(strides.as_ptr(), pointer);
    }
    #[test]
    fn failed_input_info_refill_does_not_publish_any_new_field() {
        let mut info = InInfo {
            backing_source_value: None,
            present: true,
            dtype: DataType::Float32,
            shape: vec![2, 3],
            strides: vec![3, 1],
            byte_offset: 4,
            base_ptr: 16,
            device: nxrt_ir::DeviceId::cpu(),
            backing: nxrt_ep_api::TensorBacking::Opaque,
            root_len: 64,
            lazy_unresolved: false,
            prepared_unresolved: false,
        };
        assert!(
            refill_in_info(
                &mut info,
                false,
                DataType::Float64,
                &[0, i64::MAX as usize, i64::MAX as usize],
                None,
                8,
                32usize as *const _,
                nxrt_ir::DeviceId::cuda(0),
                nxrt_ep_api::TensorBacking::Opaque,
                128,
                true,
                true
            )
            .is_err()
        );
        assert!(info.present);
        assert_eq!(info.dtype, DataType::Float32);
        assert_eq!(info.shape.as_slice(), &[2, 3]);
        assert_eq!(info.strides.as_slice(), &[3, 1]);
        assert_eq!(
            (info.byte_offset, info.base_ptr, info.root_len),
            (4, 16, 64)
        );
        assert_eq!(info.device, nxrt_ir::DeviceId::cpu());
        assert!(!info.lazy_unresolved && !info.prepared_unresolved);
    }
}

#[cfg(test)]
#[path = "borrowed_input_tests.rs"]
mod borrowed_input_tests;
