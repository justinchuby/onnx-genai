//! Scoped foreign/parent inputs share the external-input dispatch path, but may
//! never enter persistent pointer signatures or survive the synchronous call.
use super::*;

pub(crate) fn scoped_host_graph_error() -> SessionError {
    SessionError::UnsupportedModel { reason: "scoped host graph execution requires one host-accessible provider; do not reinterpret temporary host backing as persistent device storage".into() }
}

pub(crate) fn scoped_device_binding_error() -> SessionError {
    SessionError::UnsupportedModel { reason:"scoped Host inputs with device bindings require one host-accessible provider; use an explicit Host executor or the owned device-input API".into() }
}

struct ScopedBindings<'exec, 'input, Source> {
    executor: &'exec mut Executor,
    bindings: ExternalBindings<'input>,
    _source: Source,
}
impl<'exec, 'input, Source> ScopedBindings<'exec, 'input, Source> {
    fn new(executor: &'exec mut Executor, source: Source) -> Self {
        let mut bindings = std::mem::take(&mut executor.scratch_external_bindings);
        bindings.lifetime = RunBindingLifetime::Scoped;
        bindings.outputs.clear();
        Self {
            executor,
            bindings,
            _source: source,
        }
    }
    fn with_external(
        executor: &'exec mut Executor,
        mut bindings: ExternalBindings<'input>,
        source: Source,
    ) -> Self {
        bindings.lifetime = RunBindingLifetime::Scoped;
        Self {
            executor,
            bindings,
            _source: source,
        }
    }

    fn bind_host_inputs(
        &mut self,
        inputs: &'input [(&'input str, crate::HostTensorRef<'input>)],
        preserved: HashSet<ValueId>,
    ) -> Result<SmallVec<[(&'input str, crate::HostTensorRef<'input>); 8]>> {
        self.bindings.host_inputs = inputs;
        let mut bound = preserved;
        let mut provided = bound.clone();
        let mut copied = SmallVec::new();
        for (source_index, &(name, input)) in inputs.iter().enumerate() {
            let id = *self
                .executor
                .input_index
                .get(name)
                .ok_or_else(|| SessionError::InputNotFound { name: name.into() })?;
            if !provided.insert(id) {
                return Err(SessionError::Internal(format!(
                    "scoped graph input '{name}' is bound more than once across Host inputs/device bindings; supply exactly one input owner per graph port"
                )));
            }
            let bytes = input
                .try_as_bytes()
                .map_err(|error| EpError::InvalidTensorView {
                    reason: format!("scoped Host input '{name}' cannot be borrowed: {error}"),
                })?;
            let alignment = host_dtype_alignment(input.dtype());
            // Match the ordinary run's read-only classification: an input that
            // is also a graph output needs owned staging, because output owners
            // can move out of the executor after this loan ends.
            if (bytes.as_ptr() as usize).is_multiple_of(alignment)
                && !self.executor.graph.outputs().contains(&id)
            {
                self.bind(
                    name,
                    input.dtype(),
                    input.shape(),
                    bytes.as_ptr() as usize,
                    bytes.len(),
                    alignment,
                )?;
                self.bindings
                    .inputs
                    .get_mut(&id)
                    .expect("bound Host input metadata exists")
                    .backing_source = Some(RunBackingSource::HostInput(source_index));
                bound.insert(id);
            } else {
                copied.push((name, input));
            }
        }
        self.bindings.inputs.retain(|id, _| bound.contains(id));
        Ok(copied)
    }

    fn bind(
        &mut self,
        name: &str,
        dtype: DataType,
        shape: &[usize],
        pointer: usize,
        len: usize,
        alignment: usize,
    ) -> Result<ValueId> {
        let id = *self
            .executor
            .input_index
            .get(name)
            .ok_or_else(|| SessionError::InputNotFound { name: name.into() })?;
        let value = self
            .bindings
            .inputs
            .entry(id)
            .or_insert_with(|| ExternalValue {
                backing_source: None,
                dtype,
                shape: Vec::new(),
                accepts_subshape: false,
                strides: None,
                fixed_stride_shape: None,
                ptr: 0,
                len: 0,
                alignment,
                device: self.executor.ep.device_id(),
            });
        value.backing_source = None;
        value.dtype = dtype;
        value.shape.clear();
        value.shape.extend_from_slice(shape);
        value.ptr = pointer;
        value.len = len;
        value.alignment = alignment;
        value.device = self.executor.ep.device_id();
        value.accepts_subshape = false;
        value.strides = None;
        value.fixed_stride_shape = None;
        Ok(id)
    }
}
impl<Source> Drop for ScopedBindings<'_, '_, Source> {
    fn drop(&mut self) {
        for value in self
            .bindings
            .inputs
            .values_mut()
            .chain(self.bindings.outputs.values_mut())
        {
            value.ptr = 0;
        }
        // Keep only geometry/capacity for the next call. The backing borrow is
        // still held by _source throughout cleanup, including unwind.
        self.executor.scratch_external_bindings = std::mem::take(&mut self.bindings).into_scratch();
    }
}

impl Executor {
    pub(super) fn scoped_capture_binding(
        &self,
        value: ValueId,
        resolved: &FastMap<ValueId, Vec<usize>>,
        external: &ExternalBindings<'_>,
    ) -> Result<Option<ExternalValue>> {
        if external.lifetime != RunBindingLifetime::Scoped {
            return Ok(None);
        }
        if let Some(binding) = external.inputs.get(&value) {
            let mut captured = binding.clone();
            captured.backing_source = Some(RunBackingSource::ParentValue(value));
            return Ok(Some(captured));
        }
        let Some(view) = self.views.get(&value) else {
            return Ok(None);
        };
        let Some(source) = external.inputs.get(&view.source) else {
            return Ok(None);
        };
        let Some(shape) = resolved.get(&value) else {
            return Ok(None);
        };
        if !nxrt_ir::is_contiguous(shape, &view.strides) {
            return Ok(None);
        }
        let dtype = self.value_dtypes[&value];
        let bytes = nxrt_ir::checked_expected_bytes(dtype, shape).ok_or_else(|| {
            SessionError::ShapeOverflow {
                value: format!("scoped capture value#{}", value.0),
                dims: shape.clone(),
            }
        })?;
        if view
            .byte_offset
            .checked_add(bytes)
            .is_none_or(|end| end > source.len)
        {
            return Err(SessionError::Internal(format!(
                "scoped capture value#{} exceeds its source backing (offset {}, bytes {bytes}, source {}); correct the view geometry before lending it",
                value.0, view.byte_offset, source.len
            )));
        }
        let pointer = source.ptr.checked_add(view.byte_offset).ok_or_else(|| {
            SessionError::Internal(format!(
                "scoped capture value#{} address overflows; correct its source offset",
                value.0
            ))
        })?;
        let alignment = host_dtype_alignment(dtype);
        if !pointer.is_multiple_of(alignment) {
            return Ok(None);
        }
        Ok(Some(ExternalValue {
            backing_source: Some(RunBackingSource::ParentValue(view.source)),
            dtype,
            shape: shape.clone(),
            ptr: pointer,
            len: bytes,
            alignment,
            device: source.device,
            accepts_subshape: false,
            strides: None,
            fixed_stride_shape: None,
        }))
    }

    pub(super) fn clear_scoped_run_addresses(&mut self) {
        self.decode_view_plan = None;
        self.cap_mut().capture_warm_signature = None;
        for input in &mut self.scratch_input_infos {
            input.base_ptr = 0;
            input.root_len = 0;
            input.byte_offset = 0;
            input.backing = TensorBacking::Opaque;
            input.present = false;
        }
        // View metadata contains IDs/geometry only, but must not describe an
        // ended foreign input loan to a later eager or memoized call.
        self.views.clear();
        self.pinned.clear();
    }

    pub(crate) fn run_scoped_host_inputs(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        if !self.ep.device_id().is_host_accessible() {
            return Err(scoped_host_graph_error());
        }
        let mut scope = ScopedBindings::new(self, inputs);
        let copied = scope.bind_host_inputs(inputs, HashSet::new())?;
        let result = scope.executor.run_scoped_mode(
            &copied,
            &HashMap::new(),
            &scope.bindings,
            RunMode::Eager,
            None,
            None,
        );
        // A graph kernel can be nested in another native executor without
        // borrowing its workspace lane. Complete this independent host lane
        // once, rather than retiring it as if it were an in-flight child loan.
        if scope.executor.workspace_completion == WorkspaceCompletion::Pending {
            scope.executor.finish_device_validation_boundary()?;
        } else {
            scope.executor.release_workspaces()?;
        }
        let ScopedRunResult::Executed(outputs) = result? else {
            unreachable!("scoped host graph execution is eager")
        };
        outputs.into_iter().map(|output| match output {
            Some(SessionOutput::Tensor(tensor)) => Ok(tensor),
            _ => Err(SessionError::UnsupportedModel { reason: "scoped host graph execution requires tensor graph outputs; preserve fixed-width output metadata before claiming it".into() }),
        }).collect()
    }

    /// One synchronous Host-input loan plus caller-owned persistent device I/O.
    /// The latter remains a real DeviceIoBinding owner; no borrowed address is
    /// promoted into a persistent capture signature or retained after return.
    pub(crate) fn run_scoped_host_inputs_with_device_bindings(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<crate::DeviceBindingOutputs> {
        self.run_scoped_bound_outputs(inputs, bindings, Default::default())
    }

    pub(crate) fn run_with_caller_sized_kv_tails(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        pairs: &[(&str, &str)],
        positions: &str,
        require_retained: bool,
    ) -> Result<crate::DeviceBindingOutputs> {
        let full_shapes = self.prepare_caller_sized_kv_tails(
            inputs,
            bindings,
            pairs,
            positions,
            require_retained,
        )?;
        self.run_scoped_bound_outputs(inputs, bindings, full_shapes)
    }

    pub(crate) fn prepare_caller_sized_kv_tails(
        &self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &[DeviceIoBinding],
        pairs: &[(&str, &str)],
        positions: &str,
        require_retained: bool,
    ) -> Result<HashMap<ValueId, [usize; 4]>> {
        let invalid = |reason: String| SessionError::UnsupportedModel {
            reason: format!("caller-sized compact KV: {reason}"),
        };
        let input = |name| {
            inputs
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, view)| *view)
        };
        let positions_input = input(positions)
            .ok_or_else(|| invalid(format!("supply the position Host input '{positions}'")))?;
        let &[1, rows] = positions_input.shape() else {
            return Err(invalid(format!(
                "positions '{positions}' must be batch-one [1,draft]"
            )));
        };
        if rows == 0 || !matches!(positions_input.dtype(), DataType::Int32 | DataType::Int64) {
            return Err(invalid(format!(
                "positions '{positions}' must describe a nonempty integer draft"
            )));
        }
        let captures = self.graph.captured_inputs_by_node();
        let mut full_shapes = HashMap::new();
        if pairs.is_empty() {
            return Err(invalid(
                "supply the names of the certified past/present pairs".into(),
            ));
        }
        for &(past, present) in pairs {
            let history = input(past)
                .ok_or_else(|| invalid(format!("supply the retained Host input '{past}'")))?;
            let &[1, heads, capacity, width] = history.shape() else {
                return Err(invalid(format!("history '{past}' must be batch-one BNSH")));
            };
            if history.dtype() != DataType::Float16 || heads == 0 || width == 0 || rows >= capacity
            {
                return Err(invalid(format!(
                    "history '{past}' must be FP16 with nonempty heads and width and capacity larger than draft width {rows}"
                )));
            }
            if require_retained
                && (!history.has_live_retained_backing()
                    || !(history.try_as_bytes()?.as_ptr() as usize)
                        .is_multiple_of(host_dtype_alignment(history.dtype()))
                    || self
                        .input_index
                        .get(past)
                        .is_none_or(|id| self.graph.outputs().contains(id)))
            {
                return Err(invalid(format!(
                    "history '{past}' needs a live original aligned Host backing and cannot also be a graph output; use ordinary full output"
                )));
            }
            let expected = [1, heads, rows, width];
            let mut matching = bindings.iter().filter(|b| b.output_name() == Some(present));
            let exact = matching.next().is_some_and(|b| {
                !b.binds_input()
                    && b.dtype == DataType::Float16
                    && b.physical_shape() == expected
                    && b.logical_shape() == expected
            });
            if !exact || matching.next().is_some() {
                return Err(invalid(format!(
                    "bind '{present}' once as an output-only FP16 buffer with exact draft shape {expected:?}"
                )));
            }
            let value = self
                .graph
                .outputs()
                .iter()
                .copied()
                .find(|&id| self.graph.value(id).name.as_deref() == Some(present))
                .ok_or_else(|| invalid(format!("'{present}' must be a graph output")))?;
            let info = self.graph.value(value);
            let terminal =
                info.consumers().is_empty() && !captures.values().any(|ids| ids.contains(&value));
            let limit = info.producer().filter(|_| terminal).and_then(|producer| {
                let node = self.graph.node(producer);
                if require_retained {
                    let history_value = *self.input_index.get(past)?;
                    if !matches!(
                        self.graph.value(history_value).consumers().uses().as_slice(),
                        [(consumer, _)] if *consumer == producer
                    ) || captures.values().any(|ids| ids.contains(&history_value))
                    {
                        return None;
                    }
                    return crate::plugin_interop::plugin_host_retained_kv_tail_rows(
                        node, past, present, positions,
                    );
                }
                #[cfg(feature = "staged-kv-tail-test-probe")]
                {
                    crate::plugin_interop::plugin_staged_caller_sized_kv_tail_rows_for_test(
                        node, past, present, positions,
                    )
                }
                #[cfg(not(feature = "staged-kv-tail-test-probe"))]
                None
            });
            if !limit.is_some_and(|limit| rows <= limit as usize) {
                return Err(invalid(format!(
                    "terminal output '{present}' from '{past}' has no caller-sized compact declaration covering {rows} rows; use ordinary full output"
                )));
            }
            if full_shapes
                .insert(value, [1, heads, capacity, width])
                .is_some()
            {
                return Err(invalid(format!(
                    "'{present}' was requested twice; list each output once"
                )));
            }
        }
        Ok(full_shapes)
    }

    fn run_scoped_bound_outputs(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        compact_tail_full_shapes: HashMap<ValueId, [usize; 4]>,
    ) -> Result<crate::DeviceBindingOutputs> {
        if !self.ep.device_id().is_host_accessible() {
            return Err(scoped_device_binding_error());
        }
        let submission = self.begin_device_validation_submission_for_bindings(bindings)?;
        let external = self.prepare_external_bindings(bindings)?;
        let external = ExternalBindings {
            compact_tail_full_shapes,
            ..external
        };
        let preserved = external.inputs.keys().copied().collect();
        let mut scope = ScopedBindings::with_external(self, external, inputs);
        let copied = scope.bind_host_inputs(inputs, preserved)?;
        let result = scope.executor.run_scoped_mode(
            &copied,
            &HashMap::new(),
            &scope.bindings,
            RunMode::Eager,
            Some(submission),
            None,
        );
        scope.executor.release_workspaces()?;
        let ScopedRunResult::Executed(outputs) = result? else {
            unreachable!("scoped Host execution is eager")
        };
        outputs.into_iter().map(|output| match output {
            None => Ok(None),
            Some(SessionOutput::Tensor(tensor)) => Ok(Some(tensor)),
            Some(SessionOutput::Sequence(_)) => Err(SessionError::SequenceOp { op:"<graph output>".into(),reason:"scoped Host/device binding execution requires tensor graph outputs; use the owned sequence output API".into() }),
        }).collect()
    }

    pub(super) fn run_with_capture_scope(
        &mut self,
        inputs: &[(&str, &Tensor)],
        captures: &ChildCaptureScope<'_>,
    ) -> Result<ScopedOutputs> {
        if captures.source.lifetime != RunBindingLifetime::Scoped {
            return self.run_scoped(inputs, captures.owned, &ExternalBindings::default());
        }
        let mut scope = ScopedBindings::new(self, (inputs, captures));
        scope.bindings.parent_sources = Some(captures.source);
        let mut bound: SmallVec<[ValueId; 16]> = SmallVec::new();
        let mut copied: SmallVec<[(&str, &Tensor); 8]> = SmallVec::new();
        for &(name, tensor) in inputs {
            if tensor.dtype.bit_size() != 0
                && tensor.device().is_host_accessible()
                && tensor.layout.is_contiguous(&tensor.shape)
            {
                let bytes = tensor.as_bytes();
                let alignment = host_dtype_alignment(tensor.dtype);
                if (bytes.as_ptr() as usize).is_multiple_of(alignment) {
                    bound.push(scope.bind(
                        name,
                        tensor.dtype,
                        &tensor.shape,
                        bytes.as_ptr() as usize,
                        bytes.len(),
                        alignment,
                    )?);
                    continue;
                }
            }
            copied.push((name, tensor));
        }
        for (name, value) in captures.scoped {
            let id = scope.bind(
                name,
                value.dtype,
                &value.shape,
                value.ptr,
                value.len,
                value.alignment,
            )?;
            scope
                .bindings
                .inputs
                .get_mut(&id)
                .expect("capture metadata exists")
                .backing_source = value.backing_source;
            bound.push(id);
        }
        scope.bindings.inputs.retain(|id, _| bound.contains(id));
        scope
            .executor
            .run_scoped(&copied, captures.owned, &scope.bindings)
    }
}
