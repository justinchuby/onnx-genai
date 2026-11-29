//! Scoped foreign/parent inputs share the external-input dispatch path, but may
//! never enter persistent pointer signatures or survive the synchronous call.
use super::*;

struct ScopedBindings<'exec, Source> {
    executor: &'exec mut Executor,
    bindings: ExternalBindings,
    _source: Source,
}
impl<'exec, Source> ScopedBindings<'exec, Source> {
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
impl<Source> Drop for ScopedBindings<'_, Source> {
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
        self.executor.scratch_external_bindings = std::mem::take(&mut self.bindings);
    }
}

impl Executor {
    pub(super) fn scoped_capture_binding(
        &self,
        value: ValueId,
        resolved: &HashMap<ValueId, Vec<usize>>,
        external: &ExternalBindings,
    ) -> Result<Option<ExternalValue>> {
        if external.lifetime != RunBindingLifetime::Scoped {
            return Ok(None);
        }
        if let Some(binding) = external.inputs.get(&value) {
            return Ok(Some(binding.clone()));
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
        if !onnx_runtime_ir::is_contiguous(shape, &view.strides) {
            return Ok(None);
        }
        let dtype = self.value_dtypes[&value];
        let bytes = onnx_runtime_ir::checked_expected_bytes(dtype, shape).ok_or_else(|| {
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

    pub(super) fn run_scoped_host_inputs(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        if !self.ep.device_id().is_host_accessible() || self.heterogeneous.is_some() {
            return Err(SessionError::UnsupportedModel { reason: "scoped host graph execution requires one host-accessible provider; do not reinterpret temporary host backing as persistent device storage".into() });
        }
        let mut scope = ScopedBindings::new(self, inputs);
        let mut bound: SmallVec<[ValueId; 16]> = SmallVec::new();
        let mut copied: SmallVec<[(&str, crate::HostTensorRef<'_>); 8]> = SmallVec::new();
        for &(name, input) in inputs {
            let bytes = input.as_bytes();
            let alignment = host_dtype_alignment(input.dtype());
            if (bytes.as_ptr() as usize).is_multiple_of(alignment) {
                let id = scope.bind(
                    name,
                    input.dtype(),
                    input.shape(),
                    bytes.as_ptr() as usize,
                    bytes.len(),
                    alignment,
                )?;
                if bound.contains(&id) {
                    return Err(SessionError::Internal(format!(
                        "scoped graph input '{name}' is bound more than once; supply one source per named input"
                    )));
                }
                bound.push(id);
            } else {
                copied.push((name, input));
            }
        }
        scope.bindings.inputs.retain(|id, _| bound.contains(id));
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

    pub(super) fn run_with_capture_scope(
        &mut self,
        inputs: &[(&str, &Tensor)],
        captures: &ChildCaptureScope<'_>,
    ) -> Result<ScopedOutputs> {
        if captures.source.lifetime != RunBindingLifetime::Scoped {
            return self.run_scoped(inputs, captures.owned, &ExternalBindings::default());
        }
        let mut scope = ScopedBindings::new(self, (inputs, captures));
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
            bound.push(scope.bind(
                name,
                value.dtype,
                &value.shape,
                value.ptr,
                value.len,
                value.alignment,
            )?);
        }
        scope.bindings.inputs.retain(|id, _| bound.contains(id));
        scope
            .executor
            .run_scoped(&copied, captures.owned, &scope.bindings)
    }
}
