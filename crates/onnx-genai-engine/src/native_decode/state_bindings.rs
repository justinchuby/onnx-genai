//! Once-resolved native state facts lowered from the canonical workflow.
use super::*;
use onnx_genai_metadata::{
    LiteralValue, ShapeRecurrence, StateAliasing, StateKind, StateUpdate, TensorDimension,
};
use onnx_runtime_ir::{Graph, NodeId, ValueId};

pub(super) struct NativeStateBindings(HashMap<String, NativeStateBinding>);
pub(super) struct NativeStateBinding {
    pub update: StateUpdate,
    pub sequence_axis: Option<usize>,
    pub exact_cpu_update: Option<ExactCpuUpdate>,
    pub(super) single_slot_alias: bool,
    batch_axis: Option<usize>,
    shape: Vec<Dim>,
    dtype: DataType,
    bounded: Option<(usize, usize)>,
    seed_shape: Vec<usize>,
    seed: SeedBytes,
}
#[derive(Clone, Copy)]
pub(super) enum ExactCpuUpdate {
    Append { token_axis: usize },
    Replace,
}
enum SeedBytes {
    Scalar(Vec<u8>),
    Elements(Tensor),
}

fn private_incoming_use(graph: &Graph, input: ValueId) -> Option<(NodeId, u32)> {
    let uses = graph.value(input).consumers.uses();
    let &[(consumer, slot)] = uses.as_slice() else {
        return None;
    };
    // Positional uses omit both graph returns and reads through lexical capture.
    if graph.outputs.contains(&input)
        || graph
            .captured_inputs_by_node()
            .values()
            .any(|captures| captures.contains(&input))
    {
        return None;
    }
    Some((consumer, slot))
}

// Admit only an actual compiled partition whose state output is a Scatter
// of its own input. The only source of indices is the decoder's position port.
fn fixed_slot_partition(graph: &Graph, past: &str, present: &str, positions: &str) -> Option<()> {
    let past_id = graph
        .inputs
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some(past))?;
    let present_id = graph
        .outputs
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some(present))?;
    let producer = graph.value(present_id).producer?;
    if private_incoming_use(graph, past_id)?.0 != producer {
        return None;
    }
    let body = onnx_runtime_session::plugin_shape_graph(graph.node(producer))?;
    let input = body
        .inputs
        .iter()
        .copied()
        .find(|&id| body.value(id).name.as_deref() == Some(past))?;
    let output = body
        .outputs
        .iter()
        .copied()
        .find(|&id| body.value(id).name.as_deref() == Some(present))?;
    fixed_slot_body(body, input, output, positions)?;
    onnx_runtime_session::plugin_supports_host_alias(
        graph.node(producer),
        past,
        present,
        positions,
        2,
        1,
    )
    .then_some(())
}

fn fixed_slot_body(body: &Graph, input: ValueId, output: ValueId, positions: &str) -> Option<()> {
    use onnx_runtime_ir::Attribute;

    let producer_of = |id| body.value(id).producer.map(|id| body.node(id));
    let scatter = producer_of(output)?;
    if !scatter.is_default_domain()
        || !scatter.overload.is_empty()
        || scatter.inputs.first().copied().flatten() != Some(input)
    {
        return None;
    }
    // All other consumers must read the outgoing state. Aliasing could
    // otherwise expose overwritten rows to a reader of the previous version.
    if private_incoming_use(body, input)? != (scatter.id, 0) {
        return None;
    }
    let slot = match scatter.op_type.as_str() {
        "TensorScatter" => {
            // FixedKvAppend only lends rank-four BNSH backing. TensorScatter
            // defaults to the penultimate axis; either spelling selects S.
            if !matches!(scatter.attr("axis"), None | Some(Attribute::Int(2 | -2)))
                || !body
                    .effective_opset(scatter)
                    .is_some_and(|version| version >= 24)
                || scatter.attr("mode").is_some_and(
                    |mode| !matches!(mode, Attribute::String(mode) if mode == b"linear"),
                )
            {
                return None;
            }
            let [Some(_), Some(update), Some(indices)] = scatter.inputs.as_slice() else {
                return None;
            };
            // Validate the writer's extent independently of the position shape:
            // TensorScatter starts at one scalar but can write many rows.
            if !matches!(
                body.value(*update).tensor_shape()?.as_slice(),
                [_, _, Dim::Static(1), _]
            ) {
                return None;
            }
            let gather = producer_of(*indices)?;
            let [Some(slot), Some(index)] = gather.inputs.as_slice() else {
                return None;
            };
            let Some(onnx_runtime_ir::WeightRef::Inline(index_value)) =
                body.initializers.get(index)
            else {
                return None;
            };
            if !gather.is_default_domain()
                || gather.op_type != "Gather"
                || !gather.overload.is_empty()
                || !matches!(gather.attr("axis"), Some(Attribute::Int(1)))
                || !body.is_constant_initializer(*index)
                || !index_value.dims.is_empty()
                || index_value.dtype != DataType::Int64
                || index_value.data.as_slice() != [0; 8]
            {
                return None;
            }
            *slot
        }
        "ScatterElements"
            if matches!(scatter.attr("axis"), Some(Attribute::Int(2 | -2)))
                && scatter.attr("reduction").is_none() =>
        {
            let expand = producer_of(scatter.inputs.get(1).copied().flatten()?)?;
            let unsqueeze = producer_of(expand.inputs.first().copied().flatten()?)?;
            if !expand.is_default_domain()
                || expand.op_type != "Expand"
                || !expand.overload.is_empty()
                || !unsqueeze.is_default_domain()
                || unsqueeze.op_type != "Unsqueeze"
                || !unsqueeze.overload.is_empty()
            {
                return None;
            }
            unsqueeze.inputs.first().copied().flatten()?
        }
        _ => return None,
    };
    (body.inputs.contains(&slot) && body.value(slot).name.as_deref() == Some(positions))
        .then_some(())
}

impl NativeStateBindings {
    pub fn resolve(
        session: &InferenceSession,
        io: Option<&DecoderAbi>,
        pairs: &HashMap<String, String>,
    ) -> anyhow::Result<Self> {
        let mut bindings = HashMap::new();
        let explicit_replace = io
            .and_then(|io| io.state_pairs.as_ref())
            .into_iter()
            .flatten()
            .map(|p| p.input.as_str())
            .collect::<HashSet<_>>();
        for (output, input) in pairs {
            let meta = session
                .inputs()
                .iter()
                .find(|meta| &meta.name == input)
                .with_context(|| format!("declared state input '{input}' is absent"))?;
            let mut declared_ports =
                io.into_iter()
                    .flat_map(|io| &io.state_groups)
                    .flat_map(|group| {
                        group
                            .ports
                            .iter()
                            .filter(move |port| &port.input == input)
                            .map(move |port| (group, port))
                    });
            let declared = declared_ports.next();
            anyhow::ensure!(
                declared_ports.next().is_none(),
                "state '{input}' is assigned to multiple state groups; declare one actual owner/update contract"
            );
            if let Some((_, port)) = declared {
                anyhow::ensure!(
                    &port.output == output,
                    "state '{input}' past/present pairing conflicts with its canonical group; bind its actual output '{}' instead of '{output}'",
                    port.output
                );
            }
            // Keep specialized indexed/compressed binding validation authoritative.
            if declared.is_some_and(|(group, _)| {
                group.kind == StateKind::CompressedAttention
                    || matches!(group.update, Some(StateUpdate::IndexedScatter { .. }))
            }) {
                continue;
            }
            let update = declared
                .and_then(|(g, _)| g.update.clone())
                .unwrap_or_else(|| {
                    if explicit_replace.contains(input.as_str()) {
                        StateUpdate::Replace
                    } else {
                        StateUpdate::Append
                    }
                });
            if matches!(update, StateUpdate::Replace) {
                anyhow::ensure!(
                    declared.is_none_or(|(group, _)| group.sequence_axis.is_none()),
                    "state '{input}' whole replacement must not claim a prefix-reuse sequence axis"
                );
                anyhow::ensure!(
                    !declared.is_some_and(|(_, port)| matches!(
                        port.recurrence,
                        ShapeRecurrence::Growing { .. }
                    )),
                    "state '{input}' whole replacement needs invariant or bounded recurrence, not growing append semantics"
                );
            }
            let sequence_axis = if matches!(update, StateUpdate::Replace) {
                None
            } else {
                declared
                    .and_then(|(g, _)| g.sequence_axis)
                    .or_else(|| meta.shape.len().checked_sub(2))
            };
            let batch_axis = declared
                .map(|(_, p)| p.batch_axis)
                .unwrap_or_else(|| (!meta.shape.is_empty()).then_some(0));
            let mut effective_shape = meta.shape.clone();
            if let Some((_, port)) = declared {
                let kind = crate::pipeline::workflow_value_dtype(input, &port.contract.dtype)?;
                anyhow::ensure!(
                    kind == meta.dtype && port.contract.shape.len() == meta.shape.len(),
                    "state '{input}' canonical contract dtype/rank differs from its actual graph input"
                );
                for (axis, (contract, actual)) in
                    port.contract.shape.iter().zip(&meta.shape).enumerate()
                {
                    if let TensorDimension::Fixed(expected) = contract {
                        let expected=usize::try_from(*expected).with_context(||format!("state '{input}' contract axis {axis} is negative or exceeds Host address space"))?;
                        if let Dim::Static(actual) = actual {
                            anyhow::ensure!(
                                expected == *actual,
                                "state '{input}' canonical extent {expected} at axis {axis} differs from actual graph extent {actual}"
                            );
                        }
                        effective_shape[axis] = Dim::Static(expected);
                    }
                }
            }
            let bounded = match declared.map(|(_,p)|&p.recurrence) {
                Some(ShapeRecurrence::Bounded{axis,..}) => Some((*axis,declared.and_then(|(_,p)|p.maximum_extent).with_context(||format!("state '{input}' bounded maximum is not a resolved integer literal; declare the real prepared context bound before Native admission"))?)),
                _=>None,
            };
            let initial = declared.and_then(|(_, p)| p.initializer.as_ref());
            anyhow::ensure!(
                declared.is_none() || initial.is_some(),
                "state '{input}' has no resolved workflow initializer; declare an actual typed literal seed or a unique declared empty-state producer rather than silently zeroing runtime/application data"
            );
            if let Some(initial) = initial
                && let onnx_genai_metadata::DecoderStateInitializerOrigin::ComputedEmpty {
                    component,
                    output_port,
                    value_binding,
                } = &initial.origin
            {
                anyhow::ensure!(
                    declared.is_some_and(|(group, _)| group.kind == StateKind::FullAttention)
                        && matches!(update, StateUpdate::Append),
                    "state '{input}' computed empty producer '{component}.{output_port}' ({value_binding}) requires FullAttention Append ownership"
                );
                let axis = sequence_axis
                    .context("computed empty append seed has no declared sequence axis")?;
                anyhow::ensure!(
                    initial.contract.shape.get(axis) == Some(&TensorDimension::Fixed(0))
                        && matches!(&initial.value,LiteralValue::Elements(values) if values.is_empty()),
                    "state '{input}' computed empty producer '{component}.{output_port}' must declare exactly zero sequence extent and zero elements; do not replace a nonempty or opaque initializer"
                );
                for (index, dimension) in initial.contract.shape.iter().enumerate() {
                    if index == axis || Some(index) == batch_axis {
                        continue;
                    }
                    anyhow::ensure!(
                        matches!((dimension,effective_shape.get(index)),(TensorDimension::Fixed(expected),Some(Dim::Static(actual))) if *expected>0 && usize::try_from(*expected).ok()==Some(*actual)),
                        "state '{input}' computed empty producer '{component}.{output_port}' axis {index} {dimension:?} does not match the actual admitted decoder extent {:?}; retain its real typed geometry",
                        effective_shape.get(index)
                    );
                }
            }
            let mut seed_shape = Vec::new();
            if let Some(initial) = initial {
                let declared_dtype =
                    crate::pipeline::workflow_value_dtype(input, &initial.contract.dtype)?;
                anyhow::ensure!(
                    declared_dtype == meta.dtype,
                    "state '{input}' initializer dtype differs from the actual graph port"
                );
                anyhow::ensure!(
                    initial.contract.shape.len() == meta.shape.len(),
                    "state '{input}' initializer rank differs from the actual graph input"
                );
                for (axis, dim) in initial.contract.shape.iter().enumerate() {
                    let extent=match dim {
                        TensorDimension::Fixed(n)=>usize::try_from(*n).with_context(||format!("state '{input}' initializer axis {axis} is negative or exceeds Host address space"))?,
                        _ if Some(axis)==batch_axis=>1,
                        _ if Some(axis)==sequence_axis && matches!(update,StateUpdate::Append)=>0,
                        _ if matches!(effective_shape[axis], Dim::Static(_))=>effective_shape[axis].as_static().unwrap(),
                        _=>bail!("state '{input}' initializer axis {axis} is unresolved; declare its actual initial extent (zero for an empty bounded table)"),
                    };
                    seed_shape.push(extent);
                }
            } else {
                // Direct graph ABI pairs have zero initialization semantics.
                // A shape-specialized graph can expect a nonempty prefix, but
                // the logical seed remains empty until that prefix is restored.
                for (axis, dim) in meta.shape.iter().enumerate() {
                    seed_shape.push(match dim {
                    _ if Some(axis)==batch_axis=>1,
                    _ if Some(axis)==sequence_axis && matches!(update, StateUpdate::Append)=>0,
                    Dim::Static(n)=>*n,
                    _=>bail!("state '{input}' has an unresolved non-batch/non-append dimension {axis}; supply an explicit workflow initializer"),
                });
                }
            }
            let seed = match initial.map(|i| &i.value) {
                Some(LiteralValue::Scalar(value)) => {
                    let (bytes, dtype) = crate::pipeline::literal_element_bytes(
                        value,
                        &initial.unwrap().contract.dtype,
                    )
                    .with_context(|| {
                        format!("resolve literal initializer for Native state '{input}'")
                    })?;
                    anyhow::ensure!(
                        dtype == meta.dtype,
                        "state '{input}' initializer dtype differs from the actual graph port"
                    );
                    SeedBytes::Scalar(bytes)
                }
                Some(LiteralValue::Elements(values)) => {
                    let expected = seed_shape
                        .iter()
                        .try_fold(1usize, |a, b| a.checked_mul(*b))
                        .context("state initializer element count overflow")?;
                    anyhow::ensure!(
                        values.len() == expected,
                        "state '{input}' initializer elements do not fill the actual initial shape"
                    );
                    let element_bytes = meta
                        .dtype
                        .checked_storage_bytes(1)
                        .context("state initializer dtype has no element storage width")?;
                    let prototype = tensor::host_tensors_for_session(session)?.fill(
                        meta.dtype,
                        seed_shape.clone(),
                        |output| {
                            for (slot, value) in output.chunks_exact_mut(element_bytes).zip(values)
                            {
                                let (part, _) = crate::pipeline::literal_element_bytes(
                                    value,
                                    &initial.unwrap().contract.dtype,
                                )
                                .map_err(Box::<dyn std::error::Error + Send + Sync>::from)?;
                                slot.copy_from_slice(&part);
                            }
                            Ok(())
                        },
                    )?;
                    SeedBytes::Elements(prototype)
                }
                None => SeedBytes::Scalar(vec![
                    0;
                    meta.dtype.checked_storage_bytes(1).context(
                        "state zero seed dtype has no numeric storage width"
                    )?
                ]),
            };
            if let Some((axis, _)) = bounded {
                anyhow::ensure!(
                    axis < meta.shape.len(),
                    "state '{input}' bounded recurrence axis is outside its actual rank"
                );
            }
            if let Some(axis) = batch_axis {
                anyhow::ensure!(
                    axis < meta.shape.len(),
                    "state '{input}' request batch axis is outside its actual rank"
                );
            }
            if let Some(axis) = sequence_axis {
                anyhow::ensure!(
                    axis < meta.shape.len(),
                    "state '{input}' append sequence axis is outside its actual rank"
                );
            }
            let aliasing = declared
                .map(|(group, _)| group.aliasing)
                .or_else(|| io.and_then(|abi| abi.aliasing))
                .unwrap_or_default();
            let exact_cpu_update = if aliasing == StateAliasing::Required {
                None
            } else {
                match (&update, sequence_axis) {
                    (StateUpdate::Append, Some(token_axis))
                        if declared.is_none_or(|(group, _)| {
                            matches!(
                                group.kind,
                                StateKind::FullAttention
                                    | StateKind::MultiLatentAttention
                                    | StateKind::SlidingAttention
                            )
                        }) =>
                    {
                        Some(ExactCpuUpdate::Append { token_axis })
                    }
                    (StateUpdate::Replace, None)
                        if declared.is_none_or(|(group, _)| group.kind == StateKind::Recurrent) =>
                    {
                        Some(ExactCpuUpdate::Replace)
                    }
                    _ => None,
                }
            };
            let single_slot_alias = declared.is_some_and(|(group, port)| {
                group.aliasing == onnx_genai_metadata::StateAliasing::Permitted
                    && group.kind == StateKind::FullAttention
                    && matches!(
                        port.role,
                        Some(
                            onnx_genai_metadata::StatePortRole::Key
                                | onnx_genai_metadata::StatePortRole::Value
                        )
                    )
                    && group.layout == "head_major_bnsh"
                    && matches!(update, StateUpdate::Replace)
                    && io
                        .and_then(|io| io.position_ids_input.as_deref())
                        .is_some_and(|positions| {
                            fixed_slot_partition(session.graph(), input, output, positions)
                                .is_some()
                        })
            });
            let binding = NativeStateBinding {
                update,
                sequence_axis,
                exact_cpu_update,
                single_slot_alias,
                batch_axis,
                shape: effective_shape,
                dtype: meta.dtype,
                bounded,
                seed_shape,
                seed,
            };
            binding.validate_shape(input, meta.dtype, &binding.seed_shape, 0)?;
            if let SeedBytes::Elements(bytes) = &binding.seed {
                let n = binding
                    .seed_shape
                    .iter()
                    .try_fold(1usize, |a, b| a.checked_mul(*b))
                    .context("state initializer element count overflow")?;
                anyhow::ensure!(
                    meta.dtype.checked_storage_bytes(n) == Some(bytes.as_bytes().len()),
                    "state '{input}' initializer elements do not fill the declared initial shape"
                );
            }
            let out = session
                .outputs()
                .iter()
                .find(|meta| &meta.name == output)
                .with_context(|| format!("state '{input}' present output '{output}' is absent"))?;
            anyhow::ensure!(
                out.dtype == meta.dtype && out.shape.len() == meta.shape.len(),
                "state '{input}' past/present dtype or rank differs"
            );
            bindings.insert(input.clone(), binding);
        }
        Ok(Self(bindings))
    }
    pub fn get(&self, name: &str) -> Option<&NativeStateBinding> {
        self.0.get(name)
    }
    pub fn replacements(&self) -> impl Iterator<Item = &String> {
        self.0
            .iter()
            .filter(|(_, b)| matches!(b.update, StateUpdate::Replace))
            .map(|(name, _)| name)
    }
}
impl NativeStateBinding {
    pub fn shared_output_shape(
        &self,
        logical_len: usize,
        allocator: &onnx_runtime_ep_api::abi::shared_tensor::PluginSharedTensorAllocator,
    ) -> Option<(DataType, Vec<usize>)> {
        if !allocator.supports_dtype(self.dtype)
            || (self.dtype != DataType::Float32 && !matches!(self.update, StateUpdate::Replace))
        {
            return None;
        }
        match self.update {
            StateUpdate::Replace if self.bounded.is_none() => {
                onnx_runtime_ir::as_static_shape(&self.shape)
            }
            StateUpdate::Append => {
                let sequence_axis = self.sequence_axis?;
                if self
                    .bounded
                    .is_some_and(|(axis, max)| axis != sequence_axis || logical_len > max)
                {
                    return None;
                }
                self.shape
                    .iter()
                    .enumerate()
                    .map(|(axis, dim)| {
                        if axis == sequence_axis {
                            Some(logical_len)
                        } else {
                            dim.as_static()
                        }
                    })
                    .collect()
            }
            _ => None,
        }
        .map(|shape| (self.dtype, shape))
    }

    pub fn validate_shape(
        &self,
        name: &str,
        dtype: DataType,
        shape: &[usize],
        logical_len: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            dtype == self.dtype && shape.len() == self.shape.len(),
            "Native state '{name}' dtype/rank differs from its resolved graph contract"
        );
        for (axis, (actual, declared)) in shape.iter().zip(&self.shape).enumerate() {
            if let Some((bound_axis, max)) = self.bounded
                && axis == bound_axis
            {
                if let Dim::Static(expected) = declared {
                    anyhow::ensure!(
                        actual == expected,
                        "Native bounded state '{name}' axis {axis} contradicts its fixed graph extent {expected}"
                    );
                }
                anyhow::ensure!(
                    *actual <= max,
                    "Native state '{name}' axis {axis} extent {actual} exceeds declared bounded maximum {max}"
                );
                continue;
            }
            if Some(axis) == self.sequence_axis && matches!(self.update, StateUpdate::Append) {
                anyhow::ensure!(
                    *actual == logical_len,
                    "Native append state '{name}' axis {axis} extent {actual} differs from actual logical length {logical_len}"
                );
                continue;
            }
            if let Dim::Static(expected) = declared {
                anyhow::ensure!(
                    actual == expected,
                    "Native state '{name}' axis {axis} extent {actual} differs from declared {expected}"
                );
            }
        }
        Ok(())
    }
    pub fn seed(&self, session: &InferenceSession, batch: usize) -> anyhow::Result<Tensor> {
        let mut shape = self.seed_shape.clone();
        if let Some(axis) = self.batch_axis {
            shape[axis] = batch;
        }
        let allocator = tensor::host_tensors_for_session(session)?;
        Ok(allocator.fill(self.dtype,shape,|output|{
            match &self.seed {
                SeedBytes::Scalar(pattern)=>{for chunk in output.chunks_exact_mut(pattern.len()){chunk.copy_from_slice(pattern);}},
                SeedBytes::Elements(bytes)=>{
                    let bytes=bytes.as_bytes();
                    if output.len()!=bytes.len(){return Err(std::io::Error::other("explicit state initializer elements cannot be broadcast to a different batch; declare a scalar seed or the exact admitted batch").into());}
                    output.copy_from_slice(bytes);
                }
            }Ok(())
        })?)
    }
}
impl NativeStateBindings {
    pub fn requires_host_seed(&self) -> bool {
        self.0
            .values()
            .filter(|binding| matches!(binding.update, StateUpdate::Replace))
            .any(|binding| {
                binding.bounded.is_some()
                    || binding.shape.len() < 3
                    || match &binding.seed {
                        SeedBytes::Scalar(bytes) => bytes.iter().any(|byte| *byte != 0),
                        SeedBytes::Elements(tensor) => {
                            tensor.as_bytes().iter().any(|byte| *byte != 0)
                        }
                    }
            })
    }
    pub fn payload_bytes(&self, append: bool, max_context: usize) -> anyhow::Result<u64> {
        self.0
            .iter()
            .filter(|(_, binding)| matches!(binding.update, StateUpdate::Append) == append)
            .try_fold(0u64, |sum, (name, binding)| {
                let mut shape = binding.seed_shape.clone();
                if let Some(axis) = binding.batch_axis {
                    shape[axis] = 1;
                }
                if append {
                    let axis = binding
                        .sequence_axis
                        .with_context(|| format!("append state '{name}' has no sequence axis"))?;
                    shape[axis] = max_context;
                }
                if let Some((axis, max)) = binding.bounded {
                    shape[axis] = max;
                }
                let count = shape
                    .iter()
                    .try_fold(1usize, |a, b| a.checked_mul(*b))
                    .with_context(|| format!("state '{name}' major numeric extent overflow"))?;
                let bytes = binding
                    .dtype
                    .checked_storage_bytes(count)
                    .with_context(|| format!("state '{name}' numeric payload overflow"))?;
                sum.checked_add(u64::try_from(bytes)?)
                    .context("Native state numeric payload totals exceed u64")
            })
    }
}
impl NativeStateBinding {
    pub fn validate_transition(
        &self,
        name: &str,
        before: &[usize],
        after: &[usize],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            before.len() == after.len(),
            "Native state '{name}' changed rank across its declared update"
        );
        for (axis, (old, new)) in before.iter().zip(after).enumerate() {
            let varying = if matches!(self.update, StateUpdate::Append) {
                self.sequence_axis
            } else {
                self.bounded.map(|(axis, _)| axis)
            };
            if varying == Some(axis) {
                continue;
            }
            anyhow::ensure!(
                old == new,
                "Native state '{name}' changed invariant axis {axis} from {old} to {new}; declare the actual bounded recurrence instead of guessing from shape"
            );
        }
        Ok(())
    }
}
impl NativeDecodeSession {
    #[cfg(target_os = "macos")]
    pub(crate) fn configure_retained_host_kv_allocator(
        &mut self,
        resources: impl FnOnce() -> anyhow::Result<onnx_runtime_ep_cpu::CpuMemoryResources>,
    ) -> anyhow::Result<()> {
        if self
            .state_bindings
            .0
            .values()
            .any(|state| state.single_slot_alias)
        {
            let cpu = onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
                resources()?,
            )?;
            self.retained_host_kv_allocator = Some(onnx_runtime_session::HostTensorAllocator::new(
                Arc::new(cpu),
            )?);
        }
        Ok(())
    }

    pub(super) fn initial_replacement_map(&self) -> anyhow::Result<NativePastMap> {
        let names = self.state_bindings.replacements().collect::<Vec<_>>();
        let mut next = PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            names.iter().map(|name| {
                Ok((
                    name.as_str(),
                    self.state_bindings.get(name).unwrap().shape.len(),
                    true,
                ))
            }),
        )?;
        for name in names {
            let tensor = self
                .state_bindings
                .get(name)
                .unwrap()
                .seed(&self.session, 1)
                .with_context(|| {
                    format!("stage actual initial tensor for Native state '{name}'")
                })?;
            let rank = tensor.shape.len();
            next.insert_owned(name, tensor, rank)?;
        }
        next.finish()
    }
}

#[cfg(test)]
mod fixed_slot_tests {
    use super::*;
    use onnx_runtime_ir::{Attribute, GraphAttribute, Node, static_shape};

    fn scatter_graph() -> (Graph, ValueId, ValueId) {
        let mut body = Graph::new();
        body.opset_imports.insert(String::new(), 29);
        let past = body.create_named_value("past", DataType::Float32, static_shape([1, 1, 4, 1]));
        let present =
            body.create_named_value("present", DataType::Float32, static_shape([1, 1, 4, 1]));
        let positions = body.create_named_value("positions", DataType::Int64, static_shape([1, 1]));
        let axes = body.create_value(DataType::Int64, static_shape([2]));
        let shape = body.create_value(DataType::Int64, static_shape([4]));
        let view = body.create_value(DataType::Int64, static_shape([1, 1, 1, 1]));
        let indices = body.create_value(DataType::Int64, static_shape([1, 1, 1, 1]));
        let updates =
            body.create_named_value("updates", DataType::Float32, static_shape([1, 1, 1, 1]));
        for (id, values) in [(axes, &[1i64, 3][..]), (shape, &[1i64, 1, 1, 1][..])] {
            let data = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            body.set_initializer(
                id,
                onnx_runtime_ir::WeightRef::Inline(Arc::new(
                    onnx_runtime_ir::TensorData::from_raw(
                        DataType::Int64,
                        vec![values.len()],
                        data,
                    ),
                )),
            );
        }
        body.add_input(updates);
        body.add_input(past);
        body.add_input(positions);
        body.add_output(present);
        body.insert_node(Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(positions), Some(axes)],
            vec![view],
        ));
        body.insert_node(Node::new(
            NodeId(1),
            "Expand",
            vec![Some(view), Some(shape)],
            vec![indices],
        ));
        let mut scatter = Node::new(
            NodeId(2),
            "ScatterElements",
            vec![Some(past), Some(indices), Some(updates)],
            vec![present],
        );
        scatter.attributes.insert("axis".into(), Attribute::Int(2));
        body.insert_node(scatter);
        (body, past, present)
    }

    #[test]
    fn fixed_slot_scatter_requires_exclusive_use_of_the_incoming_version() {
        let (mut body, past, present) = scatter_graph();
        assert!(fixed_slot_body(&body, past, present, "positions").is_some());

        let scatter = body.value(present).producer.unwrap();
        body.node_mut(scatter).overload = "alternate".into();
        assert!(fixed_slot_body(&body, past, present, "positions").is_none());
        body.node_mut(scatter).overload.clear();

        let old_reader = body.create_value(DataType::Float16, static_shape([1, 2, 8, 4]));
        body.insert_node(Node::new(
            NodeId(3),
            "Identity",
            vec![Some(past)],
            vec![old_reader],
        ));
        assert!(fixed_slot_body(&body, past, present, "positions").is_none());
    }

    #[test]
    fn fixed_slot_scatter_rejects_lexical_reads_of_the_incoming_version() {
        let (mut body, past, present) = scatter_graph();
        let condition = body.create_named_value("condition", DataType::Bool, static_shape([]));
        let observed = body.create_value(DataType::Float32, static_shape([1, 1, 4, 1]));
        body.add_input(condition);
        body.add_output(observed);
        let reader = body.insert_node(Node::new(
            NodeId(3),
            "If",
            vec![Some(condition)],
            vec![observed],
        ));
        let branch = |captured| {
            let mut graph = Graph::new();
            let captured =
                graph.create_named_value(captured, DataType::Float32, static_shape([1, 1, 4, 1]));
            let out = graph.create_value(DataType::Float32, static_shape([1, 1, 4, 1]));
            graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(captured)],
                vec![out],
            ));
            graph.add_output(out);
            graph
        };
        for name in ["then_branch", "else_branch"] {
            body.subgraphs
                .insert((reader, GraphAttribute::single(name)), branch("present"));
        }
        assert!(fixed_slot_body(&body, past, present, "positions").is_some());

        body.subgraphs.insert(
            (reader, GraphAttribute::single("then_branch")),
            branch("past"),
        );
        assert!(fixed_slot_body(&body, past, present, "positions").is_none());
    }

    #[test]
    fn fixed_slot_incoming_version_cannot_be_returned_by_its_graph() {
        let (mut graph, past, _) = scatter_graph();
        assert!(private_incoming_use(&graph, past).is_some());
        graph.add_output(past);
        assert!(private_incoming_use(&graph, past).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn undeclared_compiled_scatter_failure_does_not_expose_the_committed_cache()
    -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let library = directory
            .path()
            .join(format!("fixture{}", std::env::consts::DLL_SUFFIX));
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let headers = manifest.join("../onnx-genai-ort/ort-sys/third_party/onnxruntime/include");
        let source = manifest.join("src/native_decode/fixtures/host_alias_failure.c");
        let output = std::process::Command::new("cc")
            .arg(if cfg!(target_os = "macos") {
                "-dynamiclib"
            } else {
                "-shared"
            })
            .arg("-fPIC")
            .arg("-I")
            .arg(headers)
            .arg("-o")
            .arg(&library)
            .arg(source)
            .output()
            .context("build Native Host alias failure fixture with the system C compiler")?;
        anyhow::ensure!(
            output.status.success(),
            "compile Host alias failure fixture: {}",
            String::from_utf8_lossy(&output.stderr)
        );

        let cpu = Arc::new(onnx_runtime_ep_cpu::CpuExecutionProvider::new()?);
        let plugin = Arc::new(
            onnx_runtime_session::PluginExecutionProvider::new(
                library,
                None,
                "HostAliasFailureFixture",
                "cpu",
                cpu,
                Default::default(),
            )?
            .without_cpu_fallback(),
        );
        let (graph, _, _) = scatter_graph();
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(onnx_runtime_loader::WeightStore::default()))
            .execution_provider(plugin)
            .option("optimization", "none")
            .build()?;
        let partition = session
            .graph()
            .nodes
            .values()
            .find_map(onnx_runtime_session::plugin_shape_graph)
            .context("fixture ScatterElements must be compiled into the mock partition")?;
        assert!(
            fixed_slot_body(
                partition,
                partition
                    .inputs
                    .iter()
                    .copied()
                    .find(|id| partition.value(*id).name.as_deref() == Some("past"))
                    .unwrap(),
                partition.outputs[0],
                "positions"
            )
            .is_some()
        );
        assert!(fixed_slot_partition(session.graph(), "past", "present", "positions").is_none());

        let history = [1f32, 2., 3., 4.];
        let past = Tensor::from_f32(&[1, 1, 4, 1], &history)?;
        let positions = Tensor::from_i64(&[1, 1], &[2])?;
        let updates = Tensor::from_f32(&[1, 1, 1, 1], &[17.])?;
        let inputs = [
            ("past", &past),
            ("positions", &positions),
            ("updates", &updates),
        ];
        let error = session.run(&inputs).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("fixture wrote historical output then failed"),
            "{error}"
        );
        assert_eq!(past.to_vec_f32(), history);
        assert_eq!(session.run(&inputs)?[0].to_vec_f32(), [1., 2., 17., 4.]);
        assert_eq!(past.to_vec_f32(), history);
        Ok(())
    }

    #[test]
    fn fixed_slot_tensor_scatter_checks_the_actual_write_extent_and_mode() {
        for (rows, axis, mode, index, opset, expected) in [
            (1, Some(2), Some("linear"), 0_i64, 29, true),
            (1, Some(-2), None, 0, 24, true),
            (1, None, None, 0, 24, true),
            (1, None, None, 0, 23, false),
            (1, Some(1), None, 0, 29, false),
            (2, None, None, 0, 29, false),
            (1, None, Some("circular"), 0, 29, false),
            (1, None, None, 1, 29, false),
        ] {
            let mut body = Graph::new();
            body.opset_imports.insert(String::new(), opset);
            let past = body.create_value(DataType::Float16, static_shape([1, 2, 8, 4]));
            let present = body.create_value(DataType::Float16, static_shape([1, 2, 8, 4]));
            let positions =
                body.create_named_value("positions", DataType::Int64, static_shape([1, 1]));
            let first = body.create_value(DataType::Int64, static_shape([]));
            body.set_initializer(
                first,
                onnx_runtime_ir::WeightRef::Inline(Arc::new(
                    onnx_runtime_ir::TensorData::from_raw(
                        DataType::Int64,
                        vec![],
                        index.to_le_bytes().to_vec(),
                    ),
                )),
            );
            let offset = body.create_value(DataType::Int64, static_shape([1]));
            let update = body.create_value(DataType::Float16, static_shape([1, 2, rows, 4]));
            body.add_input(past);
            body.add_input(positions);
            body.add_input(update);
            body.add_output(present);
            let mut gather = Node::new(
                NodeId(0),
                "Gather",
                vec![Some(positions), Some(first)],
                vec![offset],
            );
            gather.attributes.insert("axis".into(), Attribute::Int(1));
            body.insert_node(gather);
            let mut scatter = Node::new(
                NodeId(1),
                "TensorScatter",
                vec![Some(past), Some(update), Some(offset)],
                vec![present],
            );
            if let Some(axis) = axis {
                scatter
                    .attributes
                    .insert("axis".into(), Attribute::Int(axis));
            }
            if let Some(mode) = mode {
                scatter
                    .attributes
                    .insert("mode".into(), Attribute::String(mode.as_bytes().to_vec()));
            }
            body.insert_node(scatter);
            assert_eq!(
                fixed_slot_body(&body, past, present, "positions").is_some(),
                expected
            );
        }
    }
}
