//! Two-stage fixed attention. The cut is an importer-owned SSA edge before optimization.
use super::PreparedModel;
use anyhow::{Context, Result, ensure};
use nxrt_ep_api::ExecutionProvider;
use nxrt_ep_api::{
    ExternalDeviceAllocation,
    abi::shared_tensor::{PluginSharedTensor, PluginSharedTensorAllocator},
};
use nxrt_ir::{DataType, Graph, ValueId};
use nxrt_session::ExternalTensorBinding;
use nxrt_session::{InferenceSession, Tensor};
use std::{collections::HashSet, sync::Arc};

mod online;
pub(crate) use online::OnlinePipeline;
pub use online::{FixedPipeline, PipelineScope};

const HIDDEN: &str = "stage_hidden";

fn slice(
    mut graph: Graph,
    edge: ValueId,
    tail: bool,
    state: &[(String, String)],
    indices: Option<&str>,
    retain_hidden: bool,
) -> Result<Graph> {
    ensure!(
        graph.subgraphs().is_empty() && graph.sparse_initializers().is_empty(),
        "pipeline requires a flat dense graph"
    );
    ensure!(
        graph
            .try_value(edge)
            .is_some_and(|v| v.producer().is_some()),
        "residual edge was removed before partitioning"
    );
    let output = |name: &str| {
        graph
            .outputs()
            .iter()
            .copied()
            .find(|&id| graph.value(id).name.as_deref() == Some(name))
            .with_context(|| format!("missing stage output {name}"))
    };
    let mut outputs = vec![if tail { output("logits")? } else { edge }];
    if tail && retain_hidden {
        outputs.push(output("last_hidden_state")?);
    }
    for (_, name) in state {
        outputs.push(output(name)?);
    }
    let keep: HashSet<_> = graph
        .nodes_between(
            if tail {
                std::slice::from_ref(&edge)
            } else {
                &[]
            },
            &outputs,
        )
        .into_iter()
        .collect();
    let live: HashSet<_> = keep
        .iter()
        .flat_map(|&id| graph.node(id).input_values())
        .collect();
    let discard: Vec<_> = graph
        .nodes()
        .keys()
        .filter(|id| !keep.contains(id))
        .collect();
    graph.set_outputs(outputs);
    graph.remove_nodes(&discard);
    graph.retain_initializers(|id, _| live.contains(id));
    graph.retain_inputs(|id| live.contains(&id));
    graph.value_mut(edge).set_name(Some(HIDDEN.into()));
    if tail {
        graph.add_input(edge);
    }
    let mut expected: HashSet<_> = state.iter().map(|(s, _)| s.as_str()).collect();
    // A stage may only contain state transitions independent of positions.
    expected.insert(if tail { HIDDEN } else { "input_ids" });
    if tail {
        expected.extend(indices);
    }
    for &id in graph.inputs() {
        let name = graph
            .value(id)
            .name
            .as_deref()
            .context("unnamed stage input")?;
        ensure!(
            name == "position_ids" || expected.remove(name),
            "unexpected dependency {name} across residual cut"
        );
    }
    ensure!(
        expected.is_empty(),
        "unused stage inputs {expected:?}, choose a different cut"
    );
    Ok(graph)
}

/// Exclusive, reusable activation backing allocated by the consuming plugin.
pub struct FixedResidual {
    buffer: PluginSharedTensor,
    allocator: Arc<PluginSharedTensorAllocator>,
    _funding: crate::ProcessorExternalAdmission,
    shape: [usize; 3],
    identity: [u8; 32],
    cut: usize,
    ready: Option<(usize, usize)>,
}

impl FixedResidual {
    pub fn byte_len(&self) -> usize {
        self.buffer.byte_len()
    }
}

/// One stage owns all of its streams' KV. Only the residual is handed to its peer.
pub struct FixedPipelineStage {
    session: InferenceSession,
    states: Vec<Option<(usize, Vec<Tensor>)>>,
    seeds: Vec<crate::native_decode::FixedStageSeed>,
    // One synchronous writer per stage. Only the published values are per stream.
    scratch: Vec<Tensor>,
    names: Vec<(String, String)>,
    // These state pairs borrow the old tensor and publish a distinct output.
    replacements: Vec<(String, String)>,
    shared: Option<Arc<PluginSharedTensorAllocator>>,
    alias_producers: Vec<nxrt_ir::NodeId>,
    cut: usize,
    tail: bool,
    uses_positions: bool,
    indices: Option<String>,
    identity: [u8; 32],
    capacity: usize,
    scope: crate::ProcessorAllocationScope,
}

struct StagePort<'a> {
    layer: usize,
    port: &'a nxrt_metadata::DecoderStatePort,
    alias: bool,
}

fn fixed_ports(groups: &[nxrt_metadata::DecoderStateGroup]) -> Result<Vec<StagePort<'_>>> {
    use nxrt_metadata::{ShapeRecurrence, StateAliasing, StateUpdate};
    let mut ports = Vec::new();
    for group in groups {
        ensure!(
            matches!(group.update, Some(StateUpdate::Replace))
                && group.aliasing != StateAliasing::Required,
            "pipeline group '{}' must replace fixed state with optional or forbidden aliasing. Use whole-graph execution for {:?} / {:?}",
            group.name,
            group.update,
            group.aliasing
        );
        for port in &group.ports {
            ensure!(
                port.recurrence == ShapeRecurrence::Invariant,
                "pipeline state '{}' changes shape. Use a fixed layout or whole-graph execution",
                port.input
            );
            let layer = port.layer.with_context(|| {
                format!(
                    "pipeline state '{}' needs a declared layer for partitioning",
                    port.input
                )
            })?;
            ports.push(StagePort {
                layer,
                port,
                alias: crate::native_decode::fixed_kv_access(group, port, &StateUpdate::Replace)
                    == Some(crate::native_decode::FixedKvAccess::MayAlias),
            });
        }
    }
    ensure!(
        ports.iter().any(|p| p.alias),
        "fixed pipeline requires aliasable cache ports. Use whole-graph execution"
    );
    Ok(ports)
}

impl PreparedModel {
    /// Map fixed state inputs to their owning layers for prefix cost analysis.
    /// A concrete cut still needs graph slicing and alias checks at compilation.
    pub fn fixed_state_layers(&self) -> Result<std::collections::HashMap<String, usize>> {
        let io = self
            .import()
            .and_then(|m| m.metadata.decoder_io())
            .context("prepare a decoder with declared pipeline state")?;
        Ok(fixed_ports(&io.state_groups)?
            .into_iter()
            .map(|p| (p.port.input.clone(), p.layer))
            .collect())
    }

    /// Number of importer-recorded residual boundaries, including the final
    /// block. Only strictly interior cuts can form a two-stage pipeline.
    /// Stage construction still validates the state ABI and graph slice.
    pub fn fixed_residual_count(&self) -> usize {
        self.import().map_or(0, |model| model.residuals.len())
    }

    /// Prepare a Host prefix under this worker's share of the total Host budget.
    pub fn open_fixed_prefix(
        &self,
        cut: usize,
        host: impl FnOnce(Arc<dyn ExecutionProvider>) -> Result<Arc<dyn ExecutionProvider>>,
    ) -> Result<FixedPipelineStage> {
        self.open_fixed_stage(cut, None, host, None)
    }

    /// Compile the suffix with a synchronous plugin supporting shared Host tensors.
    pub fn open_fixed_suffix(
        &self,
        cut: usize,
        plugin: crate::NativeDecodeDevice,
    ) -> Result<FixedPipelineStage> {
        self.open_fixed_stage(cut, Some(plugin), Ok, None)
    }

    fn open_fixed_stage(
        &self,
        cut: usize,
        plugin_suffix: Option<crate::NativeDecodeDevice>,
        host: impl FnOnce(Arc<dyn ExecutionProvider>) -> Result<Arc<dyn ExecutionProvider>>,
        governed: Option<(
            nxrt_ep_cpu::CpuMemoryResources,
            crate::ProcessorAllocationScope,
        )>,
    ) -> Result<FixedPipelineStage> {
        use crate::native_decode_device as devices;
        self.checkpoint(crate::ModelLoadPhase::BuildGraph)?;
        let model = self.import().context("prepare a fixed attention decoder")?;
        ensure!(
            (governed.is_some() || model.device == crate::NativeDecodeDevice::Cpu)
                && model.adapter_product.is_none()
                && model.paired_workflow.is_none()
                && model.companion_sources.is_empty()
                && cut > 0
                && cut < model.residuals.len(),
            "select an interior layer boundary on a bare fixed CPU decoder ({} blocks)",
            model.residuals.len()
        );
        model.verify_sources_unchanged()?;
        let tail = plugin_suffix.is_some();
        let io = model.metadata.decoder_io().context("missing decoder ABI")?;
        let mut state = Vec::new();
        let mut replacements = Vec::new();
        for StagePort { layer, port, alias } in fixed_ports(&io.state_groups)? {
            if (layer >= cut) == tail {
                let pairs = if alias { &mut state } else { &mut replacements };
                pairs.push((port.input.clone(), port.output.clone()));
            }
        }
        let aliases = state.len();
        state.append(&mut replacements);
        let indices = io.logits_indices_input.clone().filter(|_| tail);
        let graph = slice(
            model.graph.clone(),
            model.residuals[cut - 1],
            tail,
            &state,
            indices.as_deref(),
            governed.is_some(),
        )?;
        let standalone = governed.is_none();
        let (resources, scope) = match governed {
            Some(pair) => pair,
            None => model.planning.exclusive_cpu_resources()?,
        };
        let cpu: Arc<dyn ExecutionProvider> =
            Arc::new(nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources)?);
        let funding = scope.host_resource_funding()?;
        let mut builder = InferenceSession::builder()
            .model_graph_with_keyed_weights(graph, model.keyed_files.clone())
            .external_weight_mapping_admission(model.mapping.clone())
            .load_limits(model.onnx_load_limits)
            .option("optimization", "basic")
            .cpu_fallback_provider(cpu.clone())
            .runtime_policy(devices::session_runtime_policy());
        let mut shared = None;
        if let Some(device) = plugin_suffix {
            let crate::NativeDecodeDevice::Plugin {
                library,
                registration_name,
                provider_name,
                session_options,
                require_full_graph: true,
                dimension_overrides,
                plugin_host_resources,
            } = device
            else {
                anyhow::bail!("suffix requires a full graph plugin")
            };
            ensure!(
                dimension_overrides.is_empty(),
                "pipeline requires dynamic tokens"
            );
            if let Some(resources) = devices::prepare_plugin_host_resources(
                cpu.as_ref(),
                &library,
                plugin_host_resources,
            )? {
                builder = builder.execution_resources(Arc::new(resources));
            }
            let ep = devices::plugin_execution_provider(
                library,
                registration_name,
                provider_name,
                true,
                cpu,
                session_options,
            )?;
            shared = Some(
                ep.shared_tensor_allocator()?
                    .filter(|a| a.is_host_accessible())
                    .context("suffix requires shared Host memory")?,
            );
            builder = builder.execution_provider(Arc::new(ep));
        } else {
            let provider = host(cpu.clone())?;
            ensure!(
                provider.device_id().is_host_accessible()
                    && provider
                        .host_payload_funding()
                        .is_some_and(|proof| funding.matches_host_payload(&proof)),
                "stage must delegate Host funding"
            );
            builder = builder
                .execution_resources(Arc::new(nxrt_ep_api::resources::ExecutionResources::new(
                    cpu.resource_domain()
                        .context("missing Host domain")?
                        .clone(),
                    vec![],
                )?))
                .sibling_executor_storage(nxrt_session::SiblingStoragePolicy::HostFunding(
                    nxrt_session::HostExecutorFunding::new(funding)?,
                ))
                .execution_provider(provider);
        }
        let session = builder.build().context("compile fixed pipeline stage")?;
        let seeds = if standalone {
            crate::native_decode::fixed_stage_seeds(&session, io, &state)?
        } else {
            vec![]
        };
        let replacements = state.split_off(aliases);
        let alias_producers = if tail {
            state.iter().map(|(past,present)|crate::native_decode::fixed_multi_slot_partition(session.graph(),past,present,"position_ids")
                .with_context(||format!("suffix cannot prove contiguous writes to {past}. Use whole-graph execution"))).collect::<Result<Vec<_>>>()?
        } else {
            vec![]
        };
        self.checkpoint(crate::ModelLoadPhase::PublishModel)?;
        Ok(FixedPipelineStage {
            uses_positions: session
                .inputs()
                .iter()
                .any(|port| port.name == "position_ids"),
            session,
            states: vec![],
            seeds,
            scratch: vec![],
            alias_producers,
            cut,
            names: state,
            replacements,
            shared,
            tail,
            indices,
            identity: model.identity,
            capacity: model.effective_context,
            scope,
        })
    }
}

impl FixedPipelineStage {
    /// Optimized stage graph used to identify placement slots during calibration.
    pub fn compiled_graph(&self) -> &Graph {
        self.session.graph()
    }

    /// Allocate once per in-flight shape, then return the buffer after each step.
    pub fn residual(&self, rows: usize) -> Result<FixedResidual> {
        let allocator = self
            .shared
            .as_ref()
            .context("allocate residuals on the suffix")?;
        let port = self
            .session
            .inputs()
            .iter()
            .find(|p| p.name == HIDDEN)
            .context("missing residual input")?;
        ensure!(
            rows > 0
                && rows <= self.capacity
                && port.dtype == DataType::Float32
                && port.shape.len() == 3,
            "expected batch-one Float32 residuals within capacity"
        );
        let count = u32::try_from(rows)?;
        for ((past, present), id) in self.names.iter().zip(&self.alias_producers) {
            ensure!(
                nxrt_session::plugin_interop::plugin_supports_host_alias(
                    self.session.graph().node(*id),
                    past,
                    present,
                    "position_ids",
                    2,
                    count
                ),
                "suffix cannot bind {past} in place for {rows} rows. Use whole-graph execution"
            );
        }
        let shape = [
            1,
            rows,
            port.shape[2]
                .as_static()
                .context("dynamic residual width")?,
        ];
        let bytes = nxrt_ir::checked_expected_bytes(port.dtype, &shape)
            .context("invalid residual shape")?;
        let funding = self
            .scope
            .reserve_external(bytes.try_into()?, crate::ProcessorAllocationRole::Scratch)?;
        let buffer = allocator.allocate(port.dtype, &shape)?;
        ensure!(buffer.byte_len() == bytes, "incorrect shared residual size");
        Ok(FixedResidual {
            shape,
            buffer,
            allocator: allocator.clone(),
            _funding: funding,
            identity: self.identity,
            cut: self.cut,
            ready: None,
        })
    }

    /// Fill the consumer-owned residual in place. Position zero starts a request.
    pub fn encode(
        &mut self,
        stream: usize,
        past: usize,
        ids: &[u32],
        residual: &mut FixedResidual,
    ) -> Result<()> {
        ensure!(
            !self.tail && ids.len() == residual.shape[1] && residual.ready.is_none(),
            "supply a free matching residual to the prefix"
        );
        let input = self.session.host_tensor_allocator()?.from_i64(
            &[1, ids.len()],
            &ids.iter().map(|&id| i64::from(id)).collect::<Vec<_>>(),
        )?;
        self.step(stream, past, Some(&input), residual)?;
        residual.ready = Some((stream, past));
        Ok(())
    }

    /// Consume exactly the next activation and return logits.
    pub fn decode(&mut self, residual: &mut FixedResidual) -> Result<Tensor> {
        ensure!(
            self.shared
                .as_ref()
                .is_some_and(|a| Arc::ptr_eq(a, &residual.allocator)),
            "use the suffix that allocated the residual"
        );
        let (stream, past) = residual.ready.take().context("encode before decoding")?;
        self.step(stream, past, None, residual)?
            .context("missing stage logits")
    }

    fn step(
        &mut self,
        stream: usize,
        past: usize,
        input: Option<&Tensor>,
        residual: &mut FixedResidual,
    ) -> Result<Option<Tensor>> {
        ensure!(
            residual.identity == self.identity && residual.cut == self.cut,
            "different checkpoint or cut across stages"
        );
        let rows = residual.shape[1];
        let end = past
            .checked_add(rows)
            .filter(|&n| rows > 0 && n <= self.capacity)
            .context("empty chunk or pipeline capacity exceeded")?;
        let alloc = self.session.host_tensor_allocator()?;
        if stream == self.states.len() && past == 0 {
            self.states.push(None);
        }
        let slot = self
            .states
            .get_mut(stream)
            .context("start pipeline streams in order")?;
        let mut state = if past == 0 && slot.is_some() {
            let (_, mut saved) = slot.take().unwrap();
            for (tensor, seed) in saved.iter_mut().zip(&self.seeds) {
                seed.initialize(tensor)?;
            }
            saved
        } else if past == 0 {
            let mut new = Vec::with_capacity(self.seeds.len());
            let allocate = |name: &str| -> Result<Tensor> {
                let port = self
                    .session
                    .inputs()
                    .iter()
                    .find(|p| p.name == name)
                    .with_context(|| format!("missing compiled state input {name}"))?;
                let shape = port
                    .shape
                    .iter()
                    .map(|d| d.as_static())
                    .collect::<Option<Vec<_>>>()
                    .context("pipeline requires fixed state")?;
                let dtype = port.dtype;
                let tensor = if let Some(shared) = &self.shared {
                    let bytes = nxrt_ir::checked_expected_bytes(dtype, &shape)
                        .context("invalid cache shape")?;
                    let funding = self.scope.reserve_external(
                        bytes.try_into()?,
                        crate::ProcessorAllocationRole::SemanticState,
                    )?;
                    let buffer = shared.allocate(dtype, &shape)?;
                    ensure!(buffer.byte_len() == bytes, "incorrect shared cache size");
                    // SAFETY: freshly allocated, exclusively owned Host-accessible storage.
                    // Initialize the complete allocation before adopting it as a tensor.
                    unsafe {
                        std::ptr::write_bytes(buffer.address().as_ptr().cast::<u8>(), 0, bytes);
                        alloc.adopt_plugin_output(dtype, shape, buffer, funding)?
                    }
                } else {
                    alloc.zeros(dtype, shape)?
                };
                Ok(tensor)
            };
            for ((name, _), seed) in self.names.iter().chain(&self.replacements).zip(&self.seeds) {
                let mut tensor = allocate(name)?;
                seed.initialize_zeroed(&mut tensor)?;
                new.push(tensor);
            }
            if self.scratch.is_empty() && !self.replacements.is_empty() {
                self.scratch = self
                    .replacements
                    .iter()
                    .map(|(name, _)| allocate(name))
                    .collect::<Result<_>>()?;
            }
            new
        } else {
            ensure!(
                slot.as_ref().is_some_and(|(len, _)| *len == past),
                "prefill first and advance positions contiguously"
            );
            slot.take().unwrap().1
        };
        let positions =
            alloc.from_i64(&[1, rows], &(past as i64..end as i64).collect::<Vec<_>>())?;
        let last = alloc.from_i64(&[1], &[rows as i64 - 1])?;
        let mut feeds = Vec::new();
        if self.uses_positions {
            feeds.push(("position_ids", &positions));
        }
        if let Some(input) = input {
            feeds.push(("input_ids", input));
        }
        if let Some(name) = &self.indices {
            feeds.push((name, &last));
        }
        let (cache, history) = state.split_at_mut(self.names.len());
        feeds.extend(
            self.replacements
                .iter()
                .zip(history.iter())
                .map(|((name, _), tensor)| (name.as_str(), tensor)),
        );
        let mut aliases: Vec<_> = self
            .names
            .iter()
            .zip(cache)
            .map(|((input, output), tensor)| {
                nxrt_session::ExternalTensorBinding::alias_host(input, output, tensor)
            })
            .collect();
        aliases.extend(
            self.replacements
                .iter()
                .zip(&mut self.scratch)
                .map(|((_, output), tensor)| ExternalTensorBinding::output_host(output, tensor)),
        );
        let outputs =
            Self::run_bound(&mut self.session, self.tail, &feeds, &mut aliases, residual)?;
        let primary = outputs.into_iter().next().context("missing stage output")?;
        ensure!(
            primary.is_some() == self.tail,
            "unexpected residual binding result"
        );
        history.swap_with_slice(&mut self.scratch);
        *slot = Some((end, state));
        Ok(primary)
    }
    fn run_bound<'a>(
        session: &mut InferenceSession,
        tail: bool,
        feeds: &[(&str, &Tensor)],
        aliases: &mut Vec<ExternalTensorBinding<'a>>,
        residual: &'a mut FixedResidual,
    ) -> Result<nxrt_session::DeviceBindingOutputs> {
        aliases.push(if tail {
            ExternalTensorBinding::input(
                HIDDEN,
                DataType::Float32,
                &residual.shape,
                &residual.buffer,
            )
        } else {
            ExternalTensorBinding::output(
                HIDDEN,
                DataType::Float32,
                &residual.shape,
                &mut residual.buffer,
            )
        });
        // The residual is an exclusive Host-accessible output until the synchronous
        // prefix returns. Only its allocating plugin can borrow it as an input.
        // SAFETY: the fixed ABI permits aliasing. Each loan is exclusive, allocated
        // by this synchronous Host session or its own shared plugin allocator.
        // On any failure discard the entire stream to avoid reusing partial writes.
        let (outputs, stats) =
            unsafe { session.run_with_external_tensor_bindings(feeds, aliases) }?;
        ensure!(
            stats
                .iter()
                .all(|s| s.host_upload_bytes == 0 && s.host_download_bytes == 0),
            "pipeline binding required a Host transfer"
        );
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Node, NodeId};

    use nxrt_metadata::{
        DecoderStateGroup, DecoderStatePort, ShapeRecurrence, StateAliasing, StateKind, StateUpdate,
    };

    fn group(name: &str, layer: usize, aliasing: StateAliasing) -> DecoderStateGroup {
        DecoderStateGroup {
            name: name.into(),
            kind: if aliasing == StateAliasing::Permitted {
                StateKind::FullAttention
            } else {
                StateKind::Recurrent
            },
            update: Some(StateUpdate::Replace),
            sequence_axis: None,
            properties: None,
            layout: "head_major_bnsh".into(),
            aliasing,
            reuse: Default::default(),
            capabilities: Default::default(),
            quantization: None,
            ports: vec![DecoderStatePort {
                input: name.into(),
                output: format!("new_{name}"),
                contract: Default::default(),
                batch_axis: Some(0),
                recurrence: ShapeRecurrence::Invariant,
                maximum_extent: None,
                role: (aliasing == StateAliasing::Permitted)
                    .then_some(nxrt_metadata::StatePortRole::Key),
                layer: Some(layer),
                initializer: None,
            }],
        }
    }

    #[test]
    fn fixed_stage_restores_declared_history_after_stream_reuse() -> Result<()> {
        use nxrt_metadata::{
            DecoderAbi, DecoderStateInitializer, DecoderStateInitializerOrigin, LiteralValue,
            ScalarValue, TensorDimension,
        };
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 18);
        let [x, y] = ["history", "new_history"].map(|name| {
            g.create_named_value(name, DataType::Float32, nxrt_ir::static_shape([1, 2]))
        });
        g.add_input(x);
        g.add_output(y);
        g.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
        let session = InferenceSession::builder()
            .model_graph(g, Arc::new(nxrt_loader::WeightStore::default()))
            .build()?;
        let mut io = DecoderAbi {
            state_groups: vec![group("history", 2, StateAliasing::Forbidden)],
            ..Default::default()
        };
        let ports = [("history".into(), "new_history".into())];
        let resolve =
            |io: &DecoderAbi| crate::native_decode::fixed_stage_seeds(&session, io, &ports);
        assert!(resolve(&io).is_err());
        let port = &mut io.state_groups[0].ports[0];
        port.contract.dtype = "float32".into();
        port.contract.shape = vec![TensorDimension::Fixed(1), TensorDimension::Fixed(2)];
        port.initializer = Some(DecoderStateInitializer {
            origin: DecoderStateInitializerOrigin::Literal,
            contract: port.contract.clone(),
            value: LiteralValue::Elements(vec![ScalarValue::Float(3.), ScalarValue::Float(-2.)]),
        });
        let seeds = resolve(&io)?;
        let alloc = session.host_tensor_allocator()?;
        let mut history = alloc.zeros(DataType::Float32, vec![1, 2])?;
        let expected = alloc.from_f32(&[1, 2], &[3., -2.])?;
        seeds[0].initialize_zeroed(&mut history)?;
        assert_eq!(history.as_bytes(), expected.as_bytes());
        history.unique_host_bytes_mut()?.fill(1);
        seeds[0].initialize(&mut history)?;
        assert_eq!(history.as_bytes(), expected.as_bytes());
        Ok(())
    }

    #[test]
    fn fixed_stage_checks_each_state_group_before_partitioning() -> Result<()> {
        let mut groups = [
            group("history", 2, StateAliasing::Forbidden),
            group("cache", 0, StateAliasing::Permitted),
            group("carry", 1, StateAliasing::Forbidden),
        ];
        let ports = fixed_ports(&groups)?;
        assert_eq!(
            ports.iter().map(|p| (p.layer, p.alias)).collect::<Vec<_>>(),
            [(2, false), (0, true), (1, false)]
        );
        // Permission to alias does not prove that a recurrent port supports
        // fixed-slot writes. Keep it on distinct input and output buffers.
        groups[0].aliasing = StateAliasing::Permitted;
        assert!(!fixed_ports(&groups)?[0].alias);
        assert!(fixed_ports(&groups[..1]).is_err());
        groups[0].aliasing = StateAliasing::Required;
        assert!(fixed_ports(&groups).is_err());
        groups[0].aliasing = StateAliasing::Forbidden;
        groups[0].update = Some(StateUpdate::Append);
        assert!(fixed_ports(&groups).is_err());
        groups[0].update = Some(StateUpdate::Replace);
        groups[0].ports[0].layer = None;
        assert!(
            fixed_ports(&groups)
                .err()
                .unwrap()
                .to_string()
                .contains("history")
        );
        groups[0].ports[0].layer = Some(2);
        groups[0].ports[0].recurrence = ShapeRecurrence::Bounded {
            axis: 1,
            max: "limit".into(),
        };
        assert!(fixed_ports(&groups).is_err());
        Ok(())
    }

    #[test]
    fn fixed_stage_keeps_positions_local_and_rejects_a_skip_across_the_cut() -> Result<()> {
        let mut g = Graph::new();
        let [ids, pos, front, back, edge, a, b, logits] = [
            "input_ids",
            "position_ids",
            "k0",
            "k1",
            "residual",
            "out0",
            "out1",
            "logits",
        ]
        .map(|name| g.create_named_value(name, DataType::Float32, vec![]));
        for id in [ids, pos, front, back] {
            g.add_input(id);
        }
        for id in [logits, a, b] {
            g.add_output(id);
        }
        let mut add =
            |x, y, z| g.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(y)], vec![z]));
        add(ids, pos, edge);
        add(edge, front, a);
        let update = add(pos, back, b);
        let head = add(edge, b, logits);
        let prefix = slice(
            g.clone(),
            edge,
            false,
            &[("k0".into(), "out0".into())],
            None,
            false,
        )?;
        assert_eq!(prefix.inputs(), &[ids, pos, front]);
        assert_eq!(prefix.outputs(), &[edge, a]);
        let suffix = |graph| {
            slice(
                graph,
                edge,
                true,
                &[("k1".into(), "out1".into())],
                None,
                false,
            )
        };
        let tail = suffix(g.clone())?;
        assert_eq!(tail.inputs(), &[pos, back, edge]);
        assert_eq!(tail.outputs(), &[logits, b]);
        assert!(tail.value(edge).producer().is_none());
        // A replacement-only suffix can depend solely on the residual
        // and its local state. It must not import the prefix positions.
        g.replace_input(update, 0, Some(edge));
        assert_eq!(suffix(g.clone())?.inputs(), &[back, edge]);
        g.push_input(head, Some(a));
        assert!(suffix(g).is_err());
        Ok(())
    }
}
