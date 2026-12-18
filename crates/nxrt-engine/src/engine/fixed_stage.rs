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
pub use online::FixedPipeline;
pub(crate) use online::OnlinePipeline;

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
    expected.extend(["position_ids", if tail { HIDDEN } else { "input_ids" }]);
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
            expected.remove(name),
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
    names: Vec<(String, String)>,
    shared: Option<Arc<PluginSharedTensorAllocator>>,
    alias_producers: Vec<nxrt_ir::NodeId>,
    cut: usize,
    tail: bool,
    indices: Option<String>,
    identity: [u8; 32],
    capacity: usize,
    scope: crate::ProcessorAllocationScope,
}

impl PreparedModel {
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
        let [group] = io.state_groups.as_slice() else {
            anyhow::bail!("pipeline requires one fixed KV group")
        };
        ensure!(
            group.aliasing == nxrt_metadata::StateAliasing::Permitted,
            "fixed pipeline needs aliasable state"
        );
        let mut state = Vec::new();
        for port in &group.ports {
            if (port.layer.context("missing KV layer")? >= cut) == tail {
                state.push((port.input.clone(), port.output.clone()));
            }
        }
        let indices = io.logits_indices_input.clone().filter(|_| tail);
        let graph = slice(
            model.graph.clone(),
            model.residuals[cut - 1],
            tail,
            &state,
            indices.as_deref(),
            governed.is_some(),
        )?;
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
        let alias_producers = if tail {
            state.iter().map(|(past,present)|crate::native_decode::fixed_multi_slot_partition(session.graph(),past,present,"position_ids")
                .with_context(||format!("suffix cannot prove contiguous writes to {past}. Use whole-graph execution"))).collect::<Result<Vec<_>>>()?
        } else {
            vec![]
        };
        self.checkpoint(crate::ModelLoadPhase::PublishModel)?;
        Ok(FixedPipelineStage {
            session,
            states: vec![],
            alias_producers,
            cut,
            names: state,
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
            for tensor in &mut saved {
                tensor.unique_host_bytes_mut()?.fill(0);
            }
            saved
        } else if past == 0 {
            let mut new = Vec::new();
            for (name, _) in &self.names {
                let port = self
                    .session
                    .inputs()
                    .iter()
                    .find(|p| p.name == *name)
                    .context("missing compiled state input")?;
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
                new.push(tensor);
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
        let mut feeds = vec![("position_ids", &positions)];
        if let Some(input) = input {
            feeds.push(("input_ids", input));
        }
        if let Some(name) = &self.indices {
            feeds.push((name, &last));
        }
        let mut aliases: Vec<_> = self
            .names
            .iter()
            .zip(&mut state)
            .map(|((input, output), tensor)| {
                nxrt_session::ExternalTensorBinding::alias_host(input, output, tensor)
            })
            .collect();
        let outputs =
            Self::run_bound(&mut self.session, self.tail, &feeds, &mut aliases, residual)?;
        let primary = outputs.into_iter().next().context("missing stage output")?;
        ensure!(
            primary.is_some() == self.tail,
            "unexpected residual binding result"
        );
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
        add(pos, back, b);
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
        g.push_input(head, Some(a));
        assert!(suffix(g).is_err());
        Ok(())
    }
}
