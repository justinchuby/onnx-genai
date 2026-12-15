use super::*;

/// Source of a target weight shared with an MTP sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MtpWeightSource {
    /// Standalone raw little-endian f32 matrix used by legacy/manual configs.
    File(PathBuf),
    /// Exact initializer name in the target model package.
    TargetInitializer(String),
}

impl From<PathBuf> for MtpWeightSource {
    fn from(path: PathBuf) -> Self {
        Self::File(path)
    }
}

impl From<&str> for MtpWeightSource {
    fn from(path: &str) -> Self {
        Self::File(path.into())
    }
}

impl From<String> for MtpWeightSource {
    fn from(path: String) -> Self {
        Self::File(path.into())
    }
}

/// Target hidden-state layout consumed by an MTP sidecar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpHiddenLayout {
    /// Legacy `[batch, sequence, hidden]` state.
    Bsh,
    /// Mobius `[batch, sequence, hc_mult, hidden]` Hyper-Connection state.
    Bshc,
}

impl From<onnx_genai_metadata::MtpHiddenStateLayout> for MtpHiddenLayout {
    fn from(value: onnx_genai_metadata::MtpHiddenStateLayout) -> Self {
        match value {
            onnx_genai_metadata::MtpHiddenStateLayout::Bsh => Self::Bsh,
            onnx_genai_metadata::MtpHiddenStateLayout::Bshc => Self::Bshc,
        }
    }
}

/// Lifetime of an MTP sidecar's private KV state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpCacheScope {
    /// Reset sidecar KV at each target verification iteration.
    ProposalLocal,
    /// Retain KV corresponding to the accepted draft prefix.
    AcceptedPrefix,
}

/// Files and target-model outputs required for MTP.
///
/// The target decoder must emit both logits and the configured last-layer
/// hidden-state output on every forward. The embedding and LM-head files must
/// contain the exact target weights as little-endian f32 matrices; mismatched
/// weights remain greedy-correct because every candidate is target-verified,
/// but will reduce acceptance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpConfig {
    /// ONNX model containing the MTP head.
    pub head_model: PathBuf,
    /// Target decoder output containing `[batch, sequence, hidden]` states.
    pub target_hidden_output: String,
    /// Raw little-endian f32 target embedding weights in `[vocab, hidden]` order.
    pub embedding_weights: PathBuf,
    /// Raw little-endian f32 target LM-head weights in `[hidden, vocab]` order.
    pub lm_head_weights: PathBuf,
    /// Target vocabulary size.
    pub vocab_size: usize,
    /// Target hidden size.
    pub hidden_size: usize,
    /// MTP-head cache strategy.
    pub kv_mode: MtpDraftKvMode,
    /// Number of speculative tokens produced after the guaranteed target token.
    pub num_speculative_tokens: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResolvedMtpConfig {
    pub(crate) recurrent_cells: Vec<ResolvedMtpCell>,
    pub(crate) public_config: MtpConfig,
    pub(crate) target_hidden_layout: MtpHiddenLayout,
    pub(crate) embedding_weights: MtpWeightSource,
    pub(crate) lm_head_weights: MtpWeightSource,
    pub(crate) hc_mult: usize,
    pub(crate) mtp_hidden_input: String,
    pub(crate) mtp_embedding_input: String,
    pub(crate) mtp_hidden_output: String,
    pub(crate) mtp_state_output: Option<String>,
    pub(crate) proposal_state: onnx_genai_metadata::MtpProposalState,
    pub(crate) kernel_state_lifetime: onnx_genai_metadata::MtpKernelStateLifetime,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub(crate) struct ResolvedMtpCell {
    pub(crate) storage: ResolvedMtpCellStorage,
    pub(crate) binding: onnx_genai_metadata::SpeculativeRecurrenceBinding,
    pub(crate) state: onnx_genai_metadata::WorkflowStateCell,
    pub(crate) initializer: onnx_genai_metadata::WorkflowInput,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub(crate) struct ResolvedMtpCellStorage {
    pub(crate) sequence_axis: Option<usize>,
    pub(crate) update: Option<onnx_genai_metadata::StateUpdate>,
    /// Complete indexed controls resolved from their actual state-service group.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) indexed: Option<ResolvedMtpIndexedStorage>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub(crate) struct ResolvedMtpIndexedStorage {
    pub(crate) group: String,
    pub(crate) logical_lengths: String,
    pub(crate) capacity_name: String,
    pub(crate) capacity: onnx_genai_metadata::WorkflowInput,
    /// Actual Invoke port bindings, never inferred from the workflow value name.
    pub(crate) capacity_ports: Vec<String>,
}

fn collect_mtp_literal_ports(
    steps: &[onnx_genai_metadata::WorkflowStep],
    proposer: &str,
    value: &str,
    ports: &mut Vec<String>,
) {
    use onnx_genai_metadata::WorkflowStep;
    for step in steps {
        match step {
            WorkflowStep::Invoke {
                component, inputs, ..
            } if component == proposer => {
                ports.extend(
                    inputs
                        .iter()
                        .filter(|(_, bound)| bound.as_str() == value)
                        .map(|(port, _)| port.clone()),
                );
            }
            WorkflowStep::Sequence { steps } => {
                collect_mtp_literal_ports(steps, proposer, value, ports)
            }
            WorkflowStep::Loop { setup, steps, .. } => {
                collect_mtp_literal_ports(setup, proposer, value, ports);
                collect_mtp_literal_ports(steps, proposer, value, ports);
            }
            WorkflowStep::Branch { cases, default, .. } => {
                for branch in cases.values() {
                    collect_mtp_literal_ports(std::slice::from_ref(branch), proposer, value, ports);
                }
                if let Some(branch) = default {
                    collect_mtp_literal_ports(
                        std::slice::from_ref(branch.as_ref()),
                        proposer,
                        value,
                        ports,
                    );
                }
            }
            _ => {}
        }
    }
}

fn validate_mtp_literal_ports(
    steps: &[onnx_genai_metadata::WorkflowStep],
    proposer: &str,
    value: &str,
    ports: &[String],
) -> anyhow::Result<()> {
    use onnx_genai_metadata::WorkflowStep;
    for step in steps {
        match step {
            WorkflowStep::Invoke {
                component, inputs, ..
            } if component == proposer => {
                for port in ports {
                    anyhow::ensure!(
                        inputs.get(port).is_some_and(|bound| bound == value),
                        "Native MTP indexed capacity port '{port}' has a conditional/different Invoke source; declare one immutable '{value}' binding or provide its actual runtime participant"
                    );
                }
            }
            WorkflowStep::Sequence { steps } => {
                validate_mtp_literal_ports(steps, proposer, value, ports)?
            }
            WorkflowStep::Loop { setup, steps, .. } => {
                validate_mtp_literal_ports(setup, proposer, value, ports)?;
                validate_mtp_literal_ports(steps, proposer, value, ports)?;
            }
            WorkflowStep::Branch { cases, default, .. } => {
                for branch in cases.values() {
                    validate_mtp_literal_ports(
                        std::slice::from_ref(branch),
                        proposer,
                        value,
                        ports,
                    )?;
                }
                if let Some(branch) = default {
                    validate_mtp_literal_ports(
                        std::slice::from_ref(branch.as_ref()),
                        proposer,
                        value,
                        ports,
                    )?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

impl ResolvedMtpConfig {
    pub(crate) fn cache_scope(&self) -> MtpCacheScope {
        match &self.proposal_state {
            onnx_genai_metadata::MtpProposalState::ProposalLocal => MtpCacheScope::ProposalLocal,
            onnx_genai_metadata::MtpProposalState::AcceptedPrefix { .. } => {
                MtpCacheScope::AcceptedPrefix
            }
        }
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn require_native_state_contract(&self) -> anyhow::Result<()> {
        for cell in &self.recurrent_cells {
            anyhow::ensure!(
                cell.storage.indexed.is_some()
                    == matches!(
                        cell.storage.update,
                        Some(onnx_genai_metadata::StateUpdate::IndexedScatter { .. })
                    ),
                "Native MTP state '{}' indexed plan differs from its declared update; reload canonical metadata",
                cell.binding.state
            );
            match (&cell.storage.update, cell.storage.sequence_axis) {
                (None | Some(onnx_genai_metadata::StateUpdate::Append), Some(axis)) => {
                    let compatible_recurrence = match &cell.state.recurrence {
                        // Runtime-owned full-attention services keep their SSA
                        // handle invariant while their loaded cache grows.
                        onnx_genai_metadata::ShapeRecurrence::Invariant => true,
                        onnx_genai_metadata::ShapeRecurrence::Growing {
                            axis: declared, ..
                        } => *declared == axis,
                        onnx_genai_metadata::ShapeRecurrence::Bounded { .. } => false,
                    };
                    anyhow::ensure!(
                        compatible_recurrence,
                        "Native MTP cache state '{}' declares a bounded or different-axis recurrence; supply its actual bounded storage participant rather than treating it as append cache axis {axis}",
                        cell.binding.state
                    );
                    anyhow::ensure!(
                        matches!(
                            cell.initializer.source,
                            onnx_genai_metadata::WorkflowInputSource::Literal
                        ),
                        "Native MTP cache state '{}' needs an owned literal cold initializer; resolve nonliteral initial storage before admitting its cache participant",
                        cell.binding.state
                    );
                }
                (Some(onnx_genai_metadata::StateUpdate::Replace), None) => {
                    anyhow::ensure!(
                        matches!(
                            cell.state.recurrence,
                            onnx_genai_metadata::ShapeRecurrence::Invariant
                        ),
                        "Native MTP state '{}' requires a dynamic replacement participant; this constructor owns invariant replacement cells only",
                        cell.binding.state
                    );
                    anyhow::ensure!(
                        matches!(
                            cell.initializer.source,
                            onnx_genai_metadata::WorkflowInputSource::Literal
                        ),
                        "Native MTP state '{}' initializer is not literal; provide an owned resolved initializer before admitting this participant",
                        cell.binding.state
                    );
                }
                (
                    Some(onnx_genai_metadata::StateUpdate::IndexedScatter {
                        write_indices, ..
                    }),
                    Some(axis),
                ) => {
                    let indexed = cell.storage.indexed.as_ref().with_context(|| format!(
                        "Native MTP indexed state '{}' lacks its resolved logical-length/capacity participant; reload canonical state-service metadata", cell.binding.state))?;
                    anyhow::ensure!(
                        matches!(
                            cell.state.recurrence,
                            onnx_genai_metadata::ShapeRecurrence::Invariant
                        ) && axis < cell.state.contract.shape.len(),
                        "Native MTP indexed state '{}' requires fixed invariant buffer geometry and a valid sequence axis; dynamic/multirow storage remains unsupported",
                        cell.binding.state
                    );
                    anyhow::ensure!(
                        matches!(
                            cell.initializer.source,
                            onnx_genai_metadata::WorkflowInputSource::Literal
                        ) && matches!(
                            indexed.capacity.source,
                            onnx_genai_metadata::WorkflowInputSource::Literal
                        ),
                        "Native MTP indexed state '{}' needs owned literal cold buffer/capacity seeds; nonliteral request/application/artifact initialization needs its actual session resolver",
                        cell.binding.state
                    );
                    anyhow::ensure!(
                        !cell.initializer.externally_suppliable
                            && !indexed.capacity.externally_suppliable,
                        "Native MTP indexed group '{}' needs immutable literal cold sources; externally supplied seeds require the actual session-input resolver",
                        indexed.group
                    );
                    for name in [write_indices, &indexed.logical_lengths] {
                        let control = self.recurrent_cells.iter().find(|other| &other.binding.state == name)
                            .with_context(|| format!("Native MTP indexed group '{}' control state '{name}' is missing from state.recurrent; retain buffer, destination and valid length together", indexed.group))?;
                        anyhow::ensure!(
                            !control.initializer.externally_suppliable
                                && control.storage.indexed.is_none()
                                && control.storage.sequence_axis.is_none()
                                && matches!(
                                    control.storage.update,
                                    Some(onnx_genai_metadata::StateUpdate::Replace)
                                )
                                && matches!(
                                    control.state.recurrence,
                                    onnx_genai_metadata::ShapeRecurrence::Invariant
                                ),
                            "Native MTP indexed group '{}' control '{name}' must be an invariant replacement participant",
                            indexed.group
                        );
                    }
                }
                _ => anyhow::bail!(
                    "Native MTP state '{}' requires an unsupported bounded/dynamic storage participant; declare the fixed single-row indexed or existing append/replacement contract",
                    cell.binding.state
                ),
            }
        }
        Ok(())
    }

    /// Indexed state is separately owned, not a name-inferred append KV pair.
    pub(crate) fn indexed_state_bindings(&self) -> Vec<(String, String)> {
        self.recurrent_cells
            .iter()
            .filter(|cell| cell.storage.indexed.is_some())
            .map(|cell| (cell.binding.input.clone(), cell.binding.output.clone()))
            .collect()
    }
    #[cfg(feature = "native-backend")]
    fn is_indexed_capacity_port(&self, name: &str) -> bool {
        self.recurrent_cells
            .iter()
            .filter_map(|cell| cell.storage.indexed.as_ref())
            .any(|indexed| indexed.capacity_ports.iter().any(|port| port == name))
    }

    /// Validate the complete loaded head inventory, rather than accepting
    /// only the declared-to-loaded half of a recurrence binding. No copies or
    /// admissions are needed to inspect the actual immutable graph contract.
    #[cfg(feature = "native-backend")]
    pub(crate) fn require_native_head_contract(
        &self,
        session: &onnx_genai_ort::MtpDecodeSession<'_>,
    ) -> anyhow::Result<()> {
        for port in session.input_metadata() {
            let bindings = self
                .recurrent_cells
                .iter()
                .filter(|cell| cell.binding.input == port.name)
                .count();
            anyhow::ensure!(
                bindings <= 1,
                "Native MTP input '{}' has {bindings} recurrent writers; declare exactly one typed owner per recurrent input",
                port.name
            );
            let cached = session
                .cache_inputs()
                .any(|(input, _, _, _)| input == port.name);
            if self.cache_scope() == MtpCacheScope::AcceptedPrefix && cached {
                anyhow::ensure!(
                    bindings == 1,
                    "Native MTP accepted-prefix cache input '{}' has no declared recurrent owner; include every loaded cache binding in state.recurrent",
                    port.name
                );
            }
            anyhow::ensure!(
                session.supplies_invocation_input(&port.name)
                    || cached
                    || bindings == 1
                    || self.is_indexed_capacity_port(&port.name),
                "Native MTP loaded input '{}' has no invocation source or typed recurrent owner; declare its state binding and initializer before enabling speculation",
                port.name
            );
        }
        for cell in &self.recurrent_cells {
            if let Some((_, dtype, shape, axis)) = session
                .cache_inputs()
                .find(|(input, _, _, _)| *input == cell.binding.input)
            {
                let declared_dtype = crate::pipeline::workflow_value_dtype(
                    &cell.binding.state,
                    &cell.state.contract.dtype,
                )?;
                anyhow::ensure!(
                    dtype == declared_dtype && shape.len() == cell.state.contract.shape.len(),
                    "Native MTP cache state '{}' declared dtype/rank differs from actual loaded input '{}'; export the actual cache contract",
                    cell.binding.state,
                    cell.binding.input
                );
                for (dimension_axis, (actual, declared)) in
                    shape.iter().zip(&cell.state.contract.shape).enumerate()
                {
                    if let onnx_genai_metadata::TensorDimension::Fixed(declared) = declared {
                        anyhow::ensure!(
                            *actual < 0 || *actual == *declared,
                            "Native MTP cache state '{}' axis {dimension_axis} declares {declared} but loaded input has {actual}; correct its explicit cache geometry",
                            cell.binding.state
                        );
                    }
                }
                anyhow::ensure!(
                    cell.storage.sequence_axis == Some(axis)
                        && matches!(
                            &cell.storage.update,
                            None | Some(onnx_genai_metadata::StateUpdate::Append)
                        )
                        && session.owns_cache_binding(
                            &cell.binding.input,
                            &cell.binding.output,
                            axis
                        ),
                    "Native MTP state '{}' attempts a second fixed/update owner for loaded cache input '{}'; use its actual append pair and sequence axis {axis}",
                    cell.binding.state,
                    cell.binding.input
                );
            }
            anyhow::ensure!(
                !session.supplies_invocation_input(&cell.binding.input)
                    || cell.binding.input == self.mtp_hidden_input,
                "Native MTP state '{}' overlaps automatically supplied invocation input '{}'; retain only explicitly declared conditioning state or a separate recurrent port",
                cell.binding.state,
                cell.binding.input
            );
            anyhow::ensure!(
                session
                    .input_metadata()
                    .iter()
                    .any(|port| port.name == cell.binding.input),
                "Native MTP state '{}' input '{}' is absent from the loaded head; correct its recurrence binding",
                cell.binding.state,
                cell.binding.input
            );
            anyhow::ensure!(
                session
                    .output_metadata()
                    .iter()
                    .any(|port| port.name == cell.binding.output),
                "Native MTP state '{}' output '{}' is absent from the loaded head; correct its recurrence binding",
                cell.binding.state,
                cell.binding.output
            );
            if let Some(axis) = cell.storage.sequence_axis
                && cell.storage.indexed.is_none()
            {
                anyhow::ensure!(
                    session.owns_cache_binding(&cell.binding.input, &cell.binding.output, axis),
                    "Native MTP state '{}' does not own loaded cache pair '{}' -> '{}' on declared axis {axis}; supply the exact cache binding instead of inferring alignment from a cursor",
                    cell.binding.state,
                    cell.binding.input,
                    cell.binding.output
                );
            }
            let writers = self
                .recurrent_cells
                .iter()
                .filter(|other| other.binding.output == cell.binding.output)
                .count();
            anyhow::ensure!(
                writers == 1,
                "Native MTP output '{}' is shared by {writers} recurrent states; give every retained state one unambiguous output owner",
                cell.binding.output
            );
        }
        Ok(())
    }

    /// Actual state semantics, independent of proposer/model identity.
    #[cfg(feature = "native-backend")]
    pub(crate) fn needs_target_history_replay(&self) -> bool {
        self.cache_scope() == MtpCacheScope::AcceptedPrefix
            || self.kernel_state_lifetime
                == onnx_genai_metadata::MtpKernelStateLifetime::AcceptedPrefix
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn require_native_target_replay(
        &self,
        target: &crate::native_decode::NativeDecodeSession,
    ) -> anyhow::Result<()> {
        let needs_replay = self.needs_target_history_replay();
        anyhow::ensure!(
            !needs_replay || target.supports_past_snapshots(),
            "Native MTP cache_scope={:?}, kernel_state_lifetime={:?} requires complete target KV/cursor/kernel undo before accepted-input replay; select a target provider with complete past snapshots",
            self.cache_scope(),
            self.kernel_state_lifetime
        );
        // Use the original target's actual Host/process authority. A matching
        // governor alone does not authorize constructing an independent owner.
        target.semantic_payload_scope()?;
        if needs_replay {
            target.validate_historical_host_arena().context("admit the actual loaded target allocator/storage capability before publishing accepted-history replay")?;
        }
        Ok(())
    }

    pub(crate) fn from_manual(config: MtpConfig) -> Self {
        Self {
            recurrent_cells: Vec::new(),
            embedding_weights: MtpWeightSource::File(config.embedding_weights.clone()),
            lm_head_weights: MtpWeightSource::File(config.lm_head_weights.clone()),
            public_config: config,
            target_hidden_layout: MtpHiddenLayout::Bsh,
            hc_mult: 1,
            mtp_hidden_input: "hidden_states".into(),
            mtp_embedding_input: "inputs_embeds".into(),
            mtp_hidden_output: "mtp_hidden".into(),
            mtp_state_output: None,
            proposal_state: onnx_genai_metadata::MtpProposalState::ProposalLocal,
            kernel_state_lifetime: onnx_genai_metadata::MtpKernelStateLifetime::ProposalLocal,
        }
    }

    /// Resolve an MTP head exclusively from the workflow-native speculative
    /// declaration. The width is runtime policy and is clamped by the
    /// declaration's rollback bound; every graph binding and shared weight
    /// remains package metadata.
    pub(crate) fn from_canonical_metadata(
        metadata: &onnx_genai_metadata::InferenceMetadata,
        package_root: &Path,
        vocab_size: usize,
        requested_drafts: usize,
    ) -> anyhow::Result<Self> {
        use onnx_genai_metadata::{
            ComponentImplementation, MtpProposalState, SpeculativeProposalExecution,
        };

        let speculative = metadata
            .speculative
            .as_ref()
            .context("MTP loading requires a workflow-native speculative declaration")?;
        let SpeculativeProposalExecution::Mtp {
            target_hidden,
            target_hidden_input,
            token_embedding_input,
            hidden_output,
            hidden_layout,
            hidden_size,
            hc_mult,
            state_output,
            weights,
            state,
            kernel_state_lifetime,
        } = &speculative.proposal_execution
        else {
            anyhow::bail!(
                "this package's canonical speculative declaration is not an MTP proposer; \
                     select its declared proposal executor rather than supplying a legacy MTP sidecar"
            );
        };
        let workflow = &metadata
            .pipeline
            .as_ref()
            .context("MTP loading requires pipeline.workflow")?
            .workflow;
        let proposer = workflow
            .components
            .get(&speculative.proposer)
            .with_context(|| {
                format!(
                    "canonical MTP proposer '{}' is not a workflow component",
                    speculative.proposer
                )
            })?;
        let ComponentImplementation::Onnx { artifact } = &proposer.implementation else {
            anyhow::bail!(
                "canonical MTP proposer '{}' must name an ONNX artifact",
                speculative.proposer
            );
        };
        let max_drafts = speculative.max_proposal_width.checked_sub(1).context(
            "canonical MTP max_proposal_width must reserve one target-guaranteed position",
        )?;
        anyhow::ensure!(
            max_drafts > 0,
            "canonical MTP max_proposal_width must be at least 2 (one guaranteed target token \
                 plus one draft)"
        );
        let num_speculative_tokens = requested_drafts.min(max_drafts).max(1);
        let (target_hidden_layout, kv_mode) = match state {
            MtpProposalState::ProposalLocal => (
                MtpHiddenLayout::from(*hidden_layout),
                MtpDraftKvMode::HiddenThreaded,
            ),
            MtpProposalState::AcceptedPrefix { .. } => (
                MtpHiddenLayout::from(*hidden_layout),
                MtpDraftKvMode::GrowCache,
            ),
        };
        let public_config = MtpConfig {
            head_model: package_root.join(artifact),
            target_hidden_output: target_hidden.output.clone(),
            embedding_weights: PathBuf::from(&weights.embedding.initializer),
            lm_head_weights: PathBuf::from(&weights.lm_head.initializer),
            vocab_size,
            hidden_size: *hidden_size,
            kv_mode,
            num_speculative_tokens,
        };
        let recurrent_cells = match state {
            MtpProposalState::ProposalLocal => Vec::new(),
            MtpProposalState::AcceptedPrefix { recurrent, .. } => recurrent
                .iter()
                .map(|binding| {
                    let cell = workflow.state.get(&binding.state).with_context(|| {
                        format!(
                            "MTP recurrent binding '{}' has no declared workflow state cell",
                            binding.state
                        )
                    })?;
                    let initializer =
                        workflow.inputs.get(&cell.initializer).with_context(|| {
                            format!(
                                "MTP state '{}' initializer '{}' is not a declared workflow input",
                                binding.state, cell.initializer
                            )
                        })?;
                    let groups = workflow.serving.as_ref().context("MTP recurrent storage requires its declared state service")?.state_service.groups.iter()
                        .filter(|(name, group)| cell.service_group.as_ref().is_none_or(|declared| *name == declared)
                            && group.ports.get(&speculative.proposer).and_then(|ports| ports.get(&binding.state)).is_some_and(|alias|
                                alias.access == onnx_genai_metadata::StatePortAccess::ReadWrite && alias.input == binding.input && alias.output.as_ref() == Some(&binding.output)))
                        .collect::<Vec<_>>();
                    anyhow::ensure!(groups.len() == 1, "MTP state '{}' must have one actual declared read/write storage owner; found {}", binding.state, groups.len());
                    let group = groups[0].1;
                    let indexed = if let Some(onnx_genai_metadata::StateUpdate::IndexedScatter {
                        write_indices, capacity, write_indices_ports, kv_length_ports,
                    }) = &group.update {
                        let logical_lengths = group.logical_lengths.clone().with_context(|| format!(
                            "MTP indexed group '{}' has no logical_lengths state", groups[0].0))?;
                        for (name, declared_port) in [(write_indices, write_indices_ports.get(&speculative.proposer)),
                            (&logical_lengths, kv_length_ports.get(&speculative.proposer))] {
                            let control = recurrent.iter().find(|control| &control.state == name)
                                .with_context(|| format!("MTP indexed group '{}' control '{name}' is not in state.recurrent", groups[0].0))?;
                            anyhow::ensure!(declared_port == Some(&control.input),
                                "MTP indexed group '{}' control '{name}' must declare the exact proposer input '{}' in its indexed port map", groups[0].0, control.input);
                        }
                        let capacity_input = workflow.inputs.get(capacity).with_context(|| format!(
                            "MTP indexed group '{}' capacity '{capacity}' must be a declared immutable input; state-valued/dynamic capacity needs a separate participant", groups[0].0))?;
                        let mut capacity_ports = Vec::new();
                        collect_mtp_literal_ports(&workflow.steps, &speculative.proposer, capacity, &mut capacity_ports);
                        capacity_ports.sort(); capacity_ports.dedup();
                        validate_mtp_literal_ports(&workflow.steps, &speculative.proposer, capacity, &capacity_ports)?;
                        Some(ResolvedMtpIndexedStorage { group: groups[0].0.clone(), logical_lengths,
                            capacity_name: capacity.clone(), capacity: capacity_input.clone(), capacity_ports })
                    } else { None };
                    let storage = ResolvedMtpCellStorage { sequence_axis: group.sequence_axis, update: group.update.clone(), indexed };
                    Ok(ResolvedMtpCell {
                        storage,
                        binding: binding.clone(),
                        state: cell.clone(),
                        initializer: initializer.clone(),
                    })
                })
                .collect::<anyhow::Result<Vec<_>>>()?,
        };
        Ok(Self {
            recurrent_cells,
            embedding_weights: MtpWeightSource::TargetInitializer(
                weights.embedding.initializer.clone(),
            ),
            lm_head_weights: MtpWeightSource::TargetInitializer(
                weights.lm_head.initializer.clone(),
            ),
            public_config,
            target_hidden_layout,
            hc_mult: *hc_mult,
            mtp_hidden_input: target_hidden_input.clone(),
            mtp_embedding_input: token_embedding_input.clone(),
            mtp_hidden_output: hidden_output.clone(),
            mtp_state_output: state_output.clone(),
            proposal_state: state.clone(),
            kernel_state_lifetime: kernel_state_lifetime
                .unwrap_or_else(|| state.default_kernel_state_lifetime()),
        })
    }
}

/// Files and target-model outputs required for EAGLE-3 speculation.
///
/// The head consumes the configured ordered target features, concatenates
/// their last-token rows to its declared fused input width, and autoregressively
/// recycles its own hidden output. The graph determines the feature count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Eagle3Config {
    /// ONNX model containing the EAGLE-3 draft head.
    pub head_model: PathBuf,
    /// Ordered distinct target feature outputs concatenated for the head input.
    pub target_hidden_outputs: Vec<String>,
    /// Raw little-endian f32 target embedding weights in `[vocab, hidden]` order.
    pub embedding_weights: PathBuf,
    /// Optional raw little-endian i64 table mapping each proposer token id to
    /// the corresponding target token id. Absent means identical vocabularies.
    pub token_map: Option<PathBuf>,
    /// Target vocabulary size used by the shared embedding table.
    pub vocab_size: usize,
    /// Width of each target hidden state and token embedding.
    pub hidden_size: usize,
    /// EAGLE-3 head cache strategy.
    pub kv_mode: Eagle3DraftKvMode,
    /// Number of speculative tokens produced after the guaranteed target token.
    pub num_speculative_tokens: usize,
}

/// Resolved pinned llama.cpp ngram-simple parameters. `min_hits` is retained
/// for inspectable CLI compatibility; the pinned simple proposer uses only N/M.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramSimpleConfig {
    size_n: u16,
    size_m: u16,
    min_hits: u32,
}
impl NgramSimpleConfig {
    pub fn new(size_n: u16, size_m: u16, min_hits: u32) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (1..=1024).contains(&size_n),
            "--spec-ngram-simple-size-n must be between 1 and 1024; choose a positive lookup width"
        );
        anyhow::ensure!(
            (1..=1024).contains(&size_m),
            "--spec-ngram-simple-size-m must be between 1 and 1024; choose a positive draft width"
        );
        anyhow::ensure!(
            (1..=i32::MAX as u32).contains(&min_hits),
            "--spec-ngram-simple-min-hits must be positive; pinned ngram-simple retains it for CLI compatibility but does not use it in proposal selection"
        );
        Ok(Self {
            size_n,
            size_m,
            min_hits,
        })
    }
    pub fn size_n(self) -> usize {
        usize::from(self.size_n)
    }
    pub fn size_m(self) -> usize {
        usize::from(self.size_m)
    }
    pub fn min_hits(self) -> u32 {
        self.min_hits
    }
    /// Startup diagnostic for the pinned compatibility behavior.
    pub fn compatibility_diagnostic(self) -> String {
        format!(
            "ngram-simple resolved: size-n={}, size-m={}, min-hits={}; pinned llama.cpp simple proposal uses only n/m; min-hits is retained for CLI compatibility and does not change proposals",
            self.size_n(),
            self.size_m(),
            self.min_hits()
        )
    }
}
impl Default for NgramSimpleConfig {
    fn default() -> Self {
        Self {
            size_n: 12,
            size_m: 48,
            min_hits: 1,
        }
    }
}

/// Built-in speculative candidate source.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SpeculativeMode {
    /// Disable speculative decoding.
    #[default]
    None,
    /// Propose tokens with the configured draft model.
    DraftModel,
    /// Copy continuations from the most recent matching context n-gram.
    PromptLookup {
        /// Number of trailing context tokens used as the lookup key.
        ngram: usize,
        /// Maximum copied continuation length per verification step.
        max_tokens: usize,
    },
    /// Pinned llama.cpp ngram-simple self-speculation.
    NgramSimple(NgramSimpleConfig),
    /// Stateful pinned llama.cpp map-k/map-k4v self-speculation on Native.
    NgramMap(NgramMapConfig),
    /// Stateful pinned llama.cpp modulo-table self-speculation on Native.
    NgramMod(NgramModConfig),
    /// Propose from a target hidden state with an external MTP head.
    Mtp(MtpConfig),
    /// Propose autoregressively from the declared ordered target hidden features.
    Eagle3(Eagle3Config),
    /// Propose with a loaded Qwen4Exp GGUF Native MTP sidecar from the Engine's
    /// hot-switchable proposer pool (zero trunk reload).
    GgufMtp {
        /// Number of draft tokens proposed per target verification step.
        draft_max: usize,
    },
    /// Propose a parallel block with a loaded DFlash2 GGUF sidecar from the
    /// Engine's hot-switchable proposer pool.
    DFlash2 {
        /// Number of draft tokens proposed per target verification step.
        draft_max: usize,
    },
    /// Cooperative DMTP: 1 MTP draft token + residual injected into DFlash2.
    Dmtp {
        /// Total draft tokens proposed per target verification step.
        draft_max: usize,
    },
    /// Propose with a loaded GGUF EAGLE-3 sidecar from the proposer pool.
    GgufEagle3 {
        /// Number of draft tokens proposed per target verification step.
        draft_max: usize,
    },
}

/// Kind of hot-switchable speculative sidecar managed by the Engine's proposer pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SpeculativeSidecarKind {
    Mtp,
    Dflash2,
    Eagle3,
}

impl SpeculativeSidecarKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mtp => "mtp",
            Self::Dflash2 => "dflash2",
            Self::Eagle3 => "eagle3",
        }
    }
}

/// Startup configuration for the Engine's zero-reload hot-switchable proposer pool.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpeculativePoolConfig {
    /// Optional Qwen4Exp MTP sidecar GGUF path (e.g. `mtp-Qwen4-35B-A3B-Q8_0.gguf`).
    pub mtp_sidecar: Option<PathBuf>,
    /// Optional DFlash2 sidecar GGUF path (e.g. `dflash-Qwen4-35B-A3B-Q8_0.gguf`).
    pub dflash_sidecar: Option<PathBuf>,
    /// Optional EAGLE-3 sidecar GGUF path.
    pub eagle3_sidecar: Option<PathBuf>,
    /// Pre-export union hidden taps (`mtp_hidden_state`, `hidden_tap_features`,
    /// bounded `verify_*` traces) even if no sidecar is attached at startup so
    /// sidecars can be hot-attached later via `/v1/speculative` with zero reload.
    pub enable_hot_switch_taps: bool,
}

impl SpeculativePoolConfig {
    pub fn has_any_sidecar(&self) -> bool {
        self.mtp_sidecar.is_some() || self.dflash_sidecar.is_some() || self.eagle3_sidecar.is_some()
    }

    pub fn needs_mtp_hidden(&self) -> bool {
        self.enable_hot_switch_taps || self.mtp_sidecar.is_some()
    }

    pub fn needs_layer_taps(&self) -> bool {
        self.enable_hot_switch_taps
            || self.dflash_sidecar.is_some()
            || self.eagle3_sidecar.is_some()
    }

    pub fn needs_verify_traces(&self) -> bool {
        self.enable_hot_switch_taps || self.has_any_sidecar()
    }
}

/// Metadata about one currently attached sidecar in the Engine's proposer pool.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LoadedSidecarInfo {
    pub kind: SpeculativeSidecarKind,
    pub path: String,
    pub ready: bool,
}

/// Cumulative live speculative acceptance telemetry for one strategy.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SpeculativeStrategyStats {
    pub requests: u64,
    pub verification_steps: u64,
    pub proposed_tokens: u64,
    pub accepted_tokens: u64,
    pub mean_accept_length: f64,
}

/// Live snapshot returned by `Engine::speculative_pool_status()` and `GET /v1/speculative`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SpeculativePoolStatus {
    pub active_type: String,
    pub active_draft_max: usize,
    pub hot_switch_ready: bool,
    pub loaded_sidecars: Vec<LoadedSidecarInfo>,
    pub available_modes: Vec<String>,
    pub stats: std::collections::BTreeMap<String, SpeculativeStrategyStats>,
}

pub(crate) fn validate_resolved_mtp_config(config: &ResolvedMtpConfig) -> anyhow::Result<()> {
    validate_mtp_config(&config.public_config)?;
    if config.mtp_hidden_output.is_empty() {
        anyhow::bail!("MTP mtp_hidden_output must not be empty");
    }
    if config
        .mtp_state_output
        .as_ref()
        .is_some_and(|name| name.is_empty())
    {
        anyhow::bail!("MTP mtp_state_output must not be empty when provided");
    }
    if config.hc_mult == 0 {
        anyhow::bail!("MTP hc_mult must be greater than zero");
    }
    if config.target_hidden_layout == MtpHiddenLayout::Bsh && config.hc_mult != 1 {
        anyhow::bail!("MTP BSH target_hidden_layout requires hc_mult == 1");
    }
    if config.hc_mult > 1 && config.mtp_state_output.is_none() {
        anyhow::bail!("MTP hc_mult > 1 requires mtp_state_output");
    }
    for (field, source) in [
        ("embedding_weights", &config.embedding_weights),
        ("lm_head_weights", &config.lm_head_weights),
    ] {
        let empty = match source {
            MtpWeightSource::File(path) => path.as_os_str().is_empty(),
            MtpWeightSource::TargetInitializer(name) => name.is_empty(),
        };
        if empty {
            anyhow::bail!("MTP {field} must not be empty");
        }
    }
    Ok(())
}

pub(crate) fn validate_eagle3_config(config: &Eagle3Config) -> anyhow::Result<()> {
    anyhow::ensure!(
        !config.target_hidden_outputs.is_empty(),
        "EAGLE target_hidden_outputs must declare at least one actual feature output; match the head graph's fused input width"
    );
    for (index, name) in config.target_hidden_outputs.iter().enumerate() {
        anyhow::ensure!(
            !name.is_empty() && !config.target_hidden_outputs[..index].contains(name),
            "EAGLE target_hidden_outputs[{index}] '{name}' is empty or repeated; declare each actual feature output once in concatenation order"
        );
    }
    if config.vocab_size == 0 || config.hidden_size == 0 {
        anyhow::bail!("EAGLE-3 vocab_size and hidden_size must be greater than zero");
    }
    if config.num_speculative_tokens == 0 {
        anyhow::bail!("EAGLE-3 num_speculative_tokens must be greater than zero");
    }
    Ok(())
}

#[cfg(test)]
mod mtp_config_tests {
    use super::*;

    #[test]
    fn canonical_mtp_configuration_keeps_metadata_and_runtime_policy_separate() {
        let metadata: onnx_genai_metadata::InferenceMetadata = serde_yaml::from_str(include_str!(
            "../../../../tests/fixtures/tiny-mtp-full/inference_metadata.yaml"
        ))
        .expect("canonical MTP fixture parses");
        onnx_genai_metadata::validate_metadata(&metadata)
            .expect("canonical MTP fixture is a complete portable contract");
        let config = ResolvedMtpConfig::from_canonical_metadata(
            &metadata,
            Path::new("/models/target"),
            32,
            99,
        )
        .expect("canonical MTP configuration resolves");

        assert_eq!(
            config.public_config.head_model,
            Path::new("/models/target/mtp/model.onnx.textproto")
        );
        assert_eq!(config.public_config.target_hidden_output, "hidden_states.0");
        assert_eq!(config.public_config.hidden_size, 16);
        assert_eq!(config.public_config.num_speculative_tokens, 7);
        assert_eq!(config.target_hidden_layout, MtpHiddenLayout::Bsh);
        assert_eq!(config.hc_mult, 1);
        assert_eq!(config.mtp_state_output, None);
        assert_eq!(config.cache_scope(), MtpCacheScope::ProposalLocal);
        validate_resolved_mtp_config(&config).expect("resolved config validates");
    }

    #[test]
    fn mtp_validation_enforces_hc_layout_and_state_contract() {
        let mut config = ResolvedMtpConfig {
            recurrent_cells: Vec::new(),
            public_config: MtpConfig {
                head_model: "mtp/model.onnx".into(),
                target_hidden_output: "hidden_states".into(),
                embedding_weights: "embedding.f32".into(),
                lm_head_weights: "lm_head.f32".into(),
                vocab_size: 32,
                hidden_size: 16,
                kv_mode: MtpDraftKvMode::HiddenThreaded,
                num_speculative_tokens: 4,
            },
            target_hidden_layout: MtpHiddenLayout::Bshc,
            embedding_weights: MtpWeightSource::File("embedding.f32".into()),
            lm_head_weights: MtpWeightSource::File("lm_head.f32".into()),
            hc_mult: 0,
            mtp_hidden_input: "hidden_states".into(),
            mtp_embedding_input: "inputs_embeds".into(),
            mtp_hidden_output: "mtp_hidden".into(),
            mtp_state_output: Some("mtp_state".into()),
            proposal_state: onnx_genai_metadata::MtpProposalState::ProposalLocal,
            kernel_state_lifetime: onnx_genai_metadata::MtpKernelStateLifetime::ProposalLocal,
        };
        assert!(
            validate_resolved_mtp_config(&config)
                .unwrap_err()
                .to_string()
                .contains("hc_mult")
        );

        config.hc_mult = 2;
        config.mtp_state_output = None;
        assert!(
            validate_resolved_mtp_config(&config)
                .unwrap_err()
                .to_string()
                .contains("mtp_state_output")
        );

        config.target_hidden_layout = MtpHiddenLayout::Bsh;
        config.mtp_state_output = Some("mtp_state".into());
        assert!(
            validate_resolved_mtp_config(&config)
                .unwrap_err()
                .to_string()
                .contains("requires hc_mult == 1")
        );
    }
}
