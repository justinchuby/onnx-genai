use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::schema::{WorkflowNode, WorkflowSpec};

pub(super) fn validate_workflow(workflow: &WorkflowSpec, errors: &mut Vec<String>) {
    if workflow.storage_policy == crate::WorkflowStoragePolicy::PrivateHost
        && (!workflow.state.is_empty()
            || !workflow.effects.is_empty()
            || workflow.publication_mode != crate::WorkflowPublicationMode::CommitOnly)
    {
        errors.push("pipeline.workflow.storage_policy private_host requires a stateless commit_only workflow without external effects; use reusable storage for stateful/effectful workflows".into());
    }
    validate_output_protocols(workflow, errors);
    let compiled = match crate::lowering::compile_workflow((workflow).view()) {
        Ok(compiled) => compiled,
        Err(error) => {
            errors.push(format!("pipeline.workflow lowering failed: {error}"));
            return;
        }
    };
    /// Check that a workflow tensor names a dtype this format can talk about.
    ///
    /// This is a vocabulary check, not a capability check. Metadata is portable:
    /// it cannot know which execution provider will load the package, so it must
    /// not refuse a dtype merely because some runtime lacks a kernel for it. FP8
    /// caches are the motivating case — a package may legitimately store its KV
    /// state as `float8_e4m3fn`, and whether a given EP can compute on that is
    /// answered at binding time by the runtime, with a capability error that
    /// names the EP. Rejecting it here would report an execution-provider gap as
    /// a malformed document.
    fn validate_runtime_dtype(
        path: &str,
        contract: &crate::schema::TensorContract,
        errors: &mut Vec<String>,
    ) {
        if let crate::schema::BatchLayout::RequestExpanded { factor: 0, .. } = contract.batch_layout
        {
            errors.push(format!(
                "{path} declares request_expanded.factor 0; the expansion factor must be at least 1"
            ));
        }
        if !matches!(
            contract.dtype.as_str(),
            "float16"
                | "fp16"
                | "float32"
                | "fp32"
                | "bfloat16"
                | "bf16"
                | "float8_e4m3fn"
                | "fp8_e4m3fn"
                | "float8_e4m3"
                | "fp8_e4m3"
                | "float8_e5m2"
                | "fp8_e5m2"
                | "int8"
                | "int16"
                | "int32"
                | "int64"
                | "uint8"
                | "uint16"
                | "uint32"
                | "uint64"
                | "bool"
        ) {
            errors.push(format!(
                "{path} uses dtype '{}', which is not a tensor dtype this format can name",
                contract.dtype
            ));
        }
    }

    let mut initial_value_names = workflow.inputs.keys().cloned().collect::<BTreeSet<_>>();
    for (name, input) in &workflow.inputs {
        validate_runtime_dtype(&format!("workflow input '{name}'"), &input.contract, errors);
        if matches!(input.source, crate::schema::WorkflowInputSource::Request)
            && !matches!(input.role, crate::schema::SemanticInputRole::Runtime { .. })
        {
            errors.push(format!(
                "workflow request input '{name}' must declare one versioned runtime role"
            ));
        }
        if !input.required && input.default.is_none() && input.present_as.is_none() {
            errors.push(format!(
                "workflow input '{name}' cannot be optional without a literal default or \
                 present_as predicate"
            ));
        }
        if let Some(present_as) = &input.present_as {
            if input.required {
                errors.push(format!(
                    "workflow input '{name}' uses present_as but is required; presence predicates \
                     are only valid for optional inputs"
                ));
            }
            if input.default.is_some() {
                errors.push(format!(
                    "workflow input '{name}' cannot combine present_as with a literal default"
                ));
            }
            if !matches!(
                input.source,
                crate::schema::WorkflowInputSource::Request
                    | crate::schema::WorkflowInputSource::Application { .. }
            ) {
                errors.push(format!(
                    "workflow input '{name}' can use present_as only with request or application \
                     sources"
                ));
            }
            if matches!(input.source, crate::schema::WorkflowInputSource::Request)
                && !matches!(
                    input.role,
                    crate::schema::SemanticInputRole::Runtime {
                        role: crate::schema::RuntimeInputRole::Media
                            | crate::schema::RuntimeInputRole::VideoMedia
                            | crate::schema::RuntimeInputRole::ActionInput
                            | crate::schema::RuntimeInputRole::Constraint
                            | crate::schema::RuntimeInputRole::SessionId,
                        ..
                    }
                )
            {
                errors.push(format!(
                    "workflow request input '{name}' can use present_as only with media, \
                     video_media, action_input, constraint, or session_id roles whose absence is \
                     observable"
                ));
            }
            if present_as.trim().is_empty() {
                errors.push(format!(
                    "workflow input '{name}' has an empty present_as value"
                ));
            } else if !initial_value_names.insert(present_as.clone()) {
                errors.push(format!(
                    "workflow input '{name}' present_as value '{present_as}' collides with another \
                     initial SSA value"
                ));
            }
        }
        if let Some(template) = &input.prompt_template {
            if template.trim().is_empty() {
                errors.push(format!(
                    "workflow input '{name}' declares an empty prompt_template; omit it or supply a nonempty Jinja template"
                ));
            }
            let is_prompt_role = matches!(
                &input.role,
                crate::schema::SemanticInputRole::Runtime { role, .. }
                    if matches!(
                        role,
                        crate::schema::RuntimeInputRole::PromptTokens
                            | crate::schema::RuntimeInputRole::NegativePromptTokens
                    )
            );
            if !is_prompt_role {
                errors.push(format!(
                    "workflow input '{name}' declares prompt_template on non-prompt role {:?}; only prompt_tokens and negative_prompt_tokens runtime inputs may declare prompt_template",
                    input.role
                ));
            }
        }
    }
    for (name, input) in &workflow.inputs {
        if let Some(present_as) = &input.present_as {
            validate_optional_input_guards(
                compiled.graph(),
                name,
                present_as,
                false,
                "pipeline.workflow.steps",
                errors,
            );
        }
    }
    for (name, output) in &workflow.outputs {
        validate_runtime_dtype(
            &format!("workflow output '{name}'"),
            &output.contract,
            errors,
        );
        if let Some(media) = &output.media {
            if output.role != crate::schema::WorkflowOutputRole::Audio {
                errors.push(format!(
                    "workflow output '{name}' declares a media contract but its role is not audio"
                ));
            }
            if media.sample_rate_hz == Some(0) {
                errors.push(format!(
                    "workflow output '{name}' media.sample_rate_hz must be greater than zero"
                ));
            }
            if media.source_sample_rate_hz == Some(0) {
                errors.push(format!(
                    "workflow output '{name}' media.source_sample_rate_hz must be greater than zero"
                ));
            }
            if media.channels == Some(0) {
                errors.push(format!(
                    "workflow output '{name}' media.channels must be greater than zero"
                ));
            }
            if media.sample_rate_hz.is_none() {
                errors.push(format!(
                    "workflow output '{name}' audio media contract must declare sample_rate_hz"
                ));
            }
            if media.channels.is_none() {
                errors.push(format!(
                    "workflow output '{name}' audio media contract must declare channels"
                ));
            }
            if media.container == crate::schema::MediaContainer::Wav {
                match output.stage {
                    crate::schema::OutputStage::PostAdapter if output.contract.dtype != "uint8" => {
                        errors.push(format!(
                            "workflow output '{name}' is a post-adapter WAV but its contract dtype is not uint8"
                        ));
                    }
                    crate::schema::OutputStage::PreAdapter
                        if !matches!(
                            output.contract.dtype.as_str(),
                            "float32" | "fp32" | "float16" | "fp16" | "bfloat16" | "bf16"
                        ) =>
                    {
                        errors.push(format!(
                            "workflow output '{name}' is a pre-adapter WAV source but its contract dtype is not floating point"
                        ));
                    }
                    _ => {}
                }
            }
        }
        match (&output.role, output.value_range) {
            (crate::schema::WorkflowOutputRole::Image, None) => errors.push(format!(
                "workflow image output '{name}' must declare value_range"
            )),
            (crate::schema::WorkflowOutputRole::Video, None) => errors.push(format!(
                "workflow video output '{name}' must declare value_range"
            )),
            (
                crate::schema::WorkflowOutputRole::Image | crate::schema::WorkflowOutputRole::Video,
                Some(_),
            ) => {}
            (_, Some(_)) => errors.push(format!(
                "workflow non-visual output '{name}' cannot declare pixel value_range"
            )),
            (_, None) => {}
        }
    }
    for (name, component) in &workflow.components {
        if name.trim().is_empty() || name.contains('.') {
            errors.push(format!("workflow component name is invalid: '{name}'"));
        }
        match &component.implementation {
            crate::schema::ComponentImplementation::Onnx { artifact } => {
                if artifact.trim().is_empty() {
                    errors.push(format!(
                        "workflow component '{name}' has an empty ONNX artifact"
                    ));
                }
            }
            crate::schema::ComponentImplementation::Adapter {
                abi,
                version,
                artifact: _,
            } => match workflow.manifest.adapter_abis.get(abi) {
                Some(pinned) if pinned == version => {}
                _ => errors.push(format!(
                    "workflow component '{name}' requires adapter ABI {abi}@{version}, \
                         but the manifest does not pin that exact version"
                )),
            },
            crate::schema::ComponentImplementation::Graph
            | crate::schema::ComponentImplementation::Binding => {}
        }
        for (port, contract) in &component.ports.inputs {
            validate_runtime_dtype(
                &format!("workflow component '{name}' input '{port}'"),
                contract,
                errors,
            );
        }
        for (port, contract) in &component.ports.outputs {
            validate_runtime_dtype(
                &format!("workflow component '{name}' output '{port}'"),
                contract,
                errors,
            );
        }
        if let Err(error) =
            crate::execution_semantics::auxiliary_compute_contract(workflow, name, component)
        {
            errors.push(error);
        }
        if let Some(contract) = &component.contract {
            if contract.id.trim().is_empty() || contract.version.trim().is_empty() {
                errors.push(format!(
                    "workflow component '{name}' contract id and version must not be empty"
                ));
            }
            if !(component.ports.inputs.is_empty() && component.ports.outputs.is_empty()) {
                for (role, port) in &contract.bindings {
                    if role.trim().is_empty()
                        || (!component.ports.inputs.contains_key(port)
                            && !component.ports.outputs.contains_key(port))
                    {
                        errors.push(format!(
                            "workflow component '{name}' contract binding '{role}' references \
                             unknown port '{port}'"
                        ));
                    }
                }
            }
            validate_token_context_component(name, component, contract, errors);
            if let crate::schema::ComponentImplementation::Adapter { abi, version, .. } =
                &component.implementation
            {
                if contract.id != *abi || contract.version != *version {
                    errors.push(format!(
                        "workflow adapter component '{name}' contract {}@{} must match its ABI \
                             {abi}@{version}",
                        contract.id, contract.version
                    ));
                }

                let action = match contract.parameters.get("action") {
                    Some(crate::schema::ScalarValue::String(action)) => Some(action.as_str()),
                    _ => None,
                };
                let known_contract = CONTRACT_OBLIGATIONS
                    .iter()
                    .any(|entry| entry.id == contract.id && entry.version == contract.version);
                let obligation = CONTRACT_OBLIGATIONS.iter().find(|entry| {
                    entry.id == contract.id
                        && entry.version == contract.version
                        && action == Some(entry.action)
                });
                if known_contract && obligation.is_none() {
                    errors.push(format!(
                        "workflow adapter component '{name}' has unsupported action {:?} for \
                             contract {}@{}",
                        action, contract.id, contract.version
                    ));
                }
                for role in obligation
                    .into_iter()
                    .flat_map(|entry| entry.inputs.iter().chain(entry.outputs))
                {
                    if !contract.bindings.contains_key(*role) {
                        errors.push(format!(
                            "workflow adapter component '{name}' contract {}@{} is missing \
                             required binding '{role}'",
                            contract.id, contract.version
                        ));
                    }
                }
                for (direction, roles, ports) in obligation.into_iter().flat_map(|entry| {
                    [
                        ("input", entry.inputs, &component.ports.inputs),
                        ("output", entry.outputs, &component.ports.outputs),
                    ]
                }) {
                    for role in roles {
                        if contract
                            .bindings
                            .get(*role)
                            .is_some_and(|port| !ports.contains_key(port))
                        {
                            errors.push(format!(
                                "workflow adapter component '{name}' contract role '{role}' must \
                                 bind an {direction} port"
                            ));
                        }
                    }
                }
            }
        }
        if component.application_overridable && component.contract.is_none() {
            errors.push(format!(
                "workflow component '{name}' is application-overridable but has no versioned contract"
            ));
        }
        if component.application_overridable
            && !matches!(
                component.implementation,
                crate::schema::ComponentImplementation::Onnx { .. }
                    | crate::schema::ComponentImplementation::Graph
            )
        {
            errors.push(format!(
                "workflow component '{name}' is application-overridable but is not an ONNX component"
            ));
        }
    }
    for (name, state) in &workflow.state {
        validate_runtime_dtype(&format!("workflow state '{name}'"), &state.contract, errors);
        if state.scope == crate::schema::WorkflowStateScope::Invocation && state.session.is_some() {
            errors.push(format!(
                "workflow state '{name}' has session lease settings but invocation scope"
            ));
        }
        if let Some(session) = &state.session
            && session.policy != crate::schema::SessionMutationPolicy::Exclusive
        {
            errors.push(format!(
                "workflow state '{name}' requests copy-on-write session mutation, \
                 which this runtime does not support"
            ));
        }

        let dynamic_axis = match &state.recurrence {
            crate::schema::ShapeRecurrence::Growing { axis, .. }
            | crate::schema::ShapeRecurrence::Bounded { axis, .. } => Some(*axis),
            crate::schema::ShapeRecurrence::Invariant => None,
        };
        if let Some(axis) = dynamic_axis
            && axis >= state.contract.rank()
        {
            errors.push(format!(
                "workflow state '{name}' varies on axis {axis}, outside rank {}",
                state.contract.rank()
            ));
        }
        if let Some(group_name) = &state.service_group {
            let group = workflow
                .serving
                .as_ref()
                .and_then(|serving| serving.state_service.groups.get(group_name));
            let Some(group) = group else {
                errors.push(format!(
                    "workflow state '{name}' binds unknown state service group '{group_name}'"
                ));
                continue;
            };
            if let Some(sequence_axis) = group.sequence_axis {
                if sequence_axis >= state.contract.rank() {
                    errors.push(format!(
                        "state service group '{group_name}' sequence_axis {sequence_axis} is outside state '{name}' rank {}",
                        state.contract.rank()
                    ));
                }
                if dynamic_axis.is_some_and(|axis| axis != sequence_axis) {
                    errors.push(format!(
                        "workflow state '{name}' recurrence axis {dynamic_axis:?} disagrees with \
                         state service group '{group_name}' sequence_axis {sequence_axis}"
                    ));
                }
            } else if dynamic_axis.is_some()
                && !matches!(
                    (&state.recurrence, &group.update),
                    (
                        crate::schema::ShapeRecurrence::Bounded { .. },
                        Some(crate::schema::StateUpdate::Replace)
                    )
                )
            {
                errors.push(format!(
                    "workflow state '{name}' varies along axis {dynamic_axis:?}, but state \
                     service group '{group_name}' declares no sequence_axis"
                ));
            }
            // Row-scoped model state must remain permutable: without a declared
            // request axis a runtime cannot compact the batch correctly.
            if state.contract.batch_layout.request_axis().is_none() {
                errors.push(format!(
                    "workflow state '{name}' binds state service group '{group_name}' but its \
                     contract does not declare a request_aligned batch_layout; compaction would \
                     be underivable"
                ));
            }
            if let crate::schema::ShapeRecurrence::Growing { increment, .. } = &state.recurrence
                && let Some(serving) = &workflow.serving
                && serving.accepted_len.as_deref() != Some(increment)
            {
                errors.push(format!(
                    "state service state '{name}' grows by '{increment}', but serving.accepted_len \
                     does not bind that per-row value"
                ));
            }
        }
    }

    if let Some(state_service) = workflow
        .serving
        .as_ref()
        .map(|serving| &serving.state_service)
    {
        for (group_name, group) in &state_service.groups {
            validate_checkpoint_extension(group_name, group, errors);
            if group.layout.trim().is_empty() {
                errors.push(format!(
                    "state service group '{group_name}' layout must not be empty"
                ));
            }

            fn validate_checkpoint_extension(
                group_name: &str,
                group: &crate::schema::StateGroupContract,
                errors: &mut Vec<String>,
            ) {
                let Some(checkpoint) = &group.checkpoint else {
                    return;
                };
                let path = format!(
                    "pipeline.workflow.serving.state_service.groups.{group_name}.checkpoint \
                     (state kind {:?})",
                    group.kind
                );
                if let Err(error) = admit_exact(
                    ExtensionSurface::StateCheckpoint,
                    &checkpoint.adapter,
                    &checkpoint.version,
                    path,
                    ExtensionConsumerSupport::Unsupported {
                        scope: "portable state checkpoint adapters on every backend/profile",
                        reason: "this runtime has no portable checkpoint adapter implementation",
                        guidance: "omit checkpoint to keep this state runtime-private; do not use session \
                                   snapshot/fork APIs as a portable checkpoint adapter",
                    },
                    "Use an exact registered checkpoint adapter/version implemented by the selected runtime, \
                     or omit checkpoint to keep the state private.",
                ) {
                    errors.push(error.to_string());
                }
            }
            if let Some(logical_lengths) = &group.logical_lengths {
                match workflow.state.get(logical_lengths) {
                    Some(lengths) => {
                        validate_integer_control_contract(
                            &lengths.contract,
                            &format!(
                                "state service group '{group_name}' logical_lengths state \
                                 '{logical_lengths}'"
                            ),
                            errors,
                        );
                        if lengths.contract.rank() != 1 {
                            errors.push(format!(
                                "state service group '{group_name}' logical_lengths state \
                                 '{logical_lengths}' must be rank one with one value per row"
                            ));
                        }
                        if lengths.class != crate::schema::WorkflowStateClass::Semantic {
                            errors.push(format!(
                                "state service group '{group_name}' logical_lengths state \
                                 '{logical_lengths}' must be semantic for checkpoint/replay"
                            ));
                        }
                    }
                    None => errors.push(format!(
                        "state service group '{group_name}' references unknown logical_lengths \
                         state '{logical_lengths}'"
                    )),
                }
            }
            if let Some(total_length) = &group.total_length {
                require_workflow_value(
                    total_length,
                    &workflow.state.keys().cloned().collect(),
                    &format!("state service group '{group_name}' total_length"),
                    errors,
                );
            }
            validate_state_update(group_name, group, workflow, errors);
            validate_state_group_properties(group_name, group, workflow, errors);
            validate_state_port_layers(group_name, group, errors);
            validate_attention_component_declares_sequence_role(
                group_name, group, workflow, errors,
            );
            for cascade in &group.capabilities.cascade {
                if !state_service.groups.contains_key(cascade) {
                    errors.push(format!(
                        "state service group '{group_name}' cascades to unknown group '{cascade}'"
                    ));
                }
            }
            if group.capabilities.rollback_positions == Some(0) {
                errors.push(format!(
                    "state service group '{group_name}' rollback_positions must be greater than \
                     zero when present; omit it to declare that rollback is impossible"
                ));
            }
            for (component_name, cells) in &group.ports {
                let Some(component) = workflow.components.get(component_name) else {
                    errors.push(format!(
                        "state service group '{group_name}' binds unknown component \
                         '{component_name}'"
                    ));
                    continue;
                };
                let inferred_ports = component.ports.inputs.is_empty()
                    && component.ports.outputs.is_empty()
                    && matches!(
                        component.implementation,
                        crate::schema::ComponentImplementation::Onnx { .. }
                            | crate::schema::ComponentImplementation::Graph
                    );
                for (cell_name, alias) in cells {
                    match workflow.state.get(cell_name) {
                        Some(state)
                            if state.service_group.as_deref() == Some(group_name.as_str()) => {}
                        Some(_) => errors.push(format!(
                            "state service group '{group_name}' port alias references state \
                             '{cell_name}' bound to another service group"
                        )),
                        None => errors.push(format!(
                            "state service group '{group_name}' port alias references unknown \
                             state '{cell_name}'"
                        )),
                    }
                    if !inferred_ports && !component.ports.inputs.contains_key(&alias.input) {
                        errors.push(format!(
                            "state service group '{group_name}' component '{component_name}' \
                             input alias '{}' is not a declared port",
                            alias.input
                        ));
                    }
                    match &alias.output {
                        Some(output) => {
                            if !inferred_ports && !component.ports.outputs.contains_key(output) {
                                errors.push(format!(
                                    "state service group '{group_name}' component \
                                     '{component_name}' output alias '{output}' is not a declared \
                                     port"
                                ));
                            }
                        }
                        None => {
                            // Only a read-only borrow may omit its output: a
                            // pure reader consumes a frozen buffer and advances
                            // nothing, so it exposes no present port. A
                            // read-write transition with no output could never
                            // be written back.
                            if alias.access != crate::schema::StatePortAccess::ReadOnly {
                                errors.push(format!(
                                    "state service group '{group_name}' component \
                                     '{component_name}' read-write alias for input '{}' declares \
                                     no output; only a read_only borrow may omit one",
                                    alias.input
                                ));
                            }
                        }
                    }
                }
            }
        }
        validate_compressed_attention_layers(state_service, errors);
    }

    let mut values = workflow.inputs.keys().cloned().collect::<BTreeSet<_>>();
    let mut value_contracts = workflow
        .inputs
        .iter()
        .map(|(name, input)| (name.clone(), input.contract.clone()))
        .collect::<BTreeMap<_, _>>();
    for input in workflow.inputs.values() {
        if let Some(present_as) = &input.present_as {
            values.insert(present_as.clone());
            value_contracts.insert(
                present_as.clone(),
                crate::schema::TensorContract {
                    dtype: "bool".to_string(),
                    shape: Vec::new(),
                    optional: false,
                    batch_layout: crate::schema::BatchLayout::Shared,
                    padding: Vec::new(),
                },
            );
        }
    }
    let mut effects = compiled.initial_effects().clone();
    let mut effect_tokens = effects.values().cloned().collect::<BTreeSet<_>>();
    validate_workflow_node(
        compiled.graph(),
        workflow,
        &mut values,
        &mut value_contracts,
        &mut effects,
        &mut effect_tokens,
        "pipeline.workflow.steps",
        errors,
    );
    validate_padding_companion_provenance(compiled.graph(), workflow, errors);
    validate_token_identity_provenance(compiled.graph(), workflow, errors);
    validate_emit_batch_layout_consistency(
        compiled.graph(),
        &value_contracts,
        &mut BTreeMap::new(),
        errors,
    );
    validate_compaction_derivability(
        compiled.graph(),
        workflow,
        &value_contracts,
        "pipeline.workflow.steps",
        errors,
    );
    validate_effect_declarations(workflow, errors);
    validate_row_scoped_components(workflow, errors);
    validate_batch_layout_references(workflow, errors);
    validate_shared_companions(workflow, errors);
    validate_batch_capacity(workflow, errors);
    validate_state_lifetimes(workflow, errors);
    validate_session_continuity(workflow, errors);
    errors.extend(crate::state_plan::validate_state_plan(
        workflow,
        compiled.state_plan(),
    ));
    if let Some(serving) = &workflow.serving {
        if serving.state_service.groups.is_empty() {
            errors.push(
                "pipeline.workflow.serving.state_service.groups must declare at least one bound \
                 state group"
                    .to_string(),
            );
        }
        if !serving.state_service.groups.is_empty() && serving.accepted_len.is_none() {
            errors.push(
                "pipeline.workflow.serving.accepted_len is required when state service groups are \
                 declared"
                    .to_string(),
            );
        }
        for (role, value) in [
            ("active", Some(&serving.active)),
            ("done", Some(&serving.done)),
            ("accepted_len", serving.accepted_len.as_ref()),
        ] {
            let Some(value) = value else {
                continue;
            };
            require_workflow_value(
                value,
                &values,
                &format!("pipeline.workflow.serving.{role}"),
                errors,
            );
            if let Some(contract) = value_contracts.get(value) {
                if matches!(role, "active" | "done") {
                    validate_bool_control_contract(
                        contract,
                        &format!("pipeline.workflow.serving.{role}"),
                        errors,
                    );
                } else {
                    validate_integer_control_contract(
                        contract,
                        &format!("pipeline.workflow.serving.{role}"),
                        errors,
                    );
                }
                // Serving control values steer one request each. Without a
                // request-aligned layout a runtime cannot permute them when it
                // compacts the batch.
                if contract.rank() > 0 && contract.batch_layout.request_axis() != Some(0) {
                    errors.push(format!(
                        "pipeline.workflow.serving.{role} '{value}' must declare a \
                         request_aligned batch_layout on axis 0"
                    ));
                }
            }
        }
    }
}

pub(super) fn workflow_state_results(node: &WorkflowNode) -> BTreeMap<String, String> {
    match node {
        WorkflowNode::Sequence { nodes } => {
            let mut results = BTreeMap::new();
            for node in nodes {
                results.extend(workflow_state_results(node));
            }
            results
        }
        WorkflowNode::Loop { setup, carried, .. } => {
            let mut results = workflow_state_results(setup);
            for carry in carried {
                results.insert(carry.cell.clone(), carry.next.clone());
            }
            results
        }
        WorkflowNode::Branch {
            cases,
            default,
            outputs,
            ..
        } => {
            let case_results = cases
                .iter()
                .map(|(case, node)| (case, workflow_state_results(node)))
                .collect::<BTreeMap<_, _>>();
            let default_results = default.as_deref().map(workflow_state_results);
            let mut results: BTreeMap<String, String> = BTreeMap::new();
            for (output, phi) in outputs {
                let mut cell: Option<String> = None;
                for (case, source) in &phi.cases {
                    let Some((candidate, _)) = case_results
                        .get(case)
                        .and_then(|results| results.iter().find(|(_, value)| *value == source))
                    else {
                        continue;
                    };
                    match &cell {
                        Some(expected) if expected != candidate => {
                            cell = None;
                            break;
                        }
                        None => cell = Some((*candidate).clone()),
                        _ => {}
                    }
                }
                if let (Some(source), Some(default_results)) = (&phi.default, &default_results)
                    && let Some((candidate, _)) =
                        default_results.iter().find(|(_, value)| *value == source)
                {
                    match &cell {
                        Some(expected) if expected != candidate => {
                            cell = None;
                        }
                        None => cell = Some(candidate.clone()),
                        _ => {}
                    }
                }
                if let Some(cell) = cell {
                    results.insert(cell, output.clone());
                }
            }
            results
        }
        _ => BTreeMap::new(),
    }
}

// Recursive validation threads each independent symbol/effect table explicitly.
pub(super) fn validate_emit_batch_layout_consistency(
    node: &WorkflowNode,
    value_contracts: &BTreeMap<String, crate::schema::TensorContract>,
    outputs: &mut BTreeMap<String, crate::schema::BatchLayout>,
    errors: &mut Vec<String>,
) {
    match node {
        WorkflowNode::Sequence { nodes } => {
            for node in nodes {
                validate_emit_batch_layout_consistency(node, value_contracts, outputs, errors);
            }
        }
        WorkflowNode::Loop { setup, body, .. } => {
            validate_emit_batch_layout_consistency(setup, value_contracts, outputs, errors);
            validate_emit_batch_layout_consistency(body, value_contracts, outputs, errors);
        }
        WorkflowNode::Branch { cases, default, .. } => {
            for case in cases.values() {
                validate_emit_batch_layout_consistency(case, value_contracts, outputs, errors);
            }
            if let Some(default) = default {
                validate_emit_batch_layout_consistency(default, value_contracts, outputs, errors);
            }
        }
        WorkflowNode::Emit { output, value, .. } => {
            let Some(contract) = value_contracts.get(value) else {
                return;
            };
            let layout = contract.batch_layout.clone();
            if let Some(previous) = outputs.insert(output.clone(), layout.clone())
                && previous != layout
            {
                errors.push(format!(
                    "pipeline.workflow output '{output}' mixes batch layouts across emits; every \
                     emit for one output must agree so the runtime can associate result rows with \
                     requests"
                ));
            }
        }
        WorkflowNode::Invoke { .. }
        | WorkflowNode::Transfer { .. }
        | WorkflowNode::ExecutionIsland { .. } => {}
    }
}

/// Every row-scoped value a serving workflow produces must carry a derivable
/// row axis. Row identities are never serialized, so the declared batch layout
/// is the only thing that lets a runtime compact, split, or drop result rows.
pub(super) fn validate_compaction_derivability(
    node: &WorkflowNode,
    workflow: &WorkflowSpec,
    value_contracts: &BTreeMap<String, crate::schema::TensorContract>,
    path: &str,
    errors: &mut Vec<String>,
) {
    match node {
        WorkflowNode::Sequence { nodes } => {
            for (index, node) in nodes.iter().enumerate() {
                validate_compaction_derivability(
                    node,
                    workflow,
                    value_contracts,
                    &format!("{path}[{index}]"),
                    errors,
                );
            }
        }
        WorkflowNode::Loop { setup, body, .. } => {
            validate_compaction_derivability(
                setup,
                workflow,
                value_contracts,
                &format!("{path}.setup"),
                errors,
            );
            validate_compaction_derivability(
                body,
                workflow,
                value_contracts,
                &format!("{path}.body"),
                errors,
            );
        }
        WorkflowNode::Branch { cases, default, .. } => {
            for (case, node) in cases {
                validate_compaction_derivability(
                    node,
                    workflow,
                    value_contracts,
                    &format!("{path}.cases.{case}"),
                    errors,
                );
            }
            if let Some(default) = default {
                validate_compaction_derivability(
                    default,
                    workflow,
                    value_contracts,
                    &format!("{path}.default"),
                    errors,
                );
            }
        }
        WorkflowNode::Emit {
            value,
            output,
            valid_length,
            when,
            ..
        } => {
            let Some(declared) = workflow.outputs.get(output) else {
                return;
            };
            // A per-row valid_length or guard makes the emission ragged:
            // different rows contribute different amounts, so the result cannot
            // be one dense tensor. That is exactly the case a runtime must split
            // into per-request rows, and it can only do so from a declared row
            // axis, since row identities are no longer serialized. This is
            // checked from the declared output alone, so an emit whose value
            // contract could not be inferred cannot slip past it.
            if (valid_length.is_some() || when.is_some())
                && declared.contract.batch_layout.request_axis().is_none()
            {
                errors.push(format!(
                    "{path} emits '{value}' into output '{output}' with a per-row valid_length or \
                     guard, but '{output}' does not declare request_aligned; ragged emission needs \
                     a declared row axis so the runtime can associate result rows with requests"
                ));
            }
            validate_emit_length_authority(
                path,
                value,
                output,
                valid_length.as_deref(),
                declared,
                errors,
            );
            validate_packed_emit_companions(path, value, output, declared, workflow, errors);
            validate_padded_emit_companions(path, value, output, declared, workflow, errors);
            let Some(contract) = value_contracts.get(value) else {
                return;
            };
            if declared.contract.batch_layout != contract.batch_layout {
                errors.push(format!(
                    "{path} emits '{value}' into output '{output}' with a different batch_layout; \
                     the emitted value and the declared output must agree"
                ));
            }
            // The carve-out is deliberately narrow: a `shared` emitted value is
            // admitted only when it is one of the int64 vectors some other
            // emitted value's contract names as the description of its own shape
            // — an ownership offsets or owner map, or the valid_lengths of a
            // padded dimension — and only at the rank that naming requires of
            // it. The claiming output must also be written by some step: a
            // declaration nothing writes cannot confer the carve-out, or a
            // padded output declared and never emitted would admit any vector
            // beside it. So this is decided from the workflow's own
            // declarations — its outputs and its steps — with no runtime
            // information, which is what makes it affordable at load.
            // Anything else `shared` and rank > 0 is still a per-request result
            // with no way back to a request.
            let expectations = output_companions(workflow);
            let claimed = expectations.get(output.as_str());
            let is_shape_companion = contract.dtype == "int64"
                && claimed
                    .is_some_and(|roles| roles.iter().any(|role| role.admits(contract.rank())));
            if contract.rank() > 0
                && matches!(contract.batch_layout, crate::schema::BatchLayout::Shared)
                && workflow.serving.is_some()
                && !is_shape_companion
            {
                // A value that is named as a companion but does not have a
                // companion's shape, or is named only by a declaration nothing
                // writes, gets the reason it was not admitted. The generic
                // message would tell its author to declare a row axis, which is
                // precisely what a companion must not do.
                let unwritten = claimed.map(|roles| {
                    roles
                        .iter()
                        .filter(|role| !role.claimant_emitted)
                        .map(|role| role.claimed_by)
                        .collect::<BTreeSet<_>>()
                });
                if let Some(roles) = claimed
                    && roles.iter().any(|role| role.claimant_emitted)
                {
                    let expected = roles
                        .iter()
                        .filter(|role| role.claimant_emitted)
                        .map(|role| match role.rank {
                            Some(rank) => format!("{} at rank {rank}", role.role.describe()),
                            None => role.role.describe().to_string(),
                        })
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect::<Vec<_>>()
                        .join(", ");
                    errors.push(format!(
                        "{path} emits '{value}' into output '{output}', which another emitted \
                         output names as {expected}, but it is {} at rank {}; a companion is \
                         admitted into a serving workflow only at the shape the declaration \
                         naming it requires",
                        contract.dtype,
                        contract.rank()
                    ));
                } else if let Some(unwritten) = unwritten.filter(|names| !names.is_empty()) {
                    errors.push(format!(
                        "{path} emits '{value}' into output '{output}', which only output '{}' \
                         names as a shape companion, and that output is never emitted; a \
                         companion describes a result the caller receives, so it is admitted into \
                         a serving workflow only alongside the value it describes",
                        unwritten.iter().copied().collect::<Vec<_>>().join("', '")
                    ));
                } else {
                    errors.push(format!(
                        "{path} emits per-request value '{value}' without a declared \
                         batch_layout; a serving workflow must declare request_aligned or \
                         token_packed so the runtime can associate result rows with requests"
                    ));
                }
            }
        }
        WorkflowNode::Invoke { .. }
        | WorkflowNode::Transfer { .. }
        | WorkflowNode::ExecutionIsland { .. } => {}
    }
}

/// What some declared output's contract claims about a value it names as the
/// description of its own shape.
///
/// The three companion kinds do not have the same shape, and a carve-out keyed
/// on the name alone cannot tell them apart. Offsets and owner maps are always
/// rank one: one entry per parent boundary and one per child. A validity length
/// has one entry per position of the axes *outer* to the dimension it bounds, so
/// its rank is that dimension's axis index — rank one for a padded axis 1, rank
/// two for a padded axis 2, and so on. Carrying the expectation beside the name
/// is what lets the carve-out admit each of them at its own shape instead of at
/// whichever shape happened to be written down first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) struct CompanionExpectation<'a> {
    role: CompanionRole,
    /// Rank the naming declaration requires, when the declaration determines it.
    ///
    /// `None` where the bounded value's shape does not resolve the padded
    /// dimension to an axis. That is itself an error, reported against the
    /// padding declaration; the carve-out must not add a second, misleading
    /// complaint about a rank nothing was able to compute.
    rank: Option<usize>,
    /// Output whose contract names this companion.
    claimed_by: &'a str,
    /// Whether some step actually emits that output.
    ///
    /// A declaration that is never written describes a result the caller never
    /// receives, so it cannot be the reason another value is admitted. Demanding
    /// that a companion be emitted while letting an unemitted payload confer the
    /// carve-out on it would be two answers to one question.
    claimant_emitted: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum CompanionRole {
    Offsets,
    Owner,
    ValidLengths,
}

impl CompanionRole {
    fn describe(self) -> &'static str {
        match self {
            Self::Offsets => "an ownership level's offsets",
            Self::Owner => "an ownership level's owner map",
            Self::ValidLengths => "a padded dimension's valid_lengths",
        }
    }
}

impl CompanionExpectation<'_> {
    fn admits(self, rank: usize) -> bool {
        self.claimant_emitted && self.rank.is_none_or(|expected| expected == rank)
    }
}

/// Every value a declared output's contract names as a description of its own
/// shape, with the shape that naming requires of it.
///
/// Prefix-offset and owner vectors are shared by construction. A validity
/// length is shared only when its carrier's request axis is not among the axes
/// outside the padded dimension; otherwise it is an ordinary row-scoped
/// emitted value. The carve-out matters only for the genuinely shared cases.
/// Publishing either form is what makes a packed or padded result readable.
///
/// A name can be claimed by more than one declaration — one length vector may
/// bound the same dimension of two outputs — so the expectations are collected
/// rather than overwritten, and a value satisfies the carve-out by matching any
/// one of them. Two declarations that demand different ranks of one value are a
/// contradiction, but it is `validate_padding`'s to report against the
/// declaration that is wrong, not this rule's to report as a missing row axis.
///
/// The claiming output must itself be emitted. A declared output no step writes
/// describes a result the caller never receives, so it cannot be the reason
/// another value is admitted — and the companion obligations demand that a
/// companion be emitted, so letting an unemitted payload confer the carve-out
/// would be two answers to one question. The claimant is carried so a value
/// admitted by nothing but an unwritten declaration can be told that, rather
/// than told to declare a row axis.
pub(super) fn output_companions<'a>(
    workflow: &'a WorkflowSpec,
) -> BTreeMap<&'a str, BTreeSet<CompanionExpectation<'a>>> {
    let emitted = emitted_outputs(workflow);
    let mut companions: BTreeMap<&str, BTreeSet<CompanionExpectation<'_>>> = BTreeMap::new();
    for (name, output) in &workflow.outputs {
        let contract = &output.contract;
        let claimant_emitted = emitted.contains(name.as_str());
        for (_, role, companion) in contract.batch_layout.companions() {
            let role = if role == "offsets" {
                CompanionRole::Offsets
            } else {
                CompanionRole::Owner
            };
            companions
                .entry(companion)
                .or_default()
                .insert(CompanionExpectation {
                    role,
                    rank: Some(1),
                    claimed_by: name.as_str(),
                    claimant_emitted,
                });
        }
        for entry in &contract.padding {
            companions
                .entry(entry.valid_lengths.as_str())
                .or_default()
                .insert(CompanionExpectation {
                    role: CompanionRole::ValidLengths,
                    rank: axis_of_symbol(contract, &entry.dimension),
                    claimed_by: name.as_str(),
                    claimant_emitted,
                });
        }
    }
    companions
}

/// A padded output has one account of its raggedness, and it is the declared one.
///
/// An emit's `valid_length` truncates what the step writes: it is a step-local
/// instruction, invisible in the output contract, and the caller never receives
/// it. A `padding` entry is the opposite — part of the contract the caller reads,
/// naming a length vector that rule 8 requires the workflow to publish. When an
/// emit sets `valid_length` into an output that declares `padding`, the document
/// states how much of the result is real twice, in two places that nothing
/// reconciles, and only one of them reaches whoever has to decode the tensor.
///
/// Two spellings of one fact is the duplicated state RULES.md rule 10 exists to
/// prevent, and here the duplication is worse than untidy: the two can disagree,
/// and the reader that a caller depends on is the one the emit can silently
/// contradict. So the declared `padding` is authoritative and the emit does not
/// also limit its own prefix.
///
/// This needs no version scoping. `padding` is a `1.1` field, so a document that
/// can express this contradiction has already been required to declare `1.1` by
/// [`validate_schema_version`]; an older document has no way to say the thing at
/// all. It is also a rule about values a document *did* state rather than a
/// demand that it state something new, which is the half of the version split in
/// [`validate_emit_axis`] that stays unconditional at every version.
pub(super) fn validate_emit_length_authority(
    path: &str,
    value: &str,
    output: &str,
    valid_length: Option<&str>,
    declared: &crate::schema::WorkflowOutput,
    errors: &mut Vec<String>,
) {
    let Some(valid_length) = valid_length else {
        return;
    };
    if declared.contract.padding.is_empty() {
        return;
    }
    let declared_padding = declared
        .contract
        .padding
        .iter()
        .map(|entry| {
            format!(
                "'{}' on dimension '{}'",
                entry.valid_lengths, entry.dimension
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    errors.push(format!(
        "{path} emits '{value}' into output '{output}' with valid_length '{valid_length}', but \
         '{output}' declares padding whose valid_lengths {declared_padding} already says how much \
         of it is real; a padded output has one account of its raggedness and it is the declared \
         padding, which is the only one the caller receives, so drop the emit's valid_length"
    ));
}

/// A packed result is only usable by whoever receives it if the companions that
/// describe the packing come with it.
///
/// The caller of a workflow sees its declared outputs and nothing else. A packed
/// output whose offsets and owner maps are internal SSA values is a flat run of
/// items with no way to say which request any of them belongs to, which is the
/// exact failure the packed layout exists to prevent. So every level's
/// companions are declared outputs too, and the serving rule that would
/// otherwise reject them as `shared` admits them for exactly that reason.
pub(super) fn validate_packed_emit_companions(
    path: &str,
    value: &str,
    output: &str,
    declared: &crate::schema::WorkflowOutput,
    workflow: &WorkflowSpec,
    errors: &mut Vec<String>,
) {
    let emitted = emitted_outputs(workflow);
    for (level, role, companion) in declared.contract.batch_layout.companions() {
        if !workflow.outputs.contains_key(companion) {
            errors.push(format!(
                "{path} emits '{value}' into token_packed output '{output}' whose level {level} \
                 {role} '{companion}' is not itself a declared workflow output; a caller can only \
                 split a packed result with the companions that describe it, so a packed emit \
                 publishes every level of them"
            ));
            continue;
        }
        if !emitted.contains(companion) {
            errors.push(format!(
                "{path} emits '{value}' into token_packed output '{output}' whose level {level} \
                 {role} '{companion}' is declared as a workflow output but never emitted; a \
                 declared output no step writes is delivered empty, so a caller would receive the \
                 packed result and nothing to split it with"
            ));
        }
    }
}

/// A padded result is only readable by whoever receives it if the lengths that
/// say where the padding starts come with it.
///
/// This is the same obligation `validate_packed_emit_companions` states for a
/// packing, for the other way a contract describes a shape the payload does not
/// carry. A padded output whose valid_lengths is an internal SSA value hands the
/// caller a tensor with trailing entries that mean nothing and no way to know
/// how many — and the schema deliberately refuses a payload-shaped validity mask
/// as the alternative, so the length vector is the only account there is.
pub(super) fn validate_padded_emit_companions(
    path: &str,
    value: &str,
    output: &str,
    declared: &crate::schema::WorkflowOutput,
    workflow: &WorkflowSpec,
    errors: &mut Vec<String>,
) {
    let emitted = emitted_outputs(workflow);
    for entry in &declared.contract.padding {
        if !workflow.outputs.contains_key(&entry.valid_lengths) {
            errors.push(format!(
                "{path} emits '{value}' into output '{output}', which declares padding on \
                 dimension '{}' whose valid_lengths '{}' is not itself a declared workflow \
                 output; a caller can only tell a padded result's real entries from its padding \
                 with the lengths that bound them, so a padded emit publishes them",
                entry.dimension, entry.valid_lengths
            ));
            continue;
        }
        if !emitted.contains(entry.valid_lengths.as_str()) {
            errors.push(format!(
                "{path} emits '{value}' into output '{output}', which declares padding on \
                 dimension '{}' whose valid_lengths '{}' is declared as a workflow output but \
                 never emitted; a declared output no step writes is delivered empty, so a caller \
                 would receive the padded result and no account of its padding",
                entry.dimension, entry.valid_lengths
            ));
        }
    }
}

/// Outputs some step of the workflow actually writes.
///
/// Declaring an output and never emitting into it are different facts, and only
/// the second one delivers anything. A companion obligation satisfied by the
/// declaration alone would be satisfied by a package that hands its caller a
/// ragged payload and an empty vector, which is the failure the obligation
/// exists to prevent.
///
/// This is deliberately the whole workflow rather than the path the payload's
/// own emit sits on. Whether two emits reach the caller together depends on a
/// branch predicate, and this crate does not evaluate predicates, so a
/// path-sensitive rule would either reject correct packages whose companion is
/// written in a sibling branch or pretend to a precision it does not have.
/// "Somewhere" is what can be decided soundly from the declared steps, and it
/// catches the case that actually occurs: a companion declared to satisfy the
/// contract and then never produced.
pub(super) fn emitted_outputs(workflow: &WorkflowSpec) -> BTreeSet<&str> {
    fn walk<'a>(steps: &'a [crate::schema::WorkflowStep], emitted: &mut BTreeSet<&'a str>) {
        for step in steps {
            match step {
                crate::schema::WorkflowStep::Emit { output, .. } => {
                    emitted.insert(output.as_str());
                }
                crate::schema::WorkflowStep::Sequence { steps } => walk(steps, emitted),
                crate::schema::WorkflowStep::Loop { setup, steps, .. } => {
                    walk(setup, emitted);
                    walk(steps, emitted);
                }
                crate::schema::WorkflowStep::Branch { cases, default, .. } => {
                    for case in cases.values() {
                        walk(std::slice::from_ref(case), emitted);
                    }
                    if let Some(default) = default {
                        walk(std::slice::from_ref(default), emitted);
                    }
                }
                crate::schema::WorkflowStep::Invoke { .. } => {}
            }
        }
    }

    let mut emitted = BTreeSet::new();
    walk(&workflow.steps, &mut emitted);
    emitted
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_workflow_node(
    node: &WorkflowNode,
    workflow: &WorkflowSpec,
    values: &mut BTreeSet<String>,
    value_contracts: &mut BTreeMap<String, crate::schema::TensorContract>,
    effects: &mut BTreeMap<String, String>,
    effect_tokens: &mut BTreeSet<String>,
    path: &str,
    errors: &mut Vec<String>,
) {
    match node {
        WorkflowNode::Sequence { nodes } => {
            let allows_empty =
                path.ends_with(".setup") || path.ends_with(".default") || path.contains(".cases.");
            if nodes.is_empty() && !allows_empty {
                errors.push(format!("{path}.nodes must not be empty"));
            }
            for (index, node) in nodes.iter().enumerate() {
                validate_workflow_node(
                    node,
                    workflow,
                    values,
                    value_contracts,
                    effects,
                    effect_tokens,
                    &format!("{path}.nodes[{index}]"),
                    errors,
                );
            }
        }
        WorkflowNode::Invoke {
            component,
            inputs,
            outputs,
            effects: transitions,
        } => {
            let Some(declaration) = workflow.components.get(component) else {
                errors.push(format!("{path} invokes unknown component '{component}'"));
                return;
            };
            let inferred_onnx_ports = declaration.ports.inputs.is_empty()
                && declaration.ports.outputs.is_empty()
                && matches!(
                    declaration.implementation,
                    crate::schema::ComponentImplementation::Onnx { .. }
                        | crate::schema::ComponentImplementation::Graph
                );
            for (port, value) in inputs {
                if !inferred_onnx_ports && !declaration.ports.inputs.contains_key(port) {
                    errors.push(format!("{path}.inputs has unknown port '{port}'"));
                }
                require_workflow_value(value, values, &format!("{path}.inputs.{port}"), errors);
                if let (Some(source), Some(target)) = (
                    value_contracts.get(value),
                    declaration.ports.inputs.get(port),
                ) {
                    require_compatible_contracts(
                        source,
                        target,
                        &format!("{path}.inputs.{port}"),
                        errors,
                    );
                }
            }
            if !inferred_onnx_ports {
                for (port, contract) in &declaration.ports.inputs {
                    if !contract.optional && !inputs.contains_key(port) {
                        errors.push(format!("{path}.inputs is missing port '{port}'"));
                    }
                }
            }
            for (port, value) in outputs {
                if !inferred_onnx_ports && !declaration.ports.outputs.contains_key(port) {
                    errors.push(format!("{path}.outputs has unknown port '{port}'"));
                }
                define_workflow_value(value, values, &format!("{path}.outputs.{port}"), errors);
                if let Some(contract) = declaration.ports.outputs.get(port) {
                    value_contracts.insert(value.clone(), contract.clone());
                }
            }
            if !inferred_onnx_ports {
                for (port, contract) in &declaration.ports.outputs {
                    if !contract.optional && !outputs.contains_key(port) {
                        errors.push(format!("{path}.outputs is missing port '{port}'"));
                    }
                }
            }
            for effect in &declaration.effects {
                if !transitions.contains_key(effect) {
                    errors.push(format!(
                        "{path}.effects is missing declared effect '{effect}'"
                    ));
                }
            }
            for (effect, transition) in transitions {
                apply_effect_transition(
                    effect,
                    transition,
                    effects,
                    effect_tokens,
                    &format!("{path}.effects.{effect}"),
                    errors,
                );
            }
        }
        WorkflowNode::Loop {
            setup,
            body,
            continue_when,
            max_iterations,
            iteration,
            carried,
            effects: loop_effects,
            termination: _,
        } => {
            validate_workflow_node(
                setup,
                workflow,
                values,
                value_contracts,
                effects,
                effect_tokens,
                &format!("{path}.setup"),
                errors,
            );
            require_workflow_value(
                max_iterations,
                values,
                &format!("{path}.max_iterations"),
                errors,
            );
            if let Some(contract) = value_contracts.get(max_iterations) {
                validate_integer_scalar_contract(
                    contract,
                    &format!("{path}.max_iterations"),
                    errors,
                );
            }
            let mut body_values = values.clone();
            let mut body_contracts = value_contracts.clone();
            let mut body_effects = effects.clone();
            for (domain, merge) in loop_effects {
                match effects.get(domain) {
                    Some(incoming) if incoming == &merge.incoming => {}
                    Some(incoming) => errors.push(format!(
                        "{path}.effects.{domain} consumes '{}', but the incoming token is \
                         '{incoming}'",
                        merge.incoming
                    )),
                    None => errors.push(format!(
                        "{path}.effects.{domain} references undeclared effect"
                    )),
                }
                if !effect_tokens.insert(merge.body_input.clone()) {
                    errors.push(format!(
                        "{path}.effects.{domain}.body_input '{}' is already produced",
                        merge.body_input
                    ));
                }
                body_effects.insert(domain.clone(), merge.body_input.clone());
            }
            if let Some(iteration) = iteration {
                if iteration.contract.dtype != "int64"
                    || !matches!(iteration.contract.rank(), 0 | 1)
                {
                    errors.push(format!(
                        "{path}.iteration must declare int64 rank 0 or rank 1, got {} rank {}",
                        iteration.contract.dtype,
                        iteration.contract.rank()
                    ));
                }
                match iteration.contract.rank() {
                    0 if !iteration.contract.shape.is_empty() => errors.push(format!(
                        "{path}.iteration scalar contract must have an empty shape"
                    )),
                    1 if iteration.contract.shape.len() != 1 => errors.push(format!(
                        "{path}.iteration rank-one broadcast contract must have one dimension"
                    )),
                    _ => {}
                }
                define_workflow_value(
                    &iteration.value,
                    &mut body_values,
                    &format!("{path}.iteration"),
                    errors,
                );
                body_contracts.insert(iteration.value.clone(), iteration.contract.clone());
            }
            for carry in carried {
                let Some(state) = workflow.state.get(&carry.cell) else {
                    errors.push(format!(
                        "{path}.carried references unknown cell '{}'",
                        carry.cell
                    ));
                    continue;
                };
                let recurrence_values = match &state.recurrence {
                    crate::schema::ShapeRecurrence::Invariant => Vec::new(),
                    crate::schema::ShapeRecurrence::Growing { increment, max, .. } => {
                        vec![("increment", increment), ("max", max)]
                    }
                    crate::schema::ShapeRecurrence::Bounded { max, .. } => {
                        vec![("max", max)]
                    }
                };
                for (name, value) in recurrence_values {
                    let recurrence_path =
                        format!("{path}.carried.{}.recurrence.{name}", carry.cell);
                    require_workflow_value(value, values, &recurrence_path, errors);
                    if let Some(contract) = value_contracts.get(value) {
                        validate_integer_scalar_contract(contract, &recurrence_path, errors);
                    }
                }
                require_workflow_value(
                    &state.initializer,
                    values,
                    &format!("{path}.carried.initializer"),
                    errors,
                );
                if let Some(initializer_contract) = value_contracts.get(&state.initializer) {
                    require_state_contract(
                        initializer_contract,
                        &state.contract,
                        &state.recurrence,
                        false,
                        &format!("{path}.carried.initializer"),
                        errors,
                    );
                }
                require_workflow_value(
                    &carry.current,
                    values,
                    &format!("{path}.carried.current"),
                    errors,
                );
                if let Some(current_contract) = value_contracts.get(&carry.current) {
                    require_state_contract(
                        current_contract,
                        &state.contract,
                        &state.recurrence,
                        false,
                        &format!("{path}.carried.current"),
                        errors,
                    );
                }
                body_values.insert(carry.body_input.clone());
                body_contracts.insert(carry.body_input.clone(), state.contract.clone());
                apply_effect_transition(
                    &format!("state:{}", carry.cell),
                    &carry.read_effect,
                    &mut body_effects,
                    effect_tokens,
                    &format!("{path}.carried.read_effect"),
                    errors,
                );
            }
            require_workflow_value(
                continue_when,
                &body_values,
                &format!("{path}.continue_when"),
                errors,
            );
            if let Some(contract) = body_contracts.get(continue_when) {
                validate_bool_control_contract(contract, &format!("{path}.continue_when"), errors);
            }
            validate_workflow_node(
                body,
                workflow,
                &mut body_values,
                &mut body_contracts,
                &mut body_effects,
                effect_tokens,
                &format!("{path}.body"),
                errors,
            );
            for carry in carried {
                require_workflow_value(
                    &carry.body_output,
                    &body_values,
                    &format!("{path}.carried.body_output"),
                    errors,
                );
                if let (Some(next_contract), Some(state)) = (
                    body_contracts.get(&carry.body_output),
                    workflow.state.get(&carry.cell),
                ) {
                    require_state_contract(
                        next_contract,
                        &state.contract,
                        &state.recurrence,
                        true,
                        &format!("{path}.carried.body_output"),
                        errors,
                    );
                }
                apply_effect_transition(
                    &format!("state:{}", carry.cell),
                    &carry.write_effect,
                    &mut body_effects,
                    effect_tokens,
                    &format!("{path}.carried.write_effect"),
                    errors,
                );
                define_workflow_value(&carry.next, values, &format!("{path}.carried.next"), errors);
                if let Some(contract) = body_contracts.get(&carry.body_output) {
                    value_contracts.insert(carry.next.clone(), contract.clone());
                }
            }
            for (domain, merge) in loop_effects {
                if body_effects.get(domain) != Some(&merge.body_output) {
                    errors.push(format!(
                        "{path}.effects.{domain} body produces '{}', but the final body token is \
                         {:?}",
                        merge.body_output,
                        body_effects.get(domain)
                    ));
                }
                if !effect_tokens.insert(merge.produces.clone()) {
                    errors.push(format!(
                        "{path}.effects.{domain}.produces '{}' is already produced",
                        merge.produces
                    ));
                }
                effects.insert(domain.clone(), merge.produces.clone());
            }
        }
        WorkflowNode::Branch {
            predicate,
            cases,
            default,
            outputs,
            effects: merges,
        } => {
            require_workflow_value(predicate, values, &format!("{path}.predicate"), errors);
            if let Some(contract) = value_contracts.get(predicate) {
                validate_predicate_contract(contract, &format!("{path}.predicate"), errors);
            }
            if cases.is_empty() {
                errors.push(format!("{path}.cases must not be empty"));
            }
            let mut case_scopes = BTreeMap::new();
            for (case, node) in cases {
                let mut case_values = values.clone();
                let mut case_contracts = value_contracts.clone();
                let mut case_effects = effects.clone();
                let mut case_tokens = effect_tokens.clone();
                validate_workflow_node(
                    node,
                    workflow,
                    &mut case_values,
                    &mut case_contracts,
                    &mut case_effects,
                    &mut case_tokens,
                    &format!("{path}.cases.{case}"),
                    errors,
                );
                case_scopes.insert(
                    case.clone(),
                    (case_values, case_contracts, case_effects, case_tokens),
                );
            }
            let default_scope = if let Some(default) = default {
                let mut default_values = values.clone();
                let mut default_contracts = value_contracts.clone();
                let mut default_effects = effects.clone();
                let mut default_tokens = effect_tokens.clone();
                validate_workflow_node(
                    default,
                    workflow,
                    &mut default_values,
                    &mut default_contracts,
                    &mut default_effects,
                    &mut default_tokens,
                    &format!("{path}.default"),
                    errors,
                );
                Some((
                    default_values,
                    default_contracts,
                    default_effects,
                    default_tokens,
                ))
            } else {
                None
            };

            for (case, node) in cases {
                for (cell, source) in workflow_state_results(node) {
                    if workflow.state.get(&cell).is_some_and(|state| {
                        state.scope == crate::schema::WorkflowStateScope::Session
                    }) && !outputs
                        .values()
                        .any(|phi| phi.cases.get(case) == Some(&source))
                    {
                        errors.push(format!(
                            "{path}.cases.{case} updates session state '{cell}' to '{source}' \
                             without exporting it through a branch output"
                        ));
                    }
                }
            }
            if let Some(default) = default {
                for (cell, source) in workflow_state_results(default) {
                    if workflow.state.get(&cell).is_some_and(|state| {
                        state.scope == crate::schema::WorkflowStateScope::Session
                    }) && !outputs
                        .values()
                        .any(|phi| phi.default.as_ref() == Some(&source))
                    {
                        errors.push(format!(
                            "{path}.default updates session state '{cell}' to '{source}' \
                             without exporting it through a branch output"
                        ));
                    }
                }
            }

            for (output, phi) in outputs {
                for case in cases.keys() {
                    if !phi.cases.contains_key(case) {
                        errors.push(format!(
                            "{path}.outputs.{output} has no value for case '{case}'"
                        ));
                    }
                }
                for case in phi.cases.keys() {
                    if !cases.contains_key(case) {
                        errors.push(format!(
                            "{path}.outputs.{output} references unknown case '{case}'"
                        ));
                    }
                }
                if default.is_some() != phi.default.is_some() {
                    errors.push(format!(
                        "{path}.outputs.{output} must map the default branch exactly when one \
                         is declared"
                    ));
                }

                let mut contract = None;
                for (case, source) in &phi.cases {
                    let Some((case_values, case_contracts, _, _)) = case_scopes.get(case) else {
                        continue;
                    };
                    require_workflow_value(
                        source,
                        case_values,
                        &format!("{path}.outputs.{output}.cases.{case}"),
                        errors,
                    );
                    if let Some(source_contract) = case_contracts.get(source) {
                        if let Some(expected) = &contract {
                            require_compatible_contracts(
                                source_contract,
                                expected,
                                &format!("{path}.outputs.{output}.cases.{case}"),
                                errors,
                            );
                        } else {
                            contract = Some(source_contract.clone());
                        }
                    }
                }
                if let (Some(source), Some((default_values, default_contracts, _, _))) =
                    (&phi.default, &default_scope)
                {
                    require_workflow_value(
                        source,
                        default_values,
                        &format!("{path}.outputs.{output}.default"),
                        errors,
                    );
                    if let Some(source_contract) = default_contracts.get(source) {
                        if let Some(expected) = &contract {
                            require_compatible_contracts(
                                source_contract,
                                expected,
                                &format!("{path}.outputs.{output}.default"),
                                errors,
                            );
                        } else {
                            contract = Some(source_contract.clone());
                        }
                    }
                }
                define_workflow_value(output, values, &format!("{path}.outputs.{output}"), errors);
                if let Some(contract) = contract {
                    value_contracts.insert(output.clone(), contract);
                }
            }

            for (effect_name, merge) in merges {
                match effects.get(effect_name) {
                    Some(incoming) if incoming == &merge.incoming => {}
                    Some(incoming) => errors.push(format!(
                        "{path}.effects.{effect_name} consumes '{}', but the incoming token is \
                         '{incoming}'",
                        merge.incoming
                    )),
                    None => errors.push(format!(
                        "{path}.effects.{effect_name} references undeclared effect"
                    )),
                }
                for case in cases.keys() {
                    if !merge.cases.contains_key(case) {
                        errors.push(format!(
                            "{path}.effects.{effect_name} has no successor for case '{case}'"
                        ));
                    }
                }
                for case in merge.cases.keys() {
                    if !cases.contains_key(case) {
                        errors.push(format!(
                            "{path}.effects.{effect_name} references unknown case '{case}'"
                        ));
                    }
                }
                if default.is_some() != merge.default.is_some() {
                    errors.push(format!(
                        "{path}.effects.{effect_name} must map the default branch exactly when \
                         one is declared"
                    ));
                }
                for (case, successor) in &merge.cases {
                    if let Some((_, _, case_effects, _)) = case_scopes.get(case)
                        && case_effects.get(effect_name) != Some(successor)
                    {
                        errors.push(format!(
                            "{path}.effects.{effect_name}.cases.{case} declares successor \
                             '{successor}', but the case produces {:?}",
                            case_effects.get(effect_name)
                        ));
                    }
                }
                if let (Some(successor), Some((_, _, default_effects, _))) =
                    (&merge.default, &default_scope)
                    && default_effects.get(effect_name) != Some(successor)
                {
                    errors.push(format!(
                        "{path}.effects.{effect_name}.default declares successor \
                         '{successor}', but the default produces {:?}",
                        default_effects.get(effect_name)
                    ));
                }
                if merge.cases.values().any(|token| token == &merge.produces)
                    || merge.default.as_ref() == Some(&merge.produces)
                    || case_scopes
                        .values()
                        .any(|(_, _, _, tokens)| tokens.contains(&merge.produces))
                    || default_scope
                        .as_ref()
                        .is_some_and(|(_, _, _, tokens)| tokens.contains(&merge.produces))
                {
                    errors.push(format!(
                        "{path}.effects.{effect_name} joined successor '{}' must be distinct \
                         from every case-local successor",
                        merge.produces
                    ));
                }
                if !effect_tokens.insert(merge.produces.clone()) {
                    errors.push(format!(
                        "{path}.effects.{effect_name} produces duplicate effect token '{}'",
                        merge.produces
                    ));
                }
                effects.insert(effect_name.clone(), merge.produces.clone());
            }

            for (case, (_, _, case_effects, _)) in &case_scopes {
                for (effect_name, successor) in case_effects {
                    if effects.get(effect_name) != Some(successor)
                        && !merges.contains_key(effect_name)
                    {
                        errors.push(format!(
                            "{path}.cases.{case} changes effect '{effect_name}' without an \
                             explicit branch merge"
                        ));
                    }
                }
            }
            if let Some((_, _, default_effects, _)) = &default_scope {
                for (effect_name, successor) in default_effects {
                    if effects.get(effect_name) != Some(successor)
                        && !merges.contains_key(effect_name)
                    {
                        errors.push(format!(
                            "{path}.default changes effect '{effect_name}' without an explicit \
                             branch merge"
                        ));
                    }
                }
            }
        }
        WorkflowNode::Emit {
            value,
            when,
            valid_length,
            output,
            mode,
            axis,
            effect_name,
            effect,
            ..
        } => {
            let carries_payload = matches!(
                mode,
                crate::schema::WorkflowEmitMode::Replace
                    | crate::schema::WorkflowEmitMode::Append
                    | crate::schema::WorkflowEmitMode::Event
            );
            if carries_payload {
                require_workflow_value(value, values, &format!("{path}.value"), errors);
                validate_emit_axis(
                    value_contracts.get(value),
                    mode,
                    *axis,
                    valid_length.is_some(),
                    path,
                    errors,
                );
            } else if !value.is_empty() {
                errors.push(format!(
                    "{path}.value names '{value}', but {mode:?} carries no payload; remove \
                     `value` from this control publication"
                ));
            }
            if let Some(when) = when {
                require_workflow_value(when, values, &format!("{path}.when"), errors);
                if let Some(contract) = value_contracts.get(when) {
                    validate_bool_control_contract(contract, &format!("{path}.when"), errors);
                }
            }
            if let Some(valid_length) = valid_length {
                require_workflow_value(
                    valid_length,
                    values,
                    &format!("{path}.valid_length"),
                    errors,
                );
                if let Some(contract) = value_contracts.get(valid_length) {
                    validate_integer_control_contract(
                        contract,
                        &format!("{path}.valid_length"),
                        errors,
                    );
                }
            }
            // A row-wise guard or prefix length only has meaning when the
            // emitted value declares a request-aligned axis, because that is
            // what the runtime uses to associate result rows with requests.
            let emitted_request_axis = value_contracts
                .get(value)
                .and_then(|contract| contract.batch_layout.request_axis());
            if emitted_request_axis.is_none() {
                for (field, control) in [
                    ("when", when.as_ref()),
                    ("valid_length", valid_length.as_ref()),
                ] {
                    let Some(contract) = control.and_then(|name| value_contracts.get(name)) else {
                        continue;
                    };
                    let singleton = contract.rank() == 0
                        || (contract.rank() == 1
                            && matches!(
                                contract.shape.first(),
                                Some(crate::schema::TensorDimension::Fixed(1))
                            ));
                    if !singleton {
                        errors.push(format!(
                            "{path}.{field} is row-wise but {path}.value declares no \
                             request_aligned batch_layout"
                        ));
                    }
                }
            }
            if !workflow.outputs.contains_key(output) {
                errors.push(format!("{path} emits undeclared output '{output}'"));
            } else if carries_payload
                && let (Some(value_contract), Some(output_contract)) = (
                    value_contracts.get(value),
                    workflow.outputs.get(output).map(|output| &output.contract),
                )
            {
                if valid_length.is_some() {
                    require_emit_prefix_contracts(
                        value_contract,
                        output_contract,
                        &format!("{path}.output"),
                        errors,
                    );
                } else {
                    require_compatible_contracts(
                        value_contract,
                        output_contract,
                        &format!("{path}.output"),
                        errors,
                    );
                }
            }
            apply_effect_transition(
                effect_name,
                effect,
                effects,
                effect_tokens,
                &format!("{path}.effect"),
                errors,
            );
        }
        WorkflowNode::Transfer { input, output, .. } => {
            require_workflow_value(input, values, &format!("{path}.input"), errors);
            define_workflow_value(output, values, &format!("{path}.output"), errors);
            if let Some(contract) = value_contracts.get(input).cloned() {
                value_contracts.insert(output.clone(), contract);
            }
        }
        WorkflowNode::ExecutionIsland { .. } => {}
    }
}

/// An incremental emit grows one axis of the output, and which axis that is has
/// to be knowable from the document.
///
/// The default - the final axis - is right for a token sequence and wrong for
/// anything whose growth axis sits inside the shape. A rank-four or deeper value
/// is the shape a media tensor takes, `[batch, channels, frames, height, width]`
/// or `[batch, frames, height, width]`, where the final axis is a spatial extent
/// that must never be concatenated. Rather than guess which of several plausible
/// axes was meant, such an emit names it.
///
/// Naming it is a requirement of the version that introduced video, not a
/// retroactive judgement on the documents written before it. A diffusion package
/// that appends latents along a rank-four final axis is correct and always was:
/// the default is what it meant, and it had no way to say so explicitly because
/// nothing asked. Refusing it now would be this crate deciding that shipped
/// packages became invalid the day a video model was added. So the demand starts
/// at [`BATCHING_SCHEMA_VERSION`](crate::version::BATCHING_SCHEMA_VERSION) —
/// which is also the first version in which the ambiguity is real, since a
/// rank-four media tensor is what that version introduced — and an older
/// document keeps the final-axis default it was written against. An explicitly
/// named axis is checked against the rank at every version.
///
/// The general shape of that split is worth stating, because the two halves look
/// alike in a validator and are opposites in effect: a version may gate what a
/// document must *say*, but it never gates what a document may say *wrongly*. A
/// demand to state intent explicitly starts at the version that made the default
/// ambiguous, because a document written earlier meant the default it was
/// written against. Range checks, well-formedness, and every rule about a value
/// a document did state stay unconditional at every version, because relaxing
/// those would let an older spelling assert something false rather than merely
/// leave something unsaid.
pub(super) fn validate_emit_axis(
    contract: Option<&crate::schema::TensorContract>,
    mode: &crate::schema::WorkflowEmitMode,
    axis: Option<usize>,
    length_limited: bool,
    path: &str,
    errors: &mut Vec<String>,
) {
    let Some(contract) = contract else {
        return;
    };
    if let Some(axis) = axis {
        if axis >= contract.rank() {
            errors.push(format!(
                "{path}.axis is {axis}, outside the rank {} of value it emits",
                contract.rank()
            ));
        }
        return;
    }
    let incremental = matches!(mode, crate::schema::WorkflowEmitMode::Append) || length_limited;
    if incremental && contract.rank() >= 4 {
        errors.push(format!(
            "{path} grows a rank-{} output but names no axis; the default final axis is a \
             spatial extent for a value of this rank, so the axis it grows along must be stated",
            contract.rank()
        ));
    }
}

pub(super) fn validate_integer_scalar_contract(
    contract: &crate::schema::TensorContract,
    path: &str,
    errors: &mut Vec<String>,
) {
    if !matches!(
        contract.dtype.as_str(),
        "int8" | "int16" | "int32" | "int64" | "uint8" | "uint16" | "uint32" | "uint64"
    ) {
        errors.push(format!("{path} must have an integer dtype"));
    }
    match contract.rank() {
        0 => {}
        1 => {
            if !matches!(
                contract.shape.as_slice(),
                [crate::schema::TensorDimension::Fixed(1)]
            ) {
                errors.push(format!(
                    "{path} rank-one control contract must have static shape [1]"
                ));
            }
        }
        _ => errors.push(format!("{path} must be a scalar or rank-one tensor")),
    }
}

/// Check that a state group's declared update discipline is self-consistent.
///
/// An `indexed_scatter` group is a rectangular buffer whose valid region is a
/// declared prefix rather than its shape. Every fact that makes that region
/// derivable has to be present, or the runtime is left guessing where a row
/// ends — and a guess here is silent corruption, not a failed load.
/// Check one map of scatter control ports against the components it names.
///
/// Destinations and lengths are both rank-1 integer vectors bound to ordinary
/// inputs, so a typo in either produces a graph that loads and then writes to
/// the wrong place. The only defense is checking the name against the component
/// that is supposed to have it.
pub(super) fn validate_scatter_control_ports(
    group_name: &str,
    role: &str,
    bindings: &std::collections::BTreeMap<String, String>,
    workflow: &crate::schema::WorkflowSpec,
    errors: &mut Vec<String>,
) {
    for (component_name, port) in bindings {
        match workflow.components.get(component_name) {
            Some(component) => {
                // A component that declares no ports at all has them inferred
                // from its artifact, so there is nothing here to check against.
                let inferred_ports = component.ports.inputs.is_empty()
                    && component.ports.outputs.is_empty()
                    && matches!(
                        component.implementation,
                        crate::schema::ComponentImplementation::Onnx { .. }
                            | crate::schema::ComponentImplementation::Graph
                    );
                if !inferred_ports && !component.ports.inputs.contains_key(port) {
                    errors.push(format!(
                        "state service group '{group_name}' component '{component_name}' \
                         {role} port '{port}' is not a declared port"
                    ));
                }
            }
            None => errors.push(format!(
                "state service group '{group_name}' binds {role} to unknown component \
                 '{component_name}'"
            )),
        }
    }
}

pub(super) fn validate_state_group_properties(
    group_name: &str,
    group: &crate::schema::StateGroupContract,
    workflow: &crate::schema::WorkflowSpec,
    errors: &mut Vec<String>,
) {
    use crate::schema::{
        CompressedRecordFormat, CompressionRecurrence, StateGroupProperties, StateKind,
        StatePortRole, StateUpdate,
    };

    match (group.kind, group.properties.as_ref()) {
        (
            StateKind::CompressedAttention,
            Some(StateGroupProperties::CompressedAttention {
                record_format,
                recurrence,
                ..
            }),
        ) => {
            if *record_format == CompressedRecordFormat::Fp4E2m1Block32 {
                errors.push(format!(
                    "state service group '{group_name}' declares fp4_e2m1_block32 as its \
                     compressed-KV record format; FP4 is reserved for index_key records"
                ));
            }
            if *recurrence == CompressionRecurrence::MultiTokenPrediction {
                errors.push(format!(
                    "state service group '{group_name}' declares multi_token_prediction \
                     compression recurrence, which this contract does not define"
                ));
            }
            let update = group.update.as_ref().unwrap_or(&StateUpdate::Append);
            for (component, aliases) in &group.ports {
                for (cell, alias) in aliases {
                    let Some(role) = alias.role else {
                        errors.push(format!(
                            "compressed-attention state group '{group_name}' component \
                             '{component}' cell '{cell}' must declare a typed state role"
                        ));
                        continue;
                    };
                    let role_matches_update = match update {
                        StateUpdate::Append => {
                            matches!(role, StatePortRole::CompressedKv | StatePortRole::IndexKey)
                        }
                        StateUpdate::Replace => matches!(
                            role,
                            StatePortRole::CompressionCarry | StatePortRole::IndexCarry
                        ),
                        StateUpdate::IndexedScatter { .. } => false,
                    };
                    if !role_matches_update {
                        errors.push(format!(
                            "compressed-attention state group '{group_name}' cell '{cell}' role \
                             '{role:?}' is incompatible with update '{update:?}'; record roles \
                             append and carry roles replace"
                        ));
                    }
                    if alias.layer.is_none() {
                        errors.push(format!(
                            "compressed-attention state group '{group_name}' cell '{cell}' must \
                             declare its layer index"
                        ));
                    }
                    if let Some(state) = workflow.state.get(cell) {
                        let rank = state.contract.rank();
                        let batch_axis = state.contract.batch_layout.request_axis();
                        if rank == 0 {
                            errors.push(format!(
                                "compressed-attention state group '{group_name}' cell '{cell}' is \
                                 scalar rank 0 and cannot carry row-scoped state; declare a \
                                 request-aligned rank-1-or-higher tensor, or keep the scalar \
                                 outside state_service"
                            ));
                        }
                        if batch_axis.is_some_and(|axis| axis >= rank) {
                            errors.push(format!(
                                "compressed-attention state group '{group_name}' cell '{cell}' \
                                 declares batch axis {batch_axis:?} outside rank {rank}"
                            ));
                        }
                        if matches!(update, StateUpdate::Append)
                            && batch_axis == group.sequence_axis
                        {
                            errors.push(format!(
                                "compressed-attention state group '{group_name}' cell '{cell}' \
                                 uses axis {batch_axis:?} for both request batch and record \
                                 sequence; the axes must be distinct"
                            ));
                        }
                    }
                }
            }
        }
        (
            StateKind::SlidingAttention,
            Some(StateGroupProperties::SlidingAttention {
                window_size,
                sink_tokens,
            }),
        ) => {
            if *sink_tokens >= window_size.get() {
                errors.push(format!(
                    "sliding-attention state group '{group_name}' declares sink_tokens \
                     ({sink_tokens}) >= window_size ({window_size}); sink_tokens must be \
                     strictly smaller than window_size"
                ));
            }
        }
        (_, Some(StateGroupProperties::Extension { .. })) => {
            // Syntactic identity/version validation and extension admission are
            // enforced uniformly by `validate_extensions_and_admission`.
        }
        (StateKind::CompressedAttention, None) => errors.push(format!(
            "state service group '{group_name}' has kind compressed_attention but declares no \
             compressed_attention properties"
        )),
        (kind, Some(properties)) => errors.push(format!(
            "state service group '{group_name}' declares incompatible properties {properties:?} \
             for kind '{kind:?}'"
        )),
        _ => {}
    }
}

pub(super) fn validate_compressed_attention_layers(
    state_service: &crate::schema::StateServiceContract,
    errors: &mut Vec<String>,
) {
    use crate::schema::{
        CompressionRatio, StateGroupProperties, StateKind, StatePortAccess, StatePortRole,
    };

    type Properties = (
        CompressionRatio,
        crate::schema::CompressedRecordFormat,
        bool,
        crate::schema::CompressionRecurrence,
    );
    type LayerEntry = (Option<Properties>, BTreeMap<StatePortRole, String>);
    let mut layers: BTreeMap<(String, usize), LayerEntry> = BTreeMap::new();

    for (group_name, group) in &state_service.groups {
        if group.kind != StateKind::CompressedAttention {
            continue;
        }
        let properties = group.properties.as_ref().and_then(|props| match props {
            StateGroupProperties::CompressedAttention {
                ratio,
                record_format,
                indexed,
                recurrence,
            } => Some((*ratio, *record_format, *indexed, *recurrence)),
            _ => None,
        });
        for (component, aliases) in &group.ports {
            let mut group_layers: BTreeMap<usize, Vec<(StatePortRole, String)>> = BTreeMap::new();
            for (cell, alias) in aliases {
                if alias.access != StatePortAccess::ReadWrite {
                    continue;
                }
                let (Some(layer), Some(role)) = (alias.layer, alias.role) else {
                    continue;
                };
                group_layers
                    .entry(layer)
                    .or_default()
                    .push((role, cell.clone()));
            }
            for (layer, group_roles) in group_layers {
                let entry = layers
                    .entry((component.clone(), layer))
                    .or_insert_with(|| (properties, BTreeMap::new()));
                if entry.0 != properties {
                    errors.push(format!(
                        "compressed-attention layer {layer} for component '{component}' has \
                         contradictory properties across state groups (including '{group_name}')"
                    ));
                }
                for (role, cell) in group_roles {
                    if let Some(previous) = entry.1.insert(role, cell.clone()) {
                        errors.push(format!(
                            "compressed-attention layer {layer} for component '{component}' \
                             declares role '{role:?}' more than once ('{previous}' and '{cell}')"
                        ));
                    }
                }
            }
        }
    }

    for ((component, layer), (properties, roles)) in layers {
        let Some((ratio, _, indexed, _)) = properties else {
            continue;
        };
        let expected: &[StatePortRole] = if indexed {
            &[
                StatePortRole::CompressedKv,
                StatePortRole::CompressionCarry,
                StatePortRole::IndexKey,
                StatePortRole::IndexCarry,
            ]
        } else {
            &[StatePortRole::CompressedKv, StatePortRole::CompressionCarry]
        };
        let missing = expected
            .iter()
            .filter(|role| !roles.contains_key(role))
            .collect::<Vec<_>>();
        let unexpected = roles
            .keys()
            .filter(|role| !expected.contains(role))
            .collect::<Vec<_>>();
        if !missing.is_empty() || !unexpected.is_empty() {
            errors.push(format!(
                "compressed-attention layer {layer} for component '{component}' with ratio \
                 '{ratio}' has incomplete roles; missing {missing:?}, unexpected {unexpected:?}"
            ));
        }
    }
}

pub(super) fn validate_state_update(
    group_name: &str,
    group: &crate::schema::StateGroupContract,
    workflow: &crate::schema::WorkflowSpec,
    errors: &mut Vec<String>,
) {
    match &group.update {
        Some(crate::schema::StateUpdate::Append)
        | Some(crate::schema::StateUpdate::IndexedScatter { .. })
            if group.sequence_axis.is_none() =>
        {
            errors.push(format!(
                "state service group '{group_name}' uses a sequence update but declares no \
                 sequence_axis"
            ));
        }
        Some(crate::schema::StateUpdate::Replace) => {
            if group.sequence_axis.is_some() {
                errors.push(format!(
                    "state service group '{group_name}' uses whole replacement but \
                     declares prefix-reuse sequence_axis"
                ));
            }
            for (cell_name, cell) in &workflow.state {
                if cell.service_group.as_deref() == Some(group_name) {
                    match &cell.recurrence {
                        crate::schema::ShapeRecurrence::Invariant
                        | crate::schema::ShapeRecurrence::Bounded { .. } => {}
                        crate::schema::ShapeRecurrence::Growing { .. } => errors.push(format!("workflow state '{cell_name}' binds replace-updated group '{group_name}'; declare invariant or bounded recurrence, not growing append semantics")),
                    }
                }
            }
        }
        _ => {}
    }

    let Some(crate::schema::StateUpdate::IndexedScatter {
        write_indices,
        capacity,
        write_indices_ports,
        kv_length_ports,
    }) = &group.update
    else {
        return;
    };

    if group.logical_lengths.is_none() {
        errors.push(format!(
            "state service group '{group_name}' declares an indexed_scatter update but no \
             logical_lengths; the valid prefix of a fixed-capacity buffer is not derivable from \
             its shape"
        ));
    }

    match workflow.state.get(write_indices) {
        Some(cell) => {
            validate_integer_control_contract(
                &cell.contract,
                &format!(
                    "state service group '{group_name}' write_indices state '{write_indices}'"
                ),
                errors,
            );
            if cell.contract.rank() != 1 {
                errors.push(format!(
                    "state service group '{group_name}' write_indices state '{write_indices}' \
                     must be rank one with one destination per row"
                ));
            }
            if cell.class != crate::schema::WorkflowStateClass::Semantic {
                errors.push(format!(
                    "state service group '{group_name}' write_indices state '{write_indices}' \
                     must be semantic: a write cursor that is not restored with its buffer would \
                     overwrite live positions"
                ));
            }
        }
        None => errors.push(format!(
            "state service group '{group_name}' references unknown write_indices state \
             '{write_indices}'"
        )),
    }

    let declared_values = workflow
        .inputs
        .keys()
        .chain(workflow.state.keys())
        .cloned()
        .collect::<BTreeSet<_>>();
    require_workflow_value(
        capacity,
        &declared_values,
        &format!("state service group '{group_name}' capacity"),
        errors,
    );
    if let Some(contract) = workflow
        .inputs
        .get(capacity)
        .map(|input| &input.contract)
        .or_else(|| workflow.state.get(capacity).map(|cell| &cell.contract))
    {
        validate_integer_scalar_contract(
            contract,
            &format!("state service group '{group_name}' capacity '{capacity}'"),
            errors,
        );
    }

    for (role, bindings) in [
        ("write_indices", write_indices_ports),
        ("kv_length", kv_length_ports),
    ] {
        validate_scatter_control_ports(group_name, role, bindings, workflow, errors);
    }

    // A component that reads this group's buffers but never receives the
    // destinations cannot be the one scattering into them, so the runtime would
    // have no way to bounds-check the writes it is about to perform.
    for component_name in group.ports.keys() {
        if !write_indices_ports.contains_key(component_name) {
            errors.push(format!(
                "state service group '{group_name}' binds component '{component_name}' to a \
                 fixed-capacity buffer but declares no write_indices port for it; destinations \
                 cannot be recovered from the step graph"
            ));
        }
        // The destinations say where the next write lands; only the length says
        // how much of the buffer is live. A group whose ports carry explicit
        // key/value roles is advertising the per-layer ABI that a direct driver
        // binds positionally, and that ABI is unbindable without the length —
        // `decoder_io()` would return no static cache at all, silently
        // downgrading the package rather than reporting a fault. Roleless
        // groups are exempt: they bound-check scatters for the engine and never
        // claim to expose the driver ABI.
        let advertises_kv_abi = group.ports.get(component_name).is_some_and(|bindings| {
            bindings.values().any(|alias| {
                matches!(
                    alias.role,
                    Some(crate::schema::StatePortRole::Key | crate::schema::StatePortRole::Value)
                )
            })
        });
        if advertises_kv_abi && !kv_length_ports.contains_key(component_name) {
            errors.push(format!(
                "state service group '{group_name}' gives component '{component_name}' \
                 key/value cache ports but declares no kv_length port for it; the valid prefix \
                 of a capacity-sized buffer is not recoverable from its shape, so the cache ABI \
                 it advertises cannot be bound"
            ));
        }
    }

    // A fixed-capacity buffer that also changes shape is a contradiction: the
    // scatter destinations are only meaningful against one constant extent.
    for (cell_name, cell) in &workflow.state {
        if cell.service_group.as_deref() != Some(group_name) {
            continue;
        }
        if cell_name == write_indices || Some(cell_name) == group.logical_lengths.as_ref() {
            continue;
        }
        if !matches!(cell.recurrence, crate::schema::ShapeRecurrence::Invariant) {
            errors.push(format!(
                "workflow state '{cell_name}' binds indexed_scatter group '{group_name}' but \
                 declares a varying shape; a scattered buffer's capacity is constant, and its \
                 length is carried by logical_lengths"
            ));
        }
    }
}

/// Layer indices must be explicit wherever a group binds several ports of the
/// same role.
///
/// Consumers build per-layer lists positionally, and the binding label is a
/// producer-chosen string whose lexicographic order is not the layer order
/// (`layer.10` sorts before `layer.2`). Two transposed caches still have
/// identical shapes and dtypes, so nothing downstream can detect the swap: the
/// model simply produces subtly wrong tokens. Roleless ports are exempt because
/// each alias carries its own input/output pair and is never placed
/// positionally.
pub(super) fn validate_state_port_layers(
    group_name: &str,
    group: &crate::schema::StateGroupContract,
    errors: &mut Vec<String>,
) {
    for (component_name, bindings) in &group.ports {
        let mut by_role: BTreeMap<crate::schema::StatePortRole, Vec<(&String, Option<usize>)>> =
            BTreeMap::new();
        for (label, alias) in bindings {
            if let Some(role) = alias.role {
                by_role.entry(role).or_default().push((label, alias.layer));
            }
        }
        for (role, aliases) in &by_role {
            if aliases.len() < 2 {
                continue;
            }
            let role = format!("{role:?}").to_lowercase();
            let missing = aliases
                .iter()
                .filter(|(_, layer)| layer.is_none())
                .map(|(label, _)| label.as_str())
                .collect::<Vec<_>>();
            if !missing.is_empty() {
                errors.push(format!(
                    "state service group '{group_name}' binds {} '{role}' ports for component \
                     '{component_name}' but {} declare no layer; per-layer buffers are paired by \
                     position and label order is not layer order",
                    aliases.len(),
                    missing.join(", ")
                ));
                continue;
            }
            let mut seen = BTreeSet::new();
            for (label, layer) in aliases {
                let Some(layer) = layer else { continue };
                if !seen.insert(*layer) {
                    errors.push(format!(
                        "state service group '{group_name}' binds '{label}' to layer {layer} for \
                         component '{component_name}', which another '{role}' port already \
                         claims; one buffer would shadow the other"
                    ));
                }
            }
        }

        let is_attention = matches!(
            group.kind,
            crate::schema::StateKind::FullAttention
                | crate::schema::StateKind::SlidingAttention
                | crate::schema::StateKind::MultiLatentAttention
                | crate::schema::StateKind::CrossAttention
        );
        let key_aliases = by_role.get(&crate::schema::StatePortRole::Key);
        let value_aliases = by_role.get(&crate::schema::StatePortRole::Value);
        if !is_attention || (key_aliases.is_none() && value_aliases.is_none()) {
            continue;
        }

        let layers = |aliases: Option<&Vec<(&String, Option<usize>)>>| {
            aliases
                .into_iter()
                .flatten()
                .map(|(_, layer)| layer.unwrap_or(0))
                .collect::<BTreeSet<_>>()
        };
        let key_layers = layers(key_aliases);
        let value_layers = layers(value_aliases);
        if key_layers != value_layers {
            let missing_values = key_layers
                .difference(&value_layers)
                .copied()
                .collect::<Vec<_>>();
            let missing_keys = value_layers
                .difference(&key_layers)
                .copied()
                .collect::<Vec<_>>();
            errors.push(format!(
                "state service group '{group_name}' component '{component_name}' must bind \
                 exactly one key and one value alias for the same attention layers; key layers \
                 are {key_layers:?}, value layers are {value_layers:?}, missing value layers \
                 are {missing_values:?}, missing key layers are {missing_keys:?}"
            ));
        }
    }
}

pub(super) fn validate_integer_control_contract(
    contract: &crate::schema::TensorContract,
    path: &str,
    errors: &mut Vec<String>,
) {
    if !is_integer_dtype(&contract.dtype) {
        errors.push(format!("{path} must have an integer dtype"));
    }
    if !matches!(contract.rank(), 0 | 1) {
        errors.push(format!("{path} must be a scalar or rank-one tensor"));
    }
}

pub(super) fn validate_bool_control_contract(
    contract: &crate::schema::TensorContract,
    path: &str,
    errors: &mut Vec<String>,
) {
    if contract.dtype != "bool" {
        errors.push(format!("{path} must have bool dtype"));
    }
    if !matches!(contract.rank(), 0 | 1) {
        errors.push(format!("{path} must be a scalar or rank-one row tensor"));
    }
}

pub(super) fn validate_predicate_contract(
    contract: &crate::schema::TensorContract,
    path: &str,
    errors: &mut Vec<String>,
) {
    if contract.dtype != "bool" && !is_integer_dtype(&contract.dtype) {
        errors.push(format!("{path} must have a bool or integer dtype"));
    }
    if !matches!(contract.rank(), 0 | 1) {
        errors.push(format!(
            "{path} must be a scalar or rank-one broadcast tensor"
        ));
    } else if contract.rank() == 1
        && !matches!(
            contract.shape.as_slice(),
            [crate::schema::TensorDimension::Fixed(1)]
        )
    {
        errors.push(format!(
            "{path} rank-one predicate contract must have static shape [1]"
        ));
    }
}

pub(super) fn validate_optional_input_guards(
    node: &WorkflowNode,
    input: &str,
    present_as: &str,
    guaranteed_present: bool,
    path: &str,
    errors: &mut Vec<String>,
) {
    let check = |value: &str, value_path: &str, errors: &mut Vec<String>| {
        if value == input && !guaranteed_present {
            errors.push(format!(
                "{value_path} reads optional input '{input}' outside the true case of its \
                     present_as predicate '{present_as}'"
            ));
        }
    };
    match node {
        WorkflowNode::Sequence { nodes } => {
            for (index, node) in nodes.iter().enumerate() {
                validate_optional_input_guards(
                    node,
                    input,
                    present_as,
                    guaranteed_present,
                    &format!("{path}.nodes[{index}]"),
                    errors,
                );
            }
        }
        WorkflowNode::Invoke {
            inputs: invoke_inputs,
            ..
        } => {
            for (port, value) in invoke_inputs {
                check(value, &format!("{path}.inputs.{port}"), errors);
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
            check(continue_when, &format!("{path}.continue_when"), errors);
            check(max_iterations, &format!("{path}.max_iterations"), errors);
            for (index, carry) in carried.iter().enumerate() {
                check(
                    &carry.current,
                    &format!("{path}.carried[{index}].current"),
                    errors,
                );
                check(
                    &carry.body_output,
                    &format!("{path}.carried[{index}].body_output"),
                    errors,
                );
            }
            validate_optional_input_guards(
                setup,
                input,
                present_as,
                guaranteed_present,
                &format!("{path}.setup"),
                errors,
            );
            validate_optional_input_guards(
                body,
                input,
                present_as,
                guaranteed_present,
                &format!("{path}.body"),
                errors,
            );
        }
        WorkflowNode::Branch {
            predicate,
            cases,
            default,
            outputs,
            ..
        } => {
            check(predicate, &format!("{path}.predicate"), errors);
            for (case, node) in cases {
                let case_present =
                    guaranteed_present || (predicate == present_as && case == "true");
                validate_optional_input_guards(
                    node,
                    input,
                    present_as,
                    case_present,
                    &format!("{path}.cases.{case}"),
                    errors,
                );
            }
            if let Some(default) = default {
                validate_optional_input_guards(
                    default,
                    input,
                    present_as,
                    guaranteed_present,
                    &format!("{path}.default"),
                    errors,
                );
            }
            for (output, phi) in outputs {
                for (case, value) in &phi.cases {
                    let case_present =
                        guaranteed_present || (predicate == present_as && case == "true");
                    if value == input && !case_present {
                        errors.push(format!(
                            "{path}.outputs.{output}.cases.{case} reads optional input '{input}' \
                                 outside its presence branch"
                        ));
                    }
                }
                if let Some(value) = &phi.default {
                    check(value, &format!("{path}.outputs.{output}.default"), errors);
                }
            }
        }
        WorkflowNode::Emit {
            value,
            when,
            valid_length,
            ..
        } => {
            check(value, &format!("{path}.value"), errors);
            if let Some(when) = when {
                check(when, &format!("{path}.when"), errors);
            }
            if let Some(valid_length) = valid_length {
                check(valid_length, &format!("{path}.valid_length"), errors);
            }
        }
        WorkflowNode::Transfer {
            input: transfer_input,
            ..
        } => check(transfer_input, &format!("{path}.input"), errors),
        WorkflowNode::ExecutionIsland { .. } => {}
    }
}

pub(super) fn require_emit_prefix_contracts(
    actual: &crate::schema::TensorContract,
    declared: &crate::schema::TensorContract,
    path: &str,
    errors: &mut Vec<String>,
) {
    if actual.rank() == 0 || declared.rank() == 0 {
        errors.push(format!(
            "{path} valid_length requires emitted value and output contracts with rank >= 1"
        ));
        return;
    }
    if actual.dtype != declared.dtype || actual.rank() != declared.rank() {
        errors.push(format!(
            "{path} has incompatible dtype or rank for prefix emission"
        ));
        return;
    }
    let prefix_axis = actual.rank().saturating_sub(1);
    for (axis, (actual, declared)) in actual.shape.iter().zip(&declared.shape).enumerate() {
        if axis != prefix_axis
            && matches!(
                (actual, declared),
                (
                    crate::schema::TensorDimension::Fixed(_),
                    crate::schema::TensorDimension::Fixed(_)
                )
            )
            && actual != declared
        {
            errors.push(format!(
                "{path} has incompatible fixed dimension at axis {axis}"
            ));
        }
    }
}

pub(super) fn require_workflow_value(
    value: &str,
    values: &BTreeSet<String>,
    path: &str,
    errors: &mut Vec<String>,
) {
    if !values.contains(value) {
        errors.push(format!(
            "{path} references value '{value}' before definition"
        ));
    }
}

pub(super) fn define_workflow_value(
    value: &str,
    values: &mut BTreeSet<String>,
    path: &str,
    errors: &mut Vec<String>,
) {
    if !values.insert(value.to_string()) {
        errors.push(format!("{path} redefines SSA value '{value}'"));
    }
}

pub(super) fn require_compatible_contracts(
    source: &crate::schema::TensorContract,
    target: &crate::schema::TensorContract,
    path: &str,
    errors: &mut Vec<String>,
) {
    fn normalize_dtype(dtype: &str) -> &str {
        match dtype {
            "fp32" => "float32",
            "fp16" => "float16",
            "bf16" => "bfloat16",
            other => other,
        }
    }
    if normalize_dtype(&source.dtype) != normalize_dtype(&target.dtype)
        || source.rank() != target.rank()
    {
        errors.push(format!(
            "{path} has incompatible tensor contracts: {} rank {} -> {} rank {}",
            source.dtype,
            source.rank(),
            target.dtype,
            target.rank()
        ));
        return;
    }
    for (axis, (source, target)) in source.shape.iter().zip(&target.shape).enumerate() {
        if !dimensions_compatible(source, target) {
            errors.push(format!(
                "{path} has incompatible dimensions at axis {axis}: {} -> {}",
                describe_dimension(source),
                describe_dimension(target)
            ));
        }
    }
}

pub(super) fn require_state_contract(
    actual: &crate::schema::TensorContract,
    declared: &crate::schema::TensorContract,
    recurrence: &crate::schema::ShapeRecurrence,
    next: bool,
    path: &str,
    errors: &mut Vec<String>,
) {
    fn normalize_dtype(dtype: &str) -> &str {
        match dtype {
            "fp32" => "float32",
            "fp16" => "float16",
            "bf16" => "bfloat16",
            other => other,
        }
    }
    if normalize_dtype(&actual.dtype) != normalize_dtype(&declared.dtype)
        || actual.rank() != declared.rank()
    {
        errors.push(format!(
            "{path} is incompatible with state contract {} rank {}",
            declared.dtype,
            declared.rank()
        ));
        return;
    }
    let dynamic_axis = match recurrence {
        crate::schema::ShapeRecurrence::Growing { axis, .. } if next => Some(*axis),
        crate::schema::ShapeRecurrence::Bounded { axis, .. } => Some(*axis),
        _ => None,
    };
    for (axis, (actual, declared)) in actual.shape.iter().zip(&declared.shape).enumerate() {
        if Some(axis) != dynamic_axis && !dimensions_compatible(actual, declared) {
            errors.push(format!(
                "{path} has incompatible state dimension at axis {axis}"
            ));
        }
    }
}

pub(super) fn apply_effect_transition(
    effect: &str,
    transition: &crate::schema::EffectTransition,
    effects: &mut BTreeMap<String, String>,
    tokens: &mut BTreeSet<String>,
    path: &str,
    errors: &mut Vec<String>,
) {
    match effects.get(effect) {
        Some(current) if current == &transition.consumes => {}
        Some(current) => errors.push(format!(
            "{path} consumes effect token '{}', but current token is '{current}'",
            transition.consumes
        )),
        None => errors.push(format!("{path} references undeclared effect '{effect}'")),
    }
    if !tokens.insert(transition.produces.clone()) {
        errors.push(format!(
            "{path} produces duplicate effect token '{}'",
            transition.produces
        ));
    }
    effects.insert(effect.to_string(), transition.produces.clone());
}

#[cfg(test)]
mod prompt_template_validation_tests {
    #[test]
    fn workflow_input_prompt_template_validates_role_and_nonempty() {
        let mut metadata: crate::InferenceMetadata = serde_yaml::from_str(
            r#"
schema_version: v1.0
pipeline:
  workflow:
    manifest: {}
    inputs:
      prompt_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
        prompt_template: "Prompt: {{ prompt }}"
      seed:
        contract: { dtype: int64, shape: [1] }
        role: { kind: runtime, version: "1.0", role: seed }
        source: { kind: request }
    outputs:
      out:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tokens
        stage: pre_adapter
    components: {}
    steps:
      - kind: emit
        value: prompt_ids
        output: out
        mode: replace
"#,
        )
        .expect("parse workflow with prompt_template");
        assert_eq!(crate::validate_metadata(&metadata), Ok(()));

        metadata
            .pipeline
            .as_mut()
            .unwrap()
            .workflow
            .inputs
            .get_mut("prompt_ids")
            .unwrap()
            .prompt_template = Some("   ".to_string());
        let err = crate::validate_metadata(&metadata).unwrap_err().join("; ");
        assert!(err.contains("empty prompt_template"), "{err}");

        metadata
            .pipeline
            .as_mut()
            .unwrap()
            .workflow
            .inputs
            .get_mut("prompt_ids")
            .unwrap()
            .prompt_template = None;
        metadata
            .pipeline
            .as_mut()
            .unwrap()
            .workflow
            .inputs
            .get_mut("seed")
            .unwrap()
            .prompt_template = Some("{{ prompt }}".to_string());
        let err = crate::validate_metadata(&metadata).unwrap_err().join("; ");
        assert!(err.contains("non-prompt role"), "{err}");
    }
}
