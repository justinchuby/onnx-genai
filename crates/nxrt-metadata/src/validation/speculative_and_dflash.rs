use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::schema::{InferenceMetadata, WorkflowSpec, WorkflowStep};

/// The SSA value some step binds to `component`'s `port`.
pub(super) fn workflow_component_port_binding<'a>(
    steps: &'a [WorkflowStep],
    component: &str,
    port: &str,
) -> Option<&'a str> {
    fn walk<'a>(step: &'a WorkflowStep, component: &str, port: &str) -> Option<&'a str> {
        match step {
            WorkflowStep::Sequence { steps } => {
                steps.iter().find_map(|step| walk(step, component, port))
            }
            WorkflowStep::Invoke {
                component: invoked,
                inputs,
                ..
            } => (invoked == component)
                .then(|| inputs.get(port).map(String::as_str))
                .flatten(),
            WorkflowStep::Loop { setup, steps, .. } => setup
                .iter()
                .chain(steps)
                .find_map(|step| walk(step, component, port)),
            WorkflowStep::Branch { cases, default, .. } => cases
                .values()
                .find_map(|step| walk(step, component, port))
                .or_else(|| {
                    default
                        .as_ref()
                        .and_then(|step| walk(step, component, port))
                }),
            WorkflowStep::Emit { .. } => None,
        }
    }
    steps.iter().find_map(|step| walk(step, component, port))
}

pub(super) fn workflow_component_output_binding<'a>(
    steps: &'a [WorkflowStep],
    component: &str,
    port: &str,
) -> Option<&'a str> {
    fn walk<'a>(step: &'a WorkflowStep, component: &str, port: &str) -> Option<&'a str> {
        match step {
            WorkflowStep::Sequence { steps } => {
                steps.iter().find_map(|step| walk(step, component, port))
            }
            WorkflowStep::Invoke {
                component: invoked,
                outputs,
                ..
            } => (invoked == component)
                .then(|| outputs.get(port).map(String::as_str))
                .flatten(),
            WorkflowStep::Loop { setup, steps, .. } => setup
                .iter()
                .chain(steps)
                .find_map(|step| walk(step, component, port)),
            WorkflowStep::Branch { cases, default, .. } => cases
                .values()
                .find_map(|step| walk(step, component, port))
                .or_else(|| {
                    default
                        .as_ref()
                        .and_then(|step| walk(step, component, port))
                }),
            WorkflowStep::Emit { .. } => None,
        }
    }
    steps.iter().find_map(|step| walk(step, component, port))
}

/// Every SSA value a step defines.
pub(super) fn workflow_step_produced_values(steps: &[WorkflowStep]) -> BTreeSet<String> {
    fn walk(step: &WorkflowStep, produced: &mut BTreeSet<String>) {
        match step {
            WorkflowStep::Sequence { steps } => steps.iter().for_each(|step| walk(step, produced)),
            WorkflowStep::Invoke { outputs, .. } => produced.extend(outputs.values().cloned()),
            WorkflowStep::Loop {
                setup,
                steps,
                iteration,
                carried,
                ..
            } => {
                produced.extend(iteration.iter().map(|value| value.value.clone()));
                produced.extend(carried.iter().map(|carry| carry.next.clone()));
                setup
                    .iter()
                    .chain(steps)
                    .for_each(|step| walk(step, produced));
            }
            WorkflowStep::Branch {
                cases,
                default,
                outputs,
                ..
            } => {
                produced.extend(outputs.keys().cloned());
                cases.values().for_each(|step| walk(step, produced));
                if let Some(default) = default {
                    walk(default, produced);
                }
            }
            WorkflowStep::Emit { output, .. } => {
                produced.insert(output.clone());
            }
        }
    }
    let mut produced = BTreeSet::new();
    steps.iter().for_each(|step| walk(step, &mut produced));
    produced
}

/// Speculative regions may only contain effects and state that can be undone to
/// the declared maximum proposal width.
///
/// This deliberately checks `speculation_safety`, never the retry class: an
/// idempotent effect can be safely retried and still be impossible to rewind.
pub(super) fn validate_speculative_recurrences(
    speculative: &crate::schema::SpeculativeContract,
    workflow: &WorkflowSpec,
    recurrent: &[crate::schema::SpeculativeRecurrenceBinding],
    profile: &str,
    errors: &mut Vec<String>,
) {
    let Some(proposer) = workflow.components.get(&speculative.proposer) else {
        return;
    };
    // Every state-service port map the proposer owns, across all groups. A
    // recurrence must resolve to a read_write alias in one of these.
    let proposer_group_aliases = workflow
        .serving
        .as_ref()
        .map(|serving| &serving.state_service.groups)
        .into_iter()
        .flat_map(|groups| groups.values())
        .filter_map(|group| group.ports.get(&speculative.proposer))
        .collect::<Vec<_>>();
    let mut states = BTreeSet::new();
    for binding in recurrent {
        if !states.insert(&binding.state) {
            errors.push(format!(
                "speculative {profile} proposal repeats recurrent state '{}'",
                binding.state
            ));
        }
        if !workflow.state.contains_key(&binding.state) {
            errors.push(format!(
                "speculative {profile} proposal references unknown recurrent state '{}'",
                binding.state
            ));
        }
        if !speculative.rollback_state.contains(&binding.state) {
            errors.push(format!(
                "speculative {profile} recurrent state '{}' must be listed in rollback_state",
                binding.state
            ));
        }
        if !proposer.ports.inputs.contains_key(&binding.input) {
            errors.push(format!(
                    "speculative {profile} recurrence input '{}' is not an input port of component '{}'",
                    binding.input, speculative.proposer
                ));
        }
        if !proposer.ports.outputs.contains_key(&binding.output) {
            errors.push(format!(
                    "speculative {profile} recurrence output '{}' is not an output port of component '{}'",
                    binding.output, speculative.proposer
                ));
        }
        // A recurrence is a genuine state transition, so it must resolve to a
        // read_write state-service alias on the proposer that advances this
        // exact cell through the same input/output ports the binding names. A
        // missing, read_only, or mismatched alias means the loop carry would
        // never be persisted between proposer invocations — reject it
        // fail-closed rather than silently dropping the recurrence.
        match proposer_group_aliases
            .iter()
            .find_map(|ports| ports.get(&binding.state))
        {
            None => errors.push(format!(
                "speculative {profile} recurrent state '{}' has no state-service alias on \
                     proposer '{}'; a recurrence must resolve through \
                     serving.state_service.groups.*.ports.{}",
                binding.state, speculative.proposer, speculative.proposer
            )),
            Some(alias) => {
                if alias.access != crate::schema::StatePortAccess::ReadWrite {
                    errors.push(format!(
                        "speculative {profile} recurrent state '{}' resolves to a read_only \
                             state-service alias on proposer '{}', but a recurrence must advance \
                             the state (read_write)",
                        binding.state, speculative.proposer
                    ));
                }
                if alias.input != binding.input {
                    errors.push(format!(
                        "speculative {profile} recurrent state '{}' binds input '{}' but its \
                             state-service alias names input '{}'",
                        binding.state, binding.input, alias.input
                    ));
                }
                match alias.output.as_deref() {
                    Some(output) if output == binding.output => {}
                    Some(output) => errors.push(format!(
                        "speculative {profile} recurrent state '{}' binds output '{}' but its \
                             state-service alias names output '{}'",
                        binding.state, binding.output, output
                    )),
                    None => errors.push(format!(
                        "speculative {profile} recurrent state '{}' binds output '{}' but its \
                             state-service alias declares no output",
                        binding.state, binding.output
                    )),
                }
            }
        }
    }
}

pub(super) fn validate_speculative_rollback(
    metadata: &InferenceMetadata,
    errors: &mut Vec<String>,
) {
    let Some(speculative) = &metadata.speculative else {
        return;
    };
    let Some(workflow) = metadata
        .pipeline
        .as_ref()
        .map(|pipeline| &pipeline.workflow)
    else {
        errors.push(
            "speculative metadata requires pipeline.workflow to declare the proposer and target"
                .to_string(),
        );
        return;
    };
    if speculative.identity != SPECULATIVE_V1.identity {
        errors.push(format!(
            "speculative.identity '{}' is not supported; this runtime implements \
             {}. Re-export the package with that canonical contract \
             instead of relying on a legacy speculator sidecar",
            speculative.identity,
            SPECULATIVE_V1.wire_name(),
        ));
    }
    if speculative.version != SPECULATIVE_V1.version {
        errors.push(format!(
            "speculative.version '{}' is not supported for identity '{}'; this runtime \
             implements {}. Upgrade the runtime or re-export the \
             package with the supported contract",
            speculative.version,
            speculative.identity,
            SPECULATIVE_V1.wire_name(),
        ));
    }
    for (role, component) in [
        ("proposer", &speculative.proposer),
        ("target", &speculative.target),
    ] {
        if !workflow.components.contains_key(component) {
            errors.push(format!(
                "speculative.{role} '{component}' is not a declared workflow component"
            ));
        }
    }
    validate_speculative_verification(workflow, speculative, errors);
    validate_speculative_bindings(workflow, speculative, errors);
    validate_speculative_shared_state_and_weights(workflow, speculative, errors);
    validate_speculative_proposal_ports(workflow, speculative, errors);
    if let crate::schema::SpeculativeProposalExecution::Chained {
        token_embedding_input,
        logits_output: _,
        recurrent: _,
        folded_carry_output: _,
        folded_carry_seed: _,
        token_embedding: _,
    } = &speculative.proposal_execution
        && let Some(proposer) = workflow.components.get(&speculative.proposer)
        && !proposer.ports.inputs.contains_key(token_embedding_input)
    {
        errors.push(format!(
            "speculative chained proposer input '{token_embedding_input}' is not an input \
             port of component '{}'",
            speculative.proposer
        ));
    }

    /// Check a cross-component output reference without relying on a port-name
    /// convention. A speculative contract uses these references for target
    /// verification, accepted paths, and rejection-sampling probabilities.
    fn validate_speculative_value_ref(
        workflow: &WorkflowSpec,
        value: &crate::schema::SpeculativeValueRef,
        expected_component: &str,
        expected_role: &str,
        field: &str,
        errors: &mut Vec<String>,
    ) {
        if value.component != expected_component {
            errors.push(format!(
                "{field} component '{}' must be speculative.{expected_role} '{expected_component}'",
                value.component,
            ));
            return;
        }
        match workflow.components.get(&value.component) {
            Some(component) if component.ports.outputs.contains_key(&value.output) => {}
            Some(_) => errors.push(format!(
                "{field} output '{}' is not an output port of component '{}'",
                value.output, value.component
            )),
            None => errors.push(format!(
                "{field} component '{}' is not a declared workflow component",
                value.component
            )),
        }
    }

    fn validate_speculative_verification(
        workflow: &WorkflowSpec,
        speculative: &crate::schema::SpeculativeContract,
        errors: &mut Vec<String>,
    ) {
        let verification = &speculative.verification;
        validate_speculative_value_ref(
            workflow,
            &verification.target_output,
            &speculative.target,
            "target",
            "speculative.verification.target_output",
            errors,
        );
        match &verification.accepted_path {
            crate::schema::SpeculativeAcceptedPath::Runtime { binding } => {
                if binding.trim().is_empty() {
                    errors.push(
                        "speculative.verification.accepted_path.binding must name the runtime \
                             accepted-prefix output"
                            .to_string(),
                    );
                }
            }
            crate::schema::SpeculativeAcceptedPath::Component { value } => {
                match workflow.components.get(&value.component) {
                    Some(component) if component.ports.outputs.contains_key(&value.output) => {}
                    Some(_) => errors.push(format!(
                        "speculative.verification.accepted_path output '{}' is not an output port \
                             of component '{}'",
                        value.output, value.component
                    )),
                    None => errors.push(format!(
                        "speculative.verification.accepted_path component '{}' is not declared",
                        value.component
                    )),
                }
            }
        }
        if let Some(probabilities) = &verification.probabilities {
            validate_speculative_value_ref(
                workflow,
                &probabilities.proposal,
                &speculative.proposer,
                "proposer",
                "speculative.verification.probabilities.proposal",
                errors,
            );
            validate_speculative_value_ref(
                workflow,
                &probabilities.target,
                &speculative.target,
                "target",
                "speculative.verification.probabilities.target",
                errors,
            );
        }
    }

    fn validate_speculative_bindings(
        workflow: &WorkflowSpec,
        speculative: &crate::schema::SpeculativeContract,
        errors: &mut Vec<String>,
    ) {
        let check = |bindings: &BTreeMap<String, String>,
                     component_name: &str,
                     direction: &str,
                     field: &str,
                     errors: &mut Vec<String>| {
            let Some(component) = workflow.components.get(component_name) else {
                return;
            };
            for (role, port) in bindings {
                if role.trim().is_empty() {
                    errors.push(format!("{field} contains an empty protocol role"));
                }
                let exists = match direction {
                    "input" => component.ports.inputs.contains_key(port),
                    // A target binding may identify a port that the verifier reads
                    // or writes. Its direction is explicitly declared elsewhere by
                    // the component ABI, so this check only proves it is real.
                    "either" => {
                        component.ports.inputs.contains_key(port)
                            || component.ports.outputs.contains_key(port)
                    }
                    _ => false,
                };
                if !exists {
                    errors.push(format!(
                        "{field}.{role} names '{port}', which is not a declared {direction} port \
                             of component '{component_name}'"
                    ));
                }
            }
        };
        check(
            &speculative.port_bindings,
            &speculative.proposer,
            "input",
            "speculative.port_bindings",
            errors,
        );
        check(
            &speculative.target_port_bindings,
            &speculative.target,
            "either",
            "speculative.target_port_bindings",
            errors,
        );
    }

    fn validate_speculative_shared_state_and_weights(
        workflow: &WorkflowSpec,
        speculative: &crate::schema::SpeculativeContract,
        errors: &mut Vec<String>,
    ) {
        let groups = workflow
            .serving
            .as_ref()
            .map(|serving| &serving.state_service.groups);
        for group in &speculative.shared_state {
            if groups.is_none_or(|groups| !groups.contains_key(group)) {
                errors.push(format!(
                    "speculative.shared_state references undeclared state-service group '{group}'"
                ));
            }
        }
        let mut weights = BTreeSet::new();
        for weight in &speculative.shared_weights {
            let Some(component) = workflow.components.get(&weight.component) else {
                errors.push(format!(
                    "speculative.shared_weights initializer '{}' names undeclared component '{}'",
                    weight.initializer, weight.component
                ));
                continue;
            };
            if !matches!(
                component.implementation,
                crate::schema::ComponentImplementation::Onnx { .. }
                    | crate::schema::ComponentImplementation::Graph
            ) {
                errors.push(format!(
                    "speculative.shared_weights initializer '{}' belongs to component '{}', which \
                         is not an ONNX artifact and cannot own immutable ONNX initializers",
                    weight.initializer, weight.component
                ));
            }
            if weight.initializer.trim().is_empty() {
                errors.push(format!(
                    "speculative.shared_weights on component '{}' names an empty initializer",
                    weight.component
                ));
            }
            if !weights.insert((weight.component.as_str(), weight.initializer.as_str())) {
                errors.push(format!(
                    "speculative.shared_weights repeats initializer '{}' from component '{}'",
                    weight.initializer, weight.component
                ));
            }
        }
    }

    fn validate_speculative_proposal_ports(
        workflow: &WorkflowSpec,
        speculative: &crate::schema::SpeculativeContract,
        errors: &mut Vec<String>,
    ) {
        let Some(proposer) = workflow.components.get(&speculative.proposer) else {
            return;
        };
        let require_input = |port: &str, field: &str, errors: &mut Vec<String>| {
            if !proposer.ports.inputs.contains_key(port) {
                errors.push(format!(
                    "{field} '{port}' is not an input port of proposer component '{}'",
                    speculative.proposer
                ));
            }
        };
        let require_output = |port: &str, field: &str, errors: &mut Vec<String>| {
            if !proposer.ports.outputs.contains_key(port) {
                errors.push(format!(
                    "{field} '{port}' is not an output port of proposer component '{}'",
                    speculative.proposer
                ));
            }
        };
        match &speculative.proposal_execution {
            crate::schema::SpeculativeProposalExecution::Block => {}
            crate::schema::SpeculativeProposalExecution::Chained { .. } => {}
            crate::schema::SpeculativeProposalExecution::DflashFlatBlock { .. } => {}
            crate::schema::SpeculativeProposalExecution::Mtp {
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
                kernel_state_lifetime: _,
            } => {
                validate_speculative_value_ref(
                    workflow,
                    target_hidden,
                    &speculative.target,
                    "target",
                    "speculative.proposal_execution.target_hidden",
                    errors,
                );
                require_input(
                    target_hidden_input,
                    "speculative.proposal_execution.target_hidden_input",
                    errors,
                );
                require_input(
                    token_embedding_input,
                    "speculative.proposal_execution.token_embedding_input",
                    errors,
                );
                require_output(
                    hidden_output,
                    "speculative.proposal_execution.hidden_output",
                    errors,
                );
                if matches!(hidden_layout, crate::schema::MtpHiddenStateLayout::Bsh)
                    && *hc_mult != 1
                {
                    errors.push(format!(
                        "speculative.proposal_execution declares hidden_layout bsh with hc_mult \
                             {hc_mult}; bsh has no lane axis, so set hc_mult to 1 or declare bshc"
                    ));
                }
                if *hidden_size == 0 {
                    errors.push(
                        "speculative.proposal_execution.hidden_size must be greater than zero"
                            .to_string(),
                    );
                }
                if let Some(output) = state_output {
                    require_output(
                        output,
                        "speculative.proposal_execution.state_output",
                        errors,
                    );
                }
                for (name, weight) in [
                    ("embedding", &weights.embedding),
                    ("lm_head", &weights.lm_head),
                ] {
                    if weight.component != speculative.target {
                        errors.push(format!(
                            "speculative.proposal_execution.weights.{name} must belong to target \
                                 component '{}', not '{}'",
                            speculative.target, weight.component
                        ));
                    }
                }
                match state {
                    crate::schema::MtpProposalState::ProposalLocal if state_output.is_some() => {
                        errors.push(
                                "speculative.proposal_execution.state_output requires \
                                 state.kind accepted_prefix; proposal_local MTP state must not survive \
                                 the proposal block"
                                    .to_string(),
                            );
                    }
                    crate::schema::MtpProposalState::AcceptedPrefix {
                        recurrent,
                        conditioning,
                    } => {
                        let owners = recurrent
                            .iter()
                            .filter(|binding| binding.input == *target_hidden_input)
                            .collect::<Vec<_>>();
                        match (owners.as_slice(), conditioning) {
                            ([], None) => {},
                            ([binding], Some(policy)) => {
                                if policy.state != binding.state {
                                    errors.push("MTP conditioning.state must name the unique recurrent owner of target_hidden_input; do not select a second state owner".into());
                                }
                                if binding.output != *state_output.as_ref().unwrap_or(hidden_output) {
                                    errors.push("MTP conditioning recurrence output must be the declared state_output (or hidden_output when no separate state_output exists)".into());
                                }
                                if workflow.state.get(&binding.state).is_some_and(|cell| cell.recurrence != crate::schema::ShapeRecurrence::Invariant) {
                                    errors.push("MTP conditioning state must have invariant carry geometry; declare KV growth through separate cache ports".into());
                                }
                            }
                            ([], Some(_)) => errors.push("MTP conditioning policy has no recurrent target_hidden_input owner; omit it for KV-only AcceptedPrefix, which uses a real target seed per proposal".into()),
                            ([_], None) => errors.push("MTP recurrent target_hidden_input requires explicit conditioning.state and initialization=target_hidden_on_cold_or_reset; literal initializer and target seed cannot be ordered implicitly".into()),
                            _ => errors.push("MTP target_hidden_input must have exactly one typed conditioning-state owner; remove duplicate feeds".into()),
                        }

                        if recurrent.is_empty() {
                            errors.push(
                                    "speculative.proposal_execution.state accepted_prefix must declare \
                                     every recurrent state participant"
                                        .to_string(),
                                );
                        }
                        validate_speculative_recurrences(
                            speculative,
                            workflow,
                            recurrent,
                            "MTP accepted-prefix",
                            errors,
                        );
                    }
                    crate::schema::MtpProposalState::ProposalLocal => {}
                }
            }
            crate::schema::SpeculativeProposalExecution::CandidateTree {
                candidate_tokens,
                topology,
            } => {
                require_output(
                    candidate_tokens,
                    "speculative.proposal_execution.candidate_tokens",
                    errors,
                );
                let (kind, output) = match topology {
                    crate::schema::CandidateTreeTopology::ParentIndices { output } => {
                        ("parent_indices", output)
                    }
                    crate::schema::CandidateTreeTopology::AncestorMask { output } => {
                        ("ancestor_mask", output)
                    }
                };
                require_output(
                    output,
                    &format!("speculative.proposal_execution.topology.{kind}"),
                    errors,
                );
            }
            crate::schema::SpeculativeProposalExecution::Extension { .. } => {
                // Reverse-DNS identity/version validation and admission are
                // enforced uniformly by `validate_extensions_and_admission`.
            }
        }
    }
    if matches!(
        &speculative.proposal_execution,
        crate::schema::SpeculativeProposalExecution::DflashFlatBlock { .. }
    ) {
        validate_dflash_flat_block(speculative, workflow, errors);
    }
    if let crate::schema::SpeculativeProposalExecution::Chained {
        token_embedding_input,
        logits_output,
        recurrent,
        folded_carry_output,
        folded_carry_seed,
        token_embedding,
    } = &speculative.proposal_execution
        && let Some(proposer) = workflow.components.get(&speculative.proposer)
    {
        if !proposer.ports.outputs.contains_key(logits_output) {
            errors.push(format!(
                "speculative chained proposer logits '{logits_output}' is not an output port of \
                 component '{}'",
                speculative.proposer
            ));
        }
        if recurrent.is_empty() && folded_carry_output.is_none() {
            errors.push(
                "speculative chained proposal must declare at least one recurrent binding or a \
                 folded_carry_output"
                    .to_string(),
            );
        }
        if let Some(folded) = folded_carry_output
            && !proposer.ports.outputs.contains_key(folded)
        {
            errors.push(format!(
                "speculative chained folded_carry_output '{folded}' is not an output port of \
                 component '{}'",
                speculative.proposer
            ));
        }
        // A folded carry is pinned by three explicit ports so a runtime never
        // infers by convention: the DESTINATION it lands in
        // (`port_bindings.target_hidden_context`, a proposer input port), the
        // carry_0 SOURCE (`folded_carry_seed`, a target output), and the
        // embedding table for the fused input's leading half (`token_embedding`).
        // Each is required when a folded carry is declared.
        if folded_carry_output.is_some() {
            match speculative.port_bindings.get("target_hidden_context") {
                None => errors.push(
                    "speculative chained proposal declares a folded_carry_output but no \
                     port_bindings.target_hidden_context naming the destination proposer input \
                     port the carry lands in"
                        .to_string(),
                ),
                Some(context_port) => {
                    if !proposer.ports.inputs.contains_key(context_port) {
                        errors.push(format!(
                            "speculative port_bindings.target_hidden_context '{context_port}' is \
                             not an input port of proposer component '{}'",
                            speculative.proposer
                        ));
                    } else if context_port != token_embedding_input {
                        // A folded carry re-enters through the fused input's
                        // trailing half, so the DESTINATION port is the fused
                        // `token_embedding_input` itself, never a separate port.
                        errors.push(format!(
                            "speculative port_bindings.target_hidden_context '{context_port}' must \
                             equal the fused token_embedding_input '{token_embedding_input}'; a \
                             folded carry re-enters through the fused input's trailing half, not a \
                             separate proposer input port"
                        ));
                    }
                }
            }
            match folded_carry_seed {
                None => errors.push(
                    "speculative chained proposal declares a folded_carry_output but no \
                     folded_carry_seed naming the target output that seeds carry_0"
                        .to_string(),
                ),
                Some(seed) => match workflow.components.get(&seed.component) {
                    None => errors.push(format!(
                        "speculative folded_carry_seed component '{}' is not a declared workflow \
                         component",
                        seed.component
                    )),
                    Some(seed_component) => {
                        if !seed_component.ports.outputs.contains_key(&seed.output) {
                            errors.push(format!(
                                "speculative folded_carry_seed output '{}' is not an output port \
                                 of component '{}'",
                                seed.output, seed.component
                            ));
                        }
                        // carry_0 is the target's OWN per-token hidden output, so
                        // the seed must name the speculative target — a proposer
                        // (or any non-target) seed is nonsensical and rejected.
                        if seed.component != speculative.target {
                            errors.push(format!(
                                "speculative folded_carry_seed component '{}' must be the \
                                 speculative target '{}'; the folded carry's first-step seed is \
                                 the target's own hidden output",
                                seed.component, speculative.target
                            ));
                        }
                    }
                },
            }
            match token_embedding {
                None => errors.push(
                    "speculative chained proposal declares a folded_carry_output but no \
                     token_embedding naming where embed(last_token) is gathered from"
                        .to_string(),
                ),
                Some(embedding) => match workflow.components.get(&embedding.component) {
                    None => errors.push(format!(
                        "speculative token_embedding component '{}' is not a declared \
                         workflow component",
                        embedding.component
                    )),
                    Some(embedding_component) => {
                        // The fused input's leading half is `embed(last_token)`
                        // gathered from the TARGET model's shared embedding, so
                        // the table must resolve to a real initializer in the
                        // named target model/artifact. Enforce all three facts
                        // fail-closed: it is the target, the target is an ONNX
                        // model that owns initializers, and the table is named.
                        if embedding.component != speculative.target {
                            errors.push(format!(
                                "speculative token_embedding component '{}' must be the \
                                 speculative target '{}'; a folded carry reuses the target \
                                 model's embedding table",
                                embedding.component, speculative.target
                            ));
                        }
                        let names_onnx_artifact = matches!(
                            &embedding_component.implementation,
                            crate::schema::ComponentImplementation::Onnx { artifact }
                                if !artifact.trim().is_empty()
                        );
                        if !names_onnx_artifact
                            && !matches!(
                                embedding_component.implementation,
                                crate::schema::ComponentImplementation::Graph
                            )
                        {
                            errors.push(format!(
                                "speculative token_embedding names table '{}' on component '{}', \
                                 which declares no ONNX model artifact for that initializer to \
                                 resolve against",
                                embedding.table, embedding.component
                            ));
                        }
                        if embedding.table.trim().is_empty() {
                            errors.push(
                                "speculative token_embedding table must name a real target \
                                 initializer, not an empty string"
                                    .to_string(),
                            );
                        }
                        // A normalizer is a positive, finite factor. Zero,
                        // negative, NaN and infinity all produce a table the
                        // proposer reads without complaint and drafts nothing
                        // useful from -- the exact silent failure this field was
                        // added to remove, reintroduced through its own value.
                        if let Some(scale) = embedding.scale
                            && !(scale.is_finite() && scale > 0.0)
                        {
                            errors.push(format!(
                                "speculative token_embedding.scale is {scale}; a normalizer the \
                                 target applies to an embedding row must be finite and positive, \
                                 and a package that applies none omits the field rather than \
                                 declaring 0"
                            ));
                        }
                    }
                },
            }
        }
        validate_speculative_recurrences(speculative, workflow, recurrent, "chained", errors);
    }
    let declared_groups = workflow
        .serving
        .as_ref()
        .map(|serving| &serving.state_service.groups);
    // rollback_state names workflow state cells: state is SSA-visible at the
    // cell level, so that is the unit a rejected proposal is undone at. A cell
    // bound to a runtime state group inherits that group's rollback bound, and
    // cascading groups must roll back together.
    let proposal_width = speculative.max_proposal_width;
    let mut required_groups = BTreeSet::new();
    for cell_name in &speculative.rollback_state {
        let Some(cell) = workflow.state.get(cell_name) else {
            errors.push(format!(
                "speculative.rollback_state references unknown workflow state '{cell_name}'"
            ));
            continue;
        };
        if let Some(group) = &cell.service_group {
            required_groups.insert(group.clone());
        }
    }
    let mut pending = required_groups.iter().cloned().collect::<Vec<_>>();
    while let Some(group) = pending.pop() {
        let Some(contract) = declared_groups.and_then(|groups| groups.get(&group)) else {
            errors.push(format!(
                "speculative.rollback_state reaches unknown state service group '{group}'"
            ));
            continue;
        };
        for cascade in &contract.capabilities.cascade {
            if required_groups.insert(cascade.clone()) {
                pending.push(cascade.clone());
            }
        }
    }
    for group in &required_groups {
        let Some(contract) = declared_groups.and_then(|groups| groups.get(group)) else {
            continue;
        };
        match contract.capabilities.rollback_positions {
            None => errors.push(format!(
                "speculative.rollback_state group '{group}' declares no rollback_positions; a \
                 rejected proposal could not be undone"
            )),
            Some(positions) if positions < proposal_width => errors.push(format!(
                "speculative.rollback_state group '{group}' rolls back {positions} positions but \
                 the declared maximum proposal width is {proposal_width}"
            )),
            Some(_) => {}
        }
    }
    // Only components that actually execute speculatively are constrained. The
    // check reads speculation_safety, never the retry class: an idempotent
    // effect can be safe to retry and still impossible to rewind.
    //
    // The region is the whole enclosing loop body, not just the two named
    // components. A grammar sidecar or a routing head invoked between the
    // proposer and the target runs on every speculated position too, and an
    // unrewindable effect there is just as fatal to a rejected proposal.
    let speculative_components =
        speculative_region_components(&workflow.steps, &speculative.proposer, &speculative.target);
    let speculative_domains = speculative_components
        .iter()
        .filter_map(|component| workflow.components.get(component.as_str()))
        .flat_map(|component| component.effects.iter().cloned())
        .collect::<BTreeSet<_>>();
    for domain in &speculative_domains {
        let Some(contract) = workflow.effects.get(domain) else {
            continue;
        };
        match &contract.speculation_safety {
            crate::schema::SpeculationSafety::None => errors.push(format!(
                "workflow effect '{domain}' runs inside the speculative region but declares \
                 speculation_safety none; a rejected proposal could not be undone"
            )),
            crate::schema::SpeculationSafety::Rewindable { max_depth }
                if *max_depth < proposal_width =>
            {
                errors.push(format!(
                    "workflow effect '{domain}' rewinds {max_depth} positions but the declared \
                     maximum proposal width is {proposal_width}"
                ));
            }
            crate::schema::SpeculationSafety::Clonable
            | crate::schema::SpeculationSafety::Rewindable { .. } => {}
        }
    }
}

pub(super) fn dflash_is_float(dtype: &str) -> bool {
    matches!(
        dtype,
        "float16" | "fp16" | "bfloat16" | "bf16" | "float32" | "fp32"
    )
}

pub(super) fn dflash_output_contract<'a>(
    workflow: &'a WorkflowSpec,
    source: &crate::schema::SpeculativeValueRef,
    path: &str,
    errors: &mut Vec<String>,
) -> Option<&'a crate::schema::TensorContract> {
    let Some(component) = workflow.components.get(&source.component) else {
        errors.push(format!(
            "{path} component '{}' is not declared",
            source.component
        ));
        return None;
    };
    let Some(contract) = component.ports.outputs.get(&source.output) else {
        errors.push(format!(
            "{path} output '{}' is not an output port of component '{}'",
            source.output, source.component
        ));
        return None;
    };
    if workflow_component_output_binding(&workflow.steps, &source.component, &source.output)
        .is_none()
    {
        errors.push(format!(
            "{path} names {}::{}, but no workflow invocation binds that output; DFlash \
             provenance must identify a value the graph actually produces",
            source.component, source.output
        ));
    }
    Some(contract)
}

pub(super) fn dflash_input_contract<'a>(
    workflow: &'a WorkflowSpec,
    component: &str,
    port: &str,
    path: &str,
    errors: &mut Vec<String>,
) -> Option<&'a crate::schema::TensorContract> {
    let component = workflow.components.get(component)?;
    match component.ports.inputs.get(port) {
        Some(contract) => Some(contract),
        None => {
            errors.push(format!("{path} '{port}' is not a declared input port"));
            None
        }
    }
}

pub(super) fn validate_dflash_flat_block(
    speculative: &crate::schema::SpeculativeContract,
    workflow: &WorkflowSpec,
    errors: &mut Vec<String>,
) {
    use crate::schema::{
        DFlashFeatureCombination, DFlashStateCommit, DFlashStructure, SpeculativeProposalExecution,
    };

    let SpeculativeProposalExecution::DflashFlatBlock {
        version,
        conditioning,
        block,
        outputs,
        shared_weights,
        draft_private_state,
        accepted_prefix_state,
        structure,
    } = &speculative.proposal_execution
    else {
        return;
    };

    match (version.as_str(), structure.as_ref()) {
        (version, DFlashStructure::Base) if version == DFLASH_FLAT_BLOCK_V1.version => {}
        (version, DFlashStructure::SelectorConvolutionV1 { .. })
            if version == DFLASH_FLAT_BLOCK_V2.version => {}
        (version, _) if version == DFLASH_FLAT_BLOCK_V1.version => errors.push(
            "DFlash version 1 is the base flat-block contract; selector/convolution semantics \
             require exact version '2'"
                .to_string(),
        ),
        (version, _) if version == DFLASH_FLAT_BLOCK_V2.version => errors.push(
            "DFlash version 2 requires structure.kind selector_convolution_v1; optional tensors \
             cannot implicitly select that architecture"
                .to_string(),
        ),
        (unknown, _) => errors.push(format!(
            "unsupported DFlash flat-block contract version '{unknown}'; supported versions are \
             {} (base) and {} (selector_convolution_v1)",
            DFLASH_FLAT_BLOCK_V1.version, DFLASH_FLAT_BLOCK_V2.version,
        )),
    }

    if !matches!(
        speculative.vocabulary,
        crate::schema::SpeculativeVocabulary::Identical
    ) {
        errors.push(
            "DFlash requires vocabulary.kind identical because its candidate ids use the \
             target's immutable embedding and output projection"
                .to_string(),
        );
    }

    let Some(proposer) = workflow.components.get(&speculative.proposer) else {
        return;
    };
    if !matches!(
        proposer.implementation,
        crate::schema::ComponentImplementation::Onnx { .. }
            | crate::schema::ComponentImplementation::Graph
    ) {
        errors.push(format!(
            "DFlash proposer '{}' must be an ONNX component; the drafter equations cannot live \
             in an opaque helper",
            speculative.proposer
        ));
    }

    let mut first_source: Option<&crate::schema::TensorContract> = None;
    let mut fixed_hidden_total = 0i64;
    let mut seen = BTreeSet::new();
    for (index, source) in conditioning.sources.iter().enumerate() {
        let path = format!("DFlash conditioning source {index}");
        if !seen.insert((&source.component, &source.output)) {
            errors.push(format!(
                "{path} repeats {}::{}; repeated provenance silently weights one feature twice",
                source.component, source.output
            ));
        }
        if source.component != speculative.target {
            errors.push(format!(
                "{path} comes from '{}', expected target '{}'",
                source.component, speculative.target
            ));
        }
        let Some(contract) = dflash_output_contract(workflow, source, &path, errors) else {
            continue;
        };
        if workflow
            .components
            .get(&source.component)
            .and_then(|component| component.ports.roles.get(&source.output))
            != Some(&crate::schema::PortRole::HiddenStates)
        {
            errors.push(format!(
                "{path} {}::{} lacks the hidden_states output role; shape-compatible values are \
                 not target-hidden provenance",
                source.component, source.output
            ));
        }
        if contract.rank() != 3 || !dflash_is_float(&contract.dtype) {
            errors.push(format!(
                "{path} must be floating BSH rank 3, got {}/rank {}",
                contract.dtype,
                contract.rank()
            ));
        }
        if let Some(first) = first_source {
            if first.shape.get(0..2) != contract.shape.get(0..2)
                || first.batch_layout != contract.batch_layout
            {
                errors.push(format!(
                    "{path} does not share the first source's batch/sequence geometry"
                ));
            }
        } else {
            first_source = Some(contract);
        }
        if let Some(crate::schema::TensorDimension::Fixed(width)) = contract.shape.get(2) {
            fixed_hidden_total = fixed_hidden_total.saturating_add(*width);
        }
    }
    if conditioning.sources.is_empty() {
        errors.push("DFlash conditioning requires at least one target hidden source".to_string());
    }
    if !matches!(
        conditioning.combination,
        DFlashFeatureCombination::Concatenate { axis: 2 }
    ) {
        errors
            .push("DFlash target hidden sources must concatenate on BSH hidden axis 2".to_string());
    }
    if let Some(input) = dflash_input_contract(
        workflow,
        &speculative.proposer,
        &conditioning.proposer_input,
        "DFlash conditioning proposer_input",
        errors,
    ) {
        if input.rank() != 3 || !dflash_is_float(&input.dtype) {
            errors.push(format!(
                "DFlash conditioning input '{}' must be floating rank 3, got {}/rank {}",
                conditioning.proposer_input,
                input.dtype,
                input.rank()
            ));
        }
        if let Some(first) = first_source
            && (first.shape.get(0..2) != input.shape.get(0..2)
                || first.batch_layout != input.batch_layout)
        {
            errors.push(format!(
                "DFlash conditioning input '{}' does not preserve target batch/sequence geometry",
                conditioning.proposer_input
            ));
        }
        if fixed_hidden_total > 0
            && let Some(crate::schema::TensorDimension::Fixed(actual)) = input.shape.get(2)
            && *actual != fixed_hidden_total
        {
            errors.push(format!(
                "DFlash conditioning sources total width {fixed_hidden_total}, but input '{}' \
                 declares {actual}",
                conditioning.proposer_input
            ));
        }
    }

    let block_ports = [
        (
            "noise_embeddings_input",
            block.noise_embeddings_input.as_str(),
            3,
            "floating",
        ),
        (
            "masked_positions_input",
            block.masked_positions_input.as_str(),
            2,
            "bool",
        ),
        (
            "position_ids_input",
            block.position_ids_input.as_str(),
            2,
            "int64",
        ),
        (
            "attention_mask_input",
            block.attention_mask_input.as_str(),
            2,
            "bool_or_int64",
        ),
    ];
    for (field, port, rank, dtype) in block_ports {
        let Some(contract) = dflash_input_contract(
            workflow,
            &speculative.proposer,
            port,
            &format!("DFlash block.{field}"),
            errors,
        ) else {
            continue;
        };
        let dtype_ok = match dtype {
            "floating" => dflash_is_float(&contract.dtype),
            "bool" => contract.dtype == "bool",
            "int64" => contract.dtype == "int64",
            "bool_or_int64" => matches!(contract.dtype.as_str(), "bool" | "int64"),
            _ => false,
        };
        if contract.rank() != rank || !dtype_ok {
            errors.push(format!(
                "DFlash block.{field} '{port}' must be {dtype} rank {rank}, got {}/rank {}",
                contract.dtype,
                contract.rank()
            ));
        }
    }
    if let (Some(noise), Some(masked)) = (
        proposer.ports.inputs.get(&block.noise_embeddings_input),
        proposer.ports.inputs.get(&block.masked_positions_input),
    ) && noise.shape.get(0..2) != masked.shape.get(0..2)
    {
        errors.push(
            "DFlash noise embeddings and masked positions must share [batch, block] geometry"
                .to_string(),
        );
    }
    if let (Some(positions), Some(attention)) = (
        proposer.ports.inputs.get(&block.position_ids_input),
        proposer.ports.inputs.get(&block.attention_mask_input),
    ) && positions.shape != attention.shape
    {
        errors.push(
            "DFlash position ids and attention mask must share [batch, context_plus_block] \
             geometry"
                .to_string(),
        );
    }
    if block.anchor_position != 0 || block.first_candidate_position != 1 {
        errors.push(format!(
            "DFlash flat block must declare anchor_position 0 and first_candidate_position 1, \
             got {} and {}",
            block.anchor_position, block.first_candidate_position
        ));
    }

    let candidate = proposer.ports.outputs.get(&outputs.candidate_tokens);
    if !candidate.is_some_and(|contract| contract.rank() == 2 && contract.dtype == "int64") {
        errors.push(format!(
            "DFlash candidate_tokens '{}' must be an int64 rank-2 proposer output",
            outputs.candidate_tokens
        ));
    }
    let mut proposal_probabilities = None;
    if let Some(probabilities) = &outputs.proposal_probabilities {
        proposal_probabilities = proposer.ports.outputs.get(probabilities);
        match proposal_probabilities {
            Some(contract) if contract.rank() == 3 && dflash_is_float(&contract.dtype) => {
                if let Some(candidate) = candidate
                    && candidate.shape.get(0..2) != contract.shape.get(0..2)
                {
                    errors.push(format!(
                        "DFlash candidate_tokens '{}' and proposal_probabilities \
                         '{probabilities}' must share [batch, proposal] geometry",
                        outputs.candidate_tokens
                    ));
                }
            }
            _ => errors.push(format!(
                "DFlash proposal_probabilities '{probabilities}' must be a floating rank-3 \
                 proposer output"
            )),
        }
    }
    if outputs.verifier_logits.component != speculative.target {
        errors.push(format!(
            "DFlash verifier logits must come from target '{}', not '{}'",
            speculative.target, outputs.verifier_logits.component
        ));
    }
    if let Some(logits) = dflash_output_contract(
        workflow,
        &outputs.verifier_logits,
        "DFlash verifier_logits",
        errors,
    ) {
        if logits.rank() != 3 || !dflash_is_float(&logits.dtype) {
            errors.push(format!(
                "DFlash verifier logits must be floating rank 3, got {}/rank {}",
                logits.dtype,
                logits.rank()
            ));
        }
        if let Some(probabilities) = proposal_probabilities
            && probabilities.shape.get(2) != logits.shape.get(2)
        {
            errors.push(
                "DFlash proposal probabilities and verifier logits must declare one identical \
                 vocabulary axis"
                    .to_string(),
            );
        }
    }

    let embedding = &shared_weights.input_embedding;
    for (role, component, initializer) in [
        ("input embedding", &embedding.component, &embedding.table),
        (
            "output projection",
            &shared_weights.output_projection.component,
            &shared_weights.output_projection.initializer,
        ),
    ] {
        if component != &speculative.target {
            errors.push(format!(
                "DFlash {role} component '{component}' must be target '{}'",
                speculative.target
            ));
        }
        let reference = crate::schema::SpeculativeInitializerRef {
            component: component.clone(),
            initializer: initializer.clone(),
        };
        if initializer.is_empty() || !speculative.shared_weights.contains(&reference) {
            errors.push(format!(
                "DFlash {role} initializer '{initializer}' must be non-empty and listed in \
                 speculative.shared_weights"
            ));
        }
    }
    if let Some(input) = dflash_input_contract(
        workflow,
        &speculative.proposer,
        &shared_weights.output_projection.proposer_input,
        "DFlash shared output projection proposer_input",
        errors,
    ) && (input.rank() != 2 || !dflash_is_float(&input.dtype))
    {
        errors.push(format!(
            "DFlash output projection input '{}' must be floating rank 2",
            shared_weights.output_projection.proposer_input
        ));
    }

    if accepted_prefix_state
        .keys()
        .cloned()
        .collect::<BTreeSet<_>>()
        != speculative.rollback_state
    {
        errors.push(
            "DFlash accepted_prefix_state keys must equal speculative.rollback_state exactly"
                .to_string(),
        );
    }
    for state in draft_private_state {
        if !speculative.rollback_state.contains(state) {
            errors.push(format!(
                "DFlash draft-private state '{state}' is absent from rollback_state"
            ));
        }
    }

    let groups = workflow
        .serving
        .as_ref()
        .map(|serving| &serving.state_service.groups);
    for component in [&speculative.proposer, &speculative.target] {
        for (group_name, group) in groups.into_iter().flat_map(|groups| groups.iter()) {
            let Some(aliases) = group.ports.get(component) else {
                continue;
            };
            for (cell, alias) in aliases {
                if alias.access == crate::schema::StatePortAccess::ReadWrite
                    && !speculative.rollback_state.contains(cell)
                {
                    errors.push(format!(
                        "DFlash component '{component}' mutates state '{cell}' in group \
                         '{group_name}', but rollback_state omits it"
                    ));
                }
            }
        }
    }
    for (cell, commit) in accepted_prefix_state.iter() {
        let Some(state) = workflow.state.get(cell) else {
            errors.push(format!(
                "DFlash accepted_prefix_state references unknown state '{cell}'"
            ));
            continue;
        };
        let group = state
            .service_group
            .as_deref()
            .and_then(|name| groups.and_then(|groups| groups.get(name)));
        let Some(group) = group else {
            errors.push(format!(
                "DFlash state '{cell}' has no declared state-service group"
            ));
            continue;
        };
        match commit {
            DFlashStateCommit::Sequence { source } => {
                if group.sequence_axis.is_none() {
                    errors.push(format!(
                        "DFlash fixed state '{cell}' cannot use sequence truncation; declare \
                         prefix_snapshots"
                    ));
                }
                if let Some(contract) = dflash_output_contract(
                    workflow,
                    source,
                    &format!("DFlash state '{cell}' sequence source"),
                    errors,
                ) && !state.contract.representation_compatible_with(contract)
                {
                    errors.push(format!(
                        "DFlash sequence source {}::{} is not representation-compatible with \
                         state '{cell}'",
                        source.component, source.output
                    ));
                }
            }
            DFlashStateCommit::PrefixSnapshots { source, axis } => {
                if group.sequence_axis.is_some() {
                    errors.push(format!(
                        "DFlash sequence state '{cell}' must use sequence truncation, not a \
                         second prefix-selection mechanism"
                    ));
                }
                if !group.capabilities.snapshot {
                    errors.push(format!(
                        "DFlash fixed state '{cell}' requires snapshot capability"
                    ));
                }
                if let Some(contract) = dflash_output_contract(
                    workflow,
                    source,
                    &format!("DFlash state '{cell}' prefix snapshots"),
                    errors,
                ) && (*axis >= contract.rank() || contract.rank() != state.contract.rank() + 1)
                {
                    errors.push(format!(
                        "DFlash prefix snapshots for state '{cell}' must add one valid axis to \
                         state rank {}",
                        state.contract.rank()
                    ));
                }
            }
        }
    }

    if let DFlashStructure::SelectorConvolutionV1 {
        selector,
        convolution,
    } = structure.as_ref()
    {
        if outputs.proposal_probabilities.is_some() {
            errors.push(
                "DFlash version 2 uses selector.conditional_probabilities_output as the sole \
                 proposal distribution; outputs.proposal_probabilities would create a competing \
                 sampling authority"
                    .to_string(),
            );
        }
        if selector.selected_tokens_output != outputs.candidate_tokens {
            errors.push(
                "DFlash 2 selected_tokens_output must equal outputs.candidate_tokens".to_string(),
            );
        }
        if selector.top_k == 0 || selector.rank == 0 {
            errors.push(
                "DFlash 2 selector top_k and low-rank width must both be positive".to_string(),
            );
        }
        if !proposer
            .ports
            .outputs
            .get(&selector.selected_tokens_output)
            .is_some_and(|contract| contract.rank() == 2 && contract.dtype == "int64")
        {
            errors.push(format!(
                "DFlash 2 selected tokens '{}' must be int64 rank 2",
                selector.selected_tokens_output
            ));
        }
        if !proposer
            .ports
            .outputs
            .get(&selector.candidate_ids_output)
            .is_some_and(|contract| {
                contract.rank() == 3
                    && contract.dtype == "int64"
                    && !matches!(
                        contract.shape.get(2),
                        Some(crate::schema::TensorDimension::Fixed(width))
                            if *width != selector.top_k as i64
                    )
            })
        {
            errors.push(format!(
                "DFlash 2 candidate ids '{}' must be int64 rank 3 with trailing top_k {}",
                selector.candidate_ids_output, selector.top_k
            ));
        }
        if let Some(port) = &selector.conditional_probabilities_output
            && !proposer.ports.outputs.get(port).is_some_and(|contract| {
                contract.rank() == 3
                    && dflash_is_float(&contract.dtype)
                    && !matches!(
                        contract.shape.get(2),
                        Some(crate::schema::TensorDimension::Fixed(width))
                            if *width != selector.top_k as i64
                    )
            })
        {
            errors.push(format!(
                "DFlash 2 selector probability output '{port}' must be floating rank 3 with \
                 trailing top_k {}",
                selector.top_k
            ));
        }
        if convolution.kernel_size < 2 || !convolution.first_position_reads_anchor {
            errors.push(
                "DFlash 2 convolution must have kernel_size >= 2 and explicitly read the anchor \
                 at the first candidate position"
                    .to_string(),
            );
        }
        if convolution.group_size == 0 {
            errors.push("DFlash 2 convolution group_size must be positive".to_string());
        }
        if let Some(noise) = proposer.ports.inputs.get(&block.noise_embeddings_input)
            && let Some(crate::schema::TensorDimension::Fixed(hidden)) = noise.shape.get(2)
            && (*hidden <= 0 || !(*hidden as usize).is_multiple_of(convolution.group_size))
        {
            errors.push(format!(
                "DFlash 2 convolution group_size {} does not divide hidden width {hidden}",
                convolution.group_size
            ));
        }
    }
}
