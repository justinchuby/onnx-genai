use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::schema::{WorkflowNode, WorkflowSpec};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ValueLineage {
    sources: BTreeSet<String>,
}

impl ValueLineage {
    fn one(source: impl Into<String>) -> Self {
        Self {
            sources: BTreeSet::from([source.into()]),
        }
    }

    fn joined<'a>(
        lineages: impl IntoIterator<Item = &'a Self>,
        fallback: impl FnOnce() -> String,
    ) -> Self {
        let sources = lineages
            .into_iter()
            .flat_map(|lineage| lineage.sources.iter().cloned())
            .collect::<BTreeSet<_>>();
        if sources.is_empty() {
            Self::one(fallback())
        } else {
            Self { sources }
        }
    }

    fn is_unambiguous(&self) -> bool {
        self.sources.len() == 1
    }

    fn describe(&self) -> String {
        let sources = self
            .sources
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .join(" or ");
        if self.is_unambiguous() {
            sources
        } else {
            format!("ambiguous sources ({sources})")
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct PaddingValueFlow {
    lineage: ValueLineage,
    companions: BTreeMap<usize, ValueLineage>,
}

impl PaddingValueFlow {
    fn one(source: impl Into<String>) -> Self {
        Self {
            lineage: ValueLineage::one(source),
            companions: BTreeMap::new(),
        }
    }

    fn joined<'a>(
        flows: impl IntoIterator<Item = &'a Self>,
        fallback: impl FnOnce() -> String,
    ) -> Self {
        let flows = flows.into_iter().collect::<Vec<_>>();
        let lineage = ValueLineage::joined(flows.iter().map(|flow| &flow.lineage), fallback);
        let axes = flows
            .iter()
            .flat_map(|flow| flow.companions.keys().copied())
            .collect::<BTreeSet<_>>();
        let companions = axes
            .into_iter()
            .filter_map(|axis| {
                let lineages = flows
                    .iter()
                    .map(|flow| flow.companions.get(&axis))
                    .collect::<Option<Vec<_>>>()?;
                Some((
                    axis,
                    ValueLineage::joined(lineages, || {
                        format!("unresolved valid_lengths lineage on padded axis {axis}")
                    }),
                ))
            })
            .collect();
        Self {
            lineage,
            companions,
        }
    }
}

/// Prove that a padded carrier and its validity companion stay paired through
/// authored SSA dataflow.
///
/// Shape compatibility alone cannot distinguish the right row-length vector
/// from another rank-one integer tensor. Workflow input padding establishes the
/// initial pair, component output padding establishes a transformed pair, and a
/// transfer preserves it. An invocation may consume the pair only when both
/// bindings have the same unambiguous typed lineage. Branch/loop joins that mix
/// different lineages fail closed before execution because no positional row
/// plan can recover their correlation.
pub(super) fn validate_padding_companion_provenance(
    graph: &WorkflowNode,
    workflow: &WorkflowSpec,
    errors: &mut Vec<String>,
) {
    let mut flows = workflow
        .inputs
        .keys()
        .map(|name| {
            (
                name.clone(),
                PaddingValueFlow::one(format!("workflow input '{name}'")),
            )
        })
        .collect::<BTreeMap<_, _>>();

    let mut initial_companions = Vec::new();
    for (name, input) in &workflow.inputs {
        for padding in &input.contract.padding {
            let Some(axis) = axis_of_symbol(&input.contract, &padding.dimension) else {
                continue;
            };
            let Some(companion) = flows.get(&padding.valid_lengths) else {
                continue;
            };
            initial_companions.push((name.clone(), axis, companion.lineage.clone()));
        }
    }
    for (name, axis, lineage) in initial_companions {
        if let Some(flow) = flows.get_mut(&name) {
            flow.companions.insert(axis, lineage);
        }
    }

    walk_padding_companion_provenance(
        graph,
        workflow,
        &mut flows,
        "pipeline.workflow.steps",
        errors,
    );
}

pub(super) fn walk_padding_companion_provenance(
    node: &WorkflowNode,
    workflow: &WorkflowSpec,
    flows: &mut BTreeMap<String, PaddingValueFlow>,
    path: &str,
    errors: &mut Vec<String>,
) {
    match node {
        WorkflowNode::Sequence { nodes } => {
            for (index, node) in nodes.iter().enumerate() {
                walk_padding_companion_provenance(
                    node,
                    workflow,
                    flows,
                    &format!("{path}.nodes[{index}]"),
                    errors,
                );
            }
        }
        WorkflowNode::Invoke {
            component,
            inputs,
            outputs,
            ..
        } => {
            let Some(declaration) = workflow.components.get(component) else {
                return;
            };
            for (port, contract) in &declaration.ports.inputs {
                let Some(carrier_name) = inputs.get(port) else {
                    continue;
                };
                let Some(carrier) = flows.get(carrier_name) else {
                    continue;
                };
                for padding in &contract.padding {
                    let Some(axis) = axis_of_symbol(contract, &padding.dimension) else {
                        continue;
                    };
                    let Some(companion_name) = inputs.get(&padding.valid_lengths) else {
                        errors.push(format!(
                            "{path}.inputs.{port} binds padded carrier '{carrier_name}', but \
                             component '{component}' declares valid_lengths companion port '{}' \
                             and the invocation does not bind that input; bind the typed companion \
                             so the carrier and its row plan cannot diverge",
                            padding.valid_lengths
                        ));
                        continue;
                    };
                    let Some(companion) = flows.get(companion_name) else {
                        continue;
                    };
                    let Some(expected) = carrier.companions.get(&axis) else {
                        errors.push(format!(
                            "{path}.inputs.{port} binds padded carrier '{carrier_name}', but its \
                             typed dataflow provenance does not prove a valid_lengths companion \
                             for padded axis {axis}; preserve the carrier through transfer or \
                             declare the transformed component output's companion before binding \
                             it to component '{component}'"
                        ));
                        continue;
                    };
                    if !expected.is_unambiguous()
                        || !companion.lineage.is_unambiguous()
                        || expected != &companion.lineage
                    {
                        errors.push(format!(
                            "{path}.inputs.{port} binds padded carrier '{carrier_name}' whose \
                             valid_lengths lineage is {}, but companion port '{}' binds \
                             '{companion_name}' from {}; bind the companion declared by the \
                             carrier's typed padding dataflow so repeated, reordered, and shrunk \
                             row plans cannot pair lengths with another request",
                            expected.describe(),
                            padding.valid_lengths,
                            companion.lineage.describe()
                        ));
                    }
                }
            }

            for (port, value) in outputs {
                flows.insert(
                    value.clone(),
                    PaddingValueFlow::one(format!(
                        "{path} component '{component}' output port '{port}'"
                    )),
                );
            }
            let mut output_companions = Vec::new();
            for (port, value) in outputs {
                let Some(contract) = declaration.ports.outputs.get(port) else {
                    continue;
                };
                for padding in &contract.padding {
                    let Some(axis) = axis_of_symbol(contract, &padding.dimension) else {
                        continue;
                    };
                    let companion_value = outputs
                        .get(&padding.valid_lengths)
                        .or_else(|| inputs.get(&padding.valid_lengths))
                        .map(String::as_str)
                        .unwrap_or(padding.valid_lengths.as_str());
                    let Some(companion) = flows.get(companion_value) else {
                        continue;
                    };
                    output_companions.push((value.clone(), axis, companion.lineage.clone()));
                }
            }
            for (value, axis, lineage) in output_companions {
                if let Some(flow) = flows.get_mut(&value) {
                    flow.companions.insert(axis, lineage);
                }
            }
        }
        WorkflowNode::Loop {
            setup,
            body,
            iteration,
            carried,
            ..
        } => {
            walk_padding_companion_provenance(
                setup,
                workflow,
                flows,
                &format!("{path}.setup"),
                errors,
            );
            let mut body_flows = flows.clone();
            if let Some(iteration) = iteration {
                body_flows.insert(
                    iteration.value.clone(),
                    PaddingValueFlow::one(format!("loop induction value '{}'", iteration.value)),
                );
            }
            for carry in carried {
                let current = flows.get(&carry.current).cloned().unwrap_or_else(|| {
                    PaddingValueFlow::one(format!("state cell '{}'", carry.cell))
                });
                body_flows.insert(carry.body_input.clone(), current);
            }
            walk_padding_companion_provenance(
                body,
                workflow,
                &mut body_flows,
                &format!("{path}.body"),
                errors,
            );
            for carry in carried {
                let incoming = flows
                    .get(&carry.current)
                    .into_iter()
                    .chain(body_flows.get(&carry.body_output));
                flows.insert(
                    carry.next.clone(),
                    PaddingValueFlow::joined(incoming, || {
                        format!("loop-carried state cell '{}'", carry.cell)
                    }),
                );
            }
        }
        WorkflowNode::Branch {
            cases,
            default,
            outputs,
            ..
        } => {
            let mut case_flows = BTreeMap::new();
            for (case, node) in cases {
                let mut branch = flows.clone();
                walk_padding_companion_provenance(
                    node,
                    workflow,
                    &mut branch,
                    &format!("{path}.cases[{case}]"),
                    errors,
                );
                case_flows.insert(case.as_str(), branch);
            }
            let mut default_flows = flows.clone();
            if let Some(default) = default {
                walk_padding_companion_provenance(
                    default,
                    workflow,
                    &mut default_flows,
                    &format!("{path}.default"),
                    errors,
                );
            }
            for (output, merge) in outputs {
                let incoming = merge.cases.iter().filter_map(|(case, value)| {
                    case_flows
                        .get(case.as_str())
                        .and_then(|branch| branch.get(value))
                });
                let default_flow = merge
                    .default
                    .as_ref()
                    .and_then(|value| default_flows.get(value));
                flows.insert(
                    output.clone(),
                    PaddingValueFlow::joined(incoming.chain(default_flow), || {
                        format!("branch output '{output}'")
                    }),
                );
            }
        }
        WorkflowNode::Transfer { input, output, .. } => {
            if let Some(flow) = flows.get(input).cloned() {
                flows.insert(output.clone(), flow);
            }
        }
        WorkflowNode::Emit { .. } | WorkflowNode::ExecutionIsland { .. } => {}
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SemanticValueOrigin {
    token_ids: bool,
    description: String,
}

impl SemanticValueOrigin {
    fn token_ids(description: impl Into<String>) -> Self {
        Self {
            token_ids: true,
            description: description.into(),
        }
    }

    fn other(description: impl Into<String>) -> Self {
        Self {
            token_ids: false,
            description: description.into(),
        }
    }
}

pub(super) fn join_semantic_origins<'a>(
    origins: impl IntoIterator<Item = &'a SemanticValueOrigin>,
    fallback: impl FnOnce() -> String,
) -> SemanticValueOrigin {
    let origins = origins.into_iter().collect::<Vec<_>>();
    if origins.is_empty() {
        return SemanticValueOrigin::other(fallback());
    }
    let token_ids = origins.iter().all(|origin| origin.token_ids);
    let description = origins
        .iter()
        .map(|origin| origin.description.as_str())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>()
        .join(" or ");
    SemanticValueOrigin {
        token_ids,
        description,
    }
}

pub(super) fn port_role_name(role: crate::schema::PortRole) -> &'static str {
    match role {
        crate::schema::PortRole::TokenIds => "token_ids",
        crate::schema::PortRole::InputsEmbeds => "inputs_embeds",
        crate::schema::PortRole::AttentionMask => "attention_mask",
        crate::schema::PortRole::PositionIds => "position_ids",
        crate::schema::PortRole::LogitsIndices => "logits_indices",
        crate::schema::PortRole::ValidTokens => "valid_tokens",
        crate::schema::PortRole::Logits => "logits",
        crate::schema::PortRole::HiddenStates => "hidden_states",
        crate::schema::PortRole::EncoderHiddenStates => "encoder_hidden_states",
        crate::schema::PortRole::AudioFeatures => "audio_features",
        crate::schema::PortRole::ImageFeatures => "image_features",
    }
}

/// Prove semantic value identity through authored workflow dataflow.
///
/// Tensor contracts intentionally do not encode semantic identity: token IDs
/// and position IDs are commonly shape-compatible integer tensors. Runtime
/// prompt roles and component port roles are the authorities; control-flow
/// aliases preserve a role only when every incoming path agrees.
pub(super) fn validate_token_identity_provenance(
    graph: &WorkflowNode,
    workflow: &WorkflowSpec,
    errors: &mut Vec<String>,
) {
    let mut origins = workflow
        .inputs
        .iter()
        .map(|(name, input)| {
            let origin = match &input.role {
                crate::schema::SemanticInputRole::Runtime {
                    role: crate::schema::RuntimeInputRole::PromptTokens,
                    ..
                } => SemanticValueOrigin::token_ids(format!(
                    "workflow input '{name}' with runtime role prompt_tokens"
                )),
                crate::schema::SemanticInputRole::Runtime { role, .. } => {
                    SemanticValueOrigin::other(format!(
                        "workflow input '{name}' with runtime role {role:?}"
                    ))
                }
                crate::schema::SemanticInputRole::Opaque => SemanticValueOrigin::other(format!(
                    "workflow input '{name}' with opaque semantic role"
                )),
            };
            (name.clone(), origin)
        })
        .collect::<BTreeMap<_, _>>();
    walk_token_identity_provenance(
        graph,
        workflow,
        &mut origins,
        "pipeline.workflow.steps",
        errors,
    );
}

pub(super) fn walk_token_identity_provenance(
    node: &WorkflowNode,
    workflow: &WorkflowSpec,
    origins: &mut BTreeMap<String, SemanticValueOrigin>,
    path: &str,
    errors: &mut Vec<String>,
) {
    match node {
        WorkflowNode::Sequence { nodes } => {
            for (index, node) in nodes.iter().enumerate() {
                walk_token_identity_provenance(
                    node,
                    workflow,
                    origins,
                    &format!("{path}.nodes[{index}]"),
                    errors,
                );
            }
        }
        WorkflowNode::Invoke {
            component,
            inputs,
            outputs,
            ..
        } => {
            let Some(declaration) = workflow.components.get(component) else {
                return;
            };
            let token_ports = declaration
                .ports
                .inputs
                .keys()
                .filter(|port| {
                    declaration.ports.roles.get(*port) == Some(&crate::schema::PortRole::TokenIds)
                })
                .collect::<Vec<_>>();
            let is_token_context = declaration.contract.as_ref().is_some_and(|contract| {
                contract.id == TOKEN_CONTEXT_V1.identity
                    && contract.version == TOKEN_CONTEXT_V1.version
            });
            if is_token_context
                && token_ports.len() == 1
                && let Some(binding) = inputs.get(token_ports[0])
            {
                let origin = origins.get(binding);
                if !origin.is_some_and(|origin| origin.token_ids) {
                    let observed = origin.map_or_else(
                        || format!("SSA value '{binding}' with no proved semantic source"),
                        |origin| origin.description.clone(),
                    );
                    errors.push(format!(
                        "{path} binds token-context component '{component}' token_ids port '{}' to \
                         SSA value '{binding}', whose semantic provenance is {observed}. Bind a \
                         value originating from runtime prompt_tokens or a component output \
                         declared token_ids; dtype, rank, and shape cannot distinguish token \
                         identity from position IDs",
                        token_ports[0]
                    ));
                }
            }
            for (port, value) in outputs {
                let origin = match declaration.ports.roles.get(port) {
                    Some(crate::schema::PortRole::TokenIds) => SemanticValueOrigin::token_ids(
                        format!("component '{component}' output port '{port}' declared token_ids"),
                    ),
                    Some(role) => SemanticValueOrigin::other(format!(
                        "component '{component}' output port '{port}' declared {}",
                        port_role_name(*role)
                    )),
                    None => SemanticValueOrigin::other(format!(
                        "component '{component}' output port '{port}' with no semantic role"
                    )),
                };
                origins.insert(value.clone(), origin);
            }
        }
        WorkflowNode::Loop {
            setup,
            body,
            iteration,
            carried,
            ..
        } => {
            walk_token_identity_provenance(
                setup,
                workflow,
                origins,
                &format!("{path}.setup"),
                errors,
            );
            let mut body_origins = origins.clone();
            if let Some(iteration) = iteration {
                body_origins.insert(
                    iteration.value.clone(),
                    SemanticValueOrigin::other(format!(
                        "loop induction value '{}'",
                        iteration.value
                    )),
                );
            }
            for carry in carried {
                let current = origins.get(&carry.current).cloned().unwrap_or_else(|| {
                    SemanticValueOrigin::other(format!(
                        "state cell '{}' from its typed initializer or prior session state",
                        carry.cell
                    ))
                });
                body_origins.insert(carry.body_input.clone(), current);
            }
            walk_token_identity_provenance(
                body,
                workflow,
                &mut body_origins,
                &format!("{path}.body"),
                errors,
            );
            for carry in carried {
                let current = origins.get(&carry.current);
                let body_output = body_origins.get(&carry.body_output);
                let joined = join_semantic_origins(current.into_iter().chain(body_output), || {
                    format!("loop-carried state cell '{}'", carry.cell)
                });
                origins.insert(carry.next.clone(), joined);
            }
        }
        WorkflowNode::Branch {
            cases,
            default,
            outputs,
            ..
        } => {
            let mut case_origins = BTreeMap::new();
            for (case, node) in cases {
                let mut branch = origins.clone();
                walk_token_identity_provenance(
                    node,
                    workflow,
                    &mut branch,
                    &format!("{path}.cases[{case}]"),
                    errors,
                );
                case_origins.insert(case.as_str(), branch);
            }
            let mut default_origins = origins.clone();
            if let Some(default) = default {
                walk_token_identity_provenance(
                    default,
                    workflow,
                    &mut default_origins,
                    &format!("{path}.default"),
                    errors,
                );
            }
            for (output, merge) in outputs {
                let incoming = merge.cases.iter().filter_map(|(case, value)| {
                    case_origins
                        .get(case.as_str())
                        .and_then(|branch| branch.get(value))
                });
                let default_origin = merge
                    .default
                    .as_ref()
                    .and_then(|value| default_origins.get(value));
                origins.insert(
                    output.clone(),
                    join_semantic_origins(incoming.chain(default_origin), || {
                        format!("branch output '{output}' with unresolved semantic sources")
                    }),
                );
            }
        }
        WorkflowNode::Transfer { input, output, .. } => {
            let origin = origins.get(input).cloned().unwrap_or_else(|| {
                SemanticValueOrigin::other(format!(
                    "transferred SSA value '{input}' with no proved semantic source"
                ))
            });
            origins.insert(output.clone(), origin);
        }
        WorkflowNode::Emit { .. } | WorkflowNode::ExecutionIsland { .. } => {}
    }
}

/// Validate the portable contract used by graph-internal token-context
/// components.
///
/// The contract deliberately describes only the boundary that graph structure
/// cannot recover: an embedded sequence has lost the discrete identities needed
/// to update a token-history state. Hashing, lookup tables, projections, gates,
/// convolution, and residual placement remain ordinary ONNX/component
/// semantics. This is consequently neither a model family nor an operator
/// registry.
pub(super) fn validate_token_context_component(
    component_name: &str,
    component: &crate::schema::WorkflowComponent,
    contract: &crate::schema::ComponentContract,
    errors: &mut Vec<String>,
) {
    if contract.id != TOKEN_CONTEXT_V1.identity {
        return;
    }

    if contract.version != TOKEN_CONTEXT_V1.version {
        errors.push(format!(
            "workflow token-context component '{component_name}' declares unsupported contract \
             {}@{}; supported graph ABI is {}",
            contract.id,
            contract.version,
            TOKEN_CONTEXT_V1.wire_name(),
        ));
    }
    if !matches!(
        component.implementation,
        crate::schema::ComponentImplementation::Onnx { .. }
            | crate::schema::ComponentImplementation::Graph
    ) {
        errors.push(format!(
            "workflow token-context component '{component_name}' must be an ONNX component; \
             its learned lookup and history update must be declared by ordinary graph ports and \
             state groups, not recovered from an opaque implementation"
        ));
    }

    let embeds = component
        .ports
        .roles
        .iter()
        .filter(|(port, role)| {
            **role == crate::schema::PortRole::InputsEmbeds
                && component.ports.inputs.contains_key(*port)
        })
        .map(|(port, _)| port.as_str())
        .collect::<Vec<_>>();
    let tokens = component
        .ports
        .roles
        .iter()
        .filter(|(port, role)| {
            **role == crate::schema::PortRole::TokenIds
                && component.ports.inputs.contains_key(*port)
        })
        .map(|(port, _)| port.as_str())
        .collect::<Vec<_>>();
    if embeds.len() != 1 {
        errors.push(format!(
            "workflow token-context component '{component_name}' must declare exactly one \
             inputs_embeds input role; found {}. The embedded sequence is the feature-injection \
             path and cannot be guessed from a port name",
            embeds.len()
        ));
        return;
    }
    if tokens.len() != 1 {
        errors.push(format!(
            "workflow token-context component '{component_name}' consumes inputs_embeds but \
             declares {} token_ids companion roles; declare exactly one typed token_ids input \
             carrying the original ids. Reverse embedding lookup is forbidden",
            tokens.len()
        ));
        return;
    }

    let (Some(embeds), Some(tokens)) = (
        component.ports.inputs.get(embeds[0]),
        component.ports.inputs.get(tokens[0]),
    ) else {
        errors.push(format!(
            "workflow token-context component '{component_name}' must declare typed input \
             contracts for its inputs_embeds and token_ids companion ports; an inferred ONNX \
             port list cannot prove token-history geometry before execution"
        ));
        return;
    };
    if !matches!(
        tokens.dtype.as_str(),
        "int32" | "int64" | "uint32" | "uint64"
    ) {
        errors.push(format!(
            "workflow token-context component '{component_name}' token_ids companion has dtype \
             '{}'; token ids must use an integer dtype",
            tokens.dtype
        ));
    }
    if tokens.rank().checked_add(1) != Some(embeds.rank()) {
        errors.push(format!(
            "workflow token-context component '{component_name}' token_ids companion has rank \
             {}, but inputs_embeds has rank {}; token ids must match every embedding axis except \
             the trailing feature axis",
            tokens.rank(),
            embeds.rank()
        ));
    }
    if tokens.shape.len() + 1 != embeds.shape.len()
        || !tokens
            .shape
            .iter()
            .zip(&embeds.shape)
            .all(|(token, embed)| token == embed)
    {
        errors.push(format!(
            "workflow token-context component '{component_name}' token_ids companion geometry \
             does not match the inputs_embeds prefix; bind the original token rows and sequence \
             positions, not a reconstructed or differently packed token tensor"
        ));
    }
    if tokens.batch_layout != embeds.batch_layout {
        errors.push(format!(
            "workflow token-context component '{component_name}' token_ids companion uses {} \
             batching while inputs_embeds uses {}; both must follow the same row compaction and \
             release mapping",
            tokens.batch_layout.kind_name(),
            embeds.batch_layout.kind_name()
        ));
    }
    if tokens.padding != embeds.padding {
        errors.push(format!(
            "workflow token-context component '{component_name}' token_ids companion padding \
             does not match inputs_embeds; both must use the same valid-length companions so \
             token history never absorbs padded positions"
        ));
    }
}

/// A component that owns attention state must say which port carries the
/// sequence.
///
/// Every field of the decode ABI is resolved by role, so a component that
/// declares none yields no ABI at all — `decoder_io()` returns `None` and the
/// runtime falls back to inferring ports from shapes. That fallback is the
/// behaviour the canonical form exists to remove, and reaching it by omission
/// is silent: the document validates, the package loads, and the degradation
/// only shows up as wrong ports much later.
///
/// Transcribed `ports.inputs`/`ports.outputs` contracts do not help here and
/// are not required. An ONNX artifact already states its port names, types, and
/// ranks; what it cannot state is which of several same-typed ports is the
/// autoregressive sequence — `input_ids` and `position_ids` are both rank-2
/// `int64`. So the obligation is exactly one line of `ports.roles`, and it is
/// only owed by components the workflow says own attention state.
pub(super) fn validate_attention_component_declares_sequence_role(
    group_name: &str,
    group: &crate::schema::StateGroupContract,
    workflow: &WorkflowSpec,
    errors: &mut Vec<String>,
) {
    if !crate::decoder_abi::is_self_attention(group.kind) {
        return;
    }
    // Only a package that depends on the single-decoder lowering can be hurt by
    // a missing role. A workflow with several neural components — an
    // encoder-decoder pair, a speculative draft and verifier, a TTS talker and
    // code predictor — executes each one through its own invoke bindings, and
    // `decoder_io()` deliberately declines to nominate one of them as "the"
    // decoder. Those components own attention state without ever being asked
    // for a decode ABI, so demanding a sequence role from them would be
    // demanding a declaration nothing reads.
    let neural_components = workflow
        .components
        .values()
        .filter(|component| {
            matches!(
                component.implementation,
                crate::schema::ComponentImplementation::Onnx { .. }
                    | crate::schema::ComponentImplementation::Graph
            )
        })
        .count();
    if neural_components != 1 {
        return;
    }
    for component_name in group.ports.keys() {
        let Some(component) = workflow.components.get(component_name) else {
            continue;
        };
        if !matches!(
            component.implementation,
            crate::schema::ComponentImplementation::Onnx { .. }
                | crate::schema::ComponentImplementation::Graph
        ) {
            continue;
        }
        let declares_sequence = component.ports.roles.values().any(|role| {
            matches!(
                role,
                crate::schema::PortRole::TokenIds | crate::schema::PortRole::InputsEmbeds
            )
        });
        if !declares_sequence {
            errors.push(format!(
                "state service group '{group_name}' gives component '{component_name}' attention \
                 state, and it is the only neural component in the workflow, so the package \
                 depends on resolving a decode ABI from it; it declares no token_ids or \
                 inputs_embeds role, which leaves that ABI empty and silently falls back to \
                 inferring ports from shapes. Add \
                 pipeline.workflow.components.{component_name}.ports.roles mapping the sequence \
                 port to token_ids (or inputs_embeds). Port contracts are optional and do not \
                 substitute: a graph states its port names and types, but not which one carries \
                 the sequence"
            ));
        }
    }
}
