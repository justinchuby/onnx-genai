//! Validate metadata against runtime capabilities.

use std::collections::BTreeSet;

use crate::extensions::{
    ADAPTERS_GGUF_V1, ADAPTERS_HF_PEFT_V1, ADAPTERS_JSON_V1, ADAPTERS_SAFETENSORS_V1, ADAPTERS_V1,
    DFLASH_FLAT_BLOCK_V1, DFLASH_FLAT_BLOCK_V2, ExtensionConsumerSupport, ExtensionSurface,
    GRAMMAR_GUIDANCE_V1, ORT_LORA_ADAPTER_V1, PARAMETER_OVERLAY_V1, SPECULATIVE_V1, TELEMETRY_V1,
    TOKEN_CONTEXT_V1, admit_exact,
};
use crate::schema::{InferenceMetadata, PipelineSpec, WorkflowSpec, WorkflowStep};

mod batch_layout;
mod preprocessing_and_adapters;
mod provenance;
mod speculative_and_dflash;
mod workflow;

pub(crate) use batch_layout::validate_valid_lengths_shape;
use batch_layout::*;
use preprocessing_and_adapters::*;
pub use preprocessing_and_adapters::{PipelineValidationError, validate_pipeline_spec};
use provenance::*;
use speculative_and_dflash::*;
use workflow::*;

struct ContractObligation {
    id: &'static str,
    version: &'static str,
    action: &'static str,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
}

const CONTRACT_OBLIGATIONS: &[ContractObligation] = &[
    ContractObligation {
        id: GRAMMAR_GUIDANCE_V1.identity,
        version: GRAMMAR_GUIDANCE_V1.version,
        action: "clone",
        inputs: &["state"],
        outputs: &["next_state"],
    },
    ContractObligation {
        id: GRAMMAR_GUIDANCE_V1.identity,
        version: GRAMMAR_GUIDANCE_V1.version,
        action: "lookahead",
        inputs: &["state", "tokens", "valid_length", "transition_table"],
        outputs: &[
            "next_state",
            "consumed_length",
            "logits_mask",
            "forced_tokens",
            "forced_length",
        ],
    },
    ContractObligation {
        id: GRAMMAR_GUIDANCE_V1.identity,
        version: GRAMMAR_GUIDANCE_V1.version,
        action: "commit",
        inputs: &["state", "tokens", "valid_length", "transition_table"],
        outputs: &["next_state", "consumed_length"],
    },
    ContractObligation {
        id: TELEMETRY_V1.identity,
        version: TELEMETRY_V1.version,
        action: "start",
        inputs: &[],
        outputs: &["timestamp"],
    },
    ContractObligation {
        id: TELEMETRY_V1.identity,
        version: TELEMETRY_V1.version,
        action: "elapsed",
        inputs: &["timestamp"],
        outputs: &["duration_ms"],
    },
    ContractObligation {
        id: PARAMETER_OVERLAY_V1.identity,
        version: PARAMETER_OVERLAY_V1.version,
        action: "apply",
        inputs: &["input"],
        outputs: &["output"],
    },
];

/// Validate the metadata document's core schema and typed semantic invariants.
///
/// Optional semantic modules are admitted by the exact typed declaration that
/// owns them (for example a tool protocol, adapter ABI, or speculative
/// contract). Core workflow semantics are schema-version conformance
/// obligations and are deliberately not negotiated here.
pub fn validate(metadata: &InferenceMetadata) -> Result<(), Vec<String>> {
    validate_metadata(metadata)
}

/// Return whether `id` is a valid namespaced extension identifier such as
/// `pkg.nxrt.audio-codec` or `com.vendor.feature`. It must have at least two
/// dot-separated segments, each starting with a lowercase ASCII letter.
pub fn is_valid_extension_id(id: &str) -> bool {
    let mut segments = id.split('.');
    let mut count = 0usize;
    for segment in &mut segments {
        if segment.is_empty() {
            return false;
        }
        let bytes = segment.as_bytes();
        if !bytes[0].is_ascii_lowercase() {
            return false;
        }
        if !bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-' || *b == b'_')
        {
            return false;
        }
        count += 1;
    }
    count >= 2
}

/// Validate document-level invariants independent of runtime capabilities.
///
/// Unknown `requirement: required` extensions fail closed; unknown
/// `requirement: ignorable` extensions and profiles are safely skipped.
/// Call [`validate_metadata_with_extensions`] when a runtime implements custom
/// extensions identified by `(id, version)`.
pub fn validate_metadata(metadata: &InferenceMetadata) -> Result<(), Vec<String>> {
    validate_metadata_with_extensions(metadata, &[])
}

/// Validate document-level invariants and admit the caller's exact set of
/// supported `(id, version)` extensions.
pub fn validate_metadata_with_extensions(
    metadata: &InferenceMetadata,
    supported_extensions: &[(&str, &str)],
) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();

    if let Some(protocol) = metadata
        .package
        .as_ref()
        .and_then(|package| package.tool_protocol.as_ref())
    {
        if protocol.identity.trim().is_empty() {
            errors.push(
                "package.tool_protocol.identity must name one exact non-empty protocol identity; \
                 omit tool_protocol when the package does not support tools"
                    .to_string(),
            );
        }
        if protocol.version.trim().is_empty() {
            errors.push(
                "package.tool_protocol.version must name one exact non-empty protocol version; \
                 specify the version whose rendering and envelope semantics the package uses"
                    .to_string(),
            );
        }
    }

    if let Some(infill) = metadata
        .package
        .as_ref()
        .and_then(|package| package.infill.as_ref())
    {
        let tokens = [
            &infill.prefix_token,
            &infill.middle_token,
            &infill.suffix_token,
        ];
        if tokens.iter().any(|token| token.is_empty())
            || tokens
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != 3
        {
            errors.push("package.infill requires three distinct nonempty control token spellings; use the package tokenizer's exact registered roles".into());
        }
        if infill.additional_stop_tokens.iter().any(String::is_empty) {
            errors.push("package.infill.additional_stop_tokens contains an empty spelling; declare exact registered tokenizer tokens or omit the list".into());
        }
        if infill
            .extra_context_template
            .as_ref()
            .is_some_and(|template| template.trim().is_empty())
        {
            errors.push("package.infill.extra_context_template must be nonempty; author the file context serialization or omit the capability".into());
        }
    }
    if let Some(hw) = &metadata.hardware_requirements {
        for (field, value) in [
            ("min_memory_gb", hw.min_memory_gb),
            ("weight_memory_mb", hw.weight_memory_mb),
            ("max_activation_memory_mb", hw.max_activation_memory_mb),
            (
                "kv_cache_memory_per_1k_tokens_mb",
                hw.kv_cache_memory_per_1k_tokens_mb,
            ),
        ] {
            if let Some(v) = value
                && (!v.is_finite() || v < 0.0)
            {
                errors.push(format!(
                    "hardware_requirements.{field} must be a finite non-negative number, got {v}"
                ));
            }
        }
    }
    crate::schema::validate_graph_weights(&metadata.graph_weights, &mut errors);
    if let Some(pipeline) = &metadata.pipeline
        && let Err(error) = validate_pipeline_spec_with_extensions(pipeline, supported_extensions)
    {
        errors.extend(error.errors);
    }
    if let Some(service) = &metadata.adapters {
        validate_adapter_service(
            service,
            metadata.pipeline.as_ref().map(|p| &p.workflow),
            &mut errors,
        );
    }
    validate_schema_version(metadata, &mut errors);
    validate_preprocessing_workflow(metadata, &mut errors);
    validate_token_authority(metadata, &mut errors);
    validate_generation_contract(metadata, &mut errors);
    validate_profiles(metadata, &mut errors);
    validate_profile_decoding(metadata, &mut errors);
    validate_speculative_rollback(metadata, &mut errors);
    validate_extensions_and_admission(metadata, supported_extensions, &mut errors);

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn validate_extension_map(
    map: &std::collections::BTreeMap<String, crate::schema::MetadataExtension>,
    base_path: &str,
    supported_extensions: &[(&str, &str)],
    errors: &mut Vec<String>,
) {
    for (id, ext) in map {
        let path = format!("{base_path}.{id}");
        if !is_valid_extension_id(id) {
            errors.push(format!(
                "{path} is not a valid namespaced extension identifier; use at least two \
                 dot-separated lowercase segments (for example 'pkg.nxrt.feature' or \
                 'com.vendor.feature')"
            ));
            continue;
        }
        if ext.version.trim().is_empty() {
            errors.push(format!(
                "{path}.version must be a non-empty contract version string"
            ));
            continue;
        }
        if ext.requirement == crate::schema::ExtensionRequirement::Required
            && !supported_extensions
                .iter()
                .any(|(s_id, s_ver)| *s_id == id && *s_ver == ext.version)
        {
            errors.push(format!(
                "{path} declares required extension '{id}@{}', which this runtime does not \
                 implement; upgrade to a runtime supporting '{id}@{}', or mark \
                 requirement: ignorable if the extension is advisory",
                ext.version, ext.version
            ));
        }
    }
}

pub(super) fn validate_pipeline_extensions(
    pipeline: &PipelineSpec,
    supported_extensions: &[(&str, &str)],
    errors: &mut Vec<String>,
) {
    for (comp_name, comp) in &pipeline.workflow.components {
        validate_extension_map(
            &comp.extensions,
            &format!("pipeline.workflow.components.{comp_name}.extensions"),
            supported_extensions,
            errors,
        );
    }
    for (wf_name, wf) in &pipeline.additional_workflows {
        for (comp_name, comp) in &wf.components {
            validate_extension_map(
                &comp.extensions,
                &format!(
                    "pipeline.additional_workflows.{wf_name}.components.{comp_name}.extensions"
                ),
                supported_extensions,
                errors,
            );
        }
    }
    let check_state_group_ext = |wf: &crate::schema::WorkflowSpec,
                                 prefix: &str,
                                 errors: &mut Vec<String>| {
        if let Some(serving) = &wf.serving {
            for (group_name, group) in &serving.state_service.groups {
                if let Some(crate::schema::StateGroupProperties::Extension {
                    identity,
                    version,
                    ..
                }) = &group.properties
                {
                    let path =
                        format!("{prefix}.serving.state_service.groups.{group_name}.properties");
                    if !is_valid_extension_id(identity) {
                        errors.push(format!(
                            "{path}.identity '{identity}' is not a valid namespaced extension \
                             identifier"
                        ));
                    } else if version.trim().is_empty() {
                        errors.push(format!(
                            "{path}.version must be a non-empty contract version string"
                        ));
                    } else if !supported_extensions
                        .iter()
                        .any(|(s_id, s_ver)| *s_id == identity && *s_ver == version)
                    {
                        errors.push(format!(
                            "{path} requires state-group extension '{identity}@{version}', \
                             which this runtime does not implement"
                        ));
                    }
                }
            }
        }
    };
    check_state_group_ext(&pipeline.workflow, "pipeline.workflow", errors);
    for (wf_name, wf) in &pipeline.additional_workflows {
        check_state_group_ext(
            wf,
            &format!("pipeline.additional_workflows.{wf_name}"),
            errors,
        );
    }
}

fn validate_extensions_and_admission(
    metadata: &InferenceMetadata,
    supported_extensions: &[(&str, &str)],
    errors: &mut Vec<String>,
) {
    validate_extension_map(
        &metadata.extensions,
        "extensions",
        supported_extensions,
        errors,
    );

    if let Some(speculative) = &metadata.speculative
        && let crate::schema::SpeculativeProposalExecution::Extension {
            identity, version, ..
        } = &speculative.proposal_execution
    {
        if !is_valid_extension_id(identity) {
            errors.push(format!(
                "speculative.proposal_execution.identity '{identity}' is not a valid namespaced \
                 extension identifier"
            ));
        } else if version.trim().is_empty() {
            errors.push(
                "speculative.proposal_execution.version must be a non-empty contract version string"
                    .to_string(),
            );
        } else if !supported_extensions
            .iter()
            .any(|(s_id, s_ver)| *s_id == identity && *s_ver == version)
        {
            errors.push(format!(
                "speculative.proposal_execution requires extension '{identity}@{version}', which \
                 this runtime does not implement"
            ));
        }
    }
}

fn validate_schema_version(metadata: &InferenceMetadata, errors: &mut Vec<String>) {
    let declared = match crate::version::normalize(metadata.schema_version.as_deref()) {
        Ok(version) => version,
        Err(error) => {
            errors.push(error);
            return;
        }
    };
    if declared.major != crate::version::SUPPORTED_SCHEMA_VERSION.major
        || declared.minor > crate::version::SUPPORTED_SCHEMA_VERSION.minor
    {
        errors.push(format!(
            "this package declares inference-metadata schema version {declared}, and this build \
             reads up to {}",
            crate::version::SUPPORTED_SCHEMA_VERSION
        ));
    }
}

/// Enforce one authority for numeric token facts and one executable stop policy.
fn validate_token_authority(metadata: &InferenceMetadata, errors: &mut Vec<String>) {
    let special_tokens = metadata
        .package
        .as_ref()
        .and_then(|package| package.tokenizer.as_ref())
        .and_then(|tokenizer| tokenizer.special_tokens.as_ref());
    if let Some(tokens) = special_tokens {
        if let Some(eot) = tokens.eot_token_id
            && !tokens.eos_token_id.contains(&eot)
        {
            errors.push(format!("package.tokenizer.special_tokens.eot_token_id {eot} must belong to eos_token_id; declare the end-of-turn token in the package's generation stop set"));
        }
        let mut unique = BTreeSet::new();
        for id in &tokens.eos_token_id {
            if !unique.insert(id) {
                errors.push(format!(
                    "package.tokenizer.special_tokens.eos_token_id repeats id {id}; EOS ids are \
                     an ordered set"
                ));
            }
        }
    }

    let Some(workflow) = metadata
        .pipeline
        .as_ref()
        .map(|pipeline| &pipeline.workflow)
    else {
        return;
    };

    for (name, input) in &workflow.inputs {
        if matches!(name.as_str(), "package.eos_ids" | "package.eos_token_ids") {
            errors.push(format!(
                "workflow input '{name}' is a retired duplicate of package token facts; move its \
                     numeric ids to `package.tokenizer.special_tokens.eos_token_id` and let an \
                     optional request `eos_token_ids` role override them"
            ));
        }
        if matches!(
            &input.role,
            crate::schema::SemanticInputRole::Runtime {
                role: crate::schema::RuntimeInputRole::EosTokenIds
                    | crate::schema::RuntimeInputRole::EosTokenLengths,
                ..
            }
        ) && input.default.is_some()
        {
            errors.push(format!(
                "workflow input '{name}' is a request EOS override but declares a literal \
                     default; remove the default because package defaults derive from \
                     `package.tokenizer.special_tokens.eos_token_id`"
            ));
        }
    }

    let has_tokenizer = metadata
        .package
        .as_ref()
        .and_then(|package| package.tokenizer.as_ref())
        .is_some();
    if !has_tokenizer && metadata.speculative.is_none() {
        return;
    }

    let has_eos = special_tokens.is_some_and(|tokens| !tokens.eos_token_id.is_empty());
    validate_generation_eos_steps(&workflow.steps, workflow, has_eos, errors);

    if metadata.speculative.is_some()
        && workflow.steps.iter().any(|step| {
            matches!(
                step,
                crate::schema::WorkflowStep::Loop {
                    termination: crate::schema::WorkflowLoopTermination::GenerationEos,
                    ..
                }
            )
        })
    {
        if !has_eos {
            errors.push(
                "a speculative autoregressive package must declare non-empty \
                     `package.tokenizer.special_tokens.eos_token_id`"
                    .to_string(),
            );
        }
        if !workflow.components.values().any(|component| {
            component
                .contract
                .as_ref()
                .is_some_and(is_termination_contract)
        }) {
            errors.push(
                "a speculative autoregressive package must declare a component \
                     implementing `onnx-genai.termination-predicate` or `onnx-genai.token-policy`; \
                     this may be a portable ONNX policy graph or an explicit runtime binding, but the \
                     speculative descriptor alone does not state stop semantics"
                        .to_string(),
            );
        }
    }
}

fn validate_generation_eos_steps(
    steps: &[WorkflowStep],
    workflow: &WorkflowSpec,
    has_eos: bool,
    errors: &mut Vec<String>,
) {
    for step in steps {
        match step {
            WorkflowStep::Sequence { steps } => {
                validate_generation_eos_steps(steps, workflow, has_eos, errors);
            }
            WorkflowStep::Loop {
                setup,
                steps,
                termination,
                ..
            } => {
                if *termination == crate::schema::WorkflowLoopTermination::GenerationEos {
                    if !has_eos {
                        errors.push(
                            "a `generation_eos` workflow loop must declare non-empty \
                                 `package.tokenizer.special_tokens.eos_token_id`"
                                .to_string(),
                        );
                    }
                    let mut invoked = BTreeSet::new();
                    collect_token_policy_invocations(setup, &mut invoked);
                    collect_token_policy_invocations(steps, &mut invoked);
                    let has_policy = invoked.iter().any(|name| {
                        workflow
                            .components
                            .get(*name)
                            .and_then(|component| component.contract.as_ref())
                            .is_some_and(is_termination_contract)
                    });
                    if !has_policy {
                        errors.push(
                                "a `generation_eos` workflow loop must invoke a component declaring \
                                 `onnx-genai.termination-predicate` or `onnx-genai.token-policy`; EOS \
                                 is executable semantics, not an implicit model-family behavior"
                                    .to_string(),
                            );
                    }
                }
                validate_generation_eos_steps(setup, workflow, has_eos, errors);
                validate_generation_eos_steps(steps, workflow, has_eos, errors);
            }
            WorkflowStep::Branch { cases, default, .. } => {
                for case in cases.values() {
                    validate_generation_eos_steps(
                        std::slice::from_ref(case),
                        workflow,
                        has_eos,
                        errors,
                    );
                }
                if let Some(default) = default {
                    validate_generation_eos_steps(
                        std::slice::from_ref(default),
                        workflow,
                        has_eos,
                        errors,
                    );
                }
            }
            WorkflowStep::Invoke { .. } | WorkflowStep::Emit { .. } => {}
        }
    }
}

fn collect_token_policy_invocations<'a>(
    steps: &'a [WorkflowStep],
    invoked: &mut BTreeSet<&'a str>,
) {
    for step in steps {
        match step {
            WorkflowStep::Invoke { component, .. } => {
                invoked.insert(component);
            }
            WorkflowStep::Sequence { steps } => collect_token_policy_invocations(steps, invoked),
            WorkflowStep::Loop { setup, steps, .. } => {
                collect_token_policy_invocations(setup, invoked);
                collect_token_policy_invocations(steps, invoked);
            }
            WorkflowStep::Branch { cases, default, .. } => {
                for case in cases.values() {
                    collect_token_policy_invocations(std::slice::from_ref(case), invoked);
                }
                if let Some(default) = default {
                    collect_token_policy_invocations(std::slice::from_ref(default), invoked);
                }
            }
            WorkflowStep::Emit { .. } => {}
        }
    }
}

fn is_termination_contract(contract: &crate::schema::ComponentContract) -> bool {
    matches!(
        contract.id.as_str(),
        "onnx-genai.termination-predicate" | "onnx-genai.token-policy"
    )
}

/// Generation overrides must be structural: every overridable field binds a
/// request-sourced typed workflow input. A caller override of anything else has
/// no representation and must fail loudly instead of being silently dropped.
/// Components that execute inside the speculative region.
///
/// The region is the innermost loop body that invokes both the proposer and the
/// target, because that is the body re-run per speculated position. When the two
/// are not invoked inside a common loop there is no iterated region, and only
/// the named components are constrained.
fn speculative_region_components(
    steps: &[WorkflowStep],
    proposer: &str,
    target: &str,
) -> BTreeSet<String> {
    let mut region = BTreeSet::new();
    for step in steps {
        if find_speculative_region(step, proposer, target, &mut region) {
            return region;
        }
    }
    region.insert(proposer.to_string());
    region.insert(target.to_string());
    region
}

/// Walk for the innermost loop invoking both roles, collecting its components.
///
/// Returns true once the region has been found so the caller stops descending.
fn find_speculative_region(
    step: &WorkflowStep,
    proposer: &str,
    target: &str,
    region: &mut BTreeSet<String>,
) -> bool {
    match step {
        WorkflowStep::Loop { setup, steps, .. } => {
            // Prefer the innermost enclosing loop: a nested loop that still
            // invokes both roles is the tighter region.
            for nested in steps.iter().chain(setup) {
                if find_speculative_region(nested, proposer, target, region) {
                    return true;
                }
            }
            let mut invoked = BTreeSet::new();
            for nested in steps.iter().chain(setup) {
                collect_invoked_components(nested, &mut invoked);
            }
            if invoked.contains(proposer) && invoked.contains(target) {
                region.extend(invoked);
                return true;
            }
            false
        }
        WorkflowStep::Sequence { steps } => steps
            .iter()
            .any(|nested| find_speculative_region(nested, proposer, target, region)),
        WorkflowStep::Branch { cases, default, .. } => cases
            .values()
            .chain(default.iter().map(AsRef::as_ref))
            .any(|nested| find_speculative_region(nested, proposer, target, region)),
        WorkflowStep::Invoke { .. } | WorkflowStep::Emit { .. } => false,
    }
}

/// Every component invoked anywhere beneath a step.
fn collect_invoked_components(step: &WorkflowStep, invoked: &mut BTreeSet<String>) {
    match step {
        WorkflowStep::Invoke { component, .. } => {
            invoked.insert(component.clone());
        }
        WorkflowStep::Sequence { steps } => {
            for nested in steps {
                collect_invoked_components(nested, invoked);
            }
        }
        WorkflowStep::Loop { setup, steps, .. } => {
            for nested in steps.iter().chain(setup) {
                collect_invoked_components(nested, invoked);
            }
        }
        WorkflowStep::Branch { cases, default, .. } => {
            for nested in cases.values().chain(default.iter().map(AsRef::as_ref)) {
                collect_invoked_components(nested, invoked);
            }
        }
        WorkflowStep::Emit { .. } => {}
    }
}

/// Workflow state cells whose value leaves the package through an `emit`.
///
/// An emit names an SSA value and an output key that need not match, so a state
/// cell can reach a package output under an entirely different name. Publication
/// has to be detected on the emitted value, never on the output key.
fn emitted_state_cells(steps: &[WorkflowStep], state: &BTreeSet<&str>) -> BTreeSet<String> {
    let mut emitted = BTreeSet::new();
    for step in steps {
        collect_emitted_state_cells(step, state, &mut emitted);
    }
    emitted
}

fn collect_emitted_state_cells(
    step: &WorkflowStep,
    state: &BTreeSet<&str>,
    emitted: &mut BTreeSet<String>,
) {
    match step {
        WorkflowStep::Emit { value, .. } => {
            if state.contains(value.as_str()) {
                emitted.insert(value.clone());
            }
        }
        WorkflowStep::Sequence { steps } => {
            for nested in steps {
                collect_emitted_state_cells(nested, state, emitted);
            }
        }
        WorkflowStep::Loop { setup, steps, .. } => {
            // A loop republishes each carried cell into the enclosing scope
            // under the cell's own name, so an emit of that alias is already
            // caught by the Emit arm above.
            for nested in steps.iter().chain(setup) {
                collect_emitted_state_cells(nested, state, emitted);
            }
        }
        WorkflowStep::Branch { cases, default, .. } => {
            for nested in cases.values().chain(default.iter().map(AsRef::as_ref)) {
                collect_emitted_state_cells(nested, state, emitted);
            }
        }
        WorkflowStep::Invoke { .. } => {}
    }
}

fn validate_generation_contract(metadata: &InferenceMetadata, errors: &mut Vec<String>) {
    let Some(generation) = &metadata.generation else {
        return;
    };
    let workflow = metadata
        .pipeline
        .as_ref()
        .map(|pipeline| &pipeline.workflow);
    for (field, over) in &generation.overrides {
        if field.trim().is_empty() {
            errors.push("generation.overrides contains an empty field name".to_string());
        }
        let Some(workflow) = workflow else {
            errors.push(format!(
                "generation.overrides.{field} requires pipeline.workflow to declare the \
                 request-sourced input '{}'",
                over.input
            ));
            continue;
        };
        match workflow.inputs.get(&over.input) {
            Some(input)
                if matches!(input.source, crate::schema::WorkflowInputSource::Request)
                    && matches!(input.role, crate::schema::SemanticInputRole::Runtime { .. }) => {}
            Some(_) => errors.push(format!(
                "generation.overrides.{field} input '{}' must be a request-sourced workflow input \
                 with a versioned runtime role",
                over.input
            )),
            None => errors.push(format!(
                "generation.overrides.{field} references undeclared workflow input '{}'",
                over.input
            )),
        }
        if let Some(constraint) = &over.constraint
            && let (Some(minimum), Some(maximum)) = (constraint.minimum, constraint.maximum)
            && minimum > maximum
        {
            errors.push(format!(
                "generation.overrides.{field} constraint minimum {minimum} exceeds maximum \
                 {maximum}"
            ));
        }
    }
}

/// Profile kinds this reader can interpret. An unrecognized kind is only
/// executable by a reader that understands it; here it is either a hard
/// error (`requirement: required`) or fully skipped (`requirement:
/// ignorable`), including skipping its `decoding` block in
/// `validate_profile_decoding`.
const KNOWN_PROFILE_KINDS: &[&str] = &[
    "generation",
    "embedding",
    "reranking",
    "decision",
    "classification",
    "reward",
    "transcription",
    "realtime",
];

/// A required profile must be executable by this reader; an ignorable profile
/// may be skipped. Unknown core fields still fail through `deny_unknown_fields`.
fn validate_profiles(metadata: &InferenceMetadata, errors: &mut Vec<String>) {
    if let Err(error) = crate::realtime::realtime_contract(metadata) {
        errors.push(error);
    }
    if let Err(error) = crate::decision::decision_contract(metadata) {
        errors.push(error.to_string());
    }
    if let Err(error) = crate::task_profiles::embedding_contract(metadata) {
        errors.push(error.to_string());
    }
    if let Err(error) = crate::task_profiles::reranking_contract(metadata) {
        errors.push(error.to_string());
    }
    for (name, profile) in &metadata.profiles {
        let known = KNOWN_PROFILE_KINDS.contains(&profile.kind.as_str());
        if !known && profile.requirement == crate::schema::ProfileRequirement::Required {
            errors.push(format!(
                "profiles.{name} declares required kind '{}', which this reader cannot execute; \
                 declare requirement 'ignorable' to let strict readers skip it",
                profile.kind
            ));
            continue;
        }
        if !known || crate::task_profiles::skip_unsupported_version(profile) {
            continue;
        }
        if !profile.config.is_empty() {
            errors.push(format!(
                "profiles.{name}.config contains unexpected keys {:?} for built-in profile \
                 kind '{}' version '{}'; use the profile's typed fields or declare a custom \
                 extension under top-level `extensions`",
                profile.config.keys().collect::<Vec<_>>(),
                profile.kind,
                profile.version
            ));
        }
        let selected = metadata.pipeline.as_ref().map(|pipeline| {
            pipeline.selected_workflow(
                profile
                    .decision
                    .as_ref()
                    .and_then(|spec| spec.workflow.as_deref()),
            )
        });
        let workflow = match selected {
            Some(Ok(view)) => Some(view.program),
            Some(Err(error)) => {
                errors.push(format!("profiles.{name}: {error}"));
                continue;
            }
            None => None,
        };
        for (role, output) in &profile.outputs {
            match workflow {
                Some(workflow) if workflow.outputs.contains_key(output) => {}
                Some(_) => errors.push(format!(
                    "profiles.{name}.outputs.{role} references undeclared workflow output \
                     '{output}'"
                )),
                None => errors.push(format!(
                    "profiles.{name}.outputs.{role} requires pipeline.workflow to declare output \
                     '{output}'"
                )),
            }
        }
    }
}

/// A CTC (or other frame-synchronous) profile declares how its raw sequence
/// output becomes discrete tokens. These rules only apply to a `kind` this
/// reader recognizes: an unknown, ignorable profile is fully skippable, so its
/// `decoding` block (if any) is never interpreted either.
fn validate_profile_decoding(metadata: &InferenceMetadata, errors: &mut Vec<String>) {
    for (name, profile) in &metadata.profiles {
        if !KNOWN_PROFILE_KINDS.contains(&profile.kind.as_str())
            || crate::task_profiles::skip_unsupported_version(profile)
        {
            continue;
        }
        if profile.kind == "transcription" && profile.decoding.is_none() {
            errors.push(format!(
                "profiles.{name}.decoding is required because profiles.{name}.kind is \
                 'transcription'"
            ));
        }
        let Some(decoding) = &profile.decoding else {
            continue;
        };
        if decoding.kind == "ctc" && decoding.blank_id.is_none() {
            errors.push(format!(
                "profiles.{name}.decoding requires blank_id because kind is 'ctc'"
            ));
        }
        if decoding.time_axis == decoding.class_axis {
            errors.push(format!(
                "profiles.{name}.decoding.time_axis and class_axis must not both be axis {}",
                decoding.time_axis
            ));
        }
        if let Some(role) = &decoding.lengths
            && !profile.outputs.contains_key(role)
        {
            errors.push(format!(
                "profiles.{name}.decoding references output role '{role}' that the profile does \
                 not declare"
            ));
        }
        if decoding.kind == "ctc" {
            validate_ctc_logits_contract(metadata, name, profile, decoding, errors);
        }
        if let Some(vocabulary) = &decoding.vocabulary {
            if vocabulary.source == "inline" && vocabulary.tokens.is_empty() {
                errors.push(format!(
                    "profiles.{name}.decoding.vocabulary requires non-empty tokens because \
                     source is 'inline'"
                ));
            }
            if let Some(size) = vocabulary.size
                && !vocabulary.tokens.is_empty()
                && size != vocabulary.tokens.len()
            {
                errors.push(format!(
                    "profiles.{name}.decoding.vocabulary size {size} disagrees with tokens \
                     length {}",
                    vocabulary.tokens.len()
                ));
            }
            // A renderer resolves the delimiter and the ignore list by string
            // identity against the inline table, so a token that is absent
            // there can never match and would silently change the transcript.
            if !vocabulary.tokens.is_empty() {
                if let Some(delimiter) = &vocabulary.word_delimiter
                    && !vocabulary.tokens.contains(delimiter)
                {
                    errors.push(format!(
                        "profiles.{name}.decoding.vocabulary.word_delimiter '{delimiter}' is \
                         not present in tokens"
                    ));
                }
                for ignored in &vocabulary.ignored_tokens {
                    if !vocabulary.tokens.contains(ignored) {
                        errors.push(format!(
                            "profiles.{name}.decoding.vocabulary.ignored_tokens entry \
                             '{ignored}' is not present in tokens"
                        ));
                    }
                }
                if let Some(blank_id) = decoding.blank_id
                    && blank_id as usize >= vocabulary.tokens.len()
                {
                    errors.push(format!(
                        "profiles.{name}.decoding.blank_id {blank_id} is out of range for a \
                         vocabulary of {} tokens",
                        vocabulary.tokens.len()
                    ));
                }
            }
        }
    }
}

/// Resolve CTC through its canonical logits role and bind padded time logits
/// to the padding contract's one validity truth.
///
/// `TensorContract::padding` already validates the companion's int64 dtype,
/// shared layout, and exact outer-axis rank/shape. This cross-layer rule makes
/// the CTC decoder consume that same value by name rather than permitting a
/// missing or second, contradictory frame-count source.
fn validate_ctc_logits_contract(
    metadata: &InferenceMetadata,
    profile_name: &str,
    profile: &crate::schema::TaskProfile,
    decoding: &crate::schema::SequenceDecodingSpec,
    errors: &mut Vec<String>,
) {
    let Some(logits_output) = profile.outputs.get("logits") else {
        errors.push(format!(
            "profiles.{profile_name}.outputs.logits is required because CTC decoding reads the \
             canonical 'logits' role; map that role to the workflow output containing the \
             frame-by-class logits tensor"
        ));
        return;
    };
    let Some(workflow) = metadata
        .pipeline
        .as_ref()
        .map(|pipeline| &pipeline.workflow)
    else {
        return;
    };
    let Some(logits) = workflow.outputs.get(logits_output) else {
        return;
    };
    if decoding.time_axis >= logits.contract.rank() {
        errors.push(format!(
            "profiles.{profile_name}.decoding.time_axis {} is outside workflow output \
             '{logits_output}' rank {}",
            decoding.time_axis,
            logits.contract.rank()
        ));
        return;
    }
    if decoding.class_axis >= logits.contract.rank() {
        errors.push(format!(
            "profiles.{profile_name}.decoding.class_axis {} is outside workflow output \
             '{logits_output}' rank {}",
            decoding.class_axis,
            logits.contract.rank()
        ));
    }
    let Some(padding) = logits.contract.padding.iter().find(|padding| {
        axis_of_symbol(&logits.contract, &padding.dimension) == Some(decoding.time_axis)
    }) else {
        return;
    };
    let Some(lengths_role) = decoding.lengths.as_deref() else {
        errors.push(format!(
            "profiles.{profile_name}.decoding.lengths is required because workflow output \
             '{logits_output}' pads decoded time axis {} ('{}') with valid_lengths '{}'; CTC \
             must decode exactly that valid prefix",
            decoding.time_axis, padding.dimension, padding.valid_lengths
        ));
        return;
    };
    let Some(bound_output) = profile.outputs.get(lengths_role) else {
        return;
    };
    if bound_output != &padding.valid_lengths {
        errors.push(format!(
            "profiles.{profile_name}.decoding.lengths role '{lengths_role}' binds workflow output \
             '{bound_output}', but workflow output '{logits_output}' pads decoded time axis {} \
             ('{}') with valid_lengths '{}'; bind decoding.lengths to a profile output role \
             mapping to '{}' so padding and CTC decoding have one source of truth",
            decoding.time_axis, padding.dimension, padding.valid_lengths, padding.valid_lengths
        ));
    }
}

/// Error type for metadata operations.
#[derive(Debug, thiserror::Error)]
pub enum MetadataError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Parse error: {0}")]
    Parse(String),
    #[error("Unsupported capabilities: {0:?}")]
    Unsupported(Vec<String>),
}

// Re-export at crate level
pub use MetadataError as Error;
