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

/// Validate document-level invariants independent of runtime capabilities.
pub fn validate_metadata(metadata: &InferenceMetadata) -> Result<(), Vec<String>> {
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

    // An unreadable version is reported once, by `validate_schema_version`
    // below. Falling back to the initial version here validates the rest of the
    // document at the most permissive strictness rather than adding a second,
    // derived complaint about the same missing fact.
    let version = crate::version::normalize(metadata.schema_version.as_deref())
        .unwrap_or(crate::version::INITIAL_SCHEMA_VERSION);
    if metadata
        .package
        .as_ref()
        .and_then(|p| p.tokenizer.as_ref())
        .is_some_and(|t| t.artifacts.iter().any(|a| !a.format.is_standalone_json()))
        && let Err(error) = crate::version::gate_feature_use(
            version,
            crate::version::SchemaFeature::TokenizerArtifactFormats,
            "package.tokenizer.artifacts[].format",
        )
    {
        errors.push(error);
    }
    if let Some(infill) = metadata
        .package
        .as_ref()
        .and_then(|package| package.infill.as_ref())
    {
        if let Err(error) = crate::version::gate_feature_use(
            version,
            crate::version::SchemaFeature::InfillContext,
            "package.infill",
        ) {
            errors.push(error);
        }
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
    crate::schema::validate_graph_weights(&metadata.graph_weights, &mut errors);
    if !metadata.graph_weights.is_empty()
        && let Err(error) = crate::version::gate_feature_use(
            version,
            crate::version::SchemaFeature::GraphWeights,
            "graph_weights",
        )
    {
        errors.push(error);
    }
    if let Some(pipeline) = &metadata.pipeline
        && let Err(error) = validate_pipeline_spec(pipeline, version)
    {
        errors.extend(error.errors);
    }
    if let Some(service) = &metadata.adapters {
        if (matches!(
            &service.targets,
            crate::schema::AdapterTargetRequest::Discover { .. }
        ) || matches!(
            &service.selection,
            crate::schema::AdapterSelectionContract::Request { .. }
        )) && let Err(error) = crate::version::gate_feature_use(
            version,
            crate::version::SchemaFeature::AutomaticAdapterTargets,
            "adapters.targets/selection",
        ) {
            errors.push(error);
        }
        let mut gate_alpha = |alpha: Option<f64>, path: &str| {
            if let Some(alpha) = alpha
                && let Err(error) = crate::version::gate_signed_adapter_alpha(version, alpha, path)
            {
                errors.push(error);
            }
        };
        for (index, target) in service
            .targets
            .explicit_manifest()
            .into_iter()
            .flat_map(|manifest| manifest.targets.iter())
            .enumerate()
        {
            let path = format!("adapters.targets.manifest.targets[{index}]");
            gate_alpha(target.alpha, &format!("{path}.alpha"));
            if let Some(slice) = &target.output_slice {
                gate_alpha(slice.alpha, &format!("{path}.output_slice.alpha"));
            }
        }
        for (name, artifact) in &service.artifacts {
            let path = format!("adapters.artifacts.{name}");
            gate_alpha(Some(artifact.alpha), &format!("{path}.alpha"));
            for (index, binding) in artifact.bindings.iter().enumerate() {
                gate_alpha(binding.alpha, &format!("{path}.bindings[{index}].alpha"));
            }
        }
        for (name, artifact) in &service.artifacts {
            for (index, binding) in artifact.bindings.iter().enumerate() {
                if binding.factor_storage.is_some()
                    && let Err(error) = crate::version::gate_feature_use(
                        version,
                        crate::version::SchemaFeature::GgufFactorStorage,
                        &format!("adapters.artifacts.{name}.bindings[{index}].factor_storage"),
                    )
                {
                    errors.push(error);
                }
            }
            for (index, weight) in artifact.weights.iter().enumerate() {
                if weight.format == crate::schema::AdapterWeightFormat::Gguf
                    && let Err(error) = crate::version::gate_feature_use(
                        version,
                        crate::version::SchemaFeature::GgufAdapter,
                        &format!("adapters.artifacts.{name}.weights[{index}].format"),
                    )
                {
                    errors.push(error);
                }
            }
        }
        validate_adapter_service(
            service,
            metadata.pipeline.as_ref().map(|p| &p.workflow),
            &mut errors,
        );
    }
    validate_schema_version(metadata, &mut errors);
    validate_preprocessing_workflow(metadata, &mut errors);
    validate_token_authority(metadata, version, &mut errors);
    validate_generation_contract(metadata, &mut errors);
    validate_profiles(metadata, &mut errors);
    validate_profile_decoding(metadata, &mut errors);
    validate_speculative_rollback(metadata, &mut errors);

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// A document declares the version whose fields it actually uses.
///
/// Absence is the compatibility mechanism in a schema that denies unknown
/// fields: a package that uses no *added* field keeps loading on every runtime
/// it loaded on before, and one that uses something new needs a reader that
/// knows it. That only works if the declared version tells the truth, so a
/// document carrying a `1.1` field while claiming `1.0` is refused here rather
/// than discovered by an older runtime as a mystery unknown-field error.
///
/// The emphasis is load-bearing: absence buys nothing for a field that was
/// *reshaped* rather than added, because the old spelling is absent from the
/// new reader by construction. `token_packed` is this schema's one such case
/// while it is pre-release, and it is refused by name in
/// [`crate::parser`] instead of being read as a version mismatch it is not.
fn validate_schema_version(metadata: &InferenceMetadata, errors: &mut Vec<String>) {
    let declared = match crate::version::normalize(metadata.schema_version.as_deref()) {
        Ok(version) => version,
        Err(error) => {
            errors.push(error);
            return;
        }
    };
    if declared > crate::version::SUPPORTED_SCHEMA_VERSION {
        errors.push(format!(
            "this package declares inference-metadata schema version {declared}, and this build \
             reads up to {}",
            crate::version::SUPPORTED_SCHEMA_VERSION
        ));
        return;
    }
    if metadata.speculative.as_ref().is_some_and(|spec| {
        matches!(
            &spec.proposal_execution,
            crate::schema::SpeculativeProposalExecution::Mtp {
                state: crate::schema::MtpProposalState::AcceptedPrefix {
                    conditioning: Some(_),
                    ..
                },
                ..
            }
        )
    }) && let Err(error) = crate::version::gate_feature_use(
        declared,
        crate::version::SchemaFeature::MtpConditioningState,
        "speculative.proposal_execution.state.conditioning",
    ) {
        errors.push(error);
    }
    if let Some(path) = compressed_state_schema_feature(metadata)
        && let Err(error) = crate::version::gate_feature_use(
            declared,
            crate::version::SchemaFeature::CompressedStateGroups,
            &path,
        )
    {
        errors.push(error);
    }
    validate_output_protocol_version(metadata, declared, errors);
    if let Some(workflow) = metadata
        .pipeline
        .as_ref()
        .map(|pipeline| &pipeline.workflow)
    {
        for (component, declaration) in &workflow.components {
            for (port, role) in &declaration.ports.roles {
                if *role == crate::schema::PortRole::ImageFeatures
                    && let Err(error) = crate::version::gate_feature_use(
                        declared,
                        crate::version::SchemaFeature::ImageFeaturePorts,
                        &format!("pipeline.workflow.components.{component}.ports.roles.{port}"),
                    )
                {
                    errors.push(error);
                }
            }
        }
    }
    if metadata.pipeline.as_ref().is_some_and(|pipeline| {
        pipeline.workflow.components.values().any(|component| {
            component.contract.as_ref().is_some_and(|contract| {
                contract.id == crate::extensions::AUXILIARY_COMPUTE_V1.identity
            })
        })
    }) && declared < crate::version::PUBLICATION_MODE_SCHEMA_VERSION
    {
        errors.push(format!("onnx-genai.auxiliary-compute@1.0 requires schema_version '{}' or newer so its explicit non-decoder purpose is not silently ignored; update the package schema_version or remove the coverage declaration",crate::version::PUBLICATION_MODE_SCHEMA_VERSION));
    }
    let has_special_tokens = metadata
        .package
        .as_ref()
        .and_then(|package| package.tokenizer.as_ref())
        .and_then(|tokenizer| tokenizer.special_tokens.as_ref())
        .is_some();
    if has_special_tokens && declared < crate::version::TOKEN_AUTHORITY_SCHEMA_VERSION {
        let spelled = metadata.schema_version.as_deref().unwrap_or("<absent>");
        errors.push(format!(
            "this package declares `package.tokenizer.special_tokens`, which schema version {} \
             introduced, but \
             declares schema_version '{spelled}' ({declared}); declare schema_version '{}' so an \
             older reader refuses the package as a newer contract rather than reporting \
             `special_tokens` as an unknown field",
            crate::version::TOKEN_AUTHORITY_SCHEMA_VERSION,
            crate::version::TOKEN_AUTHORITY_SCHEMA_VERSION
        ));
    }

    fn compressed_state_schema_feature(metadata: &InferenceMetadata) -> Option<String> {
        let groups = &metadata
            .pipeline
            .as_ref()?
            .workflow
            .serving
            .as_ref()?
            .state_service
            .groups;
        groups.iter().find_map(|(name, group)| {
            let compressed = group.kind == crate::schema::StateKind::CompressedAttention
                || matches!(
                    group.properties,
                    Some(crate::schema::StateGroupProperties::CompressedAttention { .. })
                )
                || group
                    .ports
                    .values()
                    .flat_map(|ports| ports.values())
                    .any(|alias| {
                        matches!(
                            alias.role,
                            Some(
                                crate::schema::StatePortRole::CompressedKv
                                    | crate::schema::StatePortRole::CompressionCarry
                                    | crate::schema::StatePortRole::IndexKey
                                    | crate::schema::StatePortRole::IndexCarry
                            )
                        )
                    });
            compressed.then(|| format!("pipeline.workflow.serving.state_service.groups.{name}"))
        })
    }
    let has_tool_protocol = metadata
        .package
        .as_ref()
        .and_then(|package| package.tool_protocol.as_ref())
        .is_some();
    if has_tool_protocol && declared < crate::version::TOOL_PROTOCOL_SCHEMA_VERSION {
        let spelled = metadata.schema_version.as_deref().unwrap_or("<absent>");
        errors.push(format!(
            "this package declares `package.tool_protocol`, which schema version {} introduced, but \
             declares schema_version '{spelled}' ({declared}); declare schema_version '{}' so an \
             older reader refuses the package as a newer contract rather than guessing a tool protocol",
            crate::version::TOOL_PROTOCOL_SCHEMA_VERSION,
            crate::version::TOOL_PROTOCOL_SCHEMA_VERSION,
        ));
    }
    if metadata.speculative.is_some()
        && declared < crate::version::CANONICAL_SPECULATION_SCHEMA_VERSION
    {
        let spelled = metadata.schema_version.as_deref().unwrap_or("<absent>");
        errors.push(format!(
            "this package declares `speculative`, which workflow-native canonical speculation \
             schema version {} introduced, but declares schema_version '{spelled}' ({declared}); \
             declare schema_version '{}' so older runtimes fail before mutation",
            crate::version::CANONICAL_SPECULATION_SCHEMA_VERSION,
            crate::version::CANONICAL_SPECULATION_SCHEMA_VERSION
        ));
    }
    let has_token_context = metadata.pipeline.as_ref().is_some_and(|pipeline| {
        pipeline.workflow.components.values().any(|component| {
            component
                .contract
                .as_ref()
                .is_some_and(|contract| contract.id == TOKEN_CONTEXT_V1.identity)
        })
    });
    if has_token_context && declared < crate::version::TOKEN_CONTEXT_SCHEMA_VERSION {
        let spelled = metadata.schema_version.as_deref().unwrap_or("<absent>");
        errors.push(format!(
            "this package declares the {} component contract, which schema \
             version {} introduced, but declares schema_version '{spelled}' ({declared}); declare \
             schema_version '{}' so an older reader refuses the package instead of silently \
             ignoring the token-identity contract",
            TOKEN_CONTEXT_V1.wire_name(),
            crate::version::TOKEN_CONTEXT_SCHEMA_VERSION,
            crate::version::TOKEN_CONTEXT_SCHEMA_VERSION,
        ));
    }
    let has_dflash = metadata.speculative.as_ref().is_some_and(|speculative| {
        matches!(
            &speculative.proposal_execution,
            crate::schema::SpeculativeProposalExecution::DflashFlatBlock { .. }
        )
    });
    if has_dflash && declared < crate::version::DFLASH_SCHEMA_VERSION {
        let spelled = metadata.schema_version.as_deref().unwrap_or("<absent>");
        errors.push(format!(
            "this package declares DFlash flat-block proposal semantics, which schema version {} \
             introduced, but declares schema_version '{spelled}' ({declared}); declare \
             schema_version '{}' so an older reader refuses the package before ignoring its \
             target-hidden conditioning and accepted-prefix state contract",
            crate::version::DFLASH_SCHEMA_VERSION,
            crate::version::DFLASH_SCHEMA_VERSION,
        ));
    }
    let Some(feature) = batching_schema_feature(metadata) else {
        return;
    };
    let required = crate::version::BATCHING_SCHEMA_VERSION;
    if declared < required {
        let spelled = metadata.schema_version.as_deref().unwrap_or("<absent>");
        errors.push(format!(
            "this package {feature}, which schema version {required} introduced, but declares \
             schema_version '{spelled}' ({declared}). Every structure in this schema refuses \
             fields it does not know, so a reader built for {declared} would reject this document \
             with a puzzled unknown-field error; declare schema_version '{required}' so it is \
             refused for the reason that is true"
        ));
    }
}

fn validate_output_protocol_version(
    metadata: &InferenceMetadata,
    version: crate::version::SchemaVersion,
    errors: &mut Vec<String>,
) {
    let Some(workflow) = metadata
        .pipeline
        .as_ref()
        .map(|pipeline| &pipeline.workflow)
    else {
        return;
    };
    if let Err(error) = crate::version::gate_feature_field(
        version,
        crate::version::SchemaFeature::PublicationMode,
        "pipeline.workflow.publication_mode",
        workflow.publication_mode_authored,
    ) {
        errors.push(error);
    }
    for (name, output) in &workflow.outputs {
        if let Err(error) = crate::version::gate_feature_field(
            version,
            crate::version::SchemaFeature::OutputProtocols,
            &format!("pipeline.workflow.outputs.{name}.family"),
            output.family_authored,
        ) {
            errors.push(error);
        }
    }

    fn validate_steps(
        steps: &[WorkflowStep],
        version: crate::version::SchemaVersion,
        path: &str,
        errors: &mut Vec<String>,
    ) {
        for (index, step) in steps.iter().enumerate() {
            let site = format!("{path}[{index}]");
            match step {
                WorkflowStep::Sequence { steps } => {
                    validate_steps(steps, version, &format!("{site}.steps"), errors);
                }
                WorkflowStep::Loop { setup, steps, .. } => {
                    validate_steps(setup, version, &format!("{site}.setup"), errors);
                    validate_steps(steps, version, &format!("{site}.steps"), errors);
                }
                WorkflowStep::Branch { cases, default, .. } => {
                    for (case, step) in cases {
                        validate_steps(
                            std::slice::from_ref(step),
                            version,
                            &format!("{site}.cases.{case}"),
                            errors,
                        );
                    }
                    if let Some(default) = default {
                        validate_steps(
                            std::slice::from_ref(default.as_ref()),
                            version,
                            &format!("{site}.default"),
                            errors,
                        );
                    }
                }
                WorkflowStep::Emit { stream, mode, .. } => {
                    if stream.is_some()
                        && let Err(error) = crate::version::gate_feature_use(
                            version,
                            crate::version::SchemaFeature::OutputProtocols,
                            &format!("{site}.stream"),
                        )
                    {
                        errors.push(error);
                    }
                    if matches!(
                        mode,
                        crate::schema::WorkflowEmitMode::Retract
                            | crate::schema::WorkflowEmitMode::Finalize
                    ) && let Err(error) = crate::version::gate_feature_use(
                        version,
                        crate::version::SchemaFeature::OutputProtocols,
                        &format!("{site}.mode"),
                    ) {
                        errors.push(error);
                    }
                }
                WorkflowStep::Invoke { .. } => {}
            }
        }
    }

    validate_steps(&workflow.steps, version, "pipeline.workflow.steps", errors);
}

/// Enforce one authority for numeric token facts and one executable stop policy.
fn validate_token_authority(
    metadata: &InferenceMetadata,
    version: crate::version::SchemaVersion,
    errors: &mut Vec<String>,
) {
    let special_tokens = metadata
        .package
        .as_ref()
        .and_then(|package| package.tokenizer.as_ref())
        .and_then(|tokenizer| tokenizer.special_tokens.as_ref());
    if let Some(tokens) = special_tokens {
        if tokens.eot_token_id.is_some()
            && let Err(error) = crate::version::gate_feature_use(
                version,
                crate::version::SchemaFeature::PreferredEnding,
                "package.tokenizer.special_tokens.eot_token_id",
            )
        {
            errors.push(error);
        }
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

    if version < crate::version::TOKEN_AUTHORITY_SCHEMA_VERSION {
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

/// The first `1.1` field this document uses, described the way a document
/// writer would recognize it.
fn batching_schema_feature(metadata: &InferenceMetadata) -> Option<String> {
    let mut sites: Vec<(String, &crate::schema::TensorContract)> = Vec::new();
    if let Some(preprocessing) = &metadata.preprocessing {
        if preprocessing.video.is_some() {
            return Some("declares preprocessing.video".to_string());
        }
        if let Some(program) = &preprocessing.image {
            for binding in &program.outputs {
                if let Some(contract) = &binding.contract {
                    sites.push((
                        format!("preprocessing.image output '{}'", binding.name),
                        contract,
                    ));
                }
            }
        }
        if let Some(program) = &preprocessing.audio {
            for binding in &program.outputs {
                if let Some(contract) = &binding.contract {
                    sites.push((
                        format!("preprocessing.audio output '{}'", binding.name),
                        contract,
                    ));
                }
            }
        }
    }
    if let Some(workflow) = metadata
        .pipeline
        .as_ref()
        .map(|pipeline| &pipeline.workflow)
    {
        for (name, component) in &workflow.components {
            if component.batch_capacity.is_some() {
                return Some(format!(
                    "declares batch_capacity on workflow component '{name}'"
                ));
            }
        }
        for (name, input) in &workflow.inputs {
            sites.push((format!("workflow input '{name}'"), &input.contract));
        }
        for (name, output) in &workflow.outputs {
            sites.push((format!("workflow output '{name}'"), &output.contract));
        }
        for (name, state) in &workflow.state {
            sites.push((format!("workflow state '{name}'"), &state.contract));
        }
        for (component, spec) in &workflow.components {
            for (direction, ports) in [
                ("input", &spec.ports.inputs),
                ("output", &spec.ports.outputs),
            ] {
                for (port, contract) in ports {
                    sites.push((
                        format!("workflow component '{component}' {direction} '{port}'"),
                        contract,
                    ));
                }
            }
        }
    }
    for (path, contract) in sites {
        if !contract.padding.is_empty() {
            return Some(format!("declares padding on {path}"));
        }
        if !contract.batch_layout.levels().is_empty() {
            return Some(format!("declares a token_packed ownership chain on {path}"));
        }
    }
    None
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
