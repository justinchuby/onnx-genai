use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::schema::{InferenceMetadata, WorkflowNode, WorkflowSpec, WorkflowStep};

/// One preprocessing output binding, viewed independently of its modality.
///
/// Image, video, and audio programs bind processor-local values to typed SSA
/// names under identical rules, so the workflow checks below are written once
/// against this view rather than duplicated per modality.
pub(super) struct PreprocessingOutputView<'a> {
    name: &'a str,
    dtype: &'a str,
    content: &'a str,
    contract: Option<&'a crate::schema::TensorContract>,
    optional: bool,
}

impl<'a> PreprocessingOutputView<'a> {
    fn pixels(program: &'a crate::schema::VisionPreprocessingProgram) -> Vec<Self> {
        program
            .outputs
            .iter()
            .map(|output| PreprocessingOutputView {
                name: &output.name,
                dtype: &output.dtype,
                content: &output.content,
                contract: output.contract.as_ref(),
                optional: output.optional.unwrap_or(false),
            })
            .collect()
    }

    fn audio(program: &'a crate::schema::AudioPreprocessingProgram) -> Vec<Self> {
        program
            .outputs
            .iter()
            .map(|output| PreprocessingOutputView {
                name: &output.name,
                dtype: &output.dtype,
                content: &output.content,
                contract: output.contract.as_ref(),
                optional: output.optional.unwrap_or(false),
            })
            .collect()
    }
}

/// A companion a program emits carries the role that says what it is.
///
/// The reference in an ownership level says *that* a value describes a packed
/// tensor; the content role says *what a runtime may do with it*. There are two
/// ownership roles for every level and every modality — `pack_offsets` and
/// `pack_owner` — so a program that emitted an owner map under the role `pixels`
/// would be handing its caller a tensor it could only guess at.
///
/// This reaches only declarations that have a role to check, which is what makes
/// it enforceable rather than merely desirable. A preprocessing program declares
/// what each of its outputs *is*, so a program that wires some other plausible
/// int64 rank-1 vector into a level is caught here instead of at the first
/// split. A companion a component's graph produces has no such declaration — it
/// is an ONNX output port, and a port contract has nowhere to carry a content
/// role — so a level whose extent is `produced` is not asked for something its
/// half of the schema does not have.
///
/// Padding deliberately does not get the same treatment, and the difference is
/// not an inconsistency. A length vector already has established modality
/// spellings that programs legitimately emit, so no single role could be
/// demanded without breaking a program that predates the generic name. The two
/// ownership roles are new, with no legacy to accommodate, so requiring them
/// rejects nothing that exists. Both rules resolve the *reference* by name; this
/// one additionally constrains what the referenced declaration may claim to be.
pub(super) fn validate_program_companion_roles(
    kind: &str,
    outputs: &[PreprocessingOutputView<'_>],
    errors: &mut Vec<String>,
) {
    let role_of: BTreeMap<&str, &str> = outputs
        .iter()
        .map(|output| (output.name, output.content))
        .collect();
    let mut require = |referrer: &str, companion: &str, allowed: &[&str], what: &str| {
        let Some(role) = role_of.get(companion) else {
            return;
        };
        if allowed.contains(role) {
            return;
        }
        errors.push(format!(
            "preprocessing.{kind} output '{referrer}' names '{companion}' as its {what}, but that \
             output carries content role '{role}'; a companion says what it is by its role, and \
             the roles that say this are {}",
            allowed
                .iter()
                .map(|role| format!("'{role}'"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    };
    for output in outputs {
        let Some(contract) = output.contract else {
            continue;
        };
        // A `padding` entry names its length value by name, not by role. The
        // audio vocabulary already spells a length `frame_lengths` and
        // `sample_lengths`, and a program pointing its padding entry at the one
        // it already emits is right rather than in need of a second output, so
        // nothing here dispatches on which spelling it chose.
        for level in contract.batch_layout.levels() {
            require(
                output.name,
                &level.offsets,
                &[crate::schema::PACK_OFFSETS_CONTENT],
                "ownership offsets",
            );
            require(
                output.name,
                &level.owner,
                &[crate::schema::PACK_OWNER_CONTENT],
                "ownership owner map",
            );
        }
    }
}

pub(super) fn validate_preprocessing_workflow(
    metadata: &InferenceMetadata,
    errors: &mut Vec<String>,
) {
    let Some(workflow) = metadata
        .pipeline
        .as_ref()
        .map(|pipeline| &pipeline.workflow)
    else {
        return;
    };
    let preprocessing = metadata.preprocessing.as_ref();
    let programs = [
        (
            "image",
            "onnx-genai.image-preprocess",
            preprocessing
                .and_then(|spec| spec.image.as_ref())
                .map(PreprocessingOutputView::pixels),
        ),
        (
            "video",
            "onnx-genai.video-preprocess",
            preprocessing
                .and_then(|spec| spec.video.as_ref())
                .map(PreprocessingOutputView::pixels),
        ),
        (
            "audio",
            "onnx-genai.audio-preprocess",
            preprocessing
                .and_then(|spec| spec.audio.as_ref())
                .map(PreprocessingOutputView::audio),
        ),
    ];
    for (kind, abi, program_outputs) in programs {
        validate_preprocessing_program(
            workflow,
            kind,
            abi,
            program_outputs,
            crate::version::normalize(metadata.schema_version.as_deref())
                .unwrap_or(crate::version::INITIAL_SCHEMA_VERSION),
            errors,
        );
    }
}

pub(super) fn validate_preprocessing_program(
    workflow: &crate::schema::WorkflowSpec,
    kind: &str,
    abi: &str,
    program_outputs: Option<Vec<PreprocessingOutputView<'_>>>,
    version: crate::version::SchemaVersion,
    errors: &mut Vec<String>,
) {
    use crate::extensions::PreprocessingOutputScope;
    let adapters = workflow
        .components
        .iter()
        .filter_map(|(name, component)| {
            let crate::schema::ComponentImplementation::Adapter {
                abi: component_abi,
                version,
                ..
            } = &component.implementation
            else {
                return None;
            };
            if component_abi != abi {
                return None;
            }
            let scope = match PreprocessingOutputScope::for_adapter(component_abi, version) {
                Ok(scope) => scope,
                Err(error) => {
                    errors.push(format!(
                        "workflow preprocessing component '{name}' using {abi}: {error}"
                    ));
                    return None;
                }
            };
            Some((name, component, scope, version))
        })
        .collect::<Vec<_>>();
    if program_outputs.is_none() && !adapters.is_empty() {
        for version in adapters
            .iter()
            .map(|(_, _, _, version)| *version)
            .collect::<std::collections::BTreeSet<_>>()
        {
            errors.push(format!(
                "workflow adapter components using {abi}@{version} require preprocessing.{kind} metadata"
            ));
        }
        return;
    }
    let Some(program_outputs) = program_outputs else {
        return;
    };
    validate_program_companion_roles(kind, &program_outputs, errors);
    // An external feature program binds a named runtime media tensor directly;
    // an encoded program instead belongs to its workflow adapter invocation.
    if kind == "audio" && adapters.is_empty() {
        let bindings = program_outputs
            .iter()
            .filter_map(|output| {
                let input = workflow.inputs.get(output.name)?;
                (input.contract.dtype == "float32"
                    && input.contract.rank() == 3
                    && matches!(
                        input.role,
                        crate::schema::SemanticInputRole::Runtime {
                            role: crate::schema::RuntimeInputRole::Media,
                            ..
                        }
                    ))
                .then_some((output, input))
            })
            .collect::<Vec<_>>();
        if !bindings.is_empty() {
            if let Err(error) = crate::version::gate_feature_use(
                version,
                crate::version::SchemaFeature::AudioFeatureInputs,
                "preprocessing.audio feature input binding",
            ) {
                errors.push(error);
            }
            if bindings.len() != 1 {
                errors.push("preprocessing.audio external feature binding is ambiguous; declare exactly one named float32 rank-3 runtime media input".into());
            }
            for (output, input) in bindings {
                if output.dtype != "float32"
                    || output.content != "audio_features"
                    || output.optional
                    || !matches!(input.source, crate::schema::WorkflowInputSource::Request)
                {
                    errors.push(format!("preprocessing.audio output '{}' must be required float32 audio_features bound to a request-sourced media input; correct its content/dtype/source", output.name));
                }
                if let Some(contract) = output.contract
                    && !contract.representation_compatible_with(&input.contract)
                {
                    errors.push(format!("preprocessing.audio external feature output '{}' disagrees with its media input; match dtype, shape, batch layout and padding",output.name));
                }
            }
            return;
        }
    }
    if adapters.len() != 1 {
        errors.push(format!(
            "preprocessing.{kind} requires exactly one workflow adapter component using \
                 {abi}, found {}",
            adapters.len()
        ));
        return;
    }
    let (adapter_name, adapter, scope, version) = adapters[0];
    if abi == crate::extensions::IMAGE_PREPROCESS_V3.identity && version == "3" {
        if adapter.ports.inputs.len() != 2 {
            errors.push(format!(
                "workflow image preprocessing adapter '{adapter_name}' version 3 requires exactly 'encoded' and 'offsets' inputs; declare its explicit indexed-file contract"
            ));
        }
        match adapter.ports.inputs.get("offsets") {
            Some(contract)
                if contract.dtype == "int64"
                    && contract.rank() == 1
                    && !matches!(contract.shape[0], crate::schema::TensorDimension::Fixed(extent) if extent < 2) => {}
            _ => errors.push(format!(
                "workflow image preprocessing adapter '{adapter_name}' version 3 requires int64 rank-one 'offsets' with at least two boundaries; bind the ordered starts and final encoded-byte end"
            )),
        }
    }
    match adapter.ports.inputs.get("encoded") {
        Some(contract) if contract.dtype == "uint8" && contract.rank() == 1 => {}
        Some(contract) => errors.push(format!(
            "workflow {kind} preprocessing adapter '{adapter_name}' input 'encoded' must be uint8 \
                 rank 1, got {} rank {}",
            contract.dtype,
            contract.rank()
        )),
        None => errors.push(format!(
            "workflow {kind} preprocessing adapter '{adapter_name}' must declare input 'encoded'"
        )),
    }

    fn collect_invocations<'a>(
        node: &'a WorkflowNode,
        component: &str,
        outputs: &mut Vec<&'a BTreeMap<String, String>>,
    ) {
        match node {
            WorkflowNode::Sequence { nodes } => {
                for node in nodes {
                    collect_invocations(node, component, outputs);
                }
            }
            WorkflowNode::Invoke {
                component: invoked,
                outputs: invoked_outputs,
                ..
            } if invoked == component => outputs.push(invoked_outputs),
            WorkflowNode::Loop { setup, body, .. } => {
                collect_invocations(setup, component, outputs);
                collect_invocations(body, component, outputs);
            }
            WorkflowNode::Branch { cases, default, .. } => {
                for case in cases.values() {
                    collect_invocations(case, component, outputs);
                }
                if let Some(default) = default {
                    collect_invocations(default, component, outputs);
                }
            }
            WorkflowNode::Invoke { .. }
            | WorkflowNode::Emit { .. }
            | WorkflowNode::Transfer { .. }
            | WorkflowNode::ExecutionIsland { .. } => {}
        }
    }
    let Ok(compiled) = crate::lowering::compile_workflow((workflow).view()) else {
        return;
    };
    let mut invocations = Vec::new();
    collect_invocations(compiled.graph(), adapter_name, &mut invocations);
    if invocations.is_empty()
        || (scope == PreprocessingOutputScope::WorkflowValue && invocations.len() != 1)
    {
        errors.push(format!(
            "workflow {kind} preprocessing adapter '{adapter_name}' version {version} requires {}; found {} invocations",
            if scope == PreprocessingOutputScope::WorkflowValue { "exactly one invocation with workflow-scoped output names" } else { "at least one invocation with component-local output ports" },
            invocations.len()
        ));
        return;
    }
    for output in &program_outputs {
        if output.optional {
            errors.push(format!(
                "preprocessing.{kind} output '{}' cannot be optional in a workflow; every declared \
                 adapter SSA output must be materialized",
                output.name
            ));
        }
        let Some(contract) = output.contract else {
            errors.push(format!(
                "preprocessing.{kind} output '{}' must declare a TensorContract for workflow use",
                output.name
            ));
            continue;
        };
        if contract.dtype != output.dtype {
            errors.push(format!(
                "preprocessing.{kind} output '{}' dtype '{}' disagrees with its TensorContract '{}'",
                output.name, output.dtype, contract.dtype
            ));
        }
        let port = match scope {
            PreprocessingOutputScope::WorkflowValue => invocations[0]
                .iter()
                .find_map(|(port, value)| (value == output.name).then_some(port.as_str())),
            PreprocessingOutputScope::ComponentPort => {
                for invocation in &invocations {
                    if !invocation.contains_key(output.name) {
                        errors.push(format!("preprocessing.{kind} output port '{}' must be bound by every invocation of '{adapter_name}'", output.name));
                    }
                }
                Some(output.name)
            }
        };
        let Some(port) = port else {
            errors.push(format!("preprocessing.{kind} output '{}' must be a declared SSA output of adapter invocation '{adapter_name}'", output.name));
            continue;
        };
        match adapter.ports.outputs.get(port) {
            Some(port_contract) => require_compatible_tensor_contracts(
                contract,
                port_contract,
                &format!("preprocessing.{kind} output '{}'", output.name),
                errors,
            ),
            None => errors.push(format!(
                "workflow {kind} preprocessing adapter '{adapter_name}' has no output port '{port}'"
            )),
        }
    }
}

pub(super) fn require_compatible_tensor_contracts(
    source: &crate::schema::TensorContract,
    target: &crate::schema::TensorContract,
    path: &str,
    errors: &mut Vec<String>,
) {
    fn normalize(dtype: &str) -> &str {
        match dtype {
            "fp32" => "float32",
            "fp16" => "float16",
            "bf16" => "bfloat16",
            other => other,
        }
    }
    // batch_layout and padding are part of the contract: a preprocessing output
    // that claims a different row correspondence, or a different notion of which
    // entries are real, than the port it feeds would let per-request rows drift
    // out of alignment with the rest of the workflow.
    if normalize(&source.dtype) != normalize(&target.dtype)
        || source.rank() != target.rank()
        || source.shape != target.shape
        || source.batch_layout != target.batch_layout
        || source.padding != target.padding
    {
        errors.push(format!(
            "{path} has a contract incompatible with its adapter output port"
        ));
    }
}

/// All structural problems found in a pipeline specification.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid pipeline spec: {errors:?}")]
pub struct PipelineValidationError {
    pub errors: Vec<String>,
}

/// Validate the pipeline DAG and component references.
///
/// `version` is the schema version the document declares, normalized. Almost
/// every rule here is version-independent, because almost every rule describes a
/// document that never worked. A rule that instead tightens what a *working*
/// document must say is scoped to the version that introduced it, so a package
/// on the shelf keeps loading: see [`validate_emit_axis`].
pub fn validate_pipeline_spec(
    spec: &PipelineSpec,
    version: crate::version::SchemaVersion,
) -> Result<(), PipelineValidationError> {
    let mut errors = Vec::new();
    validate_workflow(&spec.workflow, version, &mut errors);
    if !spec.additional_workflows.is_empty() {
        if let Err(error) = crate::version::gate_feature_use(
            version,
            crate::version::SchemaFeature::NamedWorkflows,
            "pipeline.additional_workflows",
        ) {
            errors.push(error);
        }
        for name in spec.additional_workflows.keys() {
            match spec.selected_workflow(Some(name)) {
                Ok(view) => {
                    let resolved = view.resolved_program();
                    let mut named_errors = Vec::new();
                    validate_workflow(&resolved, version, &mut named_errors);
                    errors.extend(named_errors.into_iter().map(|error| {
                        error.replace(
                            "pipeline.workflow",
                            &format!("pipeline.additional_workflows.{name}"),
                        )
                    }));
                }
                Err(error) => errors.push(error),
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(PipelineValidationError { errors })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_adapter_selection_input(
    workflow: &WorkflowSpec,
    name: &str,
    dtype: &str,
    rank: usize,
    second_dimension: Option<usize>,
    expected_role: Option<crate::schema::RuntimeInputRole>,
    field: &str,
    errors: &mut Vec<String>,
) {
    let expected_shape = |shape: &[crate::schema::TensorDimension]| match second_dimension {
        None => matches!(
            shape,
            [crate::schema::TensorDimension::Symbol(symbol)] if symbol == "batch"
        ),
        Some(extent) => matches!(
            shape,
            [
                crate::schema::TensorDimension::Symbol(symbol),
                crate::schema::TensorDimension::Fixed(actual)
            ] if symbol == "batch" && *actual == extent as i64
        ),
    };
    match workflow.inputs.get(name) {
        Some(input)
            if input.contract.dtype == dtype
                && input.contract.rank() == rank
                && expected_shape(&input.contract.shape)
                && input.contract.batch_layout
                    == crate::schema::BatchLayout::RequestAligned { axis: 0 }
                && input.required
                && matches!(
                    &input.source,
                    crate::schema::WorkflowInputSource::Request
                        | crate::schema::WorkflowInputSource::Application { .. }
                )
                && expected_role.as_ref().is_none_or(|expected_role| {
                    matches!(
                        &input.role,
                        crate::schema::SemanticInputRole::Runtime { version, role }
                            if version == "1.0" && role == expected_role
                    )
                }) => {}
        Some(_) => errors.push(format!(
            "adapters.selection.{field} '{name}' must reference a required \
             request/application-sourced {dtype}{} workflow input with \
             batch_layout request_aligned on axis 0{}",
            if let Some(extent) = second_dimension {
                format!("[batch,{extent}]")
            } else {
                "[batch]".to_string()
            },
            expected_role
                .map(|role| format!(" and runtime role {role:?}@1.0"))
                .unwrap_or_default()
        )),
        None => errors.push(format!(
            "adapters.selection.{field} '{name}' references an undeclared workflow input"
        )),
    }
}

pub(super) fn validate_adapter_service(
    service: &crate::schema::AdapterServiceContract,
    workflow: Option<&WorkflowSpec>,
    errors: &mut Vec<String>,
) {
    if service.application_capability.trim().is_empty() {
        errors.push("adapters.application_capability must not be empty".into());
    } else if !ADAPTERS_V1.matches_wire_name(&service.application_capability) {
        errors.push(format!(
            "adapters.application_capability must be {}",
            ADAPTERS_V1.wire_name()
        ));
    }
    if service.cache.max_entries == 0 {
        errors.push("adapters.cache.max_entries must be greater than zero".into());
    }
    if service.selection.max_adapters() == 0 {
        errors.push("adapters.selection.max_adapters must be greater than zero".into());
    }
    if service.artifacts.is_empty() {
        errors.push("adapters.artifacts must not be empty".into());
    }
    if let Some(selection) = service.selection.workflow_ports() {
        if let Some(workflow) = workflow {
            validate_adapter_selection_input(
                workflow,
                &selection.segments,
                "int64",
                2,
                Some(selection.max_adapters),
                Some(crate::schema::RuntimeInputRole::AdapterSegments),
                "segments",
                errors,
            );
            validate_adapter_selection_input(
                workflow,
                &selection.adapter_counts,
                "int64",
                1,
                None,
                Some(crate::schema::RuntimeInputRole::AdapterCounts),
                "adapter_counts",
                errors,
            );
            validate_adapter_selection_input(
                workflow,
                &selection.scales,
                "float32",
                2,
                Some(selection.max_adapters),
                Some(crate::schema::RuntimeInputRole::AdapterScales),
                "scales",
                errors,
            );
            if let Some(active) = &selection.active {
                validate_adapter_selection_input(
                    workflow,
                    active,
                    "bool",
                    1,
                    None,
                    Some(crate::schema::RuntimeInputRole::AdapterActive),
                    "active",
                    errors,
                );
            }
        } else {
            for (field, value) in [
                ("segments", selection.segments.as_str()),
                ("adapter_counts", selection.adapter_counts.as_str()),
                ("scales", selection.scales.as_str()),
            ] {
                if value.trim().is_empty() {
                    errors.push(format!("adapters.selection.{field} must not be empty"));
                }
            }
        }
    }
    if let crate::schema::AdapterTargetRequest::Discover {
        component,
        source_identity,
        source_storage,
    } = &service.targets
    {
        if component.trim().is_empty() {
            errors.push("adapters.targets.component must name the exact decoder component".into());
        }
        if let Some(workflow) = workflow
            && !workflow.components.contains_key(component)
        {
            errors.push(format!(
                "adapters.targets.component {component:?} is absent from the declared workflow"
            ));
        }
        if let crate::schema::AdapterSourceParameterIdentity::OriginalParameterNames {
            metadata_property,
        } = source_identity
            && metadata_property.trim().is_empty()
        {
            errors.push("adapters.targets.source_identity.metadata_property must be nonempty; declare the importer-provided original-parameter property".into());
        }
        if let crate::schema::AdapterSourceParameterStorage::MetadataProperty { metadata_property } =
            source_storage
            && metadata_property.trim().is_empty()
        {
            errors.push("adapters.targets.source_storage.metadata_property must be nonempty; declare the per-initializer out_in/in_out storage property".into());
        }
        if workflow.is_none() && component != "model" {
            errors
                .push("adapters.targets.component must be 'model' for bare-model metadata".into());
        }
        if !matches!(
            &service.selection,
            crate::schema::AdapterSelectionContract::Request { .. }
        ) {
            errors.push("runtime adapter discovery requires adapters.selection.kind: request; workflow SSA selection ports are a different execution contract".into());
        }
        if service.portable_fallback {
            errors.push("runtime adapter discovery cannot set portable_fallback; select an executor that resolves and applies the declared target catalogue".into());
        }
        if service
            .artifacts
            .values()
            .any(|artifact| !artifact.bindings.is_empty())
        {
            errors.push("runtime adapter discovery must not include manual artifact.bindings; preserve source identities so the runtime derives all target bindings".into());
        }
    }
    let mut identities = BTreeSet::new();
    let mut indices = BTreeSet::new();
    let mut manifest_targets = BTreeMap::new();
    let mut resolved_targets = BTreeSet::new();
    for (index, target) in service
        .targets
        .explicit_manifest()
        .into_iter()
        .flat_map(|manifest| manifest.targets.iter())
        .enumerate()
    {
        let path = format!("adapters.targets.manifest.targets[{index}]");
        if target.id.trim().is_empty()
            || target.component.trim().is_empty()
            || target.initializer.trim().is_empty()
            || target.node_name.trim().is_empty()
            || target.output_name.trim().is_empty()
        {
            errors.push(format!(
                "{path} id, component, initializer, node_name, and output_name must not be empty"
            ));
        }
        if manifest_targets.insert(target.id.clone(), target).is_some() {
            errors.push(format!("{path}.id '{}' is duplicated", target.id));
        }
        if !resolved_targets.insert((
            target.component.clone(),
            target.initializer.clone(),
            target.output_slice.as_ref().map(|slice| slice.role.clone()),
            target.output_slice.as_ref().map(|slice| slice.offset),
            target.output_slice.as_ref().map(|slice| slice.width),
        )) {
            errors.push(format!(
                "{path} duplicates a resolved component/initializer/slice binding"
            ));
        }
        if target.input_features == 0 || target.output_features == 0 {
            errors.push(format!(
                "{path} input_features and output_features must be greater than zero"
            ));
        }
        if !matches!(
            target.activation_dtype.as_str(),
            "float16" | "fp16" | "float32" | "fp32" | "bfloat16" | "bf16"
        ) {
            errors.push(format!(
                "{path}.activation_dtype '{}' must be a floating-point tensor dtype",
                target.activation_dtype
            ));
        }
        if target.rank == Some(0) {
            errors.push(format!(
                "{path}.rank must be greater than zero when present"
            ));
        }
        if target
            .alpha
            .is_some_and(|alpha| !alpha.is_finite() || alpha == 0.0)
        {
            errors.push(format!(
                "{path}.alpha must be finite and nonzero when present"
            ));
        }
        if let Some(slice) = &target.output_slice
            && slice
                .alpha
                .is_some_and(|alpha| !alpha.is_finite() || alpha == 0.0)
        {
            errors.push(format!("{path}.output_slice.alpha must be finite and nonzero when present; author signed nonzero alpha or omit the policy"));
        }
        if let Some(slice) = &target.output_slice
            && (slice.role.trim().is_empty()
                || slice.width == 0
                || slice.rank == Some(0)
                || slice
                    .offset
                    .checked_add(slice.width)
                    .is_none_or(|end| end > target.output_features))
        {
            errors.push(format!(
                "{path}.output_slice role must be non-empty and its range must be within output_features"
            ));
        }
        if let Some(native) = &target.graph_inputs
            && (native.a.trim().is_empty()
                || native.b.trim().is_empty()
                || native.a == native.b
                || native.scale.as_ref().is_some_and(|scale| {
                    scale.trim().is_empty() || scale == &native.a || scale == &native.b
                }))
        {
            errors.push(format!(
                "{path}.graph_inputs must contain distinct non-empty a/b/optional-scale input names"
            ));
        }
        match workflow {
            Some(workflow) if !workflow.components.contains_key(&target.component) => {
                errors.push(format!(
                    "{path}.component '{}' is undeclared",
                    target.component
                ));
            }
            None if target.component != "model" => errors.push(format!(
                "{path}.component must be 'model' for bare-model metadata"
            )),
            _ => {}
        }
    }
    if service
        .targets
        .explicit_manifest()
        .is_some_and(|manifest| manifest.targets.is_empty())
    {
        errors.push("adapters.targets.manifest.targets must not be empty".into());
    }
    for (name, artifact) in &service.artifacts {
        let path = format!("adapters.artifacts.{name}");
        if artifact.identity.trim().is_empty() || artifact.version.trim().is_empty() {
            errors.push(format!("{path} identity and version must not be empty"));
        }
        if let Some(provenance) = &artifact.provenance
            && (provenance.producer.trim().is_empty()
                || provenance
                    .source
                    .as_ref()
                    .is_some_and(|value| value.trim().is_empty())
                || provenance
                    .revision
                    .as_ref()
                    .is_some_and(|value| value.trim().is_empty()))
        {
            errors.push(format!(
                "{path}.provenance producer and present source/revision values must not be empty"
            ));
        }
        if !indices.insert(artifact.index) {
            errors.push(format!(
                "{path}.index {} duplicates another adapter wire ID",
                artifact.index
            ));
        }
        if !identities.insert((artifact.identity.clone(), artifact.version.clone())) {
            errors.push(format!(
                "{path} duplicates adapter identity {}@{}",
                artifact.identity, artifact.version
            ));
        }
        if artifact.rank == 0 {
            errors.push(format!("{path}.rank must be greater than zero"));
        }
        if !artifact.alpha.is_finite() || artifact.alpha == 0.0 {
            errors.push(format!("{path}.alpha must be finite and nonzero"));
        }
        if !matches!(
            artifact.dtype.as_str(),
            "float16" | "fp16" | "float32" | "fp32" | "bfloat16" | "bf16"
        ) {
            errors.push(format!(
                "{path}.dtype '{}' must be a floating-point adapter dtype",
                artifact.dtype
            ));
        }
        if artifact.weights.is_empty() {
            errors.push(format!(
                "{path}.weights must declare at least one external artifact"
            ));
        }
        let mut weight_formats = BTreeSet::new();
        for (index, weight) in artifact.weights.iter().enumerate() {
            if !weight_formats.insert(weight.format.clone()) {
                errors.push(format!(
                    "{path}.weights contains duplicate format {:?}",
                    weight.format
                ));
            }
            if weight.location.trim().is_empty()
                || std::path::Path::new(&weight.location).is_absolute()
                || !weight.location.starts_with(&format!("adapters/{name}/"))
                || weight
                    .location
                    .split(['/', '\\'])
                    .any(|segment| segment == "..")
            {
                errors.push(format!(
                    "{path}.weights[{index}].location must be under package path adapters/{name}/"
                ));
            }
            if weight.loader_capability.trim().is_empty() {
                errors.push(format!(
                    "{path}.weights[{index}].loader_capability must not be empty"
                ));
            }
            let expected_loader = match weight.format {
                crate::schema::AdapterWeightFormat::Json => ADAPTERS_JSON_V1,
                crate::schema::AdapterWeightFormat::OrtGenai => ORT_LORA_ADAPTER_V1,
                crate::schema::AdapterWeightFormat::HfPeft => ADAPTERS_HF_PEFT_V1,
                crate::schema::AdapterWeightFormat::Gguf => ADAPTERS_GGUF_V1,
                crate::schema::AdapterWeightFormat::Safetensors => ADAPTERS_SAFETENSORS_V1,
            };
            if !expected_loader.matches_wire_name(&weight.loader_capability) {
                errors.push(format!(
                    "{path}.weights[{index}].loader_capability must be {} for format {:?}",
                    expected_loader.wire_name(),
                    weight.format,
                ));
            }
            match (&weight.format, &weight.scale_encoding) {
                (
                    crate::schema::AdapterWeightFormat::HfPeft
                    | crate::schema::AdapterWeightFormat::Gguf,
                    crate::schema::AdapterScaleEncoding::AlphaOverRank,
                )
                | (
                    crate::schema::AdapterWeightFormat::OrtGenai,
                    crate::schema::AdapterScaleEncoding::Baked,
                )
                | (crate::schema::AdapterWeightFormat::Gguf, _)
                | (crate::schema::AdapterWeightFormat::Json, _)
                | (crate::schema::AdapterWeightFormat::Safetensors, _) => {}
                (crate::schema::AdapterWeightFormat::HfPeft, _) => errors.push(format!(
                    "{path}.weights[{index}].scale_encoding must be alpha_over_rank for hf_peft"
                )),
                (crate::schema::AdapterWeightFormat::OrtGenai, _) => errors.push(format!(
                    "{path}.weights[{index}].scale_encoding must be baked for ort_genai"
                )),
            }
            let peft = weight.format == crate::schema::AdapterWeightFormat::HfPeft;
            if peft != weight.config_location.is_some() {
                errors.push(format!(
                    "{path}.weights[{index}] hf_peft requires config_location; other formats forbid it"
                ));
            }
            if let Some(config_location) = &weight.config_location
                && (std::path::Path::new(config_location).is_absolute()
                    || !config_location.starts_with(&format!("adapters/{name}/"))
                    || config_location
                        .split(['/', '\\'])
                        .any(|segment| segment == ".."))
            {
                errors.push(format!(
                    "{path}.weights[{index}].config_location must be under package path adapters/{name}/"
                ));
            }
        }
        if artifact.bindings.is_empty() && service.targets.explicit_manifest().is_some() {
            errors.push(format!("{path}.bindings must not be empty"));
        }
        let mut local_targets = BTreeSet::new();
        let mut local_weight_keys = BTreeSet::new();
        let has_ort_bundle = artifact
            .weights
            .iter()
            .any(|weight| weight.format == crate::schema::AdapterWeightFormat::OrtGenai);
        for (index, binding) in artifact.bindings.iter().enumerate() {
            let target_path = format!("{path}.bindings[{index}]");
            if binding.factor_storage.is_some()
                && artifact
                    .weights
                    .iter()
                    .any(|weight| weight.format != crate::schema::AdapterWeightFormat::Gguf)
            {
                errors.push(format!("{target_path}.factor_storage is only supported for GGUF-only artifacts; remove the override or declare a separate GGUF artifact"));
            }
            if binding.target.trim().is_empty() || binding.weight_key.trim().is_empty() {
                errors.push(format!(
                    "{target_path} target and weight_key must not be empty"
                ));
            }
            if !local_weight_keys.insert(binding.weight_key.clone()) {
                errors.push(format!(
                    "{path} declares duplicate weight_key '{}'",
                    binding.weight_key
                ));
            }
            let Some(target) = manifest_targets.get(&binding.target) else {
                errors.push(format!(
                    "{target_path}.target '{}' is absent from adapters.targets.manifest",
                    binding.target
                ));
                continue;
            };
            if has_ort_bundle && target.graph_inputs.is_none() {
                errors.push(format!(
                    "{target_path}.target '{}' requires graph_inputs for an ort_genai weight artifact",
                    binding.target
                ));
            }
            if binding.rank == Some(0) {
                errors.push(format!(
                    "{target_path}.rank must be greater than zero when present"
                ));
            }
            if binding
                .alpha
                .is_some_and(|alpha| !alpha.is_finite() || alpha == 0.0)
            {
                errors.push(format!(
                    "{target_path}.alpha must be finite and nonzero when present"
                ));
            }
            let effective_rank = binding.rank.unwrap_or(artifact.rank);
            let effective_alpha = binding.alpha.unwrap_or(artifact.alpha);
            if target.rank.is_some_and(|rank| rank != effective_rank) {
                errors.push(format!(
                    "{target_path} effective rank {effective_rank} violates target policy {:?}",
                    target.rank
                ));
            }
            if target.alpha.is_some_and(|alpha| alpha != effective_alpha) {
                errors.push(format!(
                    "{target_path} effective alpha {effective_alpha} violates target policy {:?}",
                    target.alpha
                ));
            }
            if let Some(slice) = &target.output_slice {
                if slice.rank.is_some_and(|rank| rank != effective_rank) {
                    errors.push(format!(
                        "{target_path} effective rank {effective_rank} violates output-slice policy {:?}",
                        slice.rank
                    ));
                }
                if slice.alpha.is_some_and(|alpha| alpha != effective_alpha) {
                    errors.push(format!(
                        "{target_path} effective alpha {effective_alpha} violates output-slice policy {:?}",
                        slice.alpha
                    ));
                }
            }
            if !local_targets.insert(binding.target.clone()) {
                errors.push(format!(
                    "{path} declares duplicate target '{}'",
                    binding.target
                ));
            }
        }
    }
    if indices
        .iter()
        .copied()
        .enumerate()
        .any(|(expected, actual)| expected != actual)
    {
        errors.push(format!(
            "adapters artifact indices must be contiguous from zero; found {indices:?}"
        ));
    }
    let Some(workflow) = workflow else {
        return;
    };
    for (name, component) in &workflow.components {
        let Some(contract) = component
            .contract
            .as_ref()
            .filter(|contract| contract.id == "onnx-genai.parameter-overlay")
        else {
            continue;
        };
        for (role, ports) in [
            ("input", &component.ports.inputs),
            ("base", &component.ports.inputs),
            ("output", &component.ports.outputs),
        ] {
            if !contract
                .bindings
                .get(role)
                .is_some_and(|port| ports.contains_key(port))
            {
                errors.push(format!("workflow parameter overlay component '{name}' must bind '{role}' to a declared port; supply the source activation and actual base projection output separately"));
            }
        }
        let string_parameter = |key: &str| match contract.parameters.get(key) {
            Some(crate::schema::ScalarValue::String(value)) if !value.trim().is_empty() => {
                Some(value.as_str())
            }
            _ => None,
        };
        let target_component = string_parameter("component");
        let target_parameter = string_parameter("parameter");
        if target_component.is_none() {
            errors.push(format!(
                "workflow parameter overlay component '{name}' must declare non-empty string parameter 'component'"
            ));
        }
        if target_parameter.is_none() {
            errors.push(format!(
                "workflow parameter overlay component '{name}' must declare non-empty string parameter 'parameter'"
            ));
        }
        if let (Some(target_component), Some(target_parameter)) =
            (target_component, target_parameter)
            && !service
                .targets
                .explicit_manifest()
                .into_iter()
                .flat_map(|manifest| manifest.targets.iter())
                .any(|target| {
                    target.component == target_component && target.initializer == target_parameter
                })
        {
            errors.push(format!(
                "workflow parameter overlay component '{name}' targets undeclared adapter parameter '{target_component}.{target_parameter}'"
            ));
        }
    }
}

/// Validate output-level publication semantics before lowering makes the
/// control-flow sites opaque. A family is declared once per output; a site may
/// only select one of that family's operations.
pub(super) fn validate_output_protocols(
    workflow: &WorkflowSpec,
    version: crate::version::SchemaVersion,
    errors: &mut Vec<String>,
) {
    if matches!(
        workflow.publication_mode,
        crate::schema::WorkflowPublicationMode::ProvisionalRevisions
    ) {
        for (name, output) in &workflow.outputs {
            if !matches!(
                output.family,
                crate::schema::WorkflowOutputFamily::Revisions { version: ref revision_version }
                    if revision_version == "1"
            ) {
                errors.push(format!(
                    "pipeline.workflow.publication_mode is provisional_revisions, but output \
                     '{name}' has family {:?}; provisional publication requires every affected \
                     output to declare `family: {{ kind: revisions, version: \"1\" }}` so its \
                     transaction can be reconciled without inventing inverse operations",
                    output.family
                ));
            }
        }
    }
    for (name, output) in &workflow.outputs {
        if output.family_authored
            && let crate::schema::WorkflowOutputFamily::Revisions {
                version: revision_version,
            } = &output.family
            && revision_version != "1"
        {
            errors.push(format!(
                "pipeline.workflow.outputs.{name}.family.version is '{revision_version}', but this runtime \
                 implements typed revision protocol version '1'; declare the exact supported \
                 version rather than relying on a compatible-looking revision"
            ));
        }
    }

    fn walk(
        steps: &[WorkflowStep],
        workflow: &WorkflowSpec,
        version: crate::version::SchemaVersion,
        path: &str,
        errors: &mut Vec<String>,
    ) {
        for (index, step) in steps.iter().enumerate() {
            let site = format!("{path}[{index}]");
            match step {
                WorkflowStep::Sequence { steps } => {
                    walk(steps, workflow, version, &format!("{site}.steps"), errors);
                }
                WorkflowStep::Loop { setup, steps, .. } => {
                    walk(setup, workflow, version, &format!("{site}.setup"), errors);
                    walk(steps, workflow, version, &format!("{site}.steps"), errors);
                }
                WorkflowStep::Branch { cases, default, .. } => {
                    for (case, step) in cases {
                        walk(
                            std::slice::from_ref(step),
                            workflow,
                            version,
                            &format!("{site}.cases.{case}"),
                            errors,
                        );
                    }
                    if let Some(default) = default {
                        walk(
                            std::slice::from_ref(default.as_ref()),
                            workflow,
                            version,
                            &format!("{site}.default"),
                            errors,
                        );
                    }
                }
                WorkflowStep::Emit {
                    value,
                    when,
                    valid_length,
                    output,
                    stream,
                    mode,
                    axis,
                } => {
                    let Some(declared) = workflow.outputs.get(output) else {
                        continue;
                    };
                    if stream.as_deref().is_some_and(str::is_empty) {
                        errors.push(format!(
                            "{site}.stream is empty for output '{output}'; name a non-empty logical \
                             stream or omit it to select the output default"
                        ));
                    }
                    let carries_payload = matches!(
                        mode,
                        crate::schema::WorkflowEmitMode::Replace
                            | crate::schema::WorkflowEmitMode::Append
                            | crate::schema::WorkflowEmitMode::Event
                    );
                    if carries_payload && value.is_empty() {
                        errors.push(format!(
                            "{site}.value is required for {mode:?} publication to output '{output}'"
                        ));
                    }
                    if !carries_payload && !value.is_empty() {
                        errors.push(format!(
                            "{site}.value names '{value}' for payloadless {mode:?} publication to \
                             output '{output}' stream '{}'; remove the value because this operation \
                             cannot carry or discard a payload",
                            stream.as_deref().unwrap_or(output)
                        ));
                    }
                    if !carries_payload
                        && (when.is_some() || valid_length.is_some() || axis.is_some())
                    {
                        errors.push(format!(
                            "{site} selects {mode:?} for output '{output}', which carries no payload \
                             and therefore cannot declare `when`, `valid_length`, or `axis`"
                        ));
                    }
                    let legacy = version < crate::version::OUTPUT_PROTOCOL_SCHEMA_VERSION
                        && !declared.family_authored;
                    let legal = if legacy {
                        true
                    } else {
                        matches!(
                            (&declared.family, mode),
                            (
                                crate::schema::WorkflowOutputFamily::Materialized,
                                crate::schema::WorkflowEmitMode::Replace
                                    | crate::schema::WorkflowEmitMode::Append,
                            ) | (
                                crate::schema::WorkflowOutputFamily::Events,
                                crate::schema::WorkflowEmitMode::Event,
                            ) | (
                                crate::schema::WorkflowOutputFamily::Revisions { .. },
                                crate::schema::WorkflowEmitMode::Append
                                    | crate::schema::WorkflowEmitMode::Replace
                                    | crate::schema::WorkflowEmitMode::Retract
                                    | crate::schema::WorkflowEmitMode::Finalize,
                            )
                        )
                    };
                    if !legal {
                        errors.push(format!(
                            "{site} selects {mode:?} for output '{output}', but its declared family \
                             {:?} does not permit that operation",
                            declared.family
                        ));
                    }
                    if !legacy
                        && matches!(
                            declared.family,
                            crate::schema::WorkflowOutputFamily::Materialized
                        )
                        && stream.is_some()
                    {
                        errors.push(format!(
                            "{site}.stream names a stream for materialized output '{output}'; \
                             materialized values have exactly one output head"
                        ));
                    }
                }
                WorkflowStep::Invoke { .. } => {}
            }
        }
    }

    walk(
        &workflow.steps,
        workflow,
        version,
        "pipeline.workflow.steps",
        errors,
    );
}
