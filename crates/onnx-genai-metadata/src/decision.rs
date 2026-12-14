//! Model-independent, non-generative decision workflow admission.
mod set_contract;
use crate::schema::DecisionSpec;
use crate::{
    InferenceMetadata, RuntimeInputRole, SemanticInputRole, TensorDimension, WorkflowInputSource,
    WorkflowOutputRole,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionFeature {
    AttentionMask,
    TokenTypeIds,
    OptionCount { vector: bool },
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionMediaInput {
    pub kind: crate::EncodedMediaKind,
    pub input: crate::task_profiles::EncodedMediaInput,
}
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionContract {
    // Prepared inputs are bound to the selected authored program, not merely
    // an equal profile name/output label in another program definition.
    program: crate::WorkflowSpec,
    profile: String,
    input_policy: std::sync::Arc<crate::DecisionInputPolicy>,
    output: String,
    prompt_tokens_output: Option<String>,
    media: Vec<DecisionMediaInput>,
    spoken_input: Option<crate::task_profiles::EncodedMediaInput>,
    spec: DecisionSpec,
    bindings: Vec<(String, DecisionFeature)>,
    sequence_length: Option<usize>,
    option_count: Option<usize>,
    label_output: Option<(String, usize)>,
}
impl DecisionContract {
    pub fn input_policy(&self) -> &std::sync::Arc<crate::DecisionInputPolicy> {
        &self.input_policy
    }
    pub fn workflow(&self) -> Option<&str> {
        self.spec.workflow.as_deref()
    }
    pub fn profile(&self) -> &str {
        &self.profile
    }
    pub fn output(&self) -> &str {
        &self.output
    }
    pub fn media(&self) -> &[DecisionMediaInput] {
        &self.media
    }
    pub fn spoken_input(&self) -> Option<&crate::task_profiles::EncodedMediaInput> {
        self.spoken_input.as_ref()
    }
    pub fn prompt_tokens_output(&self) -> Option<&str> {
        self.prompt_tokens_output.as_deref()
    }
    pub fn admit_media(
        &self,
        kinds: &[crate::EncodedMediaKind],
    ) -> Result<(), DecisionContractError> {
        if kinds.len() > self.media.len() {
            return Err(invalid(format!(
                "decision profile '{}' declares {} ordered state-media inputs, but request supplies {}; reduce media or select a compatible package",
                self.profile,
                self.media.len(),
                kinds.len()
            )));
        }
        for (index, (actual, binding)) in kinds.iter().zip(&self.media).enumerate() {
            if *actual != binding.kind {
                return Err(invalid(format!(
                    "decision state media[{index}] is {actual:?}, but profile '{}' input '{}' requires {:?}; preserve the declared mixed-media order",
                    self.profile,
                    binding.input.endpoint(),
                    binding.kind
                )));
            }
        }
        if let Some(binding) = self
            .media
            .iter()
            .skip(kinds.len())
            .find(|binding| binding.input.required)
        {
            return Err(invalid(format!(
                "decision profile '{}' omits required state-media input '{}'; supply the declared ordered media",
                self.profile,
                binding.input.endpoint()
            )));
        }
        Ok(())
    }
    pub fn admit_spoken(&self, spoken: bool) -> Result<(), DecisionContractError> {
        match (&self.spoken_input, spoken) {
            (None, true) => Err(invalid(format!(
                "decision profile '{}' does not declare spoken_instructions; supply text or select an audio-capable decision v3 package",
                self.profile
            ))),
            (Some(binding), false) if binding.required => Err(invalid(format!(
                "decision profile '{}' requires spoken instructions at '{}'; provide an input_audio question",
                self.profile,
                binding.endpoint()
            ))),
            _ => Ok(()),
        }
    }
    pub fn label_output(&self) -> Option<(&str, usize)> {
        self.label_output
            .as_ref()
            .map(|(name, width)| (name.as_str(), *width))
    }
    pub fn spec(&self) -> &DecisionSpec {
        &self.spec
    }
    pub fn bindings(&self) -> &[(String, DecisionFeature)] {
        &self.bindings
    }
    pub fn sequence_length(&self) -> Option<usize> {
        self.sequence_length
    }
    pub fn option_count(&self) -> Option<usize> {
        self.option_count
    }
}
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct DecisionContractError(String);
fn invalid(message: impl Into<String>) -> DecisionContractError {
    DecisionContractError(message.into())
}

pub fn decision_contract(
    metadata: &InferenceMetadata,
) -> Result<Option<DecisionContract>, DecisionContractError> {
    let mut result = None;
    for (name, profile) in &metadata.profiles {
        if profile.decision.is_some() {
            let version =
                crate::version::normalize(metadata.schema_version.as_deref()).map_err(invalid)?;
            crate::version::gate_feature_use(
                version,
                crate::version::SchemaFeature::DecisionProfiles,
                &format!("profiles.{name}.decision"),
            )
            .map_err(invalid)?;
            crate::version::gate_feature_field(
                version,
                crate::version::SchemaFeature::DecisionInputPolicies,
                &format!("profiles.{name}.decision.input_policy"),
                profile
                    .decision
                    .as_ref()
                    .is_some_and(|spec| spec.input_policy.is_some()),
            )
            .map_err(invalid)?;
        }
        if profile.version == "2" && profile.kind == "decision"
            || profile
                .decision
                .as_ref()
                .is_some_and(|spec| !spec.images.is_empty())
        {
            let version =
                crate::version::normalize(metadata.schema_version.as_deref()).map_err(invalid)?;
            crate::version::gate_feature_use(
                version,
                crate::version::SchemaFeature::MultimodalDecisions,
                &format!("profiles.{name}.decision.images"),
            )
            .map_err(invalid)?;
        }
        if (profile.kind == "decision" && profile.version == "3")
            || profile
                .decision
                .as_ref()
                .is_some_and(|spec| !spec.media.is_empty() || spec.spoken_instructions.is_some())
        {
            let version =
                crate::version::normalize(metadata.schema_version.as_deref()).map_err(invalid)?;
            crate::version::gate_feature_use(
                version,
                crate::version::SchemaFeature::DecisionAudio,
                &format!("profiles.{name}.decision.media"),
            )
            .map_err(invalid)?;
        }
        if profile
            .decision
            .as_ref()
            .is_some_and(|spec| spec.set.is_some())
            || (profile.kind == "decision" && profile.version == "4")
        {
            let version =
                crate::version::normalize(metadata.schema_version.as_deref()).map_err(invalid)?;
            crate::version::gate_feature_use(
                version,
                crate::version::SchemaFeature::DecisionSets,
                &format!("profiles.{name}.decision.set"),
            )
            .map_err(invalid)?;
        }
        if crate::task_profiles::skip_unsupported_version(profile) {
            continue;
        }
        if profile.kind != "decision" {
            if profile.decision.is_some() {
                return Err(invalid(format!(
                    "profiles.{name}.decision requires kind 'decision'; move decision prompting to its own task profile"
                )));
            }
            continue;
        }
        if !matches!(profile.version.as_str(), "1" | "2" | "3" | "4") {
            return Err(invalid(format!(
                "profiles.{name}.version '{}' is unsupported for decision; use version '1', '2', '3' or '4' or mark an unsupported profile ignorable",
                profile.version
            )));
        }
        if result.is_some() {
            return Err(invalid(
                "multiple decision profiles are ambiguous; declare one decision workflow contract per package",
            ));
        }
        let spec=profile.decision.as_ref().ok_or_else(||invalid(format!("profiles.{name}.decision must declare prompt_template, max_options, variants, confidence and score policies")))?;
        let valid_media = match profile.version.as_str() {
            "1" => {
                spec.images.is_empty()
                    && spec.media.is_empty()
                    && spec.spoken_instructions.is_none()
            }
            "2" => {
                !spec.images.is_empty()
                    && spec.media.is_empty()
                    && spec.spoken_instructions.is_none()
            }
            "3" => {
                spec.images.is_empty()
                    && (!spec.media.is_empty() || spec.spoken_instructions.is_some())
            }
            "4" => spec.images.is_empty() && spec.set.is_some(),
            _ => false,
        };
        if profile.version != "4" && spec.set.is_some() {
            return Err(invalid(format!(
                "profiles.{name}.decision.set requires decision version '4'; retain the independent v1-v3 contract or upgrade explicitly"
            )));
        }
        if !valid_media {
            return Err(invalid(format!(
                "profiles.{name}: decision v1 omits media; v2 requires images only; v3 requires typed media/spoken inputs without images; v4 requires set.recipe and uses typed media without the legacy images field"
            )));
        }
        if let Some(policy) = &spec.input_policy {
            policy
                .validate_definition(spec.max_options.get())
                .map_err(|e| invalid(format!("profiles.{name}.decision.{e}")))?;
        }
        let input_policy = std::sync::Arc::new(
            spec.input_policy
                .clone()
                .unwrap_or_else(crate::DecisionInputPolicy::schema_v1_10),
        );
        if (spec.set.is_none() && spec.prompt_template.trim().is_empty())
            || (spec.set.is_some() && !spec.prompt_template.is_empty())
            || profile.pooling.is_some()
            || profile.decoding.is_some()
        {
            return Err(invalid(format!(
                "profiles.{name} requires a nonempty prompt_template for v1-v3 or an authored set.recipe with omitted prompt_template for v4, and final probabilities without pooling/decoding"
            )));
        }
        let pipeline = metadata
            .pipeline
            .as_ref()
            .ok_or_else(|| invalid(format!("profiles.{name} requires pipeline.workflow")))?;
        if spec.workflow.is_some() {
            let version = crate::version::normalize(metadata.schema_version.as_deref())
                .map_err(|error| invalid(error.to_string()))?;
            crate::version::gate_feature_use(
                version,
                crate::version::SchemaFeature::NamedWorkflows,
                &format!("profiles.{name}.decision.workflow"),
            )
            .map_err(invalid)?;
        }
        let selected = pipeline
            .selected_workflow(spec.workflow.as_deref())
            .map_err(invalid)?
            .resolved_program();
        let workflow = &selected;
        if workflow.outputs.values().any(|output| {
            matches!(
                output.role,
                WorkflowOutputRole::Tokens | WorkflowOutputRole::Text
            )
        }) {
            return Err(invalid(format!(
                "profiles.{name} decision profiles must execute a non-generative workflow without text/token outputs; expose a separate decision-head workflow instead of reporting generated tokens as decisions"
            )));
        }
        let expected_outputs = if profile.version == "1" {
            1
        } else if profile.version == "4" {
            3
        } else {
            2
        };
        if profile.outputs.len() != expected_outputs
            || !profile.outputs.contains_key("probabilities")
            || (profile.version != "1" && !profile.outputs.contains_key("prompt_tokens"))
        {
            return Err(invalid(format!(
                "profiles.{name}.outputs must name probabilities (and prompt_tokens for decision v2/v3); compute calibrated option probabilities and complete media-aware usage in the workflow"
            )));
        }
        let output = &profile.outputs["probabilities"];
        let declaration=workflow.outputs.get(output).ok_or_else(||invalid(format!("profiles.{name}.outputs.probabilities references missing workflow output '{output}'")))?;
        let shape = &declaration.contract.shape;
        if declaration.role != WorkflowOutputRole::Tensor
            || !matches!(
                declaration.contract.dtype.as_str(),
                "float16" | "bfloat16" | "float32"
            )
            || !(1..=2).contains(&shape.len())
            || (shape.len() == 2 && matches!(shape[0],TensorDimension::Fixed(n) if n!=1))
        {
            return Err(invalid(format!(
                "profiles.{name}.outputs.probabilities '{output}' must be a floating [options] or [1,options] tensor; found {} {shape:?}",
                declaration.contract.dtype
            )));
        }
        let option_count=match shape.last().unwrap() {
            TensorDimension::Fixed(n)=>Some(usize::try_from(*n).ok().filter(|n|*n>0 && *n<=spec.max_options.get()).ok_or_else(||invalid(format!("profiles.{name} probability dimension must be positive and within decision.max_options")))?),
            _=>None,
        };
        if spec.set.is_some() && (shape.len() != 1 || matches!(shape[0], TensorDimension::Fixed(_)))
        {
            return Err(invalid(format!(
                "profiles.{name}.outputs.probabilities must be dynamic [offered_options] for decision sets; do not use question count or padded options as actual cardinality"
            )));
        }
        let names = if profile.version == "2" {
            spec.images.clone()
        } else {
            spec.media
                .iter()
                .map(|binding| binding.input.clone())
                .collect()
        };
        let mut used = std::collections::BTreeSet::new();
        let media = crate::task_profiles::resolve_encoded_media_inputs(
            workflow,
            &names,
            &format!(
                "profiles.{name}.decision.{}",
                if profile.version == "2" {
                    "images"
                } else {
                    "media"
                }
            ),
            &mut used,
        )
        .map_err(|error| invalid(error.to_string()))?
        .into_iter()
        .enumerate()
        .map(|(index, input)| DecisionMediaInput {
            kind: if profile.version == "2" {
                crate::EncodedMediaKind::Image
            } else {
                spec.media[index].kind
            },
            input,
        })
        .collect::<Vec<_>>();
        let spoken_input = spec
            .spoken_instructions
            .as_ref()
            .map(|endpoint| {
                crate::task_profiles::resolve_encoded_media_inputs(
                    workflow,
                    std::slice::from_ref(endpoint),
                    &format!("profiles.{name}.decision.spoken_instructions"),
                    &mut used,
                )
                .map_err(|error| invalid(error.to_string()))
                .map(|mut inputs| inputs.remove(0))
            })
            .transpose()?;
        if spoken_input.is_some()
            && matches!(
                input_policy.instructions,
                crate::DecisionInstructions::Forbidden
            )
        {
            return Err(invalid(format!(
                "profiles.{name}.decision.spoken_instructions conflicts with forbidden instructions; allow question instructions or remove the spoken endpoint"
            )));
        }
        let prompt_tokens_output = if profile.version != "1" {
            let endpoint = &profile.outputs["prompt_tokens"];
            let usage = workflow.outputs.get(endpoint).ok_or_else(|| {
                invalid(format!(
                    "profiles.{name}.outputs.prompt_tokens references missing output '{endpoint}'"
                ))
            })?;
            if usage.role != WorkflowOutputRole::Tensor
                || usage.contract.dtype != "int64"
                || usage.contract.shape.len() > 2
                || usage
                    .contract
                    .shape
                    .iter()
                    .any(|dim| matches!(dim, TensorDimension::Fixed(n) if *n != 1))
            {
                return Err(invalid(format!(
                    "profiles.{name}.outputs.prompt_tokens '{endpoint}' must be an int64 scalar or one count per single batch row"
                )));
            }
            Some(endpoint.clone())
        } else {
            None
        };
        let label_output =
            set_contract::resolve_set_contract(name, profile, spec, workflow, &mut used)?;
        let mut prompt_count = 0;
        let mut bindings = Vec::new();
        let mut sequence_length = None;
        for (input_name, input) in &workflow.inputs {
            if spec
                .set
                .as_ref()
                .is_some_and(|set| set.inputs.names().contains(&input_name.as_str()))
            {
                continue;
            }
            if media
                .iter()
                .any(|binding| binding.input.endpoint() == input_name)
                || spoken_input
                    .as_ref()
                    .is_some_and(|binding| binding.endpoint() == input_name)
            {
                continue;
            }
            let feature = match (&input.role, &input.source) {
                (
                    SemanticInputRole::Runtime {
                        role: RuntimeInputRole::PromptTokens,
                        ..
                    },
                    WorkflowInputSource::Request,
                ) => {
                    prompt_count += 1;
                    None
                }
                (_, WorkflowInputSource::Application { name }) if name == "attention_mask" => {
                    Some(DecisionFeature::AttentionMask)
                }
                (_, WorkflowInputSource::Application { name }) if name == "token_type_ids" => {
                    Some(DecisionFeature::TokenTypeIds)
                }
                (_, WorkflowInputSource::Application { name }) if name == "option_count" => {
                    Some(DecisionFeature::OptionCount {
                        vector: input.contract.shape.len() == 1,
                    })
                }
                _ if input.required && input.default.is_none() => {
                    return Err(invalid(format!(
                        "profiles.{name} required input '{input_name}' is outside its decision contract; use request prompt_tokens, application attention_mask/token_type_ids/option_count, or declare a decision v2 image endpoint"
                    )));
                }
                _ => continue,
            };
            let shape = &input.contract.shape;
            let scalar = matches!(feature, Some(DecisionFeature::OptionCount { .. }));
            if input.contract.dtype != "int64"
                || (scalar && !(shape.is_empty() || shape == &[TensorDimension::Fixed(1)]))
                || (!scalar
                    && (shape.len() != 2 || matches!(shape[0],TensorDimension::Fixed(n) if n!=1)))
            {
                return Err(invalid(format!(
                    "profiles.{name} input '{input_name}' must be int64 {} ; found {} {shape:?}",
                    if scalar {
                        "scalar or [1] option_count"
                    } else {
                        "[1,sequence] tokenizer feature"
                    },
                    input.contract.dtype
                )));
            }
            if !scalar && let TensorDimension::Fixed(n) = shape[1] {
                let length = usize::try_from(n).ok().filter(|n| *n > 0).ok_or_else(|| {
                    invalid(format!(
                        "profiles.{name} input '{input_name}' needs a positive sequence dimension"
                    ))
                })?;
                if sequence_length.is_some_and(|old| old != length) {
                    return Err(invalid(format!(
                        "profiles.{name} tokenizer inputs disagree on fixed sequence length; align their contracts"
                    )));
                }
                sequence_length = Some(length);
            }
            if let Some(feature) = feature {
                bindings.push((input_name.clone(), feature));
            }
        }
        if prompt_count == 0 {
            return Err(invalid(format!(
                "profiles.{name} requires request-sourced runtime prompt_tokens; declare a tokenizer input"
            )));
        }
        if spec.set.is_some() && (!bindings.is_empty() || sequence_length.is_some()) {
            return Err(invalid(format!(
                "profiles.{name}.decision.set requires dynamic prompt tokens and explicit set feature ports; omit legacy attention_mask/token_type_ids/option_count rather than guessing their per-question meaning"
            )));
        }
        result = Some(DecisionContract {
            profile: name.clone(),
            input_policy,
            output: output.clone(),
            prompt_tokens_output,
            media,
            spoken_input,
            spec: spec.clone(),
            bindings,
            sequence_length,
            option_count,
            label_output,
            program: selected,
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn document() -> InferenceMetadata {
        crate::parser::parse_metadata(
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../tests/fixtures/onnx_genai_workflows/decision/inference_metadata.yaml"
            )),
            Some("yaml"),
        )
        .unwrap()
    }
    #[test]
    fn decision_contract_resolves_declared_cardinality_and_skips_ignorable_future_versions() {
        let mut doc = document();
        let contract = decision_contract(&doc).unwrap().unwrap();
        assert_eq!(contract.option_count(), Some(2));
        assert_eq!(contract.output(), "decision.probabilities");
        let profile = doc.profiles.get_mut("decision_head").unwrap();
        profile.version = "future".into();
        assert!(
            decision_contract(&doc)
                .unwrap_err()
                .to_string()
                .contains("version")
        );
        doc.profiles.get_mut("decision_head").unwrap().requirement =
            crate::ProfileRequirement::Ignorable;
        assert!(decision_contract(&doc).unwrap().is_none());
    }
    #[test]
    fn decision_declarations_require_their_authored_schema_version_in_parser_and_typed_admission() {
        let mut doc = document();
        doc.schema_version = Some("v1.9".into());
        assert!(
            decision_contract(&doc)
                .unwrap_err()
                .to_string()
                .contains("minimum schema version v1.10")
        );
        let source = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/onnx_genai_workflows/decision/inference_metadata.yaml"
        ))
        .replace("schema_version: v1.10", "schema_version: v1.9");
        let error = crate::parser::parse_metadata(&source, Some("yaml"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("minimum schema version v1.10"), "{error}");
    }

    #[test]
    fn decision_profile_rejects_unexecutable_declarations_at_admission() {
        for case in 0..5 {
            let mut doc = document();
            match case {
                0 => doc.profiles.get_mut("decision_head").unwrap().decision = None,
                1 => doc.profiles.get_mut("decision_head").unwrap().kind = "embedding".into(),
                2 => {
                    doc.pipeline
                        .as_mut()
                        .unwrap()
                        .workflow
                        .outputs
                        .get_mut("decision.probabilities")
                        .unwrap()
                        .contract
                        .dtype = "int64".into()
                }
                3 => {
                    doc.pipeline
                        .as_mut()
                        .unwrap()
                        .workflow
                        .inputs
                        .get_mut("question.ids")
                        .unwrap()
                        .source = WorkflowInputSource::Application {
                        name: "unknown".into(),
                    }
                }
                _ => {
                    let mut profile = doc.profiles["decision_head"].clone();
                    profile.decision.as_mut().unwrap().prompt_template.clear();
                    doc.profiles.insert("decision_head".into(), profile);
                }
            }
            assert!(decision_contract(&doc).is_err(), "case {case}");
        }
    }
}

#[cfg(test)]
mod image_contract_tests {
    use super::*;
    fn document() -> InferenceMetadata {
        crate::parse_metadata(include_str!(
            "../../../tests/fixtures/onnx_genai_workflows/decision_images/inference_metadata.yaml"
        ), None)
        .unwrap()
    }
    #[test]
    fn decision_images_have_parser_and_typed_version_gates() {
        let source = include_str!(
            "../../../tests/fixtures/onnx_genai_workflows/decision_images/inference_metadata.yaml"
        );
        let error = crate::parse_metadata(
            &source.replace("schema_version: v1.14", "schema_version: v1.13"),
            None,
        )
        .unwrap_err();
        assert!(error.to_string().contains("v1.14"), "{error}");
        let mut metadata = document();
        metadata.schema_version = Some("v1.13".into());
        let error = decision_contract(&metadata).unwrap_err();
        assert!(error.to_string().contains("v1.14"), "{error}");
    }
    #[test]
    fn decision_images_resolve_positions_usage_and_reject_invalid_bindings() {
        let metadata = document();
        let contract = decision_contract(&metadata).unwrap().unwrap();
        assert_eq!(contract.media().len(), 3);
        assert_eq!(contract.prompt_tokens_output(), Some("usage"));
        contract
            .admit_media(&[crate::EncodedMediaKind::Image; 3])
            .unwrap();
        assert!(
            contract
                .admit_media(&[crate::EncodedMediaKind::Image; 2])
                .unwrap_err()
                .to_string()
                .contains("omits required")
        );
        for mutation in 0..5 {
            let mut metadata = document();
            let profile = metadata.profiles.get_mut("decision_head").unwrap();
            match mutation {
                0 => profile.version = "1".into(),
                1 => profile
                    .decision
                    .as_mut()
                    .unwrap()
                    .images
                    .push("request.query_picture".into()),
                2 => {
                    profile.outputs.remove("prompt_tokens");
                }
                3 => {
                    metadata
                        .pipeline
                        .as_mut()
                        .unwrap()
                        .workflow
                        .inputs
                        .get_mut("request.query_picture")
                        .unwrap()
                        .contract
                        .dtype = "float32".into()
                }
                4 => {
                    metadata
                        .pipeline
                        .as_mut()
                        .unwrap()
                        .workflow
                        .outputs
                        .get_mut("usage")
                        .unwrap()
                        .contract
                        .dtype = "float32".into()
                }
                _ => unreachable!(),
            }
            assert!(
                decision_contract(&metadata).is_err(),
                "invalid mutation {mutation} admitted"
            );
        }
    }
}

#[cfg(test)]
mod audio_contract_tests {
    use super::*;
    const SOURCE: &str = include_str!(
        "../../../tests/fixtures/onnx_genai_workflows/decision_audio/inference_metadata.yaml"
    );
    fn document() -> InferenceMetadata {
        crate::parse_metadata(SOURCE, None).unwrap()
    }
    #[test]
    fn decision_audio_has_parser_and_typed_schema_floor() {
        let error = crate::parse_metadata(&SOURCE.replace("v1.15", "v1.14"), None).unwrap_err();
        assert!(error.to_string().contains("v1.15"), "{error}");
        let mut metadata = document();
        metadata.schema_version = Some("v1.14".into());
        let error = decision_contract(&metadata).unwrap_err();
        assert!(error.to_string().contains("v1.15"), "{error}");
    }
    #[test]
    fn decision_audio_proves_kind_order_and_required_spoken_endpoint() {
        use crate::EncodedMediaKind::{Audio, Image};
        let contract = decision_contract(&document()).unwrap().unwrap();
        contract.admit_media(&[Image, Audio]).unwrap();
        contract.admit_spoken(true).unwrap();
        assert_eq!(
            contract.spoken_input().unwrap().endpoint(),
            "question.audio"
        );
        assert!(contract.admit_media(&[Audio, Image]).is_err());
        assert!(contract.admit_media(&[Image]).is_err());
        assert!(contract.admit_spoken(false).is_err());
        for case in 0..7 {
            let mut metadata = document();
            let profile = metadata.profiles.get_mut("decision_head").unwrap();
            let spec = profile.decision.as_mut().unwrap();
            match case {
                0 => spec.spoken_instructions = Some(spec.media[0].input.clone()),
                1 => spec.media[1].input = spec.media[0].input.clone(),
                2 => spec.images.push("state.picture".into()),
                3 => profile.version = "2".into(),
                4 => {
                    profile.outputs.remove("prompt_tokens");
                }
                5 => {
                    spec.input_policy.as_mut().unwrap().instructions =
                        crate::DecisionInstructions::Forbidden
                }
                6 => {
                    metadata
                        .pipeline
                        .as_mut()
                        .unwrap()
                        .workflow
                        .inputs
                        .get_mut("question.audio")
                        .unwrap()
                        .contract
                        .dtype = "float32".into()
                }
                _ => unreachable!(),
            }
            assert!(
                decision_contract(&metadata).is_err(),
                "invalid case {case} admitted"
            );
        }
    }
}

#[cfg(test)]
mod set_tests {
    use super::*;
    fn source() -> serde_json::Value {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/onnx_genai_workflows/decision_sets/inference_metadata.json"
        )))
        .unwrap()
    }
    fn admit(value: &serde_json::Value) -> Result<Option<DecisionContract>, DecisionContractError> {
        decision_contract(&crate::parser::parse_metadata_json(value).unwrap())
    }
    #[test]
    fn decision_set_schema_and_typed_admission_require_the_same_versioned_ports() {
        let mut value = source();
        value["schema_version"] = serde_json::json!("v1.23");
        let error = crate::parser::parse_metadata_json(&value)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("storage_policy") && error.contains("v1.25"),
            "{error}"
        );
        let mut metadata = crate::parser::parse_metadata_json(&source()).unwrap();
        let contract = decision_contract(&metadata).unwrap().unwrap();
        assert_eq!(contract.label_output(), Some(("label_logits", 32)));
        metadata.schema_version = Some("v1.23".into());
        let error = decision_contract(&metadata).unwrap_err().to_string();
        assert!(error.contains("v1.25"), "{error}");
    }
    #[test]
    fn decision_set_ports_roles_and_actual_output_label_width_fail_closed() {
        for (field, expected) in [
            ("mask", "attention_bias"),
            ("roles", "distinct"),
            ("labels", "labels"),
            ("output", "fixed"),
            ("missing", "absent"),
            ("version", "version '4'"),
        ] {
            let mut value = source();
            match field {
                "mask" => {
                    value["pipeline"]["workflow"]["inputs"]["set.attention_bias"]["contract"]["dtype"] =
                        serde_json::json!("bool")
                }
                "roles" => {
                    value["profiles"]["decision_head"]["decision"]["set"]["span_codes"]["answer"] =
                        serde_json::json!(0)
                }
                "labels" => {
                    value["profiles"]["decision_head"]["decision"]["set"]["labels"] =
                        serde_json::json!(["hello"])
                }
                "output" => {
                    value["pipeline"]["workflow"]["outputs"]["label_logits"]["contract"]["shape"] =
                        serde_json::json!(["questions", "unknown_width"])
                }
                "missing" => {
                    value["pipeline"]["workflow"]["inputs"]
                        .as_object_mut()
                        .unwrap()
                        .remove("set.label_ids");
                }
                "version" => value["profiles"]["decision_head"]["version"] = serde_json::json!("3"),
                _ => unreachable!(),
            }
            let error = admit(&value).unwrap_err().to_string();
            assert!(error.contains(expected), "{field}: {error}");
        }
    }
    #[test]
    fn decision_set_media_grouping_is_explicit_and_does_not_reinterpret_declared_mixed_order() {
        let mut value = source();
        value["profiles"]["decision_head"]["decision"]["media"] = serde_json::json!([
            {"kind":"audio","input":"media.audio"},{"kind":"image","input":"media.image"}]);
        for (endpoint, symbol) in [
            ("media.audio", "audio_bytes"),
            ("media.image", "image_bytes"),
        ] {
            value["pipeline"]["workflow"]["inputs"][endpoint] = serde_json::json!({"contract":{"dtype":"uint8","shape":[symbol]},"role":{"kind":"opaque"},"source":{"kind":"application","name":endpoint},"required":true});
        }
        let contract = admit(&value).unwrap().unwrap();
        contract
            .admit_media(&[
                crate::EncodedMediaKind::Audio,
                crate::EncodedMediaKind::Image,
            ])
            .unwrap();
        assert!(
            contract
                .admit_media(&[
                    crate::EncodedMediaKind::Image,
                    crate::EncodedMediaKind::Audio
                ])
                .is_err()
        );
        value["profiles"]["decision_head"]["decision"]["set"]["media_order"] =
            serde_json::json!("grouped_kinds");
        let error = admit(&value).unwrap_err().to_string();
        assert!(error.contains("image endpoints before audio"), "{error}");
    }

    #[test]
    fn private_workflow_storage_is_explicit_versioned_and_old_default_serialization_is_unchanged() {
        let mut value = source();
        value["profiles"] = serde_json::json!({});
        value["schema_version"] = serde_json::json!("v1.24");
        for policy in ["private_host", "reusable"] {
            value["pipeline"]["workflow"]["storage_policy"] = serde_json::json!(policy);
            let cause = crate::parser::parse_metadata_json(&value)
                .unwrap_err()
                .to_string();
            assert!(
                cause.contains("storage_policy") && cause.contains("v1.25"),
                "{cause}"
            );
        }
        value["pipeline"]["workflow"]
            .as_object_mut()
            .unwrap()
            .remove("storage_policy");
        let mut metadata = crate::parser::parse_metadata_json(&value).unwrap();
        let spec = metadata.pipeline.as_mut().unwrap();
        assert_eq!(
            spec.workflow.storage_policy,
            crate::WorkflowStoragePolicy::Reusable
        );
        let serialized = serde_json::to_value(&spec.workflow).unwrap();
        assert!(serialized.get("storage_policy").is_none());
        spec.workflow.storage_policy = crate::WorkflowStoragePolicy::PrivateHost;
        let cause = crate::validation::validate_pipeline_spec(
            spec,
            crate::version::SchemaVersion::new(1, 24),
        )
        .unwrap_err()
        .to_string();
        assert!(
            cause.contains("storage_policy") && cause.contains("v1.25"),
            "{cause}"
        );
        crate::validation::validate_pipeline_spec(spec, crate::version::SchemaVersion::new(1, 25))
            .unwrap();
    }
}

#[cfg(test)]
mod named_program_tests {
    use super::*;
    fn document() -> InferenceMetadata {
        crate::parse_metadata(
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../tests/fixtures/onnx_genai_workflows/decision/inference_metadata.yaml"
            )),
            Some("yaml"),
        )
        .unwrap()
    }
    fn with_named(mut metadata: InferenceMetadata) -> InferenceMetadata {
        metadata.schema_version = Some("v1.26".into());
        let pipeline = metadata.pipeline.as_mut().unwrap();
        let mut decision = pipeline.workflow.clone();
        decision.components = Default::default();
        pipeline
            .additional_workflows
            .insert("judge".into(), decision);
        metadata
            .profiles
            .get_mut("decision_head")
            .unwrap()
            .decision
            .as_mut()
            .unwrap()
            .workflow = Some("judge".into());
        // Raising the authored version also authors the formerly implicit
        // request rules; production admission never supplies this fallback.
        metadata
            .profiles
            .get_mut("decision_head")
            .unwrap()
            .decision
            .as_mut()
            .unwrap()
            .input_policy = Some(crate::DecisionInputPolicy::schema_v1_10());
        // The root can now publish generation tokens. They must not invalidate
        // the different decision program selected by this same package.
        pipeline.workflow.outputs.values_mut().next().unwrap().role =
            crate::WorkflowOutputRole::Tokens;
        metadata
    }
    #[test]
    fn named_decision_uses_selected_outputs_and_canonical_shared_registry() {
        let metadata = with_named(document());
        let contract = decision_contract(&metadata).unwrap().unwrap();
        assert_eq!(contract.workflow(), Some("judge"));
        let pipeline = metadata.pipeline.as_ref().unwrap();
        let view = pipeline.selected_workflow(contract.workflow()).unwrap();
        assert!(std::ptr::eq(view.components, &pipeline.workflow.components));
        let program = view.resolved_program();
        assert!(
            program
                .components
                .shares_storage_with(&pipeline.workflow.components)
        );
        assert!(pipeline.additional_workflows["judge"].components.is_empty());
        assert!(crate::lowering::compile_workflow(view).is_ok());
    }
    #[test]
    fn named_decision_rejects_old_version_missing_selector_target_and_duplicate_registry_then_retries()
     {
        let mut metadata = with_named(document());
        metadata.schema_version = Some("v1.25".into());
        assert!(
            decision_contract(&metadata)
                .unwrap_err()
                .to_string()
                .contains("v1.26")
        );
        metadata.schema_version = Some("v1.26".into());
        metadata
            .profiles
            .get_mut("decision_head")
            .unwrap()
            .decision
            .as_mut()
            .unwrap()
            .workflow = Some("absent".into());
        assert!(
            decision_contract(&metadata)
                .unwrap_err()
                .to_string()
                .contains("absent")
        );
        metadata
            .profiles
            .get_mut("decision_head")
            .unwrap()
            .decision
            .as_mut()
            .unwrap()
            .workflow = Some("judge".into());
        let pipeline = metadata.pipeline.as_mut().unwrap();
        pipeline
            .additional_workflows
            .get_mut("judge")
            .unwrap()
            .components = pipeline.workflow.components.clone();
        assert!(
            decision_contract(&metadata)
                .unwrap_err()
                .to_string()
                .contains("components")
        );
        metadata
            .pipeline
            .as_mut()
            .unwrap()
            .additional_workflows
            .get_mut("judge")
            .unwrap()
            .components = Default::default();
        assert!(decision_contract(&metadata).is_ok());
    }
}
