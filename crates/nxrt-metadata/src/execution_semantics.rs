//! Explicit semantics for ONNX work outside a logical decoder invocation.
use crate::schema::{
    ComponentImplementation, PortRole, ScalarValue, StateKind, WorkflowComponent, WorkflowSpec,
};

pub const AUXILIARY_COMPUTE_CONTRACT: &str = crate::extensions::AUXILIARY_COMPUTE_V1.identity;

/// These operations can execute real provider work while remaining outside
/// llama's logical autoregressive decoder counters. None selects output tokens.
/// Input preparation and feature encoding preserve the logical history of every
/// causal state they derive from; they cannot advance, rewind or reset it.
/// State initialization discards any inherited history authority instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuxiliaryComputePurpose {
    InputPreparation,
    FeatureEncoding,
    StateInitialization,
}

/// No history proof is inferred from an initializer's output shape or zeros.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuxiliaryStateHistory {
    Unspecified,
    Empty,
}

/// A validated exact extension declaration. Only this resolver can mint the
/// optional fresh-history authority; callers cannot construct it from a purpose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuxiliaryComputeContract {
    purpose: AuxiliaryComputePurpose,
    state_history: AuxiliaryStateHistory,
}
impl AuxiliaryComputeContract {
    pub fn purpose(self) -> AuxiliaryComputePurpose {
        self.purpose
    }
    pub fn state_history(self) -> AuxiliaryStateHistory {
        self.state_history
    }
}

/// Resolve a declaration, never infer a purpose from graph/node/model names.
/// A recognized but malformed declaration is an admission error, not absence.
pub fn auxiliary_compute_contract(
    workflow: &WorkflowSpec,
    name: &str,
    component: &WorkflowComponent,
) -> Result<Option<AuxiliaryComputeContract>, String> {
    let Some(contract) = component
        .contract
        .as_ref()
        .filter(|contract| contract.id == AUXILIARY_COMPUTE_CONTRACT)
    else {
        return Ok(None);
    };
    let fail = |reason: &str| {
        format!(
            "workflow component '{name}' {AUXILIARY_COMPUTE_CONTRACT}@{} {reason}; declare an ONNX non-decoder purpose input_preparation, feature_encoding or state_initialization with version 1.0, or remove this coverage claim",
            contract.version
        )
    };
    if contract.version != crate::extensions::AUXILIARY_COMPUTE_V1.version {
        return Err(fail("has an unsupported version"));
    }
    if !matches!(
        component.implementation,
        ComponentImplementation::Onnx { .. } | ComponentImplementation::Graph
    ) {
        return Err(fail("requires an actual ONNX implementation"));
    }
    if !contract.bindings.is_empty()
        || contract
            .parameters
            .keys()
            .any(|key| !matches!(key.as_str(), "purpose" | "state_history"))
    {
        return Err(fail(
            "requires purpose and only optional state_history on state_initialization, with no semantic port substitutions",
        ));
    }
    let purpose = match contract.parameters.get("purpose") {
        Some(ScalarValue::String(value)) if value == "input_preparation" => {
            AuxiliaryComputePurpose::InputPreparation
        }
        Some(ScalarValue::String(value)) if value == "feature_encoding" => {
            AuxiliaryComputePurpose::FeatureEncoding
        }
        Some(ScalarValue::String(value)) if value == "state_initialization" => {
            AuxiliaryComputePurpose::StateInitialization
        }
        _ => return Err(fail("has no supported explicit purpose")),
    };
    let state_history = match contract.parameters.get("state_history") {
        None => AuxiliaryStateHistory::Unspecified,
        Some(ScalarValue::String(value))
            if purpose == AuxiliaryComputePurpose::StateInitialization && value == "empty" =>
        {
            AuxiliaryStateHistory::Empty
        }
        Some(_) if purpose != AuxiliaryComputePurpose::StateInitialization => {
            return Err(fail(
                "allows state_history only for state_initialization; remove the history claim from other purposes",
            ));
        }
        Some(_) => {
            return Err(fail(
                "supports only state_history: empty; omit it for restored, prefilled or otherwise unproven history",
            ));
        }
    };
    for (port, role) in &component.ports.roles {
        if component.ports.outputs.contains_key(port)
            && (*role == PortRole::Logits
                || (*role == PortRole::TokenIds
                    && purpose != AuxiliaryComputePurpose::InputPreparation))
        {
            return Err(fail(
                "cannot exclude a logits producer or output-token selection from logical decoder accounting",
            ));
        }
    }
    if workflow.serving.as_ref().is_some_and(|serving| {
        serving.state_service.groups.values().any(|group| {
            group.ports.contains_key(name)
                && !matches!(group.kind, StateKind::Encoder | StateKind::CrossAttention)
        })
    }) {
        return Err(fail(
            "cannot claim non-decoder work while invoking a causal decoder state group",
        ));
    }
    Ok(Some(AuxiliaryComputeContract {
        purpose,
        state_history,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn workflow() -> WorkflowSpec {
        let metadata: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/onnx_genai_workflows/mixed_media_decoder/inference_metadata.yaml"
        )))
        .unwrap();
        serde_json::from_value(metadata["pipeline"]["workflow"].clone()).unwrap()
    }
    fn auxiliary(purpose: &str) -> WorkflowComponent {
        serde_json::from_value(json!({"implementation":{"kind":"onnx","artifact":"helper.onnx"},"ports":{"inputs":{},"outputs":{}},"contract":{"id":AUXILIARY_COMPUTE_CONTRACT,"version":"1.0","parameters":{"purpose":purpose}}})).unwrap()
    }
    #[test]
    fn non_decoder_purposes_are_explicit_and_unknown_declarations_stay_unknown() {
        let workflow = workflow();
        for (purpose, expected) in [
            (
                "input_preparation",
                AuxiliaryComputePurpose::InputPreparation,
            ),
            ("feature_encoding", AuxiliaryComputePurpose::FeatureEncoding),
            (
                "state_initialization",
                AuxiliaryComputePurpose::StateInitialization,
            ),
        ] {
            assert_eq!(
                auxiliary_compute_contract(&workflow, "helper", &auxiliary(purpose))
                    .unwrap()
                    .map(AuxiliaryComputeContract::purpose),
                Some(expected)
            );
        }
        let mut fresh = auxiliary("state_initialization");
        assert_eq!(
            auxiliary_compute_contract(&workflow, "helper", &fresh)
                .unwrap()
                .unwrap()
                .state_history(),
            AuxiliaryStateHistory::Unspecified
        );
        fresh
            .contract
            .as_mut()
            .unwrap()
            .parameters
            .insert("state_history".into(), ScalarValue::String("empty".into()));
        assert_eq!(
            auxiliary_compute_contract(&workflow, "helper", &fresh)
                .unwrap()
                .unwrap()
                .state_history(),
            AuxiliaryStateHistory::Empty
        );
        let mut component = auxiliary("feature_encoding");
        component.contract = None;
        assert_eq!(
            auxiliary_compute_contract(&workflow, "helper", &component).unwrap(),
            None
        );
    }
    #[test]
    fn false_or_ambiguous_auxiliary_claims_are_actionable_admission_errors() {
        let workflow = workflow();
        let mut invalid = auxiliary("feature_encoding");
        invalid.contract.as_mut().unwrap().version = "2.0".into();
        assert!(
            auxiliary_compute_contract(&workflow, "helper", &invalid)
                .unwrap_err()
                .contains("unsupported version")
        );
        for purpose in ["input_preparation", "feature_encoding"] {
            let mut claimed = auxiliary(purpose);
            claimed
                .contract
                .as_mut()
                .unwrap()
                .parameters
                .insert("state_history".into(), ScalarValue::String("empty".into()));
            assert!(
                auxiliary_compute_contract(&workflow, "helper", &claimed)
                    .unwrap_err()
                    .contains("only for state_initialization")
            );
        }
        for claim in [
            ScalarValue::String("restored".into()),
            ScalarValue::Integer(0),
        ] {
            let mut claimed = auxiliary("state_initialization");
            claimed
                .contract
                .as_mut()
                .unwrap()
                .parameters
                .insert("state_history".into(), claim);
            assert!(
                auxiliary_compute_contract(&workflow, "helper", &claimed)
                    .unwrap_err()
                    .contains("only state_history: empty")
            );
        }
        invalid = auxiliary("guessed_from_model_name");
        assert!(
            auxiliary_compute_contract(&workflow, "helper", &invalid)
                .unwrap_err()
                .contains("explicit purpose")
        );
        invalid = auxiliary("feature_encoding");
        invalid.implementation = ComponentImplementation::Binding;
        assert!(
            auxiliary_compute_contract(&workflow, "helper", &invalid)
                .unwrap_err()
                .contains("actual ONNX")
        );
        invalid = auxiliary("feature_encoding");
        let logits = workflow.components["decoder"].ports.outputs["logits"].clone();
        invalid
            .ports
            .outputs
            .insert("arbitrary_scores".into(), logits);
        invalid
            .ports
            .roles
            .insert("arbitrary_scores".into(), PortRole::Logits);
        assert!(
            auxiliary_compute_contract(&workflow, "helper", &invalid)
                .unwrap_err()
                .contains("logits producer")
        );
        invalid = auxiliary("state_initialization");
        assert!(
            auxiliary_compute_contract(&workflow, "decoder", &invalid)
                .unwrap_err()
                .contains("causal decoder state")
        );
        invalid = auxiliary("feature_encoding");
        invalid
            .contract
            .as_mut()
            .unwrap()
            .parameters
            .insert("hidden_alias".into(), ScalarValue::String("decoder".into()));
        assert!(
            auxiliary_compute_contract(&workflow, "helper", &invalid)
                .unwrap_err()
                .contains("only optional state_history")
        );
    }
}
