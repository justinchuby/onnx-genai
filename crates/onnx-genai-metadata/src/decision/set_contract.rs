//! Cold proof for authored set bindings, independent of model identity.
use super::*;
use crate::{DecisionPieceText, DecisionSetMediaOrder, DecisionVariants, TensorContract};
use std::collections::BTreeSet;

pub(super) fn resolve_set_contract(
    name: &str,
    profile: &crate::TaskProfile,
    spec: &DecisionSpec,
    workflow: &crate::WorkflowSpec,
    used: &mut BTreeSet<String>,
) -> Result<Option<(String, usize)>, DecisionContractError> {
    let Some(set) = &spec.set else {
        return Ok(None);
    };
    if workflow.storage_policy != crate::WorkflowStoragePolicy::PrivateHost {
        return Err(invalid(format!(
            "profiles.{name}.decision.set requires pipeline.workflow.storage_policy: private_host; declare the actual private Host invocation storage capability"
        )));
    }
    if !workflow.state.is_empty()
        || !workflow.effects.is_empty()
        || workflow.publication_mode != crate::WorkflowPublicationMode::CommitOnly
    {
        return Err(invalid(format!(
            "profiles.{name}.decision.set requires a stateless commit_only workflow without external effects; expose a separate decision-head workflow"
        )));
    }
    if spec.variants != DecisionVariants::Direct {
        return Err(invalid(format!(
            "profiles.{name}.decision.set currently requires variants: direct; author calibration/ensembling in the actual set workflow"
        )));
    }
    if set.labels.len() != spec.max_options.get() || set.labels.iter().any(String::is_empty) {
        return Err(invalid(format!(
            "profiles.{name}.decision.set.labels must declare one nonempty independently tokenized label per max_options position; found {} labels for {} positions",
            set.labels.len(),
            spec.max_options
        )));
    }
    let codes = &set.span_codes;
    if [
        codes.shared,
        codes.choice,
        codes.score,
        codes.noul,
        codes.option,
        codes.answer,
    ]
    .into_iter()
    .collect::<BTreeSet<_>>()
    .len()
        != 6
    {
        return Err(invalid(format!(
            "profiles.{name}.decision.set.span_codes must assign distinct authored codes to shared/choice/score/noul/option/answer roles"
        )));
    }
    for (piece_name, piece) in [
        ("shared", &set.recipe.shared),
        ("question", &set.recipe.question),
        ("option", &set.recipe.option),
        ("answer", &set.recipe.answer),
    ] {
        let text = match piece {
            DecisionPieceText::Literal { text, .. } => text,
            DecisionPieceText::Rendered { template } => template,
        };
        if text.is_empty() {
            return Err(invalid(format!(
                "profiles.{name}.decision.set.recipe.{piece_name} must be a nonempty authored piece; request data cannot invent typed spans"
            )));
        }
    }
    if set.media_order == DecisionSetMediaOrder::GroupedKinds {
        let mut seen_audio = false;
        for binding in &spec.media {
            match binding.kind {
                crate::EncodedMediaKind::Audio => seen_audio = true,
                crate::EncodedMediaKind::Image if seen_audio => {
                    return Err(invalid(format!(
                        "profiles.{name}.decision.set.media_order grouped_kinds requires image endpoints before audio endpoints; reorder authored bindings rather than changing v3 mixed order"
                    )));
                }
                crate::EncodedMediaKind::Image => {}
            }
        }
    }
    let names = set.inputs.names();
    for endpoint in names {
        if endpoint.is_empty() || !used.insert(endpoint.to_owned()) {
            return Err(invalid(format!(
                "profiles.{name}.decision.set input '{endpoint}' is empty or reuses another set/media binding; declare distinct actual workflow inputs"
            )));
        }
    }
    let binding = |endpoint: &str| -> Result<&TensorContract, DecisionContractError> {
        let input = workflow.inputs.get(endpoint).ok_or_else(|| {
            invalid(format!(
                "profiles.{name}.decision.set references absent workflow input '{endpoint}'"
            ))
        })?;
        if !matches!(&input.source, WorkflowInputSource::Application { .. })
            || !input.required
            || input.default.is_some()
        {
            return Err(invalid(format!(
                "profiles.{name}.decision.set input '{endpoint}' must be a required application tensor without a default; the runtime supplies the validated set layout"
            )));
        }
        Ok(&input.contract)
    };
    let dynamic = |dim: &TensorDimension| !matches!(dim, TensorDimension::Fixed(_));
    let shape_error = |endpoint: &str, expected: &str| {
        invalid(format!(
            "profiles.{name}.decision.set input '{endpoint}' must be {expected}; declare actual dynamic set geometry, not request-batch or padded-option cardinality"
        ))
    };
    let attention = binding(&set.inputs.attention_bias)?;
    if attention.dtype != "float32"
        || attention.shape.len() != 4
        || attention.shape[..2] != [TensorDimension::Fixed(1), TensorDimension::Fixed(1)]
        || !attention.shape[2..].iter().all(dynamic)
    {
        return Err(shape_error(
            &set.inputs.attention_bias,
            "float32 [1,1,sequence,sequence] attention bias",
        ));
    }
    let spans = binding(&set.inputs.token_spans)?;
    if spans.dtype != "int64"
        || spans.shape.len() != 2
        || !dynamic(&spans.shape[0])
        || spans.shape[1] != TensorDimension::Fixed(4)
    {
        return Err(shape_error(
            &set.inputs.token_spans,
            "int64 [sequence,4] role/question/option/scope rows",
        ));
    }
    for endpoint in [&set.inputs.answer_positions, &set.inputs.label_questions] {
        let input = binding(endpoint)?;
        if input.dtype != "int64" || input.shape.len() != 1 || !dynamic(&input.shape[0]) {
            return Err(shape_error(
                endpoint,
                "dynamic int64 [questions] positions or [offered_options] question ordinals",
            ));
        }
    }
    for endpoint in [&set.inputs.label_ids, &set.inputs.label_mask] {
        let input = binding(endpoint)?;
        if input.dtype != "int64" || input.shape.len() != 2 || !input.shape.iter().all(dynamic) {
            return Err(shape_error(
                endpoint,
                "int64 [offered_options,label_tokens] label groups or validity mask",
            ));
        }
    }
    let endpoint = profile.outputs.get("label_logits").ok_or_else(|| invalid(format!("profiles.{name}.outputs must include label_logits from the actual head; do not guess output vocabulary from tokenizer entry count")))?;
    let output = workflow.outputs.get(endpoint).ok_or_else(|| {
        invalid(format!(
            "profiles.{name}.outputs.label_logits references absent workflow output '{endpoint}'"
        ))
    })?;
    if output.role != WorkflowOutputRole::Tensor
        || !matches!(
            output.contract.dtype.as_str(),
            "float16" | "bfloat16" | "float32"
        )
        || output.contract.shape.len() != 2
        || !dynamic(&output.contract.shape[0])
    {
        return Err(invalid(format!(
            "profiles.{name}.outputs.label_logits '{endpoint}' must be a floating [questions,output_vocabulary] head tensor"
        )));
    }
    let width = match output.contract.shape[1] { TensorDimension::Fixed(n) => usize::try_from(n).ok().filter(|n| *n > 0), _ => None }.ok_or_else(|| invalid(format!("profiles.{name}.outputs.label_logits must declare a positive fixed actual output width; input-only tokenizer IDs are not output-label authority")))?;
    Ok(Some((endpoint.clone(), width)))
}
