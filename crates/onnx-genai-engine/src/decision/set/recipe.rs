//! Authored recipe interpreter: structural roles never come from rendered text.
use super::super::set_layout::*;
use anyhow::{Context, ensure};
use onnx_genai_metadata::decision::DecisionContract;
use onnx_genai_metadata::*;
use onnx_genai_model_io::{ChatTemplate, TemplateLimits, TokenizationOptions, Tokenizer};
use std::collections::BTreeMap;

macro_rules! request_ensure {
    ($condition:expr, $($message:tt)*) => {
        ensure!($condition, crate::decision::DecisionPreparationError(format!($($message)*)))
    };
}

pub struct QuestionInput<'a> {
    pub kind: DecisionKind,
    pub instructions: &'a serde_json::Value,
    pub options: &'a [serde_json::Value],
    pub spoken: bool,
}
fn encode_piece(
    source: &DecisionPieceText,
    piece_name: &str,
    kwargs: &BTreeMap<String, serde_json::Value>,
    tokenizer: &Tokenizer,
    limits: TemplateLimits,
    remaining_bytes: &mut usize,
) -> anyhow::Result<Vec<u32>> {
    let(text,parse_special)=match source {
        DecisionPieceText::Literal{text,parse_special}=>(std::borrow::Cow::Borrowed(text.as_str()),*parse_special),
        DecisionPieceText::Rendered{template}=>(std::borrow::Cow::Owned(ChatTemplate::from_source(template).render_with_limited_kwargs(&[],None,false,None,kwargs,TemplateLimits {
            max_output_bytes:std::num::NonZeroUsize::new(*remaining_bytes).context(crate::decision::DecisionPreparationError("decision batch rendered-byte limit exhausted; reduce request text or raise its configured limit".into()))?,
            max_operations:limits.max_operations,
        }).map_err(|error| {
            let error=anyhow::Error::new(error);
            if error.chain().any(|cause| cause.is::<onnx_genai_model_io::TemplateLimitError>()) {
                error.context(crate::decision::DecisionPreparationError(format!("decision.set.recipe.{piece_name} exceeds the configured template limit; reduce request text or raise max_decision_prompt_bytes/max_decision_template_operations")))
            } else { error }
        }).with_context(||format!("render decision.set.recipe.{piece_name}; correct the template or its configured limits"))?),false),
    };
    request_ensure!(
        text.len() <= *remaining_bytes,
        "decision.set.recipe.{piece_name} exceeds the batch rendered-byte limit; reduce request text or increase the configured limit"
    );
    *remaining_bytes -= text.len();
    tokenizer
        .encode_with_options(
            &text,
            TokenizationOptions {
                add_special: false,
                parse_special,
            },
        )
        .with_context(|| {
            format!("tokenize decision.set.recipe.{piece_name}; correct its recipe/tokenizer")
        })
}
fn append_piece(
    pieces: &mut Vec<TokenizedPiece>,
    token_count: &mut usize,
    role: PieceRole,
    tokens: Vec<u32>,
    limit: usize,
) -> anyhow::Result<()> {
    ensure!(
        !tokens.is_empty(),
        "decision {role:?} piece tokenizes to no tokens; correct its authored recipe"
    );
    *token_count = token_count
        .checked_add(tokens.len())
        .context("decision set token count overflows")?;
    request_ensure!(
        *token_count <= limit,
        "decision set has {} text tokens, exceeding its {limit}-token limit; reduce state/questions or the packed set size",
        *token_count
    );
    pieces.push(TokenizedPiece { role, tokens });
    Ok(())
}
/// Creates every set before any workflow submission. Usage is later counted once
/// per returned layout, not once per question. Existing v1-v3 never call this path.
pub fn prepare_layouts(
    contract: &DecisionContract,
    tokenizer: &Tokenizer,
    state: &serde_json::Value,
    questions: &[QuestionInput<'_>],
    limits: super::DecisionLimits,
    media_types: &[EncodedMediaKind],
    control: &crate::GenerationControl,
) -> anyhow::Result<Vec<SetLayout>> {
    let spec = contract
        .spec()
        .set
        .as_ref()
        .context("decision recipe requires an authored set contract")?;
    let (_, width) = contract
        .label_output()
        .context("decision recipe requires its actual output-head width")?;
    let label_authority = OutputLabelAuthority::for_fixed_head(
        tokenizer,
        std::num::NonZeroUsize::new(width).context("decision output head has zero width")?,
    );
    let maximum_tokens = limits.max_input_tokens.get();
    let template_limits = limits.template;
    ensure!(
        !questions.is_empty(),
        "decision questions must not be empty"
    );
    let mut groups = Vec::new();
    match spec.execution {
        DecisionSetExecution::Joint => groups.push(0..questions.len()),
        DecisionSetExecution::Packed {
            max_questions,
            spoken,
        } => {
            if questions.iter().any(|question| question.spoken) {
                request_ensure!(
                    matches!(spoken, PackedSpokenPolicy::Independent),
                    "packed decision request includes spoken instructions but metadata declares spoken=reject; choose a profile explicitly admitting independent fallback"
                );
                groups.extend((0..questions.len()).map(|index| index..index + 1));
            } else {
                for start in (0..questions.len()).step_by(max_questions.get()) {
                    groups.push(
                        start
                            ..questions
                                .len()
                                .min(start.saturating_add(max_questions.get())),
                    );
                }
            }
        }
    }

    let mut remaining_bytes = template_limits.max_output_bytes.get();
    // Tokenize the complete authored output-label catalog once. Every group,
    // including an option not offered by this request, must be valid for the
    // actual declared output head; per-question preparation only clones IDs.
    let mut label_bytes = 0usize;
    let mut label_tokens = 0usize;
    request_ensure!(
        spec.labels.len() <= maximum_tokens,
        "decision label catalog has {} nonempty groups, exceeding its {maximum_tokens}-token limit; reduce authored labels or raise the explicit input-token limit",
        spec.labels.len()
    );
    let mut compiled_labels = Vec::with_capacity(spec.labels.len());
    for (index, text) in spec.labels.iter().enumerate() {
        label_bytes = label_bytes
            .checked_add(text.len())
            .context("decision label catalog byte count overflows")?;
        request_ensure!(
            label_bytes <= template_limits.max_output_bytes.get(),
            "decision label catalog exceeds its {}-byte limit at label {index}; shorten authored decision.set.labels",
            template_limits.max_output_bytes
        );
        let ids = tokenizer
            .encode_with_options(
                text,
                TokenizationOptions {
                    add_special: false,
                    parse_special: false,
                },
            )
            .with_context(|| format!("tokenize authored decision.set.labels[{index}]"))?;
        ensure!(
            !ids.is_empty(),
            "decision.set.labels[{index}] tokenizes to no IDs; declare a nonempty label group"
        );
        label_tokens = label_tokens
            .checked_add(ids.len())
            .context("decision label catalog token count overflows")?;
        request_ensure!(
            label_tokens <= maximum_tokens,
            "decision label catalog exceeds its {maximum_tokens}-token limit at label {index}; shorten authored labels or raise the explicit input-token limit"
        );
        for &id in &ids {
            ensure!(
                label_authority.contains(id),
                "decision.set.labels[{index}] token ID {id} is not defined within the actual declared output head; correct label metadata or the output-head contract"
            );
        }
        compiled_labels.push(ids);
    }
    let mut prepared = Vec::with_capacity(groups.len());
    let mut kwargs = BTreeMap::from([
        ("state".into(), state.clone()),
        ("media_types".into(), serde_json::to_value(media_types)?),
    ]);
    for group in groups {
        control.check(crate::GenerationBoundary::BeforeWorkflowNode)?;
        for key in [
            "question_index",
            "instructions",
            "spoken_instructions",
            "type",
            "option_index",
            "option",
        ] {
            kwargs.remove(key);
        }
        let mut pieces = Vec::new();
        let mut token_count = 0;
        append_piece(
            &mut pieces,
            &mut token_count,
            PieceRole::Shared,
            encode_piece(
                &spec.recipe.shared,
                "shared",
                &kwargs,
                tokenizer,
                template_limits,
                &mut remaining_bytes,
            )?,
            maximum_tokens,
        )?;
        let mut declarations = Vec::new();
        for (local, original) in group.clone().enumerate() {
            control.check(crate::GenerationBoundary::BeforeWorkflowNode)?;
            let q = &questions[original];
            request_ensure!(
                !q.options.is_empty() && q.options.len() <= spec.labels.len(),
                "decision question {original} offers {} options but the authored head declares {} label groups",
                q.options.len(),
                spec.labels.len()
            );
            kwargs.insert("question_index".into(), serde_json::json!(original));
            kwargs.insert("instructions".into(), q.instructions.clone());
            kwargs.insert("spoken_instructions".into(), serde_json::json!(q.spoken));
            kwargs.insert(
                "type".into(),
                serde_json::json!(match q.kind {
                    DecisionKind::Choice => "choice",
                    DecisionKind::Score => "score",
                    DecisionKind::Noul => "noul",
                }),
            );
            let qi = QuestionIndex(local);
            append_piece(
                &mut pieces,
                &mut token_count,
                PieceRole::Question {
                    question: qi,
                    kind: q.kind,
                },
                encode_piece(
                    &spec.recipe.question,
                    "question",
                    &kwargs,
                    tokenizer,
                    template_limits,
                    &mut remaining_bytes,
                )?,
                maximum_tokens,
            )?;
            let mut labels = Vec::with_capacity(q.options.len());
            for (option, value) in q.options.iter().enumerate() {
                control.check(crate::GenerationBoundary::BeforeWorkflowNode)?;
                kwargs.insert("option_index".into(), serde_json::json!(option));
                kwargs.insert("option".into(), value.clone());
                append_piece(
                    &mut pieces,
                    &mut token_count,
                    PieceRole::Option {
                        question: qi,
                        option: OptionIndex(option),
                    },
                    encode_piece(
                        &spec.recipe.option,
                        "option",
                        &kwargs,
                        tokenizer,
                        template_limits,
                        &mut remaining_bytes,
                    )?,
                    maximum_tokens,
                )?;
                labels.push(compiled_labels[option].clone());
            }
            control.check(crate::GenerationBoundary::BeforeWorkflowNode)?;
            // Prevent the answer template accidentally inheriting the last option.
            kwargs.remove("option");
            kwargs.remove("option_index");
            append_piece(
                &mut pieces,
                &mut token_count,
                PieceRole::Answer { question: qi },
                encode_piece(
                    &spec.recipe.answer,
                    "answer",
                    &kwargs,
                    tokenizer,
                    template_limits,
                    &mut remaining_bytes,
                )?,
                maximum_tokens,
            )?;
            declarations.push((q.kind, labels));
        }
        let labels = declarations
            .iter()
            .flat_map(|(_, labels)| labels)
            .map(Vec::len)
            .try_fold(0usize, |n, v| n.checked_add(v))
            .context("decision label token count overflow")?;
        request_ensure!(
            labels <= maximum_tokens,
            "decision set labels use {labels} tokens, exceeding its {maximum_tokens}-token label-workspace limit; shorten authored label groups"
        );
        prepared.push(SetLayout::assemble(
            pieces,
            declarations,
            maximum_tokens,
            &label_authority,
            matches!(spec.execution, DecisionSetExecution::Packed { .. }),
            spec.attention,
        )?);
    }
    Ok(prepared)
}
