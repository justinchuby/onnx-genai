//! Authored recipe interpreter: structural roles never come from rendered text.
use super::super::set_layout::*;
use anyhow::{Context, ensure};
use onnx_genai_metadata::*;
use onnx_genai_ort::{ChatTemplate, TemplateLimits, TokenizationOptions, Tokenizer};
use std::collections::BTreeMap;

pub struct QuestionInput<'a> {
    pub kind: DecisionKind,
    pub instructions: &'a serde_json::Value,
    pub options: &'a [serde_json::Value],
    pub spoken: bool,
}
fn encode_piece(
    source: &DecisionPieceText,
    kwargs: &BTreeMap<String, serde_json::Value>,
    tokenizer: &Tokenizer,
    budget: &mut PieceBudget,
) -> anyhow::Result<Vec<u32>> {
    let (text, parse_special) = match source {
        DecisionPieceText::Literal { text, parse_special } => (std::borrow::Cow::Borrowed(text.as_str()), *parse_special),
        DecisionPieceText::Rendered { template } => (
            std::borrow::Cow::Owned(ChatTemplate::from_source(template)
                .render_with_limited_kwargs(&[], None, false, None, kwargs, TemplateLimits { max_output_bytes: std::num::NonZeroUsize::new(budget.bytes).context("decision batch exhausted its total rendered-byte budget; reduce state/questions or raise the configured limit")?, max_operations: budget.operations })
                .context("render authored decision piece; correct decision.set.recipe")?), false),
    };
    ensure!(
        text.len() <= budget.bytes,
        "decision piece requires {} bytes but only {} of the batch render budget remain; reduce the request",
        text.len(),
        budget.bytes
    );
    budget.bytes -= text.len();
    tokenizer
        .encode_with_options(
            &text,
            TokenizationOptions {
                add_special: false,
                parse_special,
            },
        )
        .context("tokenize one independent decision piece; correct the recipe/tokenizer")
}
struct PieceBudget {
    bytes: usize,
    operations: std::num::NonZeroU64,
}
fn rendered(source: &DecisionPieceText) -> usize {
    usize::from(matches!(source, DecisionPieceText::Rendered { .. }))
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
    ensure!(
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
    spec: &DecisionSetSpec,
    tokenizer: &Tokenizer,
    state: &serde_json::Value,
    questions: &[QuestionInput<'_>],
    maximum_tokens: usize,
    template_limits: TemplateLimits,
    label_authority: &OutputLabelAuthority,
    media_types: &[EncodedMediaKind],
) -> anyhow::Result<Vec<SetLayout>> {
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
                ensure!(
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

    let render_count = groups
        .len()
        .checked_mul(rendered(&spec.recipe.shared))
        .and_then(|n| {
            n.checked_add(
                questions
                    .len()
                    .checked_mul(rendered(&spec.recipe.question) + rendered(&spec.recipe.answer))?,
            )
        })
        .and_then(|n| {
            questions.iter().try_fold(n, |n, q| {
                n.checked_add(q.options.len().checked_mul(rendered(&spec.recipe.option))?)
            })
        })
        .context("decision recipe piece count overflows")?;
    // A conservative partition of one request-wide operation cap. Unused fuel
    // is not refreshed by another piece or another actual packed execution.
    let per_piece = template_limits.max_operations.get() / u64::try_from(render_count.max(1))?;
    let operations = std::num::NonZeroU64::new(per_piece).context("decision rendered-piece count exceeds its total template-operation limit; reduce questions/options or raise the explicit operation limit")?;
    let mut budget = PieceBudget {
        bytes: template_limits.max_output_bytes.get(),
        operations,
    };
    // Tokenize the complete authored output-label catalog once. Every group,
    // including an option not offered by this request, must be valid for the
    // actual declared output head; per-question preparation only clones IDs.
    let mut label_bytes = 0usize;
    let mut label_tokens = 0usize;
    ensure!(
        spec.labels.len() <= maximum_tokens,
        "decision label catalog has {} nonempty groups, exceeding its {maximum_tokens}-token limit; reduce authored labels or raise the explicit input-token limit",
        spec.labels.len()
    );
    let mut compiled_labels = Vec::with_capacity(spec.labels.len());
    for (index, text) in spec.labels.iter().enumerate() {
        label_bytes = label_bytes
            .checked_add(text.len())
            .context("decision label catalog byte count overflows")?;
        ensure!(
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
        ensure!(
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
    for group in groups {
        let mut kwargs = BTreeMap::from([
            ("state".into(), state.clone()),
            ("media_types".into(), serde_json::to_value(media_types)?),
        ]);
        let mut pieces = Vec::new();
        let mut token_count = 0;
        append_piece(
            &mut pieces,
            &mut token_count,
            PieceRole::Shared,
            encode_piece(&spec.recipe.shared, &kwargs, tokenizer, &mut budget)?,
            maximum_tokens,
        )?;
        let mut declarations = Vec::new();
        for (local, original) in group.clone().enumerate() {
            let q = &questions[original];
            ensure!(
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
                encode_piece(&spec.recipe.question, &kwargs, tokenizer, &mut budget)?,
                maximum_tokens,
            )?;
            let mut labels = Vec::with_capacity(q.options.len());
            for (option, value) in q.options.iter().enumerate() {
                kwargs.insert("option_index".into(), serde_json::json!(option));
                kwargs.insert("option".into(), value.clone());
                append_piece(
                    &mut pieces,
                    &mut token_count,
                    PieceRole::Option {
                        question: qi,
                        option: OptionIndex(option),
                    },
                    encode_piece(&spec.recipe.option, &kwargs, tokenizer, &mut budget)?,
                    maximum_tokens,
                )?;
                labels.push(compiled_labels[option].clone());
            }
            // Prevent the answer template accidentally inheriting the last option.
            kwargs.remove("option");
            kwargs.remove("option_index");
            append_piece(
                &mut pieces,
                &mut token_count,
                PieceRole::Answer { question: qi },
                encode_piece(&spec.recipe.answer, &kwargs, tokenizer, &mut budget)?,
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
        ensure!(
            labels <= maximum_tokens,
            "decision set labels use {labels} tokens, exceeding its {maximum_tokens}-token label-workspace limit; shorten authored label groups"
        );
        prepared.push(SetLayout::assemble(
            pieces,
            declarations,
            maximum_tokens,
            label_authority,
            matches!(spec.execution, DecisionSetExecution::Packed { .. }),
            spec.attention,
        )?);
    }
    Ok(prepared)
}
