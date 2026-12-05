//! Validated typed token geometry for one actual decision workflow execution.
use anyhow::{Context, ensure};
use onnx_genai_metadata::{DecisionAttentionDirection, DecisionKind};
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuestionIndex(pub usize);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptionIndex(pub usize);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceRole {
    Shared,
    Question {
        question: QuestionIndex,
        kind: DecisionKind,
    },
    Option {
        question: QuestionIndex,
        option: OptionIndex,
    },
    Answer {
        question: QuestionIndex,
    },
}
/// Constructed by the authored recipe interpreter, never deserialized from request text.
pub struct TokenizedPiece {
    pub role: PieceRole,
    pub tokens: Vec<u32>,
}
#[derive(Debug)]
pub struct QuestionLayout {
    kind: DecisionKind,
    body: Range<usize>,
    scope: Range<usize>,
    options: Vec<Range<usize>>,
    answer_position: usize,
    labels: Vec<Vec<u32>>,
}
#[derive(Debug)]
pub struct SetLayout {
    isolated: bool,
    direction: DecisionAttentionDirection,
    tokens: Vec<u32>,
    scopes: Vec<usize>,
    roles: Vec<PieceRole>,
    questions: Vec<QuestionLayout>,
}
/// Defined tokenizer IDs intersected with an explicit actual output-head width.
/// This is not a sampler/grammar mask, and high input-only IDs are excluded.
pub struct OutputLabelAuthority {
    ids: onnx_genai_model_io::tokenizer::TokenIdInventory,
}
impl OutputLabelAuthority {
    pub(super) fn for_fixed_head(
        tokenizer: &onnx_genai_model_io::Tokenizer,
        width: std::num::NonZeroUsize,
    ) -> Self {
        Self {
            ids: onnx_genai_model_io::tokenizer::TokenIdInventory::from_ids(
                tokenizer
                    .token_id_inventory()
                    .ids()
                    .iter()
                    .copied()
                    .filter(|id| (*id as usize) < width.get()),
            ),
        }
    }
    pub(super) fn contains(&self, id: u32) -> bool {
        self.ids.contains(id)
    }
}
impl QuestionLayout {
    pub fn answer_position(&self) -> usize {
        self.answer_position
    }
    pub fn labels(&self) -> &[Vec<u32>] {
        &self.labels
    }
}
impl SetLayout {
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    pub fn into_tokens(self) -> Vec<u32> {
        self.tokens
    }
    pub fn questions(&self) -> &[QuestionLayout] {
        &self.questions
    }
    /// All cardinalities and positions are checked before a workflow can receive this value.
    pub fn assemble(
        pieces: Vec<TokenizedPiece>,
        declarations: Vec<(DecisionKind, Vec<Vec<u32>>)>,
        maximum_tokens: usize,
        label_authority: &OutputLabelAuthority,
        isolated: bool,
        direction: DecisionAttentionDirection,
    ) -> anyhow::Result<Self> {
        ensure!(
            !declarations.is_empty(),
            "decision set has no questions; provide at least one question"
        );
        let total = pieces
            .iter()
            .try_fold(0usize, |n, p| n.checked_add(p.tokens.len()))
            .context("decision piece token count overflows usize; reduce the request")?;
        ensure!(
            total > 0 && total <= maximum_tokens,
            "decision set has {total} tokens, outside 1..={maximum_tokens}; reduce state/questions or raise the admitted token limit"
        );
        ensure!(
            !declarations.is_empty(),
            "decision set requires at least one typed question declaration; correct the authored set recipe"
        );
        let mut questions = Vec::with_capacity(declarations.len());
        for (i, (kind, labels)) in declarations.into_iter().enumerate() {
            ensure!(
                !labels.is_empty(),
                "decision question {i} has no offered labels"
            );
            for (j, group) in labels.iter().enumerate() {
                ensure!(
                    !group.is_empty() && group.iter().all(|&id| label_authority.contains(id)),
                    "decision question {i} label {j} must contain IDs present in the resolved output-label inventory; correct the authored label contract"
                );
            }
            questions.push(QuestionLayout {
                kind,
                body: 0..0,
                scope: 0..0,
                options: vec![0..0; labels.len()],
                answer_position: usize::MAX,
                labels,
            });
        }
        let mut tokens = Vec::with_capacity(total);
        let mut scopes = Vec::with_capacity(total);
        let mut roles = Vec::with_capacity(total);
        let mut last_question = None;
        for piece in pieces {
            ensure!(
                !piece.tokens.is_empty(),
                "decision {:?} piece tokenizes to no tokens; correct its authored template",
                piece.role
            );
            let start = tokens.len();
            let end = start + piece.tokens.len();
            let scope = match piece.role {
                PieceRole::Shared => {
                    ensure!(
                        last_question.is_none(),
                        "shared decision pieces must precede question pieces; correct recipe order"
                    );
                    0
                }
                PieceRole::Question {
                    question: QuestionIndex(i),
                    kind,
                } => {
                    let q = questions.get_mut(i).with_context(|| {
                        format!("decision piece references absent question {i}")
                    })?;
                    ensure!(
                        q.kind == kind && q.body.is_empty(),
                        "decision question {i} has a duplicate span or incorrect kind"
                    );
                    ensure!(
                        last_question.map_or(i == 0, |last| i == last + 1),
                        "decision question {i} is out of authored order"
                    );
                    q.body = start..end;
                    q.scope = start..end;
                    last_question = Some(i);
                    i + 1
                }
                PieceRole::Option {
                    question: QuestionIndex(i),
                    option: OptionIndex(j),
                } => {
                    ensure!(
                        last_question == Some(i),
                        "decision option {i}/{j} is outside its question scope"
                    );
                    let q = &mut questions[i];
                    ensure!(
                        q.answer_position == usize::MAX
                            && q.options.iter().take(j).all(|s| !s.is_empty()),
                        "decision question {i} option {j} is out of order or follows its answer marker"
                    );
                    let span = q
                        .options
                        .get_mut(j)
                        .with_context(|| format!("decision question {i} has no option {j}"))?;
                    ensure!(
                        span.start == span.end,
                        "decision question {i} option {j} is duplicated"
                    );
                    *span = start..end;
                    q.scope.end = end;
                    i + 1
                }
                PieceRole::Answer {
                    question: QuestionIndex(i),
                } => {
                    ensure!(
                        last_question == Some(i),
                        "decision answer {i} is outside its question scope"
                    );
                    let q = &mut questions[i];
                    ensure!(
                        q.answer_position == usize::MAX && q.options.iter().all(|s| !s.is_empty()),
                        "decision question {i} answer is duplicated or precedes its offered options"
                    );
                    q.answer_position = end - 1;
                    q.scope.end = end;
                    i + 1
                }
            };
            roles.extend(std::iter::repeat_n(piece.role, piece.tokens.len()));
            scopes.extend(std::iter::repeat_n(scope, piece.tokens.len()));
            tokens.extend(piece.tokens);
        }
        for (i, q) in questions.iter().enumerate() {
            ensure!(
                !q.body.is_empty() && q.options.iter().all(|s| !s.is_empty()),
                "decision question {i} is missing its question or offered-option span"
            );
            ensure!(
                q.scope.contains(&q.answer_position),
                "decision question {i} answer position {} is outside its actual token span {:?}",
                q.answer_position,
                q.scope
            );
        }
        Ok(Self {
            isolated,
            direction,
            tokens,
            scopes,
            roles,
            questions,
        })
    }
    /// Canonical authored-role input, distinct from attention scopes. Absent
    /// question/option ordinals are -1; real request ordinals are zero-based.
    pub fn write_token_spans(
        &self,
        codes: &onnx_genai_metadata::DecisionSpanCodes,
        destination: &mut [i64],
    ) -> anyhow::Result<()> {
        let required = self
            .tokens
            .len()
            .checked_mul(4)
            .context("decision typed-span geometry overflows")?;
        ensure!(
            destination.len() == required,
            "decision typed-span input requires {required} values, got {}",
            destination.len()
        );
        for (i, (role, row)) in self
            .roles
            .iter()
            .zip(destination.chunks_exact_mut(4))
            .enumerate()
        {
            let (code, question, option) = match *role {
                PieceRole::Shared => (codes.shared, -1, -1),
                PieceRole::Question {
                    question: QuestionIndex(q),
                    kind,
                } => (
                    match kind {
                        DecisionKind::Choice => codes.choice,
                        DecisionKind::Score => codes.score,
                        DecisionKind::Noul => codes.noul,
                    },
                    i64::try_from(q)?,
                    -1,
                ),
                PieceRole::Option {
                    question: QuestionIndex(q),
                    option: OptionIndex(o),
                } => (codes.option, i64::try_from(q)?, i64::try_from(o)?),
                PieceRole::Answer {
                    question: QuestionIndex(q),
                } => (codes.answer, i64::try_from(q)?, -1),
            };
            row.copy_from_slice(&[code, question, option, i64::try_from(self.scopes[i])?]);
        }
        Ok(())
    }
    /// Fill an already admitted workflow input. Caller funds actual storage before allocation.
    /// Shared prefix is visible to all questions. Packed sets isolate question
    /// scopes; joint sets permit cross-question attention in the declared direction.
    pub fn write_attention_bias(&self, destination: &mut [f32]) -> anyhow::Result<()> {
        let n = self.tokens.len();
        let required = n
            .checked_mul(n)
            .context("decision attention geometry overflows; reduce set size")?;
        ensure!(
            destination.len() == required,
            "decision attention input requires {required} values, got {}; allocate through the execution Host scope",
            destination.len()
        );
        for (query, row) in destination.chunks_exact_mut(n).enumerate() {
            for (key, value) in row.iter_mut().enumerate() {
                *value = if (self.direction == DecisionAttentionDirection::Bidirectional
                    || key <= query)
                    && (!self.isolated
                        || self.scopes[key] == 0
                        || self.scopes[key] == self.scopes[query])
                {
                    0.0
                } else {
                    f32::NEG_INFINITY
                };
            }
        }
        Ok(())
    }
}
