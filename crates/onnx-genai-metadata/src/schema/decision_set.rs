//! Authored joint/packed decision-head contract (schema v1.24).
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionSetExecution {
    Joint,
    Packed {
        max_questions: NonZeroUsize,
        spoken: PackedSpokenPolicy,
    },
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PackedSpokenPolicy {
    Reject,
    Independent,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionSetMediaOrder {
    DeclaredMixed,
    GroupedKinds,
}
/// Request values can only populate template variables. They cannot create roles,
/// introduce a new piece, or opt into special-token parsing.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionPieceText {
    Literal { text: String, parse_special: bool },
    Rendered { template: String },
}
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionSetRecipe {
    pub shared: DecisionPieceText,
    pub question: DecisionPieceText,
    pub option: DecisionPieceText,
    pub answer: DecisionPieceText,
}
/// Every field names a real workflow input; metadata validation must prove its
/// dtype/rank/dynamic axes and reject duplicate or unconsumed bindings.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionSetInputs {
    /// Float32 [1,1,S,S], causal shared-prefix + isolated question attention.
    pub attention_bias: String,
    /// Int64 [S,4]: role code, question ordinal, option ordinal, scope ordinal.
    /// Role code values are declared below, not inferred from token spelling.
    pub token_spans: String,
    /// Int64 [Q], actual final answer-marker token positions.
    pub answer_positions: String,
    /// Int64 [O,K], multi-token label groups, padded with zero and masked.
    pub label_ids: String,
    /// Int64 [O,K], one for actual label IDs, zero for padding.
    pub label_mask: String,
    /// Int64 [O], maps each offered option to its question ordinal.
    pub label_questions: String,
}
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionSpanCodes {
    pub shared: i64,
    pub choice: i64,
    pub score: i64,
    pub noul: i64,
    pub option: i64,
    pub answer: i64,
}
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionSetSpec {
    pub execution: DecisionSetExecution,
    pub media_order: DecisionSetMediaOrder,
    pub attention: DecisionAttentionDirection,
    pub recipe: DecisionSetRecipe,
    pub inputs: DecisionSetInputs,
    pub span_codes: DecisionSpanCodes,
    /// One label string per admitted option, in authored order. Independently
    /// tokenize each with parse_special=false; no one-token-label assumption.
    pub labels: Vec<String>,
}

impl DecisionSetInputs {
    pub fn names(&self) -> [&str; 6] {
        [
            &self.attention_bias,
            &self.token_spans,
            &self.answer_positions,
            &self.label_ids,
            &self.label_mask,
            &self.label_questions,
        ]
    }
}
/// Direction is authored independently of packed question isolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionAttentionDirection {
    Causal,
    Bidirectional,
}
