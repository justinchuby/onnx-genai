use super::*;

/// Author-declared text-generation defaults (sampling and beam search).
///
/// Every field is optional so only values the author declared are carried over.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GenerationDefaults {
    /// Whether to randomize sampling through `top_k`/`top_p` (else greedy).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub do_sample: Option<bool>,

    /// Softmax temperature applied before sampling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// Number of highest-probability tokens kept for top-k filtering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,

    /// Nucleus (top-p) cumulative-probability threshold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// Penalty applied to already-generated tokens (`1.0` = no penalty).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,

    /// Number of beams for beam search (`1` = no beam search).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_beams: Option<usize>,

    /// Number of sequences returned after search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_return_sequences: Option<usize>,

    /// Minimum final sequence length.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_length: Option<usize>,

    /// Maximum final sequence length.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_length: Option<usize>,

    /// Exponential length penalty used with beam search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length_penalty: Option<f32>,

    /// Disallow repeating n-grams of this size (`0` = disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_repeat_ngram_size: Option<usize>,

    /// Diversity penalty for diverse beam groups.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diversity_penalty: Option<f32>,

    /// Whether beam search stops once enough beams have finished.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early_stopping: Option<bool>,
}
