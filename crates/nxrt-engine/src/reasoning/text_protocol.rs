//! Resolve tokenizer and template contracts for reasoning controls, after
//! the caller has interpreted its request fields and defaults.

use anyhow::{Context, ensure};
use nxrt_model_io::{TokenizationOptions, Tokenizer};

use super::{ReasoningBudget, ReasoningBudgetSpec};
use crate::config::{GenerateConstraint, GenerateOptions};
use crate::response_template::{ReasoningBoundary, ResponseProjection, ResponseTemplate};

/// The prompt context in which text-level controls are resolved.
pub enum BudgetContext<'a> {
    Raw,
    Chat {
        template: Option<&'a ResponseTemplate>,
        prompt: &'a str,
    },
}

/// Transport-independent reasoning controls, after aliases and operator
/// defaults have been resolved. `max_tokens: None` means unlimited.
pub struct ReasoningTextControls<'a> {
    pub max_tokens: Option<usize>,
    pub start: Option<&'a str>,
    pub ends: Option<&'a [String]>,
    pub message: Option<&'a str>,
    pub control: bool,
    pub generation_prompt: Option<&'a str>,
}

impl ReasoningTextControls<'_> {
    /// Bind prompt continuation and, where applicable, the model's declared
    /// reasoning delimiters to the generation request.
    pub fn apply(
        &self,
        options: &mut GenerateOptions,
        tokenizer: &Tokenizer,
        context: BudgetContext<'_>,
    ) -> anyhow::Result<()> {
        let explicit = self.start.is_some() || self.ends.is_some();
        let hint_only = self.control
            && self.max_tokens.is_none()
            && !explicit
            && self.generation_prompt.is_none()
            && self.message.unwrap_or_default().is_empty();
        match self.apply_protocol(options, tokenizer, context, explicit) {
            Err(error) if hint_only => {
                tracing::debug!(reason=%format!("{error:#}"), "optional reasoning control is unavailable for this tokenizer/template contract");
                options.reasoning_budget = None;
                Ok(())
            }
            result => result,
        }
    }

    fn apply_generation_prompt(
        &self,
        options: &mut GenerateOptions,
        context: &BudgetContext<'_>,
        tokenizer: &Tokenizer,
    ) -> anyhow::Result<()> {
        let Some(explicit) = self.generation_prompt else {
            return Ok(());
        };
        match context {
            BudgetContext::Chat {
                template: Some(template),
                prompt,
            } => ensure!(
                template.generation_prefix(prompt)? == explicit,
                "generation_prompt conflicts with the final assistant prefill from response_template; omit it or supply that exact suffix"
            ),
            BudgetContext::Chat { prompt, .. } => ensure!(
                prompt.ends_with(explicit),
                "generation_prompt is not a suffix of the rendered chat prompt; supply the actual assistant prefill"
            ),
            BudgetContext::Raw => {}
        }
        // A resolved projection already owns the complete declared prefix.
        if let Some(projection) = options.response_projection.as_ref() {
            if matches!(context, BudgetContext::Raw) {
                options.response_projection = Some(ResponseProjection::resolve(
                    projection.template().clone(),
                    explicit.to_owned(),
                    projection.max_bytes(),
                    Some(tokenizer),
                )?);
            }
            return Ok(());
        }
        if let Some(
            GenerateConstraint::Json { prefix }
            | GenerateConstraint::JsonSchema { prefix, .. }
            | GenerateConstraint::Regex { prefix, .. }
            | GenerateConstraint::Lark { prefix, .. }
            | GenerateConstraint::LarkCatalog { prefix, .. },
        ) = options.constraint.as_mut()
        {
            if matches!(context, BudgetContext::Chat { .. }) && !prefix.is_empty() {
                ensure!(
                    prefix == explicit,
                    "generation_prompt conflicts with the prepared constrained-content prefix; preserve the existing assistant continuation"
                );
            }
            *prefix = explicit.to_owned();
        }
        Ok(())
    }

    fn apply_protocol(
        &self,
        options: &mut GenerateOptions,
        tokenizer: &Tokenizer,
        context: BudgetContext<'_>,
        explicit_protocol: bool,
    ) -> anyhow::Result<()> {
        self.apply_generation_prompt(options, &context, tokenizer)?;
        if self.max_tokens.is_none() && !self.control {
            return Ok(());
        }
        if !explicit_protocol {
            match &context {
                BudgetContext::Raw => return Ok(()),
                BudgetContext::Chat { template, .. }
                    if template.is_none_or(|template| !template.has_reasoning_channel()) =>
                {
                    return Ok(());
                }
                _ => {}
            }
        }
        let (starts, ends, prefix, initially_active) = match context {
            BudgetContext::Chat {
                template: Some(template),
                prompt,
            } => {
                let boundaries = template.reasoning_boundaries()?;
                let prefix = template.generation_prefix(prompt)?;
                let starts = if let Some(start) = boundaries.start.as_ref() {
                    marker_alternatives(
                        start,
                        self.start.map(|tag| vec![tag.to_owned()]),
                        "reasoning_budget_start_tag",
                    )?
                } else {
                    ensure!(
                        self.start.is_none(),
                        "response_template declares an implicit reasoning channel; omit reasoning_budget_start_tag instead of inventing an opener"
                    );
                    Vec::new()
                };
                let ends = marker_alternatives(
                    &boundaries.end,
                    self.ends.map(<[String]>::to_vec),
                    "reasoning_budget_end_tags",
                )?;
                (starts, ends, prefix, boundaries.start.is_none())
            }
            context => {
                let start = self.start.context("reasoning budget needs a declared response_template or explicit reasoning_budget_start_tag; supply the model's actual reasoning protocol")?;
                let ends = self.ends.context("reasoning budget needs a declared response_template or explicit reasoning_budget_end_tags; supply a nonempty closer list")?;
                let prefix = match context {
                    BudgetContext::Raw => self.generation_prompt.unwrap_or_default(),
                    BudgetContext::Chat { prompt, .. } => {
                        let prefix = self.generation_prompt.context("chat reasoning controls without a response_template require explicit generation_prompt matching the actual assistant prefill; declare response_template or supply that suffix")?;
                        ensure!(
                            prompt.ends_with(prefix),
                            "generation_prompt must be a suffix of the rendered chat prompt; use its actual final assistant prefill"
                        );
                        prefix
                    }
                };
                (vec![start.to_owned()], ends.to_vec(), prefix, false)
            }
        };
        let start_sequences = starts
            .iter()
            .map(|tag| encode_delimiter(tokenizer, tag, "reasoning_budget_start_tag"))
            .collect::<anyhow::Result<_>>()?;
        let end_sequences = ends
            .iter()
            .map(|tag| encode_delimiter(tokenizer, tag, "reasoning_budget_end_tags"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let closer = end_sequences.first().context(
            "reasoning_budget_end_tags must contain a nonempty closer; provide the declared end-of-reasoning token sequence",
        )?;
        let mut forced_tokens = encode_protocol_text(tokenizer, self.message.unwrap_or_default())
            .context("tokenize reasoning_budget_message")?;
        forced_tokens.extend_from_slice(closer);
        let prefix_tokens = encode_protocol_text(tokenizer, prefix)
            .context("tokenize existing reasoning generation_prompt")?;
        options.reasoning_budget = Some(
            ReasoningBudget::resolve(
                tokenizer,
                ReasoningBudgetSpec {
                    start_sequences,
                    end_sequences,
                    forced_tokens,
                    prefix_tokens,
                    max_tokens: self.max_tokens,
                    initially_active,
                },
            )
            .context("resolve request reasoning budget against the declared tokenizer protocol")?,
        );
        Ok(())
    }
}

fn marker_alternatives(
    boundary: &ReasoningBoundary<'_>,
    explicit: Option<Vec<String>>,
    field: &str,
) -> anyhow::Result<Vec<String>> {
    let alternatives = explicit
        .or_else(|| boundary.literal_alternatives().map(<[String]>::to_vec))
        .with_context(|| format!("{field} uses a patterned response_template boundary; supply an explicit matching delimiter instead of guessing one"))?;
    ensure!(
        !alternatives.is_empty(),
        "{field} requires a nonempty delimiter list"
    );
    for literal in &alternatives {
        boundary
            .validate_literal(literal)
            .with_context(|| format!("validate {field} against response_template"))?;
    }
    Ok(alternatives)
}

fn encode_protocol_text(tokenizer: &Tokenizer, text: &str) -> nxrt_model_io::Result<Vec<u32>> {
    tokenizer.encode_with_options(
        text,
        TokenizationOptions {
            add_special: false,
            parse_special: true,
        },
    )
}

fn encode_delimiter(tokenizer: &Tokenizer, text: &str, field: &str) -> anyhow::Result<Vec<u32>> {
    ensure!(
        !text.is_empty(),
        "{field} must not contain an empty delimiter"
    );
    let tokens =
        encode_protocol_text(tokenizer, text).with_context(|| format!("tokenize {field}"))?;
    ensure!(
        !tokens.is_empty(),
        "{field} encodes to no tokens; repair the tokenizer protocol"
    );
    let decoded = tokenizer
        .decode_with_special_tokens(&tokens)
        .with_context(|| format!("validate {field} tokenizer round-trip"))?;
    ensure!(
        decoded == text,
        "{field} encodes as {decoded:?}, not the declared {text:?}; provide a lossless delimiter or repair the tokenizer vocabulary/decoder"
    );
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_controls_bind_raw_prefill_to_the_budget_and_constraint() {
        let tokenizer = Tokenizer::from_file(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
        )
        .unwrap();
        let mut options = GenerateOptions {
            constraint: Some(GenerateConstraint::Json {
                prefix: String::new(),
            }),
            ..Default::default()
        };
        let ends = ["tok23".to_owned()];
        ReasoningTextControls {
            max_tokens: Some(0),
            start: Some("tok22"),
            ends: Some(&ends),
            message: None,
            control: false,
            generation_prompt: Some("tok22"),
        }
        .apply(&mut options, &tokenizer, BudgetContext::Raw)
        .unwrap();
        assert!(options.reasoning_budget.is_some());
        assert!(matches!(
            options.constraint,
            Some(GenerateConstraint::Json { prefix }) if prefix == "tok22"
        ));
    }
}
