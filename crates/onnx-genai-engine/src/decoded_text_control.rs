//! Synchronous decoded-text work borrows the request's existing cancellation
//! authority. A binding cannot cross threads or outlive its stack invocation;
//! owned matcher probes retain that exact authority, never a second lifecycle.
use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
use std::{cell::RefCell, marker::PhantomData, rc::Rc, sync::Arc};

thread_local! {
    static CURRENT: RefCell<Option<GenerationControl>> = const { RefCell::new(None) };
}
pub(crate) struct Binding {
    previous: Option<GenerationControl>,
    _thread: PhantomData<Rc<()>>,
}
pub(crate) fn bind(control: Option<&GenerationControl>) -> Binding {
    Binding {
        previous: CURRENT.with(|current| current.replace(control.cloned())),
        _thread: PhantomData,
    }
}
impl Drop for Binding {
    fn drop(&mut self) {
        CURRENT.with(|current| *current.borrow_mut() = self.previous.take());
    }
}
pub(crate) fn probe() -> Arc<dyn Fn() -> bool + Send + Sync> {
    let control = CURRENT.with(|current| current.borrow().clone());
    Arc::new(move || {
        control
            .as_ref()
            .is_some_and(GenerationControl::cancellation_requested)
    })
}
/// Whether decoded-text evaluation could not establish a complete language
/// decision within its implementation resource budget. Serving must preserve
/// this as a retryable resource refusal, never invalid grammar or mask=false.
pub fn decoded_text_resource_limit(error: &anyhow::Error) -> bool {
    error.chain().any(|source| {
        matches!(
            source
                .downcast_ref::<onnx_genai_metadata::tool_protocol::channel_xml::ChannelXmlError>(),
            Some(onnx_genai_metadata::tool_protocol::channel_xml::ChannelXmlError::Limit { .. })
        ) || source.is::<crate::contextual_decoder::DecoderResourceExceeded>()
            || source.is::<crate::response_template::ResponseBufferExceeded>()
            || source.is::<crate::tool_catalog::ToolArgumentBytesExceeded>()
            || source.is::<crate::byte_grammar::GrammarByteBudgetExceeded>()
            || source.is::<crate::byte_stream::ByteStreamBufferExceeded>()
            || source.is::<crate::contextual_decoder::DecoderHistoryResourceExceeded>()
            || source.is::<crate::regex_program::ProgramPolicyExceeded>()
            || source.is::<crate::contextual_search::SearchResourceExceeded>()
            || source.is::<crate::response_constraint::FrontierResourceExceeded>()
            || source.is::<crate::byte_stream::StreamWorkExceeded>()
            || source.is::<std::collections::TryReserveError>()
            || matches!(
                source.downcast_ref::<fancy_regex::RuntimeError>(),
                Some(
                    fancy_regex::RuntimeError::StackOverflow
                        | fancy_regex::RuntimeError::BacktrackLimitExceeded
                )
            )
            || matches!(
                source.downcast_ref::<fancy_regex::budget::BudgetError>(),
                Some(
                    fancy_regex::budget::BudgetError::WorkExceeded { .. }
                        | fancy_regex::budget::BudgetError::AllocationExceeded { .. }
                        | fancy_regex::budget::BudgetError::LiveCapacityExceeded { .. }
                        | fancy_regex::budget::BudgetError::ProgramSizeExceeded { .. }
                        | fancy_regex::budget::BudgetError::SizeOverflow
                        | fancy_regex::budget::BudgetError::AdmissionRejected(_)
                )
            )
    })
}
pub(crate) fn classify(error: anyhow::Error) -> anyhow::Error {
    if error.chain().any(|source| {
        matches!(
            source.downcast_ref::<fancy_regex::budget::BudgetError>(),
            Some(fancy_regex::budget::BudgetError::Cancelled)
        )
    }) {
        GenerationCancelled {
            boundary: GenerationBoundary::BeforeOutputPublication,
        }
        .into()
    } else {
        error
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_workspace_causes_remain_retryable_through_direct_and_boxed_boundaries() {
        for boxed in [false, true] {
            let source = fancy_regex::Error::Budget(
                fancy_regex::budget::BudgetError::LiveCapacityExceeded {
                    requested: 257,
                    remaining: 16,
                },
            );
            let error = if boxed {
                anyhow::Error::from_boxed(Box::new(source))
            } else {
                anyhow::Error::new(source)
            }
            .context("response_template shared matcher workspace");
            assert!(decoded_text_resource_limit(&error));
            assert!(!classify(error).is::<GenerationCancelled>());
            let cancelled = fancy_regex::Error::Budget(fancy_regex::budget::BudgetError::Cancelled);
            let error = if boxed {
                anyhow::Error::from_boxed(Box::new(cancelled))
            } else {
                anyhow::Error::new(cancelled)
            }
            .context("response_template shared matcher cancellation");
            assert!(!decoded_text_resource_limit(&error));
            assert!(classify(error).is::<GenerationCancelled>());
        }
    }
    #[test]
    fn direct_and_boxed_matcher_causes_keep_resource_and_cancel_classification() {
        for boxed in [false, true] {
            let wrap = |error: fancy_regex::Error| {
                if boxed {
                    anyhow::Error::from_boxed(Box::new(error))
                } else {
                    anyhow::Error::new(error)
                }
                .context("declared tokenizer normalizer refresh")
            };
            let resource = wrap(fancy_regex::Error::Budget(
                fancy_regex::budget::BudgetError::WorkExceeded {
                    requested: 17,
                    remaining: 0,
                },
            ));
            assert!(
                decoded_text_resource_limit(&resource),
                "typed resource cause lost at boxed={boxed}: {resource:#}"
            );
            for runtime in [
                fancy_regex::RuntimeError::StackOverflow,
                fancy_regex::RuntimeError::BacktrackLimitExceeded,
            ] {
                let refused = wrap(fancy_regex::Error::RuntimeError(runtime));
                assert!(
                    decoded_text_resource_limit(&refused),
                    "runtime resource cause lost at boxed={boxed}: {refused:#}"
                );
                assert!(!classify(refused).is::<GenerationCancelled>());
            }
            let cancelled = wrap(fancy_regex::Error::Budget(
                fancy_regex::budget::BudgetError::Cancelled,
            ));
            assert!(!decoded_text_resource_limit(&cancelled));
            assert!(
                classify(cancelled).is::<GenerationCancelled>(),
                "typed cancellation cause lost at boxed={boxed}"
            );
        }
    }
    #[test]
    fn actual_backtracking_exhaustion_stays_resource_refusal_through_boxed_tokenizer_boundary() {
        let matcher = fancy_regex::RegexBuilder::new("(x+x+)+(?>y)")
            .backtrack_limit(1)
            .build()
            .unwrap();
        let actual = matcher
            .find_iter("xxxxxxxxxxy")
            .next()
            .unwrap()
            .unwrap_err();
        assert!(matches!(
            actual,
            fancy_regex::Error::RuntimeError(fancy_regex::RuntimeError::BacktrackLimitExceeded)
        ));
        let boxed = anyhow::Error::from_boxed(Box::new(actual))
            .context("actual tokenizer Replace execution after provider backtracking limit");
        assert!(
            decoded_text_resource_limit(&boxed),
            "lost real runtime refusal: {boxed:#}"
        );
        assert!(!classify(boxed).is::<GenerationCancelled>());
        let retried = fancy_regex::Regex::new("(x+x+)+(?>y)").unwrap();
        assert!(retried.find("xxxxxxxxxxy").unwrap().is_some());
    }

    #[test]
    fn nested_scope_restores_authority_and_owned_probe_does_not_retarget() {
        let outer = GenerationControl::new();
        let inner = GenerationControl::new();
        let _outer = bind(Some(&outer));
        let saved = probe();
        {
            let _inner = bind(Some(&inner));
            outer.cancel();
            assert!(saved());
            assert!(!probe()());
        }
        assert!(probe()());
        {
            let _disabled = bind(None);
            assert!(!probe()());
        }
        assert!(probe()());
    }
}

/// Text size and local decoder safeguards used by generation and realtime.
/// Bytes, tokens and native regex fuel are separate. These are coarse guards,
/// not aggregate request CPU or process RSS guarantees, and add no llama.cpp wire fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextResources {
    pub output_bytes: std::num::NonZeroUsize,
    /// Capacity guard for major decoder stages and local regex scratch,
    /// not the sum of every allocation made during a request.
    pub decoder_workspace_bytes: Option<std::num::NonZeroUsize>,
    /// Approximate compiled size of one regex, not borrowed-memory credits.
    pub decoder_program_bytes: Option<std::num::NonZeroUsize>,
    /// Native regex-operation fuel, independent of output language and other VM units.
    pub decoder_work_units: Option<std::num::NonZeroU64>,
}
pub(crate) const DEFAULT_DECODER_PROGRAM_BYTES: usize = 32 * 1024 * 1024;
pub(crate) const DEFAULT_DECODER_WORK: u64 = 256 * 1024 * 1024;
impl Default for TextResources {
    fn default() -> Self {
        Self {
            output_bytes: std::num::NonZeroUsize::new(4 * 1024 * 1024).unwrap(),
            decoder_workspace_bytes: None,
            decoder_program_bytes: None,
            decoder_work_units: None,
        }
    }
}
impl TextResources {
    pub(crate) fn workspace_bytes(self) -> anyhow::Result<usize> {
        use anyhow::Context;
        self.decoder_workspace_bytes.map_or_else(
            || self.output_bytes.get().checked_mul(8).context(
                "default decoder workspace policy overflows; reduce max_constraint_bytes or supply max_decoder_workspace_bytes"),
            |bytes| Ok(bytes.get()),
        )
    }
    pub(crate) fn program_bytes(self) -> usize {
        self.decoder_program_bytes
            .map_or(DEFAULT_DECODER_PROGRAM_BYTES, std::num::NonZeroUsize::get)
    }
    pub(crate) fn work_units(self) -> u64 {
        self.decoder_work_units
            .map_or(DEFAULT_DECODER_WORK, std::num::NonZeroU64::get)
    }
    pub(crate) fn options(self) -> crate::GenerateOptions {
        crate::GenerateOptions {
            max_constraint_bytes: self.output_bytes.get(),
            admission: crate::DecoderAdmissionPolicy {
                max_decoder_workspace_bytes: self
                    .decoder_workspace_bytes
                    .map(std::num::NonZeroUsize::get),
                max_decoder_program_bytes: self
                    .decoder_program_bytes
                    .map(std::num::NonZeroUsize::get),
                max_decoder_work_units: self.decoder_work_units.map(std::num::NonZeroU64::get),
            },
            ..Default::default()
        }
    }
}
impl crate::GenerateOptions {
    pub fn text_resources(&self) -> anyhow::Result<TextResources> {
        use anyhow::Context;
        let capacity = |value, field| {
            std::num::NonZeroUsize::new(value).with_context(|| format!(
            "{field} must be positive; supply a funded text-resource capacity before response/constraint preparation"))
        };
        Ok(TextResources {
            output_bytes: capacity(self.max_constraint_bytes, "max_constraint_bytes")?,
            decoder_workspace_bytes: self.admission.max_decoder_workspace_bytes.map(|value| capacity(value, "max_decoder_workspace_bytes")).transpose()?,
            decoder_program_bytes: self.admission.max_decoder_program_bytes.map(|value| capacity(value, "max_decoder_program_bytes")).transpose()?,
            decoder_work_units: self.admission.max_decoder_work_units.map(|value| std::num::NonZeroU64::new(value).context("max_decoder_work_units must be positive; configure a positive native regex-operation fuel limit")).transpose()?,
        })
    }
}
#[cfg(test)]
mod resource_tests {
    use super::*;
    #[test]
    fn text_limits_preserve_defaults_and_keep_native_regex_fuel_local() -> anyhow::Result<()> {
        let defaults = crate::GenerateOptions::default().text_resources()?;
        assert_eq!(defaults, TextResources::default());
        assert_eq!(defaults.workspace_bytes()?, 32 * 1024 * 1024);
        assert_eq!(defaults.program_bytes(), 32 * 1024 * 1024);
        assert_eq!(defaults.work_units(), 256 * 1024 * 1024);
        let options = crate::GenerateOptions {
            max_constraint_bytes: 37,
            admission: crate::DecoderAdmissionPolicy {
                max_decoder_workspace_bytes: Some(113),
                max_decoder_program_bytes: Some(257),
                max_decoder_work_units: Some(509),
            },
            ..Default::default()
        };
        let resources = options.text_resources()?;
        assert_eq!(resources.output_bytes.get(), 37);
        assert_eq!(resources.workspace_bytes()?, 113);
        assert_eq!(resources.program_bytes(), 257);
        assert_eq!(resources.work_units(), 509);
        let restored = resources.options();
        assert_eq!(restored.max_constraint_bytes, options.max_constraint_bytes);
        assert_eq!(
            restored.admission.max_decoder_workspace_bytes,
            options.admission.max_decoder_workspace_bytes
        );
        assert_eq!(
            restored.admission.max_decoder_program_bytes,
            options.admission.max_decoder_program_bytes
        );
        assert_eq!(
            restored.admission.max_decoder_work_units,
            options.admission.max_decoder_work_units
        );
        Ok(())
    }
    #[test]
    fn invalid_zero_resource_fields_name_the_actual_capacity_before_preparation() {
        for (field, options) in [
            (
                "max_constraint_bytes",
                crate::GenerateOptions {
                    max_constraint_bytes: 0,
                    ..Default::default()
                },
            ),
            (
                "max_decoder_workspace_bytes",
                crate::GenerateOptions {
                    admission: crate::DecoderAdmissionPolicy {
                        max_decoder_workspace_bytes: Some(0),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            ),
            (
                "max_decoder_program_bytes",
                crate::GenerateOptions {
                    admission: crate::DecoderAdmissionPolicy {
                        max_decoder_program_bytes: Some(0),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            ),
            (
                "max_decoder_work_units",
                crate::GenerateOptions {
                    admission: crate::DecoderAdmissionPolicy {
                        max_decoder_work_units: Some(0),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            ),
        ] {
            let error = options.text_resources().unwrap_err();
            assert!(format!("{error:#}").contains(field));
            assert!(format!("{error:#}").contains("positive"));
        }
    }
}
