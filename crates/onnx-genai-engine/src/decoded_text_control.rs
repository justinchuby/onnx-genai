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
        source.is::<crate::contextual_decoder::DecoderResourceExceeded>()
            || source.is::<crate::contextual_decoder::DecoderHistoryResourceExceeded>()
            || source.is::<crate::regex_program::ImportAllocationError>()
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
