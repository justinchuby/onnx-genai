//! Borrowed source-binding views keep authored metadata and resolved runtime
//! catalogues separate without cloning large graph names once per artifact.
use onnx_genai_metadata::{AdapterFactorStoragePair, AdapterTargetBinding};
#[cfg(feature = "native-backend")]
use std::sync::Arc;

#[cfg(feature = "native-backend")]
pub(super) struct ResolvedAdapterBinding {
    pub(super) target: Arc<str>,
    pub(super) weight_key: Arc<str>,
    pub(super) factor_storage: Option<AdapterFactorStoragePair>,
    pub(super) rank: usize,
    pub(super) alpha: f64,
}
#[derive(Clone, Copy)]
pub(super) enum AdapterBindings<'a> {
    Authored(&'a [AdapterTargetBinding]),
    #[cfg(feature = "native-backend")]
    Resolved(&'a [ResolvedAdapterBinding]),
}
#[derive(Clone, Copy)]
pub(super) struct AdapterBindingRef<'a> {
    pub(super) target: &'a str,
    pub(super) weight_key: &'a str,
    pub(super) factor_storage: Option<AdapterFactorStoragePair>,
    pub(super) rank: Option<usize>,
    pub(super) alpha: Option<f64>,
}
impl<'a> AdapterBindings<'a> {
    pub(super) fn names_are_catalogue_owned(self) -> bool {
        match self {
            Self::Authored(_) => false,
            #[cfg(feature = "native-backend")]
            Self::Resolved(_) => true,
        }
    }

    pub(super) fn len(self) -> usize {
        match self {
            Self::Authored(bindings) => bindings.len(),
            #[cfg(feature = "native-backend")]
            Self::Resolved(bindings) => bindings.len(),
        }
    }
    pub(super) fn iter(self) -> impl ExactSizeIterator<Item = AdapterBindingRef<'a>> + 'a {
        (0..self.len()).map(move |index| match self {
            Self::Authored(bindings) => {
                let b = &bindings[index];
                AdapterBindingRef {
                    target: &b.target,
                    weight_key: &b.weight_key,
                    factor_storage: b.factor_storage,
                    rank: b.rank,
                    alpha: b.alpha,
                }
            }
            #[cfg(feature = "native-backend")]
            Self::Resolved(bindings) => {
                let b = &bindings[index];
                AdapterBindingRef {
                    target: &b.target,
                    weight_key: &b.weight_key,
                    factor_storage: b.factor_storage,
                    rank: Some(b.rank),
                    alpha: Some(b.alpha),
                }
            }
        })
    }
}
