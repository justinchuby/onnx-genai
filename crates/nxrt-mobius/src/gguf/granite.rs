//! Original dense Granite, with source-declared branch and head scaling.
use super::{
    BuildOptions,
    scaled_dense::{self, Defaults, Profile},
};
use crate::{Result, models::dense::ResolvedDenseModel};
use onnx_runtime_loader::GgufIndex;
pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<ResolvedDenseModel> {
    scaled_dense::resolve(
        index,
        options,
        Profile {
            prefix: "granite",
            attention_scale: true,
            rope_switch: true,
            defaults: |_, _| Defaults {
                embedding: 0.,
                residual: 0.,
                logit_divisor: None,
            },
        },
    )
}
