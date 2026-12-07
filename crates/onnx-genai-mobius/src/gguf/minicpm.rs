//! Original dense MiniCPM; absent and explicitly converted scalar facts differ.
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
            prefix: "minicpm",
            attention_scale: false,
            rope_switch: false,
            defaults: |layers, hidden| Defaults {
                embedding: 12.,
                residual: 1.4_f32 / (layers as f32).sqrt(),
                logit_divisor: Some(256.0_f32 / hidden as f32),
            },
        },
    )
}
