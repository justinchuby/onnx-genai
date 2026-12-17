//! Explicit conventional linear RoPE metadata; no architecture-name policy.
use super::dense::number;
use crate::{MobiusError, Result};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
pub(super) fn scale(index: &GgufIndex<'_>, prefix: &str) -> Result<f64> {
    let kind = format!("{prefix}.rope.scaling.type");
    let factor = format!("{prefix}.rope.scaling.factor");
    let legacy = format!("{prefix}.rope.scale_linear");
    let bad = |field: &str, reason: &str| {
        MobiusError::InvalidArgument(format!("GGUF rotary field {field:?}: {reason}"))
    };
    if !matches!(
        index.metadata.get(kind.as_str()),
        None | Some(M::String("none" | "linear"))
    ) {
        return Err(bad(
            &kind,
            "long/YaRN/other rotary scaling requires its actual structural implementation",
        ));
    }
    let scale = match (
        index.metadata.get(legacy.as_str()),
        index.metadata.get(factor.as_str()),
    ) {
        (Some(_), Some(_)) => {
            return Err(bad(
                &factor,
                "two overlapping rotary scale declarations are ambiguous",
            ));
        }
        (Some(_), None) => number(index, &legacy, None)?,
        _ => number(index, &factor, Some(1.))?,
    };
    if matches!(index.metadata.get(kind.as_str()), Some(M::String("none"))) && scale != 1. {
        return Err(bad(
            &factor,
            "none scaling conflicts with a non-unit factor",
        ));
    }
    Ok(scale)
}
