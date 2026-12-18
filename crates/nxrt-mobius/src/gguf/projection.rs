//! Original GGUF affine projection layouts; source bytes are never split.
use super::dense::projection;
use crate::{MobiusError, Result, component::TensorBinding, models::dense::QkvWeights};
use std::collections::BTreeMap;
fn invalid(field: &str, why: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("GGUF projection {field:?}: {why}"))
}
pub(super) fn qkv(
    t: &BTreeMap<String, TensorBinding>,
    s: &str,
    widths: [usize; 3],
) -> Result<QkvWeights> {
    let fused = format!("{s}.attn_qkv");
    let separate = [
        format!("{s}.attn_q"),
        format!("{s}.attn_k"),
        format!("{s}.attn_v"),
    ];
    if t.contains_key(&format!("{fused}.weight")) {
        if separate
            .iter()
            .any(|v| t.contains_key(&format!("{v}.weight")))
        {
            return Err(invalid(
                s,
                "fused and separate QKV weights coexist; select one complete original layout",
            ));
        }
        let projection = projection(t, &fused);
        let biases = separate.each_ref().map(|v| format!("{v}.bias"));
        let n = biases.iter().filter(|v| t.contains_key(*v)).count();
        let output_biases = match (projection.bias.is_some(), n) {
            (false, 0) | (true, 0) => None,
            (false, 3) => Some(biases),
            _ => {
                return Err(invalid(
                    s,
                    "partial or overlapping fused/separate QKV biases; preserve one complete affine layout",
                ));
            }
        };
        Ok(QkvWeights::Fused {
            projection,
            widths,
            output_biases,
        })
    } else {
        Ok(QkvWeights::Separate {
            query: projection(t, &separate[0]),
            key: projection(t, &separate[1]),
            value: projection(t, &separate[2]),
        })
    }
}
