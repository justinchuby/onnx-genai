//! Shared ONNX window-generator attribute contract (`HannWindow`, `HammingWindow`, `BlackmanWindow`).

use onnx_runtime_ir::Node;

/// Opset 17–28 default `HammingWindow` `alpha` coefficient (`25/46`).
pub const HAMMING_OPSET17_ALPHA: f64 = 25.0 / 46.0;
/// Opset 17–28 default `HammingWindow` `beta` coefficient (`21/46`).
pub const HAMMING_OPSET17_BETA: f64 = 21.0 / 46.0;
/// Opset 29+ default `HammingWindow` `alpha` coefficient (`0.54`).
pub const HAMMING_OPSET29_ALPHA: f64 = 0.54;
/// Opset 29+ default `HammingWindow` `beta` coefficient (`0.46`).
pub const HAMMING_OPSET29_BETA: f64 = 0.46;

/// Parse ONNX `HammingWindow` `(alpha, beta)` coefficients for `opset`.
///
/// - Opset 17–28: `alpha` and `beta` attributes are rejected; defaults are `(25/46, 21/46)`.
/// - Opset 29+: optional float attributes `alpha` and `beta`; defaults are `(0.54, 0.46)`.
pub fn parse_hamming_coeffs(node: &Node, opset: u64) -> std::result::Result<(f64, f64), String> {
    let raw_alpha = node.attr("alpha");
    let raw_beta = node.attr("beta");
    if opset < 29 {
        if raw_alpha.is_some() || raw_beta.is_some() {
            return Err(
                "HammingWindow: alpha and beta attributes require opset 29 or later; \
                 export at opset 29+ or omit alpha/beta for opset-17 defaults (25/46, 21/46)"
                    .into(),
            );
        }
        return Ok((HAMMING_OPSET17_ALPHA, HAMMING_OPSET17_BETA));
    }
    let alpha = match raw_alpha {
        None => HAMMING_OPSET29_ALPHA,
        Some(attr) => f64::from(attr.as_float().ok_or_else(|| {
            "HammingWindow: alpha attribute must be a float; supply a scalar float value"
                .to_string()
        })?),
    };
    let beta = match raw_beta {
        None => HAMMING_OPSET29_BETA,
        Some(attr) => f64::from(attr.as_float().ok_or_else(|| {
            "HammingWindow: beta attribute must be a float; supply a scalar float value".to_string()
        })?),
    };
    Ok((alpha, beta))
}
