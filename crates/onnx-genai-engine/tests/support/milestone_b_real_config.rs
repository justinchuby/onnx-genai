//! Configuration owned by this manual real-model harness, never production runtime policy.
use std::{ffi::OsString, path::PathBuf};

pub struct MilestoneBenchmarkConfig {
    pub mb_full: Option<PathBuf>,
    pub mb_target: Option<PathBuf>,
    pub mb_prompt: String,
    pub mb_max: usize,
}
impl MilestoneBenchmarkConfig {
    pub fn from_env() -> Self {
        Self::from_fn(|name| std::env::var_os(name))
    }
    fn from_fn(lookup: impl Fn(&str) -> Option<OsString>) -> Self {
        Self {
            mb_full: lookup("ONNX_GENAI_MB_FULL")
                .and_then(|v| v.into_string().ok())
                .map(PathBuf::from),
            mb_target: lookup("ONNX_GENAI_MB_TARGET")
                .and_then(|v| v.into_string().ok())
                .map(PathBuf::from),
            mb_prompt: lookup("ONNX_GENAI_MB_PROMPT")
                .and_then(|v| v.into_string().ok())
                .unwrap_or_else(|| "<bos>The capital of France is".to_owned()),
            mb_max: lookup("ONNX_GENAI_MB_MAX")
                .and_then(|v| v.into_string().ok())
                .and_then(|v| v.parse().ok())
                .unwrap_or(64),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn manual_harness_defaults_and_explicit_values() {
        let defaults = MilestoneBenchmarkConfig::from_fn(|_| None);
        assert_eq!(defaults.mb_full, None);
        assert_eq!(defaults.mb_target, None);
        assert_eq!(defaults.mb_prompt, "<bos>The capital of France is");
        assert_eq!(defaults.mb_max, 64);
        let explicit = MilestoneBenchmarkConfig::from_fn(|key| {
            Some(
                match key {
                    "ONNX_GENAI_MB_FULL" => "",
                    "ONNX_GENAI_MB_TARGET" => "",
                    "ONNX_GENAI_MB_PROMPT" => "",
                    "ONNX_GENAI_MB_MAX" => "48",
                    _ => return None,
                }
                .into(),
            )
        });
        assert_eq!(explicit.mb_full, Some(PathBuf::new()));
        assert_eq!(explicit.mb_target, Some(PathBuf::new()));
        assert_eq!(explicit.mb_prompt, "");
        assert_eq!(explicit.mb_max, 48);
    }
    #[test]
    fn malformed_numeric_values_use_harness_defaults() {
        let config = MilestoneBenchmarkConfig::from_fn(|_| Some(" 48 ".into()));
        assert_eq!(config.mb_max, 64);
        let config = MilestoneBenchmarkConfig::from_fn(|_| Some("bad".into()));
        assert_eq!(config.mb_max, 64);
        let config = MilestoneBenchmarkConfig::from_fn(|_| Some("-1".into()));
        assert_eq!(config.mb_max, 64);
    }
}
