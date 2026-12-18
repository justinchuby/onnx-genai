//! Configuration owned by this manual real-model harness, never production runtime policy.
use std::{ffi::OsString, path::PathBuf};

pub struct SpeculativeBenchmarkConfig {
    pub spec_target: Option<PathBuf>,
    pub spec_draft: Option<PathBuf>,
    pub spec_prompt: String,
    pub spec_max_new_tokens: usize,
    pub spec_k: usize,
    pub spec_allow_slow: bool,
}
impl SpeculativeBenchmarkConfig {
    pub fn from_env() -> Self {
        Self::from_fn(|name| std::env::var_os(name))
    }
    fn from_fn(lookup: impl Fn(&str) -> Option<OsString>) -> Self {
        Self {
            spec_target: lookup("ONNX_GENAI_SPEC_TARGET").map(PathBuf::from),
            spec_draft: lookup("ONNX_GENAI_SPEC_DRAFT").map(PathBuf::from),
            spec_prompt: lookup("ONNX_GENAI_SPEC_PROMPT")
                .and_then(|v| v.into_string().ok())
                .unwrap_or_else(|| "Once upon a time, there was a small robot who".to_owned()),
            spec_max_new_tokens: lookup("ONNX_GENAI_SPEC_MAX_NEW_TOKENS")
                .and_then(|v| v.into_string().ok())
                .and_then(|v| v.parse().ok())
                .unwrap_or(32),
            spec_k: lookup("ONNX_GENAI_SPEC_K")
                .and_then(|v| v.into_string().ok())
                .and_then(|v| v.parse().ok())
                .unwrap_or(4)
                .max(1),
            spec_allow_slow: lookup("ONNX_GENAI_SPEC_ALLOW_SLOW").is_some(),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn manual_harness_defaults_and_explicit_values() {
        let defaults = SpeculativeBenchmarkConfig::from_fn(|_| None);
        assert_eq!(defaults.spec_target, None);
        assert_eq!(defaults.spec_draft, None);
        assert_eq!(
            defaults.spec_prompt,
            "Once upon a time, there was a small robot who"
        );
        assert_eq!(defaults.spec_max_new_tokens, 32);
        assert_eq!(defaults.spec_k, 4);
        assert!(!defaults.spec_allow_slow);
        let explicit = SpeculativeBenchmarkConfig::from_fn(|key| {
            Some(
                match key {
                    "ONNX_GENAI_SPEC_TARGET" => "",
                    "ONNX_GENAI_SPEC_DRAFT" => "",
                    "ONNX_GENAI_SPEC_PROMPT" => "",
                    "ONNX_GENAI_SPEC_MAX_NEW_TOKENS" => "48",
                    "ONNX_GENAI_SPEC_K" => "0",
                    "ONNX_GENAI_SPEC_ALLOW_SLOW" => "",
                    _ => return None,
                }
                .into(),
            )
        });
        assert_eq!(explicit.spec_target, Some(PathBuf::new()));
        assert_eq!(explicit.spec_draft, Some(PathBuf::new()));
        assert_eq!(explicit.spec_prompt, "");
        assert_eq!(explicit.spec_max_new_tokens, 48);
        assert_eq!(explicit.spec_k, 1);
        assert!(explicit.spec_allow_slow);
    }
    #[test]
    fn malformed_numeric_values_use_harness_defaults() {
        let config = SpeculativeBenchmarkConfig::from_fn(|_| Some(" 48 ".into()));
        assert_eq!(config.spec_max_new_tokens, 32);
        assert_eq!(config.spec_k, 4);
        let config = SpeculativeBenchmarkConfig::from_fn(|_| Some("bad".into()));
        assert_eq!(config.spec_max_new_tokens, 32);
        assert_eq!(config.spec_k, 4);
        let config = SpeculativeBenchmarkConfig::from_fn(|_| Some("-1".into()));
        assert_eq!(config.spec_max_new_tokens, 32);
        assert_eq!(config.spec_k, 4);
    }
}
