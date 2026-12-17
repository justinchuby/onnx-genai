//! GGUF decision-model metadata parsing (`{arch}.decision.*`,
//! `tokenizer.chat_template.systemone`) matching upstream `llama.cpp`
//! (`server-decision.cpp`, PR #29818 and follow-ups).
use crate::{MobiusError, Result};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeMap;

/// Causal GGUF decision-model families supported for direct `/v1/systemone`
/// execution via prefill-only pure-ONNX decision graphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionGgufType {
    /// Pointer head on `cls.output.weight` / `cls.output.bias` (`ggml-org/Kev-4B-GGUF`).
    Kev,
    /// Causal next-token logits over `A..Z, a..z` (`ggml-org/OpenJev-GGUF`, when uniform temperature).
    OpenJev,
    /// Causal next-token logits over `A..Z, AA..ZZ` (`ggml-org/vllm-d3-*`).
    VllmD3,
    /// Causal next-token logits over `A..Z, AA..ZZ`.
    PplxDecider,
}

impl DecisionGgufType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Kev => "kev",
            Self::OpenJev => "openjev",
            Self::VllmD3 => "vllm-d3",
            Self::PplxDecider => "pplx-decider",
        }
    }

    fn parse(raw: &str) -> Result<Self> {
        match raw {
            "kev" => Ok(Self::Kev),
            "openjev" => Ok(Self::OpenJev),
            "vllm-d3" => Ok(Self::VllmD3),
            "pplx-decider" => Ok(Self::PplxDecider),
            other => Err(MobiusError::InvalidArgument(format!(
                "GGUF decision.type {other:?} is not yet supported for bare GGUF decision import; supported causal decision types are kev, openjev (uniform temperature), vllm-d3, and pplx-decider"
            ))),
        }
    }
}

/// Parsed decision-model metadata from a bare GGUF header.
#[derive(Clone, Debug)]
pub struct DecisionGgufConfig {
    pub decision_type: DecisionGgufType,
    pub systemone_template: String,
    pub temperatures: BTreeMap<String, f32>,
    pub has_cls_output_head: bool,
}

impl DecisionGgufConfig {
    /// Resolve the single calibration temperature applied inside the ONNX
    /// softmax head; refuses checkpoints that declare distinct per-question-type
    /// or per-bucket temperatures rather than silently miscalibrating them.
    pub fn uniform_temperature(&self) -> Result<f32> {
        let mut iter = self.temperatures.iter();
        let Some((first_key, &first_val)) = iter.next() else {
            return Ok(1.0);
        };
        for (key, &val) in iter {
            if (val - first_val).abs() > 1e-6 {
                return Err(MobiusError::InvalidArgument(format!(
                    "GGUF decision model (type={:?}) declares distinct per-type/bucket temperatures ({first_key}={first_val} vs {key}={val}); bare GGUF decision import currently requires a uniform temperature across question types",
                    self.decision_type.as_str()
                )));
            }
        }
        Ok(first_val)
    }
}

fn meta_f32(value: M<'_>, key: &str) -> Result<f32> {
    let v = match value {
        M::Float32(x) => x,
        M::Float64(x) => x as f32,
        M::Int32(x) => x as f32,
        M::Uint32(x) => x as f32,
        M::String(s) => s.parse::<f32>().map_err(|_| {
            MobiusError::InvalidArgument(format!(
                "GGUF decision metadata {key:?} value {s:?} is not a valid finite float"
            ))
        })?,
        other => {
            return Err(MobiusError::InvalidArgument(format!(
                "GGUF decision metadata {key:?} must be numeric, got {other:?}"
            )));
        }
    };
    if !v.is_finite() || v <= 0.0 {
        return Err(MobiusError::InvalidArgument(format!(
            "GGUF decision metadata {key:?} must be finite and positive, got {v}"
        )));
    }
    Ok(v)
}

/// Detect and parse `{arch}.decision.*` metadata if present on `index`.
pub(crate) fn parse_decision_config(
    index: &GgufIndex<'_>,
    arch: &str,
) -> Result<Option<DecisionGgufConfig>> {
    let type_key = format!("{arch}.decision.type");
    let Some(raw_type) = index.metadata.get(type_key.as_str()) else {
        return Ok(None);
    };
    let M::String(type_str) = raw_type else {
        return Err(MobiusError::InvalidArgument(format!(
            "GGUF {type_key:?} must be a STRING, got {raw_type:?}"
        )));
    };
    let decision_type = DecisionGgufType::parse(type_str)?;
    let systemone_template = match index.metadata.get("tokenizer.chat_template.systemone") {
        Some(M::String(tmpl)) if !tmpl.trim().is_empty() => (*tmpl).to_owned(),
        Some(other) => {
            return Err(MobiusError::InvalidArgument(format!(
                "GGUF decision model tokenizer.chat_template.systemone must be a nonempty STRING, got {other:?}"
            )));
        }
        None => {
            return Err(MobiusError::InvalidArgument(format!(
                "GGUF decision model (type={type_str:?}) is missing required metadata key \"tokenizer.chat_template.systemone\""
            )));
        }
    };
    let temp_prefix = format!("{arch}.decision.temperature.");
    let mut temperatures = BTreeMap::new();
    for (k, v) in &index.metadata {
        if let Some(suffix) = k.strip_prefix(temp_prefix.as_str()) {
            temperatures.insert(suffix.to_owned(), meta_f32(*v, k)?);
        }
    }
    let has_cls_output_head = index.tensors.contains_key("cls.output.weight");
    if decision_type == DecisionGgufType::Kev && !has_cls_output_head {
        return Err(MobiusError::InvalidArgument(
            "GGUF Kev decision model is missing required pointer-head tensor \"cls.output.weight\""
                .into(),
        ));
    }
    Ok(Some(DecisionGgufConfig {
        decision_type,
        systemone_template,
        temperatures,
        has_cls_output_head,
    }))
}
