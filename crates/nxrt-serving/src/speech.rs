use std::{fs, path::Path, sync::Arc};

use anyhow::{Context, bail};
use regex::Regex;
use serde::Deserialize;

pub const TEXT_ASSEMBLY_ABI: &str = "onnx-genai.text-assembly";

/// A resolved speech capability: the single text-assembly prompt processor
/// bound to the single workflow audio output that serving will encode.
///
/// The pair is resolved once at load time; buffered-only outputs cannot be
/// silently promoted to a raw streaming contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechOutputDelivery {
    Buffered,
    RawStreaming,
}

#[derive(Debug, Clone)]
pub struct SpeechCapability {
    pub processor: Arc<SpeechPromptProcessor>,
    /// Name of the workflow output that serving encodes for this model.
    pub audio_output: String,
    pub delivery: SpeechOutputDelivery,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeechPromptProcessor {
    pub max_input_tokens: usize,
    pub max_output_units: usize,
    #[serde(default)]
    pub state_advance_units: usize,
    segments: Vec<TextSegment>,
    #[serde(default)]
    guidance_rows: Option<GuidanceRows>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct GuidanceRows {
    unconditional_token_id: u32,
    replace_from: usize,
    preserve_trailing: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct TextSegment {
    #[serde(default)]
    literal: Option<String>,
    #[serde(default)]
    field: Option<SpeechField>,
    #[serde(default)]
    transforms: Vec<TextTransform>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SpeechField {
    Input,
    Instructions,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum TextTransform {
    RewriteDelimitedTags { open: String, close: String },
    StripMarkdown,
    KeepLeadingBracketTags,
    Replace { from: String, to: String },
    LowercaseBracketTags,
    CollapseNewlines,
    Prefix { value: String },
}

impl SpeechPromptProcessor {
    pub fn assemble(&self, input: &str, instructions: &str) -> anyhow::Result<String> {
        let mut prompt = String::new();
        for segment in &self.segments {
            match (&segment.literal, segment.field) {
                (Some(literal), None) => prompt.push_str(literal),
                (None, Some(field)) => {
                    let mut value = match field {
                        SpeechField::Input => input.to_string(),
                        SpeechField::Instructions => instructions.to_string(),
                    };
                    for transform in &segment.transforms {
                        value = transform.apply(value)?;
                    }
                    prompt.push_str(&value);
                }
                _ => bail!("text-assembly segment must declare exactly one of literal or field"),
            }
        }
        Ok(prompt)
    }

    pub fn token_rows(&self, tokens: Vec<u32>) -> anyhow::Result<Vec<Vec<u32>>> {
        let Some(guidance) = &self.guidance_rows else {
            return Ok(vec![tokens]);
        };
        anyhow::ensure!(
            tokens.len() >= guidance.replace_from + guidance.preserve_trailing,
            "tokenized prompt is too short for the declared guidance-row replacement"
        );
        let mut unconditional = tokens.clone();
        let end = unconditional.len() - guidance.preserve_trailing;
        unconditional[guidance.replace_from..end].fill(guidance.unconditional_token_id);
        Ok(vec![tokens, unconditional])
    }
}

impl TextTransform {
    fn apply(&self, value: String) -> anyhow::Result<String> {
        match self {
            Self::RewriteDelimitedTags { open, close } => {
                let pattern = format!("{}(.*?){}", regex::escape(open), regex::escape(close));
                let regex = Regex::new(&pattern)?;
                Ok(regex
                    .replace_all(&value, |captures: &regex::Captures<'_>| {
                        let inner = captures[1].trim();
                        let mut parts = inner.splitn(2, char::is_whitespace);
                        let head = parts.next().unwrap_or_default();
                        parts.next().map_or_else(
                            || head.to_string(),
                            |tail| format!("{head} is {}", tail.trim()),
                        )
                    })
                    .into_owned())
            }
            Self::StripMarkdown => strip_markdown(&value),
            Self::KeepLeadingBracketTags => {
                let tags = Regex::new(r"^[ \t]*((?:\[[^\]]+\][ \t]*)+)")?;
                Ok(value
                    .split('\n')
                    .map(|line| {
                        tags.captures(line).map_or_else(
                            || line.to_string(),
                            |capture| capture[1].trim().to_string(),
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n"))
            }
            Self::Replace { from, to } => Ok(value.replace(from, to)),
            Self::LowercaseBracketTags => {
                let tags = Regex::new(r"\[([^\]]+)\]")?;
                Ok(tags
                    .replace_all(&value, |captures: &regex::Captures<'_>| {
                        format!("[{}]", captures[1].to_lowercase())
                    })
                    .into_owned())
            }
            Self::CollapseNewlines => Ok(Regex::new(r"\n{2,}")?
                .replace_all(&value, "\n")
                .into_owned()),
            Self::Prefix { value: prefix } => Ok(format!("{prefix}{value}")),
        }
    }
}

fn strip_markdown(value: &str) -> anyhow::Result<String> {
    let heading = Regex::new(r"^\s{0,3}#{1,6}\s+")?;
    let bullet = Regex::new(r"^\s*[*+-]\s+")?;
    let bold = Regex::new(r"\*\*([^*]+)\*\*")?;
    let italic = Regex::new(r"(?m)(?P<prefix>^|[^*])\*(?P<text>[^*\n]+)\*(?P<suffix>[^*]|$)")?;
    let rule = Regex::new(r"^\s*[-*_]{3,}\s*$")?;
    let lines = value
        .split('\n')
        .map(|line| {
            let line = heading.replace(line, "");
            let line = bullet.replace(&line, "");
            let mut line = line.into_owned();
            loop {
                let updated = bold.replace_all(&line, "$1").into_owned();
                if updated == line {
                    break;
                }
                line = updated;
            }
            italic
                .replace_all(&line, "${prefix}${text}${suffix}")
                .trim_end()
                .to_string()
        })
        .filter(|line| !rule.is_match(line))
        .collect::<Vec<_>>()
        .join("\n");
    Ok(lines.replace("• ", "").replace("    ", ""))
}

pub fn load_speech_prompt_processor(
    model_dir: &Path,
) -> anyhow::Result<Option<Arc<SpeechPromptProcessor>>> {
    let metadata_path = ["inference_metadata.yaml", "inference_metadata.yml"]
        .into_iter()
        .map(|name| model_dir.join(name))
        .find(|path| path.is_file());
    let Some(metadata_path) = metadata_path else {
        return Ok(None);
    };
    let document: serde_yaml::Value = serde_yaml::from_str(
        &fs::read_to_string(&metadata_path)
            .with_context(|| format!("failed to read {}", metadata_path.display()))?,
    )
    .with_context(|| format!("failed to parse {}", metadata_path.display()))?;
    let components = document
        .get("pipeline")
        .and_then(|value| value.get("workflow"))
        .and_then(|value| value.get("components"))
        .and_then(serde_yaml::Value::as_mapping);
    let Some(components) = components else {
        return Ok(None);
    };
    // Collect every component that implements the text-assembly contract. Zero
    // means the package is not speech-capable; more than one is ambiguous and
    // must fail closed rather than silently binding the first match.
    let mut adapters = Vec::new();
    for (name, component) in components {
        let id = component
            .get("contract")
            .and_then(|value| value.get("id"))
            .and_then(serde_yaml::Value::as_str);
        if id == Some(TEXT_ASSEMBLY_ABI) {
            let label = name
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| TEXT_ASSEMBLY_ABI.to_string());
            adapters.push((label, component));
        }
    }
    let component = match adapters.as_slice() {
        [] => return Ok(None),
        [single] => single.1,
        many => {
            let names = many
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "workflow declares {} components implementing the {TEXT_ASSEMBLY_ABI} contract ({names}); exactly one is required for speech synthesis",
                many.len()
            );
        }
    };
    let artifact = component
        .get("implementation")
        .and_then(|value| value.get("artifact"))
        .and_then(serde_yaml::Value::as_str)
        .context("text-assembly adapter must declare an artifact")?;
    let path = model_dir.join(artifact);
    let processor = serde_json::from_str::<SpeechPromptProcessor>(
        &fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?,
    )
    .with_context(|| format!("failed to parse {}", path.display()))?;
    if processor.max_input_tokens == 0 || processor.max_output_units == 0 {
        bail!("text-assembly limits must be greater than zero");
    }
    Ok(Some(Arc::new(processor)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_driven_program_reproduces_caption_and_lyrics_contract() {
        let processor: SpeechPromptProcessor = serde_json::from_str(
            r#"{
              "max_input_tokens": 5000,
              "max_output_units": 9000,
              "state_advance_units": 1,
              "guidance_rows": {
                "unconditional_token_id": 151654,
                "replace_from": 1,
                "preserve_trailing": 2
              },
              "segments": [
                {"literal":"<c>"},
                {"field":"instructions","transforms":[
                  {"kind":"rewrite_delimited_tags","open":"<|","close":"|>"},
                  {"kind":"strip_markdown"},
                  {"kind":"collapse_newlines"}
                ]},
                {"literal":"</c><l>"},
                {"field":"input","transforms":[
                  {"kind":"keep_leading_bracket_tags"},
                  {"kind":"replace","from":"] ","to":"]\n"},
                  {"kind":"replace","from":" [","to":"\n["},
                  {"kind":"replace","from":" ^ ","to":"\n"},
                  {"kind":"lowercase_bracket_tags"},
                  {"kind":"prefix","value":"[start]\n"}
                ]},
                {"literal":"</l>"}
              ]
            }"#,
        )
        .expect("processor");
        let prompt = processor
            .assemble(
                "[VERSE] text discarded\nHello [CHORUS]\nWorld",
                "## Genre\n<|BPM 96|>\n\n**Warm**",
            )
            .expect("assembly");
        assert_eq!(
            prompt,
            "<c>Genre\nBPM is 96\nWarm</c><l>[start]\n[verse]\nHello\n[chorus]\nWorld</l>"
        );
        let rows = processor
            .token_rows(vec![10, 11, 12, 13, 14])
            .expect("guidance rows");
        assert_eq!(
            rows,
            vec![vec![10, 11, 12, 13, 14], vec![10, 151654, 151654, 13, 14]]
        );
        assert_eq!(processor.state_advance_units, 1);
    }
}

mod sampling;
use crate::{prompt::InputError, registry::ModelHandle, types::AudioSpeechRequest};
use nxrt_engine::{GenerateOptions, GeneratePrompt, GenerateRequest};
pub use sampling::SpeechSampling;

pub fn validate_delivery(
    request: &AudioSpeechRequest,
    format: nxrt_engine::AudioOutputFormat,
) -> Result<(), InputError> {
    if request.stream && matches!(format, nxrt_engine::AudioOutputFormat::Wav) {
        return Err(InputError::invalid_request(
            "stream=true requires raw pcm (or Native pcm16); WAV streaming is not supported",
        ));
    }
    #[cfg(not(feature = "native-backend"))]
    if request.stream {
        return Err(InputError::invalid_request(
            "stream=true speech requires the native-backend feature; use a Native build or stream=false",
        ));
    }
    Ok(())
}
/// Resolve the workflow output and prepare guidance rows for the admitted speech model.
fn prepare_speech(
    handle: &ModelHandle,
    request: &AudioSpeechRequest,
    format: nxrt_engine::AudioOutputFormat,
    sampling: SpeechSampling,
) -> Result<(GenerateRequest, String), InputError> {
    validate_delivery(request, format)?;
    let capability = handle.speech.as_ref().ok_or_else(|| {
        InputError::invalid_request(format!(
            "model '{}' does not declare both a text-assembly adapter and compatible buffered PCM16 WAV output or raw streaming PCM output",
            handle.id
        ))
    })?;
    if request.stream && capability.delivery != crate::speech::SpeechOutputDelivery::RawStreaming {
        return Err(InputError::invalid_request(format!(
            "model '{}' output '{}' is buffered-only; stream=true requires a declared raw streaming PCM output",
            handle.id, capability.audio_output
        )));
    }
    if capability.delivery == crate::speech::SpeechOutputDelivery::RawStreaming
        && matches!(format, nxrt_engine::AudioOutputFormat::Wav)
    {
        return Err(InputError::invalid_request(format!(
            "model '{}' output '{}' declares raw PCM only; choose pcm (or Native pcm16), not wav",
            handle.id, capability.audio_output
        )));
    }
    let processor = &capability.processor;
    let prompt = if request.raw_prompt {
        if !request.instructions.is_empty() {
            return Err(InputError::invalid_request(
                "raw_prompt=true bypasses text assembly; omit instructions or supply the complete assembled prompt as input",
            ));
        }
        request.input.clone()
    } else {
        processor
            .assemble(&request.input, &request.instructions)
            .map_err(|error| {
                InputError::invalid_request(format!("invalid speech input: {error:#}"))
            })?
    };
    let token_ids = handle.tokenizer.encode(&prompt).map_err(|error| {
        InputError::invalid_request(format!("failed to tokenize speech input: {error}"))
    })?;
    if token_ids.len() > processor.max_input_tokens {
        return Err(InputError::invalid_request(format!(
            "speech prompt contains {} tokens, exceeding the declared maximum of {}",
            token_ids.len(),
            processor.max_input_tokens
        )));
    }
    let token_rows = processor.token_rows(token_ids).map_err(|error| {
        InputError::invalid_request(format!("invalid speech guidance rows: {error:#}"))
    })?;
    let output_units = request
        .max_output_units
        .unwrap_or(processor.max_output_units);
    if output_units == 0 || output_units > processor.max_output_units {
        return Err(InputError::invalid_request(format!(
            "max_output_units must be between 1 and {}",
            processor.max_output_units
        )));
    }
    let prompt = if request.stream {
        let [row]: [Vec<u32>; 1] = token_rows.try_into().map_err(|rows: Vec<Vec<u32>>| {
            InputError::invalid_request(format!(
                "stream=true speech requires exactly one guidance row, got {}; use stream=false for multi-row guidance",
                rows.len()
            ))
        })?;
        GeneratePrompt::TokenIds(row)
    } else {
        GeneratePrompt::TokenRows(token_rows)
    };
    let mut generation = GenerateRequest {
        prompt,
        options: GenerateOptions {
            max_new_tokens: output_units.saturating_add(processor.state_advance_units),
            max_context: handle.model_max_context,
            ..GenerateOptions::default()
        },
    };
    sampling.apply(&mut generation.options);
    Ok((generation, capability.audio_output.clone()))
}

/// Delivery mode selected from the request and the loaded speech capability.
#[allow(
    clippy::large_enum_variant,
    reason = "one response per request, moved directly to the transport without an extra allocation"
)]
pub enum Speech {
    Buffered(nxrt_engine::EncodedAudio),
    #[cfg(feature = "native-backend")]
    Stream(crate::driver::DriverSpeechStream),
}

/// Submit prepared guidance to the model owner. For a stream, await admission
/// and the first committed PCM batch before publishing success to a client.
pub async fn synthesize(
    handle: &ModelHandle,
    request: &AudioSpeechRequest,
    format: nxrt_engine::AudioOutputFormat,
    sampling: SpeechSampling,
) -> Result<Speech, crate::media_input::TaskError> {
    let (generation, audio_output) = prepare_speech(handle, request, format, sampling)?;
    #[cfg(feature = "native-backend")]
    if request.stream {
        return handle
            .engine
            .stream_speech(generation, audio_output, format)
            .await
            .map(Speech::Stream)
            .map_err(crate::media_input::TaskError::submit);
    }
    handle
        .engine
        .synthesize_speech(generation, audio_output, format)
        .await
        .map(Speech::Buffered)
        .map_err(crate::media_input::TaskError::submit)
}
