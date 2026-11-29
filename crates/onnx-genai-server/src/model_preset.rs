//! Bounded llama-server INI syntax and explicit option provenance.
use anyhow::{Context, ensure};
use std::{
    collections::BTreeMap,
    io::Read,
    path::Path,
    sync::{Arc, OnceLock},
};

pub(crate) const PRESET_BYTES: usize = 1024 * 1024;
const PRESET_ENTRIES: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum OptionOrigin {
    Global {
        path: Arc<Path>,
        line: usize,
    },
    Section {
        path: Arc<Path>,
        name: Arc<str>,
        line: usize,
    },
    Environment,
    CommandLine,
    Catalog {
        id: Arc<str>,
    },
}
/// Cascading a large global value shares its immutable backing across lazy
/// declarations; a bounded input must not expand into model-count copies.
#[derive(Debug)]
struct SharedPresetText {
    text: Arc<str>,
    path: OnceLock<Arc<Path>>,
    repository: OnceLock<Result<crate::model_hub::HubModel, String>>,
}
#[derive(Debug, Clone)]
pub(crate) struct PresetText(Arc<SharedPresetText>);
impl PartialEq for PresetText {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}
impl Eq for PresetText {}
impl PresetText {
    pub(crate) fn as_str(&self) -> &str {
        &self.0.text
    }
    pub(crate) fn shared_text(&self) -> Arc<str> {
        Arc::clone(&self.0.text)
    }
    pub(crate) fn shared_path(&self) -> Arc<Path> {
        Arc::clone(
            self.0
                .path
                .get_or_init(|| Arc::from(Path::new(self.as_str()))),
        )
    }
    pub(crate) fn repository_request(&self) -> anyhow::Result<crate::model_hub::HubModel> {
        self.0
            .repository
            .get_or_init(|| {
                crate::model_hub::HubModel::new(self.as_str().to_owned(), "main".into())
                    .map_err(|error| format!("{error:#}"))
            })
            .clone()
            .map_err(anyhow::Error::msg)
    }
    pub(crate) fn from_shared(text: Arc<str>) -> Self {
        Self(Arc::new(SharedPresetText {
            text,
            path: OnceLock::new(),
            repository: OnceLock::new(),
        }))
    }
}
impl std::ops::Deref for PresetText {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}
impl From<String> for PresetText {
    fn from(value: String) -> Self {
        Self::from_shared(value.into())
    }
}
impl From<&str> for PresetText {
    fn from(value: &str) -> Self {
        Self::from_shared(value.into())
    }
}
impl PartialEq<&str> for PresetText {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}
#[derive(Debug, Clone)]
pub(crate) struct PresetValue {
    pub(crate) value: PresetText,
    pub(crate) origin: OptionOrigin,
}
pub(crate) type PresetOptions = BTreeMap<String, PresetValue>;
#[derive(Debug)]
pub(crate) struct ModelPresets {
    pub(crate) global: PresetOptions,
    pub(crate) models: BTreeMap<String, PresetOptions>,
}

/// Resolved per-model runtime policy from a startup preset. Memory budgets stay
/// process-owned; a preset cannot silently create another resource authority.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelPresetRuntime {
    pub(crate) origins: BTreeMap<String, OptionOrigin>,
    pub(crate) warmup: bool,
    pub(crate) backend: Option<onnx_genai_engine::EngineDecodeBackend>,
    pub(crate) device: Option<crate::runtime_args::DeviceChoice>,
    pub(crate) context: Option<usize>,
    pub(crate) defaults: Option<onnx_genai_metadata::GenerationDefaults>,
    pub(crate) template: Option<TemplateSource>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TemplateSource {
    Inline(PresetText),
    File(PresetText),
}
impl TemplateSource {
    pub(crate) fn read(&self) -> anyhow::Result<PresetText> {
        match self {
            Self::Inline(source) => Ok(source.clone()),
            Self::File(value) => {
                let path = Path::new(value.as_str());
                let mut bytes = Vec::new();
                std::fs::File::open(path).with_context(|| format!("open preset chat-template-file {}; paths are relative to the server working directory", path.display()))?.take(PRESET_BYTES as u64 + 1).read_to_end(&mut bytes).with_context(|| format!("read preset chat-template-file {}; restore readable UTF-8 content before retrying the model load", path.display()))?;
                ensure!(
                    bytes.len() <= PRESET_BYTES,
                    "preset chat-template-file {} exceeds {PRESET_BYTES} bytes; supply a bounded UTF-8 template",
                    path.display()
                );
                String::from_utf8(bytes)
                    .with_context(|| {
                        format!("preset chat-template-file {} is not UTF-8", path.display())
                    })
                    .map(Into::into)
            }
        }
    }
}
impl ModelPresetRuntime {
    pub(crate) fn resolve(options: &PresetOptions) -> anyhow::Result<Self> {
        Self::resolve_values(options).with_context(|| {
            let sources = options
                .iter()
                .map(|(key, value)| format!("{key}: {:?}", value.origin))
                .collect::<Vec<_>>()
                .join(", ");
            format!("resolve startup model options from [{sources}]")
        })
    }
    fn resolve_values(options: &PresetOptions) -> anyhow::Result<Self> {
        let get = |key: &str| options.get(key).map(|v| v.value.as_str());
        let backend = get("backend")
            .map(crate::runtime_args::parse_decode_backend)
            .transpose()
            .map_err(anyhow::Error::msg)?;
        let device = get("device")
            .map(crate::runtime_args::parse_device)
            .transpose()
            .map_err(anyhow::Error::msg)?;
        let context = get("ctx-size").map(|value| {
            let n = value.parse::<usize>().context("preset ctx-size must be a nonnegative integer; use 0 for the model's declared context")?;
            Ok::<_, anyhow::Error>((n != 0).then_some(n))
        }).transpose()?.flatten();
        let mut defaults = onnx_genai_metadata::GenerationDefaults::default();
        if let Some(value) = get("temperature") {
            let temperature = value
                .parse::<f32>()
                .context("preset temperature must be a finite nonnegative number")?;
            ensure!(
                temperature.is_finite() && temperature >= 0.,
                "preset temperature {value:?} must be finite and nonnegative; use 0 for greedy decoding"
            );
            defaults.temperature = Some(temperature);
            defaults.do_sample = Some(temperature > 0.);
        }
        if let Some(value) = get("top-p") {
            let probability = value
                .parse::<f32>()
                .context("preset top-p must be a finite nonnegative number; values >= 1 disable nucleus truncation")?;
            ensure!(
                probability.is_finite() && probability >= 0.,
                "preset top-p {value:?} must be finite and nonnegative; use 1 or greater to disable nucleus truncation"
            );
            defaults.top_p = Some(probability);
        }
        if let Some(value) = get("top-k") {
            let k = value
                .parse::<i64>()
                .context("preset top-k must be an integer; use 0 or -1 to disable truncation")?;
            defaults.top_k = Some(if k <= 0 {
                0
            } else {
                usize::try_from(k).context("preset top-k exceeds this platform's index range")?
            });
        }
        if defaults.do_sample.is_none() && (defaults.top_p.is_some() || defaults.top_k.is_some()) {
            defaults.do_sample = Some(true);
        }
        if let Some(value) = get("mmproj-auto") {
            parse_bool(value, "mmproj-auto")?;
        }
        if let Some(value) = get("jinja") {
            ensure!(
                parse_bool(value, "jinja")?,
                "preset jinja=false is unsupported: nxrt executes declared Jinja templates; remove this option or set jinja=true"
            );
        }
        ensure!(
            get("chat-template").is_none() || get("chat-template-file").is_none(),
            "preset has both chat-template and chat-template-file; choose exactly one template source"
        );
        let template = options
            .get("chat-template-file")
            .map(|value| TemplateSource::File(value.value.clone()))
            .or_else(|| {
                options
                    .get("chat-template")
                    .map(|value| TemplateSource::Inline(value.value.clone()))
            });
        Ok(Self {
            warmup: false,
            origins: options
                .iter()
                .map(|(key, value)| (key.clone(), value.origin.clone()))
                .collect(),
            backend,
            device,
            context,
            defaults: (defaults != Default::default()).then_some(defaults),
            template,
        })
    }
}

/// Canonicalize only options whose meaning this server actually implements.
/// Recognizing upstream syntax is not a promise that GPU placement or a child
/// process lifecycle exists in this runtime.
fn option_key(key: &str) -> anyhow::Result<&'static str> {
    Ok(match key {
        "m" | "model" | "LLAMA_ARG_MODEL" => "model",
        "hf" | "hfr" | "hf-repo" | "LLAMA_ARG_HF_REPO" => "hf-repo",
        "hff" | "hf-file" | "LLAMA_ARG_HF_FILE" => "hf-file",
        "mmproj-auto" | "no-mmproj" | "no-mmproj-auto" | "LLAMA_ARG_MMPROJ_AUTO" => "mmproj-auto",
        "load-on-startup" => "load-on-startup",
        "backend" | "ONNX_GENAI_BACKEND" => "backend",
        "device" | "ONNX_GENAI_DEVICE" => "device",
        "c" | "ctx-size" | "LLAMA_ARG_CTX_SIZE" => "ctx-size",
        "temp" | "temperature" | "LLAMA_ARG_TEMP" => "temperature",
        "top-k" | "LLAMA_ARG_TOP_K" => "top-k",
        "top-p" | "LLAMA_ARG_TOP_P" => "top-p",
        "chat-template" | "LLAMA_ARG_CHAT_TEMPLATE" => "chat-template",
        "chat-template-file" | "LLAMA_ARG_CHAT_TEMPLATE_FILE" => "chat-template-file",
        "jinja" | "no-jinja" | "LLAMA_ARG_JINJA" => "jinja",
        "dedup-cache-models" => "dedup-cache-models",
        _ => anyhow::bail!(
            "preset option {key:?} is unknown or unsupported by nxrt; remove it or use a supported source, context, sampling, template, backend or device option (GPU-layer placement and subprocess stop-timeout are not implemented)"
        ),
    })
}

pub(crate) fn parse_bool(value: &str, key: &str) -> anyhow::Result<bool> {
    match value {
        "1" | "true" | "enabled" | "on" => Ok(true),
        "0" | "false" | "disabled" | "off" => Ok(false),
        _ => {
            anyhow::bail!("preset option {key:?} has invalid boolean {value:?}; use true or false")
        }
    }
}

impl ModelPresets {
    pub(crate) fn canonical_name(name: &str) -> String {
        if name != "default"
            && let Some((prefix, tag)) = name.rsplit_once(':')
        {
            let suffix = tag
                .rsplit_once(['-', '.'])
                .map(|(_, tail)| tail)
                .filter(|tail| {
                    !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                })
                .unwrap_or(tag);
            format!("{prefix}:{}", suffix.to_ascii_uppercase())
        } else {
            name.to_owned()
        }
    }

    pub(crate) fn from_file(path: &Path) -> anyhow::Result<Self> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .with_context(|| {
                format!(
                    "open models-preset {}; supply an existing UTF-8 INI file",
                    path.display()
                )
            })?
            .take(PRESET_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .with_context(|| format!("read models-preset {}", path.display()))?;
        Self::parse(path, &bytes)
    }
    pub(crate) fn parse(path: &Path, bytes: &[u8]) -> anyhow::Result<Self> {
        ensure!(
            bytes.len() <= PRESET_BYTES,
            "models-preset {} exceeds {PRESET_BYTES} bytes; split the model catalog",
            path.display()
        );
        let text = std::str::from_utf8(bytes).with_context(|| {
            format!(
                "models-preset {} is not UTF-8; save the INI file as UTF-8",
                path.display()
            )
        })?;
        let source_path: Arc<Path> = Arc::from(path);
        let mut global = PresetOptions::new();
        let mut models = BTreeMap::<String, PresetOptions>::new();
        let mut section = "default".to_owned();
        let mut entries = 0;
        // Upstream accepts CR, LF and CRLF and starts with an implicit default
        // section. Repeated sections replace that section; repeated keys use
        // their last value. Paths remain relative to the server CWD.
        let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
        for (index, raw) in normalized.split('\n').enumerate() {
            let line = index + 1;
            let raw = raw.trim_end_matches([' ', '\t']);
            if raw.is_empty() || raw.trim_start_matches([' ', '\t']).starts_with(['#', ';']) {
                continue;
            }
            ensure!(
                !raw.starts_with([' ', '\t']),
                "models-preset {} line {line} has an indented assignment/header; llama-server requires option keys and section headers at the start of the line",
                path.display()
            );
            let context = || {
                format!(
                    "models-preset {} line {line} section [{section}]",
                    path.display()
                )
            };
            if raw.starts_with('[') {
                let end = raw.find(']').with_context(|| {
                    format!(
                        "{} has an invalid section header; use [model-id]",
                        context()
                    )
                })?;
                let trailing = raw[end + 1..].trim_start_matches([' ', '\t']);
                ensure!(
                    trailing.is_empty() || trailing.starts_with(['#', ';']),
                    "{} has trailing text after the first closing ']'; finish the header or add a #/; comment",
                    context()
                );
                let name = raw[1..end].trim_start_matches([' ', '\t']);
                ensure!(
                    !name.is_empty() && name.len() <= 255 && !name.chars().any(char::is_control),
                    "{} has an invalid model id; use a nonempty name of at most 255 bytes",
                    context()
                );
                section = name.to_owned();
                if section == "*" {
                    global.clear();
                } else {
                    models.insert(section.clone(), PresetOptions::new());
                }
                continue;
            }
            let raw = raw
                .split(['#', ';'])
                .next()
                .unwrap_or_default()
                .trim_end_matches([' ', '\t']);
            let (key, value) = raw
                .split_once('=')
                .with_context(|| format!("{} expects key = value", context()))?;
            let key = key.trim_end_matches([' ', '\t']);
            ensure!(
                key.as_bytes()
                    .first()
                    .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
                    && key
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-')),
                "{} has invalid option key {key:?}; use a CLI option name without leading dashes",
                context()
            );
            if key == "version" {
                continue;
            }
            entries += 1;
            ensure!(
                entries <= PRESET_ENTRIES,
                "models-preset {} exceeds {PRESET_ENTRIES} option entries; split the model catalog",
                path.display()
            );
            let negated = matches!(key, "no-jinja" | "no-mmproj" | "no-mmproj-auto");
            let key = option_key(key).with_context(context)?;
            let value = value.trim_matches([' ', '\t']).to_owned();
            let value = if negated {
                (!parse_bool(&value, key)?).to_string()
            } else {
                value
            };
            if matches!(
                key,
                "jinja" | "mmproj-auto" | "load-on-startup" | "dedup-cache-models"
            ) {
                parse_bool(&value, key).with_context(context)?;
            }
            let origin = if section == "*" {
                OptionOrigin::Global {
                    path: Arc::clone(&source_path),
                    line,
                }
            } else {
                OptionOrigin::Section {
                    path: Arc::clone(&source_path),
                    name: section.as_str().into(),
                    line,
                }
            };
            let values = if section == "*" {
                &mut global
            } else {
                models.entry(section.clone()).or_default()
            };
            values.insert(
                key.into(),
                PresetValue {
                    value: value.into(),
                    origin,
                },
            );
        }
        let mut canonical = BTreeMap::new();
        for (name, options) in models {
            if name == "default" && options.is_empty() {
                continue;
            }
            let name = Self::canonical_name(&name);
            canonical.insert(name, options);
        }
        Ok(Self {
            global,
            models: canonical,
        })
    }

    /// Preserve provenance while cascading [*], named section and explicitly
    /// supplied invocation values. Defaults are deliberately absent from the
    /// invocation map; explicit false/default-valued arguments remain present.
    #[cfg(test)]
    pub(crate) fn layered(
        &self,
        name: &str,
        invocation: &PresetOptions,
    ) -> anyhow::Result<PresetOptions> {
        let model = self.models.get(name).with_context(|| {
            format!("preset [{name}] is absent; select a declared model section")
        })?;
        Ok(self.cascade(model, invocation))
    }
    pub(crate) fn cascade(
        &self,
        model: &PresetOptions,
        invocation: &PresetOptions,
    ) -> PresetOptions {
        self.cascade_with_base(&PresetOptions::new(), model, invocation)
    }
    pub(crate) fn cascade_with_base(
        &self,
        base: &PresetOptions,
        model: &PresetOptions,
        invocation: &PresetOptions,
    ) -> PresetOptions {
        let mut options: PresetOptions = invocation
            .iter()
            .filter(|(_, value)| value.origin == OptionOrigin::Environment)
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        options.extend(self.global.clone());
        options.extend(base.clone());
        options.extend(model.clone());
        options.extend(
            invocation
                .iter()
                .filter(|(_, value)| value.origin == OptionOrigin::CommandLine)
                .map(|(key, value)| (key.clone(), value.clone())),
        );
        options
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn global_template_layers_share_backing_across_lazy_catalog_entries() {
        let text = "x".repeat(PRESET_BYTES / 2);
        let input = format!("[*]\nchat-template={text}\n[a]\nmodel=package\n");
        let file = ModelPresets::parse(Path::new("shared.ini"), input.as_bytes()).unwrap();
        let mut runtimes = Vec::new();
        let mut layers = Vec::new();
        for _ in 0..1024 {
            let layer = file.layered("a", &PresetOptions::new()).unwrap();
            runtimes.push(ModelPresetRuntime::resolve(&layer).unwrap());
            layers.push(layer);
        }
        let backing = &file.global["chat-template"].value.0;
        for (layer, runtime) in layers.iter().zip(&runtimes) {
            assert!(Arc::ptr_eq(backing, &layer["chat-template"].value.0));
            let Some(TemplateSource::Inline(value)) = &runtime.template else {
                panic!("expected inline template")
            };
            assert!(Arc::ptr_eq(backing, &value.0));
        }
    }

    #[test]
    fn template_file_is_deferred_bounded_and_retryable_at_load() {
        let shared = ModelPresets::parse(
            Path::new("shared-file.ini"),
            format!(
                "[*]\nchat-template-file={}\n[a]\nmodel=package\n",
                "x".repeat(PRESET_BYTES / 2)
            )
            .as_bytes(),
        )
        .unwrap();
        let mut retained = Vec::new();
        for _ in 0..1024 {
            let runtime =
                ModelPresetRuntime::resolve(&shared.layered("a", &PresetOptions::new()).unwrap())
                    .unwrap();
            let Some(TemplateSource::File(value)) = runtime.template.as_ref() else {
                panic!("expected file template")
            };
            assert!(Arc::ptr_eq(
                &shared.global["chat-template-file"].value.0,
                &value.0
            ));
            retained.push(runtime);
        }
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("template.jinja");
        let options = PresetOptions::from([(
            "chat-template-file".into(),
            PresetValue {
                value: path.to_str().unwrap().into(),
                origin: OptionOrigin::CommandLine,
            },
        )]);
        let runtime = ModelPresetRuntime::resolve(&options).unwrap();
        let template = runtime.template.unwrap();
        assert!(format!("{:#}", template.read().unwrap_err()).contains("template.jinja"));
        std::fs::write(&path, [0xff]).unwrap();
        assert!(format!("{:#}", template.read().unwrap_err()).contains("not UTF-8"));
        std::fs::write(&path, vec![b'x'; PRESET_BYTES + 1]).unwrap();
        assert!(format!("{:#}", template.read().unwrap_err()).contains("exceeds"));
        std::fs::write(&path, "{{ messages }}").unwrap();
        assert_eq!(template.read().unwrap(), "{{ messages }}");
    }

    #[test]
    fn header_comments_begin_after_first_closing_bracket_not_inside_name() {
        // 918fe468 common/preset.cpp header-line consumes chars('[^]]') for
        // the name, then ']', then eol. Value comment syntax is a separate rule.
        let parsed = ModelPresets::parse(Path::new("headers.ini"), b"[local#one] # comment may contain ]\nmodel=package\n[local;two]; comment\nmodel=other\n").unwrap();
        assert_eq!(parsed.models.len(), 2);
        assert_eq!(parsed.models["local#one"]["model"].value, "package");
        assert_eq!(parsed.models["local;two"]["model"].value, "other");
        for invalid in [
            "[local] trailing]\nmodel=package\n",
            "[local]trailing\nmodel=package\n",
            "[local]]\nmodel=package\n",
            "[local#missing\nmodel=package\n",
        ] {
            let error =
                ModelPresets::parse(Path::new("headers.ini"), invalid.as_bytes()).unwrap_err();
            assert!(format!("{error:#}").contains("headers.ini"), "{error:#}");
        }
    }
    #[test]
    fn upstream_ini_values_are_literal_not_shell_quoted_or_csv_lists() {
        // Hand-derived from 918fe468 common/preset.cpp parse_ini_from_file:
        // value ::= (!eol-start .)*; eol-start includes # and ; regardless of
        // quoting. There is no shell unquoting, CSV expansion or continuation.
        let file = ModelPresets::parse(Path::new("fixture.ini"), "version=reserved\r\n[*]\rtemperature=0.7\n[owner/repo:model-q8_0]\nhf-file=模型/part two.gguf\nchat-template=\"literal, comma\" # comment\nmodel=\n[quoted]\nchat-template=\"a#b\"\ntop-k=-1\n".as_bytes()).unwrap();
        let model = &file.models["owner/repo:Q8_0"];
        assert_eq!(model["hf-file"].value, "模型/part two.gguf");
        assert_eq!(model["chat-template"].value, "\"literal, comma\"");
        assert_eq!(model["model"].value, "");
        assert_eq!(file.models["quoted"]["chat-template"].value, "\"a");
        assert_eq!(file.models["quoted"]["top-k"].value, "-1");
        assert!(ModelPresets::parse(Path::new("x"), b"[a]\nmodel=first\\\nsecond\n").is_err());
        assert!(ModelPresets::parse(Path::new("x"), b"[a]\n model=indented\n").is_err());
        assert!(
            ModelPresets::parse(Path::new("x"), b"[default]\nversion=1\n")
                .unwrap()
                .models
                .is_empty()
        );
    }

    #[test]
    fn environment_is_below_ini_and_explicit_command_line_is_above_it() {
        let file = ModelPresets::parse(
            Path::new("x"),
            b"[*]\nbackend=ort\njinja=true\n[a]\nmodel=package\nload-on-startup=false\n",
        )
        .unwrap();
        let mut values = PresetOptions::new();
        values.insert(
            "backend".into(),
            PresetValue {
                value: "native".into(),
                origin: OptionOrigin::Environment,
            },
        );
        values.insert(
            "jinja".into(),
            PresetValue {
                value: "false".into(),
                origin: OptionOrigin::Environment,
            },
        );
        let layered = file.layered("a", &values).unwrap();
        assert_eq!(layered["backend"].value, "ort");
        assert_eq!(layered["jinja"].value, "true");
        values.get_mut("backend").unwrap().origin = OptionOrigin::CommandLine;
        values.get_mut("jinja").unwrap().origin = OptionOrigin::CommandLine;
        let layered = file.layered("a", &values).unwrap();
        assert_eq!(layered["backend"].value, "native");
        assert_eq!(layered["jinja"].value, "false");
        assert!(
            format!("{:#}", ModelPresetRuntime::resolve(&layered).unwrap_err())
                .contains("jinja=false")
        );
    }
    #[test]
    fn preset_layering_retains_explicit_false_and_default_value_origins() {
        let file = ModelPresets::parse(Path::new("models.ini"), b"version = 1\n[*]\nload-on-startup=true\ntemp=0.7\nbackend=ort\n[local]\nmodel=relative/package\ntemp=0\nload-on-startup=false\n").unwrap();
        let mut invocation = PresetOptions::new();
        invocation.insert(
            "backend".into(),
            PresetValue {
                value: "native".into(),
                origin: OptionOrigin::CommandLine,
            },
        );
        let result = file.layered("local", &invocation).unwrap();
        assert_eq!(result["backend"].value, "native");
        assert_eq!(result["backend"].origin, OptionOrigin::CommandLine);
        assert!(!parse_bool(&result["load-on-startup"].value, "load-on-startup").unwrap());
        assert_eq!(result["temperature"].value, "0");
        assert_eq!(result["model"].value, "relative/package");
        assert!(
            matches!(&result["temperature"].origin, OptionOrigin::Section { name, .. } if name.as_ref() == "local")
        );
        invocation.insert(
            "backend".into(),
            PresetValue {
                value: "ort".into(),
                origin: OptionOrigin::Environment,
            },
        );
        assert_eq!(
            file.layered("local", &invocation).unwrap()["backend"].origin,
            file.global["backend"].origin,
            "equal-valued environment input still loses to the explicitly authored global field"
        );
    }
    #[test]
    fn preset_unknown_unsupported_and_malformed_options_name_the_source() {
        for value in [
            "unknown=value",
            "n-gpu-layers=99",
            "stop-timeout=5",
            "--model=x",
            "missing equals",
            "[unterminated",
        ] {
            let error =
                ModelPresets::parse(Path::new("catalog.ini"), value.as_bytes()).unwrap_err();
            assert!(format!("{error:#}").contains("catalog.ini"), "{error:#}");
        }
        let headers = (0..4097)
            .map(|index| format!("[section{index}]\n"))
            .collect::<String>();
        let parsed = ModelPresets::parse(Path::new("headers.ini"), headers.as_bytes()).unwrap();
        assert_eq!(
            parsed.models.len(),
            4097,
            "option count is not a hidden section-count cap"
        );
        let options = format!(
            "[a]\n{}{}",
            "version=reserved\n".repeat(PRESET_ENTRIES + 1),
            "temp=0\n".repeat(PRESET_ENTRIES)
        );
        let parsed = ModelPresets::parse(Path::new("options.ini"), options.as_bytes()).unwrap();
        assert_eq!(parsed.models["a"]["temperature"].value, "0");
        let too_many = format!("{options}temp=0\n");
        let error = ModelPresets::parse(Path::new("options.ini"), too_many.as_bytes()).unwrap_err();
        assert!(
            format!("{error:#}").contains("4096 option entries"),
            "{error:#}"
        );
        assert!(format!("{error:#}").contains("options.ini"), "{error:#}");
        assert!(ModelPresets::parse(Path::new("x"), &vec![b'x'; PRESET_BYTES + 1]).is_err());
        assert!(ModelPresets::parse(Path::new("x"), &[0xff]).is_err());
        assert!(
            parse_bool("maybe", "jinja")
                .unwrap_err()
                .to_string()
                .contains("jinja")
        );
    }
    #[test]
    fn repeated_sections_and_keys_follow_upstream_replacement_and_comments() {
        let file = ModelPresets::parse(Path::new("x"), b"[*]\ntemp=1 # comment\n[a]\nmodel=old\n[a]\nhf-repo=owner/repo\nhf-file=dir/model.gguf ; comment\ntemp=2\ntemp=3\n").unwrap();
        let values = file.layered("a", &PresetOptions::new()).unwrap();
        assert!(!values.contains_key("model"));
        assert_eq!(values["temperature"].value, "3");
        assert_eq!(values["hf-file"].value, "dir/model.gguf");
    }
}
