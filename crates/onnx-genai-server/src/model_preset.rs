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
    constraint: OnceLock<crate::startup_constraint_arg::CapturedConstraint>,
    capture_lock: std::sync::Mutex<()>,
    constraint_budget: Option<Arc<std::sync::Mutex<usize>>>,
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
    pub(crate) fn captured(
        text: String,
        value: crate::startup_constraint_arg::CapturedConstraint,
    ) -> Self {
        let captured = Self::from_shared(text.into());
        let _ = captured.0.constraint.set(value);
        captured
    }
    fn capture_constraint(
        &self,
        key: &str,
    ) -> anyhow::Result<crate::startup_constraint_arg::CapturedConstraint> {
        if let Some(captured) = self.0.constraint.get() {
            return Ok(captured.clone());
        }
        let _held = self.0.capture_lock.lock().map_err(|_| {
            anyhow::anyhow!("preset constraint capture lock poisoned; restart startup")
        })?;
        if let Some(captured) = self.0.constraint.get() {
            return Ok(captured.clone());
        }
        // Failed reads/schema validation do not create an immutable payload.
        // Retrying a repaired file is safe; successful capture is never reopened.
        let captured =
            crate::startup_constraint_arg::CapturedConstraint::capture(key, self.as_str())?;
        if let Some(budget) = &self.0.constraint_budget {
            let bytes = captured.retained_payload_bytes()?;
            let mut used = budget.lock().map_err(|_| {
                anyhow::anyhow!(
                    "preset constraint payload admission lock poisoned; restart startup"
                )
            })?;
            let next = used.checked_add(bytes).filter(|next| *next <= PRESET_BYTES).with_context(|| format!("preset referenced constraint payloads exceed the catalog's {PRESET_BYTES}-byte aggregate admission budget; use fewer/smaller constraints or share them through [*]"))?;
            *used = next;
        }
        Ok(self.0.constraint.get_or_init(|| captured).clone())
    }

    fn with_constraint_budget(text: Arc<str>, budget: Arc<std::sync::Mutex<usize>>) -> Self {
        Self(Arc::new(SharedPresetText {
            text,
            path: OnceLock::new(),
            repository: OnceLock::new(),
            constraint: OnceLock::new(),
            capture_lock: std::sync::Mutex::new(()),
            constraint_budget: Some(budget),
        }))
    }
    pub(crate) fn from_shared(text: Arc<str>) -> Self {
        Self(Arc::new(SharedPresetText {
            text,
            path: OnceLock::new(),
            repository: OnceLock::new(),
            constraint: OnceLock::new(),
            capture_lock: std::sync::Mutex::new(()),
            constraint_budget: None,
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
#[derive(Debug, Clone, PartialEq)]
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

/// A selected immutable Hub artifact default, distinct from an operator override.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum SourceMmproj {
    Files(onnx_genai_engine::GgufSourceFiles),
    Unsupported(String),
}
/// Resolved per-model runtime policy from a startup preset. Memory budgets stay
/// process-owned; a preset cannot silently create another resource authority.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelPresetRuntime {
    pub(crate) hf_config: Option<std::path::PathBuf>,
    pub(crate) mmproj: Option<std::path::PathBuf>,
    pub(crate) mmproj_auto: Option<bool>,
    pub(crate) source_mmproj: Option<SourceMmproj>,
    pub(crate) source_primary: Option<onnx_genai_engine::GgufSourceSelection>,
    pub(crate) origins: BTreeMap<String, OptionOrigin>,
    pub(crate) warmup: bool,
    pub(crate) backend: Option<onnx_genai_engine::EngineDecodeBackend>,
    pub(crate) device: Option<crate::runtime_args::DeviceChoice>,
    pub(crate) context: Option<usize>,
    pub(crate) defaults: Option<onnx_genai_metadata::GenerationDefaults>,
    pub(crate) template: Option<TemplateSource>,
    pub(crate) output_constraint: ModelOutputDefault,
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
/// A future catalog fallback is not an executed child. Only a selected model
/// may execute its retained callbacks; loaded handles always retain an owner.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) enum ModelOutputDefault {
    #[default]
    Absent,
    CatalogCallbacks(PresetOptions),
    Selected(crate::OutputConstraintDefault),
}
impl ModelOutputDefault {
    pub(crate) fn resolve(&self) -> anyhow::Result<Option<crate::OutputConstraintDefault>> {
        match self {
            Self::Absent => Ok(None),
            Self::Selected(owner) => Ok(Some(owner.clone())),
            Self::CatalogCallbacks(options) => resolve_output_callbacks(options),
        }
    }
}
#[derive(Clone, Copy)]
enum OutputResolutionStage<'a> {
    Model,
    Catalog,
    Direct(Option<&'a crate::startup_constraint_arg::CapturedConstraint>),
}
const OUTPUT_KEYS: [&str; 4] = ["grammar", "grammar-file", "json-schema", "json-schema-file"];
fn resolve_output_callbacks(
    options: &PresetOptions,
) -> anyhow::Result<Option<crate::OutputConstraintDefault>> {
    let mut selected = None;
    for key in OUTPUT_KEYS {
        if let Some(value) = options.get(key) {
            let captured = value
                .value
                .capture_constraint(key)
                .with_context(|| format!("capture preset {key} from {:?}", value.origin))?;
            selected = Some((key, value, captured));
        }
    }
    selected
        .map(|(key, value, captured)| {
            captured
                .resolve()
                .map(|owner| owner.with_preset_origin(key, value.origin.clone()))
                .with_context(|| format!("resolve selected preset {key} from {:?}", value.origin))
        })
        .transpose()
}
impl ModelPresetRuntime {
    pub(crate) fn resolved_mmproj(
        &self,
        explicit_global: Option<&onnx_genai_engine::GgufSourceSelection>,
    ) -> anyhow::Result<Option<onnx_genai_engine::GgufSourceSelection>> {
        if let Some(path) = self.mmproj.as_ref() {
            return Ok(Some(onnx_genai_engine::GgufSourceSelection::Discover(
                path.clone(),
            )));
        }
        if let Some(source) = explicit_global {
            return Ok(Some(source.clone()));
        }
        if self.mmproj_auto == Some(false) {
            return Ok(None);
        }
        match &self.source_mmproj {
            None => Ok(None),
            Some(SourceMmproj::Files(files)) => Ok(Some(
                onnx_genai_engine::GgufSourceSelection::Exact(files.clone()),
            )),
            Some(SourceMmproj::Unsupported(reason)) => anyhow::bail!("{reason}"),
        }
    }

    pub(crate) fn resolve(options: &PresetOptions) -> anyhow::Result<Self> {
        Self::resolve_at(options, OutputResolutionStage::Model)
    }
    pub(crate) fn resolve_direct(
        options: &PresetOptions,
        selected: Option<&crate::startup_constraint_arg::CapturedConstraint>,
    ) -> anyhow::Result<Self> {
        ensure!(
            selected.is_some()
                || !options
                    .keys()
                    .any(|key| OUTPUT_KEYS.contains(&key.as_str())),
            "direct output options need their ordered captured CLI selection; build ServeInvocation from actual Clap matches"
        );
        Self::resolve_at(options, OutputResolutionStage::Direct(selected))
    }
    pub(crate) fn catalog_defaults(options: &PresetOptions) -> anyhow::Result<Self> {
        Self::resolve_at(options, OutputResolutionStage::Catalog)
    }
    fn resolve_at(
        options: &PresetOptions,
        stage: OutputResolutionStage<'_>,
    ) -> anyhow::Result<Self> {
        Self::resolve_values(options, stage).with_context(|| {
            let sources = options
                .iter()
                .map(|(key, value)| format!("{key}: {:?}", value.origin))
                .collect::<Vec<_>>()
                .join(", ");
            format!("resolve startup model options from [{sources}]")
        })
    }
    fn resolve_values(
        options: &PresetOptions,
        stage: OutputResolutionStage<'_>,
    ) -> anyhow::Result<Self> {
        let get = |key: &str| options.get(key).map(|v| v.value.as_str());
        let hf_config=get("hf-config").map(|value|{
            ensure!(!value.is_empty(),"preset hf-config path is empty; specify the original model config file or remove the explicit companion option");
            Ok::<_,anyhow::Error>(std::path::PathBuf::from(value))
        }).transpose()?;
        let mmproj = get("mmproj").map(|value| {
            ensure!(!value.is_empty(), "preset mmproj path is empty; specify the original companion file or remove mmproj");
            Ok::<_, anyhow::Error>(std::path::PathBuf::from(value))
        }).transpose()?;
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
        let mmproj_auto = get("mmproj-auto")
            .map(|value| parse_bool(value, "mmproj-auto"))
            .transpose()?;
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
        // common_arg::operator< compares args[0]. The child renders these
        // independent keys in this exact order, regardless of INI line order.
        let output_constraint = match stage {
            OutputResolutionStage::Direct(selected) => selected
                .map(|captured| captured.resolve())
                .transpose()?
                .map(ModelOutputDefault::Selected)
                .unwrap_or_default(),
            OutputResolutionStage::Model => resolve_output_callbacks(options)?
                .map(ModelOutputDefault::Selected)
                .unwrap_or_default(),
            OutputResolutionStage::Catalog => {
                let callbacks = options
                    .iter()
                    .filter(|(key, _)| OUTPUT_KEYS.contains(&key.as_str()))
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect::<PresetOptions>();
                if callbacks.is_empty() {
                    ModelOutputDefault::Absent
                } else {
                    ModelOutputDefault::CatalogCallbacks(callbacks)
                }
            }
        };
        Ok(Self {
            hf_config,
            mmproj,
            mmproj_auto,
            source_mmproj: None,
            source_primary: None,
            output_constraint,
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
    if key == "gguf-source-config" || key.starts_with("gguf-source-config.") {
        anyhow::bail!(
            "models-preset does not support per-model GGUF source configuration roles; launch the model with repeatable --gguf-source-config ROLE=PATH arguments"
        );
    }
    if key == "gguf-kv-storage" || key == "ONNX_GENAI_GGUF_KV_STORAGE" {
        anyhow::bail!(
            "models-preset does not support per-model GGUF graph KV storage; launch with --gguf-kv-storage f32|f16|bf16, which applies to every bare-GGUF model in the invocation"
        );
    }

    Ok(match key {
        "m" | "model" | "LLAMA_ARG_MODEL" => "model",
        "hf" | "hfr" | "hf-repo" | "LLAMA_ARG_HF_REPO" => "hf-repo",
        "hff" | "hf-file" | "LLAMA_ARG_HF_FILE" => "hf-file",
        "hf-config" => "hf-config",
        "mm" | "mmproj" | "LLAMA_ARG_MMPROJ" => "mmproj",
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
        "grammar" => "grammar",
        "grammar-file" => "grammar-file",
        "j" | "json-schema" => "json-schema",
        "jf" | "json-schema-file" => "json-schema-file",
        "jinja" | "no-jinja" | "LLAMA_ARG_JINJA" => "jinja",
        "dedup-cache-models" => "dedup-cache-models",
        _ => anyhow::bail!(
            "preset option {key:?} is unknown or unsupported by nxrt; remove it or use a supported source, context, sampling, template, backend or device option (GPU-layer placement and subprocess stop-timeout are not implemented)"
        ),
    })
}

#[cfg(test)]
#[test]
fn per_model_gguf_source_configs_reject_with_repeatable_cli_alternative() {
    for key in ["gguf-source-config", "gguf-source-config.processor"] {
        let ini = format!("[selected]\n{key}=processor.json\n");
        let error = ModelPresets::parse(Path::new("source.ini"), ini.as_bytes())
            .err()
            .expect("the INI entry must not be silently ignored");
        assert!(format!("{error:#}").contains("--gguf-source-config ROLE=PATH"));
    }
    for key in ["gguf-kv-storage", "ONNX_GENAI_GGUF_KV_STORAGE"] {
        let ini = format!("[selected]\n{key}=f16\n");
        let error = ModelPresets::parse(Path::new("source.ini"), ini.as_bytes())
            .err()
            .expect("per-model graph KV storage must not be silently ignored");
        assert!(format!("{error:#}").contains("--gguf-kv-storage f32|f16|bf16"));
    }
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
        let constraint_budget = Arc::new(std::sync::Mutex::new(0usize));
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
            let value =
                PresetText::with_constraint_budget(value.into(), Arc::clone(&constraint_budget));
            let values = if section == "*" {
                &mut global
            } else {
                models.entry(section.clone()).or_default()
            };
            values.insert(key.into(), PresetValue { value, origin });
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
    fn preset_four_output_keys_preserve_all_cross_layer_child_orders() {
        let dir = tempfile::tempdir().unwrap();
        let mut rows = Vec::new();
        for word in ["global", "model", "cli"] {
            let grammar = format!("root ::= \"{word}\"");
            let schema = format!(r#"{{"const":"{word}"}}"#);
            let gf = dir.path().join(format!("{word}.gbnf"));
            let jf = dir.path().join(format!("{word}.json"));
            std::fs::write(&gf, &grammar).unwrap();
            std::fs::write(&jf, &schema).unwrap();
            rows.push([
                (grammar.clone(), ("grammar", serde_json::json!(grammar))),
                (
                    gf.display().to_string(),
                    ("grammar", serde_json::json!(grammar)),
                ),
                (schema, ("json_schema", serde_json::json!({"const":word}))),
                (
                    jf.display().to_string(),
                    ("json_schema", serde_json::json!({"const":word})),
                ),
            ]);
        }
        let keys = ["grammar", "grammar-file", "json-schema", "json-schema-file"];
        for left in 0..4 {
            for right in 0..4 {
                let ini = format!(
                    "[*]\n{}={}\n[A]\n{}={}\n",
                    keys[left], rows[0][left].0, keys[right], rows[1][right].0
                );
                let parsed =
                    ModelPresets::parse(Path::new("ordering.ini"), ini.as_bytes()).unwrap();
                let output =
                    ModelPresetRuntime::resolve(&parsed.layered("A", &Default::default()).unwrap())
                        .unwrap()
                        .output_constraint
                        .resolve()
                        .unwrap()
                        .unwrap();
                let expected = if right >= left {
                    &rows[1][right].1
                } else {
                    &rows[0][left].1
                };
                assert_eq!(
                    &output.advertised_parameter(),
                    expected,
                    "global{left}/section{right}"
                );
                let mut cli = PresetOptions::new();
                cli.insert(
                    keys[left].into(),
                    PresetValue {
                        value: rows[2][left].0.clone().into(),
                        origin: OptionOrigin::CommandLine,
                    },
                );
                let output = ModelPresetRuntime::resolve(&parsed.layered("A", &cli).unwrap())
                    .unwrap()
                    .output_constraint
                    .resolve()
                    .unwrap()
                    .unwrap();
                let expected = if left >= right {
                    &rows[2][left].1
                } else {
                    &rows[1][right].1
                };
                assert_eq!(
                    &output.advertised_parameter(),
                    expected,
                    "CLI{left}/section{right}"
                );
            }
        }
    }

    #[test]
    fn preset_shared_constraints_charge_catalog_payload_once_and_reject_total_expansion() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("shared.gbnf");
        // Most bytes are valid whitespace, so this tests actual retained source
        // payload rather than relying on a compiler expansion estimate.
        std::fs::write(
            &file,
            format!("root ::= \"world\"{}", " ".repeat(PRESET_BYTES / 2)),
        )
        .unwrap();
        let text = format!("[*]\ngrammar-file={}\n[A]\n[B]\n[C]\n", file.display());
        let preset = ModelPresets::parse(Path::new("shared.ini"), text.as_bytes()).unwrap();
        let mut owners = Vec::new();
        for name in ["A", "B", "C"] {
            owners.push(
                ModelPresetRuntime::resolve(&preset.layered(name, &Default::default()).unwrap())
                    .unwrap()
                    .output_constraint
                    .resolve()
                    .unwrap()
                    .unwrap(),
            );
        }
        assert_eq!(
            owners[0].advertised_parameter(),
            owners[2].advertised_parameter()
        );
        let shared = preset.global["grammar-file"]
            .value
            .0
            .constraint_budget
            .as_ref()
            .unwrap();
        assert_eq!(
            *shared.lock().unwrap(),
            std::fs::metadata(&file).unwrap().len() as usize
        );
        let text = format!(
            "[A]\ngrammar-file={}\n[B]\ngrammar-file={}\n",
            file.display(),
            file.display()
        );
        let preset = ModelPresets::parse(Path::new("expanded.ini"), text.as_bytes()).unwrap();
        ModelPresetRuntime::resolve(&preset.layered("A", &Default::default()).unwrap()).unwrap();
        let error = ModelPresetRuntime::resolve(&preset.layered("B", &Default::default()).unwrap())
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("aggregate admission budget"),
            "{error:#}"
        );
    }

    #[test]
    fn preset_output_constraints_follow_child_key_order_and_same_key_cli_overlay() {
        let preset = ModelPresets::parse(
            Path::new("policy.ini"),
            br#"[*]
json-schema={"const":"global"}
[A]
grammar=root ::= ?
json-schema={"const":"model"}
"#,
        )
        .unwrap();
        let mut invocation = PresetOptions::new();
        invocation.insert(
            "grammar".into(),
            PresetValue {
                value: "root ::= ?".into(),
                origin: OptionOrigin::CommandLine,
            },
        );
        let resolved =
            ModelPresetRuntime::resolve(&preset.layered("A", &invocation).unwrap()).unwrap();
        assert_eq!(
            resolved
                .output_constraint
                .resolve()
                .unwrap()
                .unwrap()
                .advertised_parameter(),
            ("json_schema", serde_json::json!({"const":"model"}))
        );
        invocation.insert(
            "json-schema".into(),
            PresetValue {
                value: r#"{"const":"cli"}"#.into(),
                origin: OptionOrigin::CommandLine,
            },
        );
        let resolved =
            ModelPresetRuntime::resolve(&preset.layered("A", &invocation).unwrap()).unwrap();
        assert_eq!(
            resolved
                .output_constraint
                .resolve()
                .unwrap()
                .unwrap()
                .advertised_parameter()
                .1,
            serde_json::json!({"const":"cli"})
        );
    }

    #[test]
    fn preset_constraint_files_are_captured_once_with_origin_and_bounded_errors() {
        let dir = tempfile::tempdir().unwrap();
        let grammar = dir.path().join("model.lark");
        std::fs::write(&grammar, "%llguidance\nstart: ?").unwrap();
        let text = format!("[A]\ngrammar-file={}\n", grammar.display());
        let parsed = ModelPresets::parse(Path::new("trusted-policy.ini"), text.as_bytes()).unwrap();
        let options = parsed.layered("A", &PresetOptions::new()).unwrap();
        let first = ModelPresetRuntime::resolve(&options)
            .unwrap()
            .output_constraint
            .resolve()
            .unwrap()
            .unwrap();
        std::fs::remove_file(&grammar).unwrap();
        let second = ModelPresetRuntime::resolve(&options)
            .unwrap()
            .output_constraint
            .resolve()
            .unwrap()
            .unwrap();
        assert_eq!(first, second);
        let origin = second.error_context();
        assert!(
            origin.contains("trusted-policy.ini")
                && origin.contains("model.lark")
                && origin.contains("Section"),
            "{origin}"
        );
        for (name, bytes, expected) in [
            ("bad.json", b"{?".as_slice(), "JSON"),
            ("bad-utf8.json", &[255][..], "UTF-8"),
        ] {
            let path = dir.path().join(name);
            std::fs::write(&path, bytes).unwrap();
            let text = format!("[A]\njson-schema-file={}\n", path.display());
            let preset = ModelPresets::parse(Path::new("errors.ini"), text.as_bytes()).unwrap();
            let options = preset.layered("A", &Default::default()).unwrap();
            let error = ModelPresetRuntime::resolve(&options).unwrap_err();
            let message = format!("{error:#}");
            assert!(
                message.contains(expected)
                    && message.contains(name)
                    && message.contains("errors.ini"),
                "{message}"
            );
            std::fs::write(&path, "{}").unwrap();
            let repaired = ModelPresetRuntime::resolve(&options).unwrap();
            assert_eq!(
                repaired
                    .output_constraint
                    .resolve()
                    .unwrap()
                    .unwrap()
                    .advertised_parameter(),
                ("json_schema", serde_json::json!({}))
            );
        }
        let text = format!(
            "[A]\ngrammar-file={}\njson-schema={{}}\n",
            grammar.display()
        );
        let preset = ModelPresets::parse(Path::new("missing.ini"), text.as_bytes()).unwrap();
        let error = ModelPresetRuntime::resolve(&preset.layered("A", &Default::default()).unwrap())
            .unwrap_err();
        assert!(format!("{error:#}").contains("model.lark"));
    }

    #[test]
    fn preset_replaced_keys_are_not_callbacks_but_retained_schema_keys_validate() {
        let preset = ModelPresets::parse(
            Path::new("keys.ini"),
            b"[A]\njson-schema={?\njson-schema={}\n",
        )
        .unwrap();
        assert!(
            ModelPresetRuntime::resolve(&preset.layered("A", &Default::default()).unwrap()).is_ok()
        );
        let preset = ModelPresets::parse(
            Path::new("keys.ini"),
            b"[A]\njson-schema={?\njson-schema-file=missing.json\n",
        )
        .unwrap();
        let message = format!(
            "{:#}",
            ModelPresetRuntime::resolve(&preset.layered("A", &Default::default()).unwrap())
                .unwrap_err()
        );
        assert!(
            message.contains("JSON Schema") && !message.contains("cannot open"),
            "{message}"
        );
    }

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

#[cfg(test)]
mod mmproj_preset_tests {
    use super::*;
    #[test]
    fn upstream_mmproj_aliases_resolve_one_original_companion_path() {
        for alias in ["mm", "mmproj", "LLAMA_ARG_MMPROJ"] {
            assert_eq!(option_key(alias).unwrap(), "mmproj");
        }
        let options = PresetOptions::from([(
            "mmproj".into(),
            PresetValue {
                value: "companions/mmproj-F16.gguf".into(),
                origin: OptionOrigin::CommandLine,
            },
        )]);
        let runtime = ModelPresetRuntime::resolve(&options).unwrap();
        assert_eq!(
            runtime.mmproj.as_deref(),
            Some(std::path::Path::new("companions/mmproj-F16.gguf"))
        );
        let empty = PresetOptions::from([(
            "mmproj".into(),
            PresetValue {
                value: "".into(),
                origin: OptionOrigin::CommandLine,
            },
        )]);
        assert!(
            ModelPresetRuntime::resolve(&empty)
                .unwrap_err()
                .to_string()
                .contains("mmproj")
        );
    }
}

#[cfg(test)]
mod mmproj_source_policy_tests {
    use super::*;
    #[test]
    fn no_auto_policy_survives_runtime_resolution_and_source_default_injection() {
        let options = BTreeMap::from([(
            "mmproj-auto".into(),
            PresetValue {
                value: "false".into(),
                origin: OptionOrigin::Environment,
            },
        )]);
        let mut runtime = ModelPresetRuntime::catalog_defaults(&options).unwrap();
        assert_eq!(runtime.mmproj_auto, Some(false));
        runtime.source_mmproj = Some(SourceMmproj::Files(
            onnx_genai_engine::GgufSourceFiles::new(vec!["actual-cache/mmproj.gguf".into()])
                .unwrap(),
        ));
        assert_eq!(runtime.resolved_mmproj(None).unwrap(), None);
        assert_eq!(
            runtime
                .resolved_mmproj(Some(&onnx_genai_engine::GgufSourceSelection::Discover(
                    "operator.gguf".into()
                )))
                .unwrap(),
            Some(onnx_genai_engine::GgufSourceSelection::Discover(
                "operator.gguf".into()
            ))
        );
        runtime.mmproj = Some("per-model.gguf".into());
        assert_eq!(
            runtime
                .resolved_mmproj(Some(&onnx_genai_engine::GgufSourceSelection::Discover(
                    "operator.gguf".into()
                )))
                .unwrap(),
            Some(onnx_genai_engine::GgufSourceSelection::Discover(
                "per-model.gguf".into()
            ))
        );
    }
}

#[cfg(test)]
mod model_config_preset_tests {
    use super::*;
    #[test]
    fn explicit_hf_config_is_retained_as_per_model_source_policy() {
        let presets = ModelPresets::parse(
            std::path::Path::new("fixture.ini"),
            b"[original]\nhf-config=original config.json\n",
        )
        .unwrap();
        let options = &presets.models["original"];
        assert_eq!(options["hf-config"].value.as_str(), "original config.json");
        assert_eq!(option_key("hf-config").unwrap(), "hf-config");
        assert_eq!(
            ModelPresetRuntime::resolve(options)
                .unwrap()
                .hf_config
                .as_deref(),
            Some(std::path::Path::new("original config.json"))
        );
        let invocation = PresetOptions::from([(
            "hf-config".into(),
            PresetValue {
                value: "explicit CLI config.json".into(),
                origin: OptionOrigin::CommandLine,
            },
        )]);
        let selected = presets.layered("original", &invocation).unwrap();
        assert_eq!(
            ModelPresetRuntime::resolve(&selected)
                .unwrap()
                .hf_config
                .as_deref(),
            Some(std::path::Path::new("explicit CLI config.json"))
        );
        let empty = ModelPresets::parse(
            std::path::Path::new("fixture.ini"),
            b"[original]\nhf-config=\n",
        )
        .unwrap();
        assert!(ModelPresetRuntime::resolve(&empty.models["original"]).is_err());
    }
}
