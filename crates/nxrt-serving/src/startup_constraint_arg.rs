//! Immutable, bounded output constraint captures shared by presets and CLI.
use crate::OutputConstraintDefault;
use anyhow::Context;
use std::{
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
};
/// Captured, bounded UTF-8 grammar text; only the selected grammar is compiled.
#[derive(Clone, Debug, PartialEq)]
pub struct StartupGrammar {
    text: Arc<str>,
    source_path: Option<PathBuf>,
    resolved: Arc<std::sync::OnceLock<Result<OutputConstraintDefault, String>>>,
}

impl FromStr for StartupGrammar {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let limit = nxrt_engine::GenerateOptions::default().max_constraint_bytes;
        if value.len() > limit {
            return Err(format!(
                "--grammar exceeds the {limit}-byte constraint budget; shorten the grammar"
            ));
        }
        Ok(Self {
            text: Arc::from(value),
            source_path: None,
            resolved: Arc::new(std::sync::OnceLock::new()),
        })
    }
}

/// A JSON Schema validated at its argument occurrence, shared immutably.
#[derive(Clone, Debug, PartialEq)]
pub struct StartupJsonSchema(OutputConstraintDefault);

impl FromStr for StartupJsonSchema {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        OutputConstraintDefault::json_schema(value)
            .map(Self)
            .map_err(|error| format!("{error:#}"))
    }
}

pub fn read_constraint(path: &Path, flag: &str) -> anyhow::Result<String> {
    use std::io::Read;

    let limit = nxrt_engine::GenerateOptions::default().max_constraint_bytes;
    let read_limit = u64::try_from(limit)
        .ok()
        .and_then(|limit| limit.checked_add(1))
        .context(
            "startup constraint byte limit cannot be represented; reduce the configured limit",
        )?;
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .with_context(|| {
            format!(
                "cannot open {flag} {}; provide a readable constraint file",
                path.display()
            )
        })?
        .take(read_limit)
        .read_to_end(&mut bytes)
        .with_context(|| {
            format!(
                "cannot read {flag} {}; restore a readable constraint file",
                path.display()
            )
        })?;
    anyhow::ensure!(
        bytes.len() <= limit,
        "{flag} {} exceeds the {limit}-byte constraint budget; shorten the constraint",
        path.display()
    );
    String::from_utf8(bytes).with_context(|| {
        format!(
            "{flag} {} is not UTF-8; provide a UTF-8 constraint file",
            path.display()
        )
    })
}

/// The captured callback value, before final preset child-argument ordering.
#[derive(Clone, Debug, PartialEq)]
pub enum CapturedConstraint {
    Grammar(StartupGrammar),
    Schema(StartupJsonSchema),
}
impl CapturedConstraint {
    pub fn capture(key: &str, value: &str) -> anyhow::Result<Self> {
        Ok(match key {
            "grammar" => Self::Grammar(value.parse().map_err(anyhow::Error::msg)?),
            "grammar-file" => Self::Grammar(StartupGrammar {
                text: read_constraint(Path::new(value), "--grammar-file")?.into(),
                source_path: Some(value.into()),
                resolved: Arc::new(std::sync::OnceLock::new()),
            }),
            "json-schema" => Self::Schema(value.parse().map_err(anyhow::Error::msg)?),
            "json-schema-file" => Self::Schema(StartupJsonSchema(
                OutputConstraintDefault::json_schema(&read_constraint(
                    Path::new(value),
                    "--json-schema-file",
                )?)
                .with_context(|| {
                    format!(
                        "invalid preset --json-schema-file {value}; correct this schema document"
                    )
                })?
                .with_file_origin(value.into()),
            )),
            _ => anyhow::bail!("{key} is not an output constraint option"),
        })
    }
    pub fn retained_payload_bytes(&self) -> anyhow::Result<usize> {
        match self {
            Self::Grammar(grammar) => Ok(grammar.text.len()),
            Self::Schema(schema) => schema.0.retained_payload_bytes(),
        }
    }
    pub fn resolve(&self) -> anyhow::Result<OutputConstraintDefault> {
        match self {
            Self::Schema(schema) => Ok(schema.0.clone()),
            Self::Grammar(grammar) => grammar
                .resolved
                .get_or_init(|| {
                    OutputConstraintDefault::grammar(grammar.text.to_string())
                        .with_context(|| match &grammar.source_path {
                            Some(path) => format!(
                                "invalid --grammar-file {}; correct this grammar document",
                                path.display()
                            ),
                            None => "invalid --grammar; correct this grammar document".into(),
                        })
                        .map(|owner| match &grammar.source_path {
                            Some(path) => owner.with_file_origin(path.clone()),
                            None => owner,
                        })
                        .map_err(|error| format!("{error:#}"))
                })
                .clone()
                .map_err(anyhow::Error::msg),
        }
    }
}

impl StartupGrammar {
    pub fn from_file(path: PathBuf) -> anyhow::Result<Self> {
        Ok(Self {
            text: read_constraint(&path, "--grammar-file")?.into(),
            source_path: Some(path),
            resolved: Default::default(),
        })
    }
    pub fn inline_text(&self) -> Option<&str> {
        self.source_path.is_none().then_some(&*self.text)
    }
}
impl StartupJsonSchema {
    pub fn from_file(path: PathBuf) -> anyhow::Result<Self> {
        let text = read_constraint(&path, "--json-schema-file")?;
        let owner = OutputConstraintDefault::json_schema(&text).with_context(|| format!("invalid startup JSON Schema from --json-schema-file {}; correct this schema document", path.display()))?;
        Ok(Self(owner.with_file_origin(path)))
    }
}
