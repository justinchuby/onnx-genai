//! Immutable command-line output constraints with upstream callback ordering.
//!
//! Every occurrence reads and bounds its input, and schemas compile immediately.
//! Grammar callbacks capture text only: startup compiles the final selected
//! grammar, so a later valid option can replace earlier malformed grammar text.
//! Captured files are never reopened during resolution.

use std::{
    ffi::OsStr,
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
};

use anyhow::Context;
use clap::builder::TypedValueParser;

use crate::OutputConstraintDefault;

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
        let limit = onnx_genai_engine::GenerateOptions::default().max_constraint_bytes;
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

#[derive(Clone, Debug)]
pub(crate) struct GrammarFileParser;

#[derive(Clone, Debug)]
pub(crate) struct JsonSchemaFileParser;

pub(crate) fn read_constraint(path: &Path, flag: &str) -> anyhow::Result<String> {
    use std::io::Read;

    let limit = onnx_genai_engine::GenerateOptions::default().max_constraint_bytes;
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

fn value_error(command: &clap::Command, error: anyhow::Error) -> clap::Error {
    clap::Error::raw(
        clap::error::ErrorKind::ValueValidation,
        format!("{error:#}"),
    )
    .with_cmd(command)
}

impl TypedValueParser for GrammarFileParser {
    type Value = StartupGrammar;

    fn parse_ref(
        &self,
        command: &clap::Command,
        _argument: Option<&clap::Arg>,
        value: &OsStr,
    ) -> Result<Self::Value, clap::Error> {
        let path = PathBuf::from(value);
        let text = read_constraint(&path, "--grammar-file")
            .map_err(|error| value_error(command, error))?;
        Ok(StartupGrammar {
            text: Arc::from(text),
            source_path: Some(path),
            resolved: Arc::new(std::sync::OnceLock::new()),
        })
    }
}

impl TypedValueParser for JsonSchemaFileParser {
    type Value = StartupJsonSchema;

    fn parse_ref(
        &self,
        command: &clap::Command,
        _argument: Option<&clap::Arg>,
        value: &OsStr,
    ) -> Result<Self::Value, clap::Error> {
        let path = PathBuf::from(value);
        let text = read_constraint(&path, "--json-schema-file")
            .map_err(|error| value_error(command, error))?;
        let owner = OutputConstraintDefault::json_schema(&text).with_context(|| format!("invalid startup JSON Schema from --json-schema-file {}; correct this schema document", path.display())).map_err(|error| value_error(command, error))?;
        Ok(StartupJsonSchema(owner.with_file_origin(path)))
    }
}

/// Four retained callback keys and the direct invocation's actual last key.
/// Keeping Clap's indices here preserves both argv order and child-map order
/// without rescanning argv, reopening files, or using a global parse counter.
#[derive(Clone, Debug, Default)]
pub struct StartupConstraintArgs {
    grammar: Option<StartupGrammar>,
    grammar_file: Option<StartupGrammar>,
    json_schema: Option<StartupJsonSchema>,
    json_schema_file: Option<StartupJsonSchema>,
    selected: Option<OutputKey>,
}
#[derive(Clone, Copy, Debug)]
enum OutputKey {
    Grammar,
    GrammarFile,
    Schema,
    SchemaFile,
}
impl clap::Args for StartupConstraintArgs {
    fn augment_args(command: clap::Command) -> clap::Command {
        command
            .arg(clap::Arg::new("grammar").long("grammar").value_name("GRAMMAR").value_parser(clap::value_parser!(StartupGrammar)).overrides_with("grammar").help("Default GBNF or %llguidance grammar; direct CLI uses the last output option"))
            .arg(clap::Arg::new("grammar_file").long("grammar-file").value_name("FILE").value_parser(GrammarFileParser).value_hint(clap::ValueHint::FilePath).overrides_with("grammar_file").help("Capture the default grammar from a bounded UTF-8 file"))
            .arg(clap::Arg::new("json_schema").short('j').long("json-schema").value_name("SCHEMA").value_parser(clap::value_parser!(StartupJsonSchema)).overrides_with("json_schema").help("Default JSON Schema document for requests without explicit constraints"))
            .arg(clap::Arg::new("json_schema_file").long("json-schema-file").value_name("FILE").value_parser(JsonSchemaFileParser).value_hint(clap::ValueHint::FilePath).overrides_with("json_schema_file").help("Capture and validate the default JSON Schema from a bounded UTF-8 file"))
    }
    fn augment_args_for_update(command: clap::Command) -> clap::Command {
        Self::augment_args(command)
    }
}
impl clap::FromArgMatches for StartupConstraintArgs {
    fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let selected = [
            ("grammar", OutputKey::Grammar),
            ("grammar_file", OutputKey::GrammarFile),
            ("json_schema", OutputKey::Schema),
            ("json_schema_file", OutputKey::SchemaFile),
        ]
        .into_iter()
        .filter_map(|(id, key)| {
            matches
                .indices_of(id)
                .and_then(|mut indices| indices.next_back())
                .map(|index| (index, key))
        })
        .max_by_key(|(index, _)| *index)
        .map(|(_, key)| key);
        Ok(Self {
            grammar: matches.get_one::<StartupGrammar>("grammar").cloned(),
            grammar_file: matches.get_one::<StartupGrammar>("grammar_file").cloned(),
            json_schema: matches.get_one::<StartupJsonSchema>("json_schema").cloned(),
            json_schema_file: matches
                .get_one::<StartupJsonSchema>("json_schema_file")
                .cloned(),
            selected,
        })
    }
    fn update_from_arg_matches(&mut self, matches: &clap::ArgMatches) -> Result<(), clap::Error> {
        let updated = Self::from_arg_matches(matches)?;
        if updated.grammar.is_some() {
            self.grammar = updated.grammar;
        }
        if updated.grammar_file.is_some() {
            self.grammar_file = updated.grammar_file;
        }
        if updated.json_schema.is_some() {
            self.json_schema = updated.json_schema;
        }
        if updated.json_schema_file.is_some() {
            self.json_schema_file = updated.json_schema_file;
        }
        if updated.selected.is_some() {
            self.selected = updated.selected;
        }
        Ok(())
    }
}
impl StartupConstraintArgs {
    pub(crate) fn selected_callback(&self) -> Option<CapturedConstraint> {
        match self.selected {
            Some(OutputKey::Grammar) => self.grammar.clone().map(CapturedConstraint::Grammar),
            Some(OutputKey::GrammarFile) => {
                self.grammar_file.clone().map(CapturedConstraint::Grammar)
            }
            Some(OutputKey::Schema) => self.json_schema.clone().map(CapturedConstraint::Schema),
            Some(OutputKey::SchemaFile) => self
                .json_schema_file
                .clone()
                .map(CapturedConstraint::Schema),
            None => None,
        }
    }
}
/// Compile only the actual last direct callback; every schema/file capture has
/// already run. Preset rendering deliberately consumes all retained keys.
pub(crate) fn resolve(
    args: &crate::cli_support::ServeArgs,
) -> anyhow::Result<Option<OutputConstraintDefault>> {
    args.output
        .selected_callback()
        .map(|captured| captured.resolve())
        .transpose()
}

/// The captured callback value, before final preset child-argument ordering.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum CapturedConstraint {
    Grammar(StartupGrammar),
    Schema(StartupJsonSchema),
}
impl CapturedConstraint {
    pub(crate) fn capture(key: &str, value: &str) -> anyhow::Result<Self> {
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
    pub(crate) fn retained_payload_bytes(&self) -> anyhow::Result<usize> {
        match self {
            Self::Grammar(grammar) => Ok(grammar.text.len()),
            Self::Schema(schema) => schema.0.retained_payload_bytes(),
        }
    }
    pub(crate) fn resolve(&self) -> anyhow::Result<OutputConstraintDefault> {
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

pub(crate) fn invocation_values(
    args: &crate::cli_support::ServeArgs,
) -> Vec<(&'static str, crate::model_preset::PresetText)> {
    let mut values = Vec::new();
    for (key, grammar) in [
        ("grammar", &args.output.grammar),
        ("grammar-file", &args.output.grammar_file),
    ] {
        if let Some(grammar) = grammar {
            // A CLI file path stays opaque in the captured typed callback.
            // This unused text slot must never lossily render/reopen that path.
            let spelling = if grammar.source_path.is_some() {
                String::new()
            } else {
                grammar.text.to_string()
            };
            values.push((
                key,
                crate::model_preset::PresetText::captured(
                    spelling,
                    CapturedConstraint::Grammar(grammar.clone()),
                ),
            ));
        }
    }
    for (key, schema) in [
        ("json-schema", &args.output.json_schema),
        ("json-schema-file", &args.output.json_schema_file),
    ] {
        if let Some(schema) = schema {
            values.push((
                key,
                crate::model_preset::PresetText::captured(
                    String::new(),
                    CapturedConstraint::Schema(schema.clone()),
                ),
            ));
        }
    }
    values
}
