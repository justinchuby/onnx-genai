//! Immutable command-line output constraints with upstream callback ordering.
//!
//! Every occurrence reads and bounds its input, and schemas compile immediately.
//! Grammar callbacks capture text only: startup compiles the final selected
//! grammar, so a later valid option can replace earlier malformed grammar text.
//! Captured files are never reopened during resolution.

use std::{ffi::OsStr, path::PathBuf};

use clap::builder::TypedValueParser;

use crate::OutputConstraintDefault;

pub use nxrt_serving::startup_constraint_arg::{
    CapturedConstraint, StartupGrammar, StartupJsonSchema,
};
#[derive(Clone, Debug)]
pub(crate) struct GrammarFileParser;

#[derive(Clone, Debug)]
pub(crate) struct JsonSchemaFileParser;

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
        StartupGrammar::from_file(path).map_err(|error| value_error(command, error))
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
        StartupJsonSchema::from_file(path).map_err(|error| value_error(command, error))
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
            let spelling = grammar.inline_text().unwrap_or_default().to_string();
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
