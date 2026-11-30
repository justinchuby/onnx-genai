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
#[derive(Clone, Debug)]
pub struct StartupGrammar {
    text: Arc<str>,
    source_path: Option<PathBuf>,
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
        })
    }
}

/// A JSON Schema validated at its argument occurrence, shared immutably.
#[derive(Clone, Debug)]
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

fn read_constraint(path: &Path, flag: &str) -> anyhow::Result<String> {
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

/// Compile only the selected captured grammar; schema owners are already valid.
pub(crate) fn resolve(args: &crate::ServeArgs) -> anyhow::Result<Option<OutputConstraintDefault>> {
    if let Some(grammar) = args.grammar.as_ref().or(args.grammar_file.as_ref()) {
        let owner = OutputConstraintDefault::grammar(grammar.text.to_string()).with_context(|| {
            if let Some(path) = &grammar.source_path {
                format!("invalid selected startup grammar from --grammar-file {}; correct this grammar document", path.display())
            } else {
                "invalid selected startup --grammar; correct this grammar document".to_owned()
            }
        })?;
        return Ok(Some(if let Some(path) = &grammar.source_path {
            owner.with_file_origin(path.clone())
        } else {
            owner
        }));
    }
    Ok(args
        .json_schema
        .as_ref()
        .or(args.json_schema_file.as_ref())
        .map(|schema| schema.0.clone()))
}
