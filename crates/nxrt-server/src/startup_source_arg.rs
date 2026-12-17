//! Source ownership across initial CLI parsing and incremental updates.
//! Environment defaults are captured only by initial parsing; updates preserve
//! that snapshot unless a replacement is explicitly present in update argv.

use std::path::PathBuf;

/// Captured server source options. An explicit new primary source replaces the
/// previous primary source; omitted options keep their existing captured value.
#[derive(Clone, Debug, Default)]
pub struct StartupSourceArgs {
    pub model: Option<PathBuf>,
    pub models_dir: Option<PathBuf>,
    pub models_config: Option<PathBuf>,
    pub hf_repo: Option<String>,
    pub models_preset: Option<PathBuf>,
    pub model_cache_dir: Option<PathBuf>,
}

impl StartupSourceArgs {
    fn augment(command: clap::Command, required: bool) -> clap::Command {
        use clap::{Arg, ArgGroup, value_parser};
        command
            .arg(Arg::new("model").value_name("MODEL").env(required.then_some("ONNX_GENAI_MODEL")).value_parser(value_parser!(PathBuf)).help("Original GGUF file (including complete split sources) or authored model directory"))
            .arg(Arg::new("models_dir").long("models-dir").value_name("MODELS_DIR").env(required.then_some("ONNX_GENAI_MODELS_DIR")).value_parser(value_parser!(PathBuf)).help("Parent directory whose immediate subdirectories are model packages"))
            .arg(Arg::new("models_config").long("models-config").value_name("MODELS_CONFIG").env(required.then_some("ONNX_GENAI_MODELS_CONFIG")).value_parser(value_parser!(PathBuf)).help("TOML or JSON model catalog"))
            .arg(Arg::new("hf_repo").long("hf-repo").value_name("HF_REPO").env(required.then_some("LLAMA_ARG_HF_REPO")).help("Download a pinned Hub source before binding HTTP; requires --model-cache-dir"))
            .arg(Arg::new("models_preset").long("models-preset").value_name("MODELS_PRESET").env(required.then_some("LLAMA_ARG_MODELS_PRESET")).value_parser(value_parser!(PathBuf)).conflicts_with("hf_repo").help("llama-server INI router presets; paths use server CWD"))
            .arg(Arg::new("model_cache_dir").long("model-cache-dir").value_name("MODEL_CACHE_DIR").env(required.then_some("NXRT_MODEL_CACHE_DIR")).value_parser(value_parser!(PathBuf)).help("Operator-owned resumable Hub cache; may start an empty catalog"))
            .group(ArgGroup::new("model_source").args(["model", "models_dir", "models_config", "hf_repo"]))
            .group(ArgGroup::new("startup_source").required(required).multiple(true).args(["model", "models_dir", "models_config", "hf_repo", "models_preset", "model_cache_dir"]))
    }
}

impl clap::Args for StartupSourceArgs {
    fn augment_args(command: clap::Command) -> clap::Command {
        Self::augment(command, true)
    }
    fn augment_args_for_update(command: clap::Command) -> clap::Command {
        Self::augment(command, false)
    }
}
impl clap::FromArgMatches for StartupSourceArgs {
    fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        Ok(Self {
            model: matches.get_one::<PathBuf>("model").cloned(),
            models_dir: matches.get_one::<PathBuf>("models_dir").cloned(),
            models_config: matches.get_one::<PathBuf>("models_config").cloned(),
            hf_repo: matches.get_one::<String>("hf_repo").cloned(),
            models_preset: matches.get_one::<PathBuf>("models_preset").cloned(),
            model_cache_dir: matches.get_one::<PathBuf>("model_cache_dir").cloned(),
        })
    }
    fn update_from_arg_matches(&mut self, matches: &clap::ArgMatches) -> Result<(), clap::Error> {
        let updated = Self::from_arg_matches(matches)?;
        // Clap validates conflicts within the update before mutating this owner.
        // A replacement source must not coexist with the previous primary.
        if updated.model.is_some()
            || updated.models_dir.is_some()
            || updated.models_config.is_some()
            || updated.hf_repo.is_some()
        {
            self.model = updated.model;
            self.models_dir = updated.models_dir;
            self.models_config = updated.models_config;
            self.hf_repo = updated.hf_repo;
            if self.hf_repo.is_some() {
                self.models_preset = None;
            }
        }
        if let Some(preset) = updated.models_preset {
            self.models_preset = Some(preset);
            self.hf_repo = None;
        }
        if let Some(cache) = updated.model_cache_dir {
            self.model_cache_dir = Some(cache);
        }
        Ok(())
    }
}
