//! Unified `onnx-genai` command-line interface.
//!
//! Subcommands:
//! - `serve`    — start the OpenAI-compatible HTTP server
//! - `generate` — one-shot text generation; image and speech generation use the server APIs
//! - `show`     — inspect a model's resolved files and metadata
//! - `list`     — list model directories under a models directory
//! - `version`  — print version and available execution providers
//!
//! `generate` and `show` accept either a model directory or a config
//! file inside it (a non-GGUF file resolves to its parent directory). A bare
//! GGUF file remains an explicit source for Native CPU generation.
//!
//! `generate` accepts image and audio input on any package whose
//! metadata declares the corresponding contract, reusing the same preprocessing
//! and placeholder-expansion path as the server (`onnx_genai_server::multimodal`)
//! so both front ends behave identically.
//!
//! This crate is built two ways:
//! - as the `onnx-genai` binary (`src/main.rs`) for local development, and
//! - as the `onnx-genai-server` wheel's private `_onnx_genai_server` extension
//!   module (behind the `python` feature). The wheel ships a Python console
//!   entry point (`onnx_genai_server:main`) that calls [`run`] through `_run_cli`.
//!   Native execution is the default and needs no ONNX Runtime installation.
//!   The launcher provides optional library-path hints without importing ORT;
//!   only explicit reference execution selects and loads that support library.
//!   The standalone binary uses the same Native-default execution policy.

use anyhow::Context as _;
use std::io::{self, Read, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Mutex, OnceLock};

use clap::{ArgAction, Args, CommandFactory, FromArgMatches, Parser, Subcommand};

mod execution;
mod generate;
mod memory;
mod model_inspection;
mod output;
mod profile;
mod transcribe;
#[cfg(test)]
use execution::{
    InputMode, Interrupted, apply_context_sized_max_new_tokens, context_exhaustion_error,
    context_window_is_full, initial_show_stats, input_mode, is_interrupt_error,
};
use generate::generate;
use model_inspection::{list, show, version};
#[cfg(test)]
use onnx_genai::advanced::engine::EngineDecodeBackend;
use onnx_genai::{GenerateOptions, SamplingOverrides, StopSequence};
use onnx_genai_server::cli_support::{
    CpuArgs, EngineArgs, ServeArgs, ServeInvocation, decode_backend_name, normalize_server_args,
    run_serve,
};
use output::write_merged_trace;
use profile::RunProfile;
use transcribe::transcribe;

const CLI_FALLBACK_MAX_NEW_TOKENS: usize = 512;

#[cfg(test)]
use onnx_genai_model_io::ChatMessage;
#[cfg(test)]
use output::{build_turn_prompt, load_chat_template};

#[derive(Debug, Parser)]
#[command(
    name = "onnx-genai",
    version,
    about = "Run generative AI models from ONNX packages"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    #[command(flatten)]
    profiling: ProfileArgs,
}

// `Serve` and `Generate` carry much larger argument structs than the rest, so
// the variants are boxed to keep the enum from being sized by its widest arm.
#[derive(Debug, Subcommand)]
enum Commands {
    /// Start an OpenAI-compatible HTTP server.
    Serve(Box<ServeArgs>),
    /// Generate text from a single prompt and exit.
    Generate(Box<GenerateArgs>),
    /// Show a model's resolved files and metadata.
    Show(ShowArgs),
    /// List model directories under a models directory.
    #[command(alias = "ls")]
    List(ListArgs),
    /// Transcribe speech to text, from files or a live stream.
    Transcribe(Box<TranscribeArgs>),
    /// Print version and available execution providers.
    Version,
}

/// Sampling flags for `generate`.
#[derive(Debug, Args)]
struct SamplingArgs {
    /// Maximum number of new tokens to generate.
    #[arg(long)]
    max_new_tokens: Option<usize>,

    /// Maximum total context length (prompt + generated tokens).
    /// Applied before loading; original GGUF task state bounds use this ceiling.
    #[arg(long, value_name = "TOKENS")]
    max_context: Option<NonZeroUsize>,

    /// Temperature applied before token selection.
    #[arg(long)]
    temperature: Option<f32>,

    /// Nucleus sampling probability. Values >= 1 disable top-p filtering.
    #[arg(long)]
    top_p: Option<f32>,

    /// Keep only the top-k logits before token selection. Zero disables top-k filtering.
    #[arg(long)]
    top_k: Option<usize>,

    /// Force deterministic argmax token selection.
    #[arg(long, action = ArgAction::SetTrue, conflicts_with = "no_greedy")]
    greedy: bool,

    /// Use stochastic sampling. Sampling flags also imply this unless temperature is 0.
    #[arg(long = "no-greedy", action = ArgAction::SetTrue)]
    no_greedy: bool,

    /// Text stop sequence. May be provided multiple times.
    #[arg(long)]
    stop: Vec<String>,

    /// Send the prompt to the model verbatim, bypassing the model's chat
    /// template. Use for base (non-chat) models or to reproduce raw prompts.
    #[arg(long)]
    raw: bool,
}

impl SamplingArgs {
    fn to_options(&self) -> GenerateOptions {
        let mut options = GenerateOptions {
            max_new_tokens: self.max_new_tokens.unwrap_or(CLI_FALLBACK_MAX_NEW_TOKENS),
            max_context: self.max_context.map(NonZeroUsize::get),
            ..GenerateOptions::default()
        };
        if self
            .temperature
            .is_some_and(|temperature| temperature > 0.0)
            || self.top_p.is_some()
            || self.top_k.is_some_and(|top_k| top_k > 0)
        {
            options.greedy = false;
        }
        if let Some(temperature) = self.temperature {
            options.temperature = temperature;
        }
        if let Some(top_p) = self.top_p {
            options.top_p = top_p;
        }
        if let Some(top_k) = self.top_k {
            options.top_k = top_k;
        }
        if self.no_greedy {
            options.greedy = false;
        }
        if self.greedy {
            options.greedy = true;
        }
        if self.temperature == Some(0.0) {
            options.greedy = true;
        }
        options.stop_sequences = self.stop.iter().cloned().map(StopSequence::Text).collect();
        options
    }

    /// The caller's *explicit* sampling selections, for
    /// [`GenerateOptions::resolve_sampling_defaults`].
    ///
    /// This is the "flags win" half of the precedence contract. A greedy
    /// decision is explicit when the user forced determinism (`--greedy` or
    /// `--temperature 0`) or requested sampling (`--no-greedy`, or any positive
    /// sampling control). When the user is silent about greediness the decision
    /// is deferred (`None`) so the model's declared `do_sample` can drive it.
    fn sampling_overrides(&self) -> SamplingOverrides {
        let forces_greedy = self.greedy || self.temperature == Some(0.0);
        let requests_sampling = self.no_greedy
            || self
                .temperature
                .is_some_and(|temperature| temperature > 0.0)
            || self.top_p.is_some()
            || self.top_k.is_some_and(|top_k| top_k > 0);
        let greedy = if forces_greedy {
            Some(true)
        } else if requests_sampling {
            Some(false)
        } else {
            None
        };
        SamplingOverrides {
            greedy,
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
        }
    }
}

/// Shared profiling flags.
#[derive(Debug, Args, Default, Clone)]
struct ProfileArgs {
    /// Report timing and throughput to stderr after the run: time to first
    /// token, decode tok/s, inter-token latency percentiles, and per-phase time.
    #[arg(long)]
    profile: bool,

    /// Also write the report as one JSON object, for diffing runs or plotting.
    /// Use `-` for stdout.
    #[arg(long, value_name = "PATH")]
    profile_json: Option<PathBuf>,

    /// Write a Chrome Trace Event timeline, viewable at https://ui.perfetto.dev.
    #[arg(long, value_name = "PATH")]
    profile_trace: Option<PathBuf>,
}

impl ProfileArgs {
    /// Whether anything at all was requested.
    fn requested(&self) -> bool {
        self.profile || self.profile_json.is_some() || self.profile_trace.is_some()
    }

    /// Turn on the engine's stage profiler and timeline tracer.
    ///
    /// Both are read once from the environment by the runtime config, so this
    /// must run before any engine call. It is called from `run` before the
    /// command dispatches, while the process is still single-threaded.
    fn install(&self) {
        if !self.requested() {
            return;
        }
        // SAFETY: called at startup from the single-threaded argument-parsing
        // path, before any engine, driver, or runtime thread exists.
        unsafe {
            if self.profile || self.profile_json.is_some() {
                std::env::set_var("ONNX_GENAI_PROFILE", "1");
            }
            if let Some(path) = &self.profile_trace {
                std::env::set_var("ONNX_GENAI_TRACE", path);
            }
        }
    }

    /// Emit whatever the caller asked for.
    fn emit(&self, profile: &mut RunProfile) -> anyhow::Result<()> {
        self.emit_when(self.profile, profile)
    }

    /// Emit with the text report gated on `show_text` rather than on the
    /// startup flag, so an interactive session can turn it on and off.
    ///
    /// The JSON output stays tied to its flag, which names a file chosen at
    /// startup. The timeline does not: a session can pick a destination later
    /// with `/profile trace`, and having asked for one *is* the request.
    fn emit_when(&self, show_text: bool, profile: &mut RunProfile) -> anyhow::Result<()> {
        let trace = onnx_genai::advanced::ort::profile::trace_destination();
        if !self.requested() && !show_text && trace.is_none() {
            return Ok(());
        }
        profile.memory.sample_peak();
        if show_text {
            eprint!("{}", profile.to_text());
        }
        if let Some(path) = &self.profile_json {
            let json = format!("{}\n", profile.to_json());
            if path.as_os_str() == "-" {
                print!("{json}");
                io::stdout().flush()?;
            } else {
                std::fs::write(path, json).map_err(|error| {
                    anyhow::anyhow!(
                        "What: the profile report could not be written to {}. \
                         Why: {error}. \
                         How: choose a path in a writable directory.",
                        path.display()
                    )
                })?;
            }
        }
        // Not `self.profile_trace`: an interactive session can choose a
        // destination after startup with `/profile trace`, and the startup flag
        // sets the same place, so asking where the timeline goes covers both.
        if let Some(path) = trace {
            let path = path.as_path();
            write_merged_trace(path).map_err(|error| {
                anyhow::anyhow!(
                    "What: the timeline trace could not be written to {}. \
                     Why: {error}. \
                     How: choose a path in a writable directory.",
                    path.display()
                )
            })?;
            eprintln!(
                "[profile] wrote {} (open it at https://ui.perfetto.dev)",
                path.display()
            );
        }
        Ok(())
    }
}

/// Multimodal attachment flags for `generate`.
#[derive(Debug, Args, Default, Clone)]
struct AttachmentArgs {
    /// Image file sent with the prompt. May be provided multiple times.
    /// Requires a pipeline package that declares an image preprocessing program.
    #[arg(long = "image", value_name = "PATH")]
    images: Vec<PathBuf>,

    /// Supported encoded audio file sent with the prompt. Requires a pipeline package that
    /// declares an `input_features` audio input.
    #[arg(long = "audio", value_name = "PATH")]
    audio: Vec<PathBuf>,
}

#[derive(Debug, Args)]
struct GenerateArgs {
    /// Maximum raw decoded PCM work and resident PCM bytes per audio attachment.
    #[arg(long, default_value_t = onnx_genai::advanced::preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY.max_decoded_bytes)]
    max_decoded_audio_bytes: std::num::NonZeroUsize,
    /// Model directory, or a config file inside it (e.g. inference_metadata.yaml).
    model: PathBuf,

    #[command(flatten)]
    sampling: SamplingArgs,

    #[command(flatten)]
    attachments: AttachmentArgs,

    #[command(flatten)]
    engine: EngineArgs,

    #[command(flatten)]
    cpu: CpuArgs,

    /// Print generated tokens as they arrive.
    #[arg(long)]
    stream: bool,

    /// Do not show compact per-turn stats by default in an interactive terminal.
    #[arg(long)]
    no_stats: bool,

    /// Prompt text, supplied with `--prompt` instead of positionally.
    #[arg(long = "prompt", value_name = "PROMPT")]
    prompt_flag: Option<String>,

    /// Prompt text, given after the model: `generate MODEL "your prompt"`.
    ///
    /// Both spellings are optional at the parser so their absence or duplicate
    /// use can be answered with guidance rather than a bare clap error.
    #[arg(value_name = "PROMPT")]
    prompt_positional: Option<String>,
}

impl GenerateArgs {
    /// The prompt to generate from.
    fn take_prompt(&mut self) -> Result<String, String> {
        match (self.prompt_flag.take(), self.prompt_positional.take()) {
            (Some(_), Some(_)) => Err(
                "What: the prompt was given both positionally and with --prompt. \
                 Why: `generate` accepts exactly one prompt. \
                 How: use either `generate MODEL \"your prompt\"` or \
                 `generate MODEL --prompt \"your prompt\"`, but not both."
                    .to_string(),
            ),
            (Some(prompt), None) | (None, Some(prompt)) => Ok(prompt),
            (None, None) => Err(
                "What: no prompt was given. Why: `generate` needs text to continue. \
                 How: use either `generate MODEL \"your prompt\"` or \
                 `generate MODEL --prompt \"your prompt\"`."
                    .to_string(),
            ),
        }
    }
}

/// Output shape for `transcribe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum TranscriptFormat {
    /// One line of text per segment.
    Text,
    /// One JSON object per segment, with timings.
    Json,
    /// SubRip subtitles.
    Srt,
}

#[derive(Debug, Args)]
struct TranscribeArgs {
    /// Maximum raw decoded PCM work and resident PCM bytes per audio file.
    #[arg(long, default_value_t = onnx_genai::advanced::preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY.max_decoded_bytes)]
    max_decoded_audio_bytes: std::num::NonZeroUsize,
    /// Model directory, or a config file inside it (e.g. inference_metadata.yaml).
    model: PathBuf,

    /// Supported encoded audio files to transcribe. Use `-` to read PCM16/WAV from standard
    /// input, which is transcribed live: each segment is printed as soon as it
    /// is recognized. Defaults to `-` when no path is given.
    #[arg(value_name = "AUDIO")]
    audio: Vec<PathBuf>,

    /// Model-declared spoken language label, e.g. `en` or `zh`. Defaults to the model's own choice.
    #[arg(long)]
    language: Option<String>,

    /// Optional prior transcript/context, when the model declares prompt conditioning.
    #[arg(long)]
    prompt: Option<String>,
    /// Maximum tokens in one generative decoder prompt.
    #[arg(long, default_value_t=onnx_genai::advanced::engine::transcription::generative::PromptLimits::default().max_input_tokens)]
    max_input_tokens: std::num::NonZeroUsize,
    /// Maximum rendered decoder prompt bytes.
    #[arg(long, default_value_t=onnx_genai::advanced::engine::transcription::generative::PromptLimits::default().template.max_output_bytes)]
    max_prompt_bytes: std::num::NonZeroUsize,
    /// Maximum interpreter operations in one decoder prompt template.
    #[arg(long, default_value_t=onnx_genai::advanced::engine::transcription::generative::PromptLimits::default().template.max_operations)]
    max_template_operations: std::num::NonZeroU64,
    /// Maximum retained raw/projected transcript bytes per segment.
    #[arg(long, default_value_t=onnx_genai::advanced::engine::transcription::TranscriptionLimits::default().max_text_bytes)]
    max_text_bytes: std::num::NonZeroUsize,

    /// Transcript format.
    #[arg(long, value_enum, default_value_t = TranscriptFormat::Text)]
    format: TranscriptFormat,

    /// Longest segment to transcribe at once, in seconds. Defaults to the
    /// model's declared input window, which is also the hard maximum.
    #[arg(long)]
    segment_seconds: Option<f32>,

    /// Silence needed to end a segment early, in seconds. Zero cuts on the
    /// window alone.
    #[arg(long, default_value_t = 0.5)]
    silence_seconds: f32,

    /// Amplitude (RMS) at or below which audio counts as silence.
    #[arg(long, default_value_t = 0.01)]
    silence_threshold: f32,

    /// Shortest segment worth transcribing, in seconds. Ignores brief clicks.
    #[arg(long, default_value_t = 0.1)]
    min_segment_seconds: f32,

    /// Sample rate of raw PCM16 arriving on standard input. Ignored when the
    /// stream begins with a WAV header, which declares its own rate.
    #[arg(long, default_value_t = 16_000)]
    sample_rate: u32,

    /// Channel count of raw PCM16 on standard input; channels are mixed to mono.
    #[arg(long, default_value_t = 1)]
    channels: u16,

    /// Maximum tokens to decode per segment.
    #[arg(long)]
    max_new_tokens: Option<usize>,

    #[command(flatten)]
    engine: EngineArgs,

    #[command(flatten)]
    cpu: CpuArgs,
}

#[derive(Debug, Args)]
struct ShowArgs {
    /// Model directory, or a config file inside it (e.g. inference_metadata.yaml).
    model: PathBuf,
}

#[derive(Debug, Args)]
struct ListArgs {
    /// Parent directory whose immediate subdirectories are each treated as one
    /// model. Falls back to ONNX_GENAI_MODELS_DIR.
    #[arg(value_name = "MODELS_DIR", env = "ONNX_GENAI_MODELS_DIR")]
    models_dir: PathBuf,
}

/// Preserve an explicit GGUF source; retain config-file package references.
/// The four-byte discriminator only chooses the front door. The canonical
/// prepared loader validates the complete admitted source and owns its identity.
fn resolve_model_dir(path: &Path) -> anyhow::Result<PathBuf> {
    if path.is_file() {
        let mut source = std::fs::File::open(path).with_context(|| format!(
            "open CLI model source '{}' for bounded format detection; repair its read permission or select an accessible source", path.display()
        ))?;
        let gguf = probe_gguf_signature(&mut source, path)?;
        if gguf {
            return Ok(path.to_path_buf());
        }
        Ok(path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| path.to_path_buf()))
    } else {
        Ok(path.to_path_buf())
    }
}

/// Routing metadata only: a signature never replaces canonical source validation.
fn probe_gguf_signature(source: &mut impl Read, path: &Path) -> anyhow::Result<bool> {
    let mut signature = [0u8; 4];
    match source.read_exact(&mut signature) {
        Ok(()) => Ok(signature == *b"GGUF"),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(error) => Err(error).with_context(|| format!(
            "read four-byte format signature from CLI model source '{}'; repair the source or select an accessible package", path.display()
        )),
    }
}

/// Initialize tracing once. Safe to call from either the binary or the Python
/// entry point; a second call is ignored.
fn init_tracing() {
    let _ = tracing_subscriber::fmt()
        // Diagnostics go to stderr: stdout carries the command's actual output
        // (generated text, transcripts), which is routinely piped and parsed.
        .with_writer(DeferredStderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init();
}

static DEFERRED_TRACING: OnceLock<Mutex<Vec<u8>>> = OnceLock::new();

struct DeferredStderr;

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for DeferredStderr {
    type Writer = DeferredStderrWriter;

    fn make_writer(&'a self) -> Self::Writer {
        DeferredStderrWriter
    }
}

struct DeferredStderrWriter;

impl Write for DeferredStderrWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if execution::GENERATING.load(Ordering::SeqCst) {
            DEFERRED_TRACING
                .get_or_init(|| Mutex::new(Vec::new()))
                .lock()
                .map_err(|_| io::Error::other("deferred tracing buffer is poisoned"))?
                .extend_from_slice(bytes);
            return Ok(bytes.len());
        }
        flush_deferred_tracing()?;
        io::stderr().write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        if !execution::GENERATING.load(Ordering::SeqCst) {
            flush_deferred_tracing()?;
            io::stderr().flush()?;
        }
        Ok(())
    }
}

pub(crate) fn flush_deferred_tracing() -> io::Result<()> {
    let Some(buffer) = DEFERRED_TRACING.get() else {
        return Ok(());
    };
    let bytes = {
        let mut buffer = buffer
            .lock()
            .map_err(|_| io::Error::other("deferred tracing buffer is poisoned"))?;
        std::mem::take(&mut *buffer)
    };
    if !bytes.is_empty() {
        let mut stderr = io::stderr().lock();
        stderr.write_all(&bytes)?;
        stderr.flush()?;
    }
    Ok(())
}

/// Clears the streaming flag and flushes any diagnostics buffered during a turn
/// when it drops, so the buffer is drained on *every* exit from
/// [`run_generation_turn`](crate::output::run_generation_turn) — a normal
/// return, a `?` early-return while finalizing the reply, or a panic unwind —
/// not just the happy path.
///
/// The forced `process::exit` taken on a double Ctrl-C cannot run this: it
/// terminates the process from the signal-handler thread without unwinding the
/// generating thread's stack, so that path flushes explicitly before exiting.
pub(crate) struct FlushGuard;

impl Drop for FlushGuard {
    fn drop(&mut self) {
        execution::GENERATING.store(false, Ordering::SeqCst);
        let _ = flush_deferred_tracing();
    }
}

/// Parse `args` (an argv vector whose first element is the program name) and run
/// the requested subcommand. Clap prints `--help`/`--version` and exits the
/// process on a usage error, matching a normal binary.
pub fn run(args: Vec<String>) -> anyhow::Result<()> {
    // Windows' process entry thread has a smaller stack than Rust workers.
    // Use the same standard worker stack as the server and engine tests for
    // native execution, including when a Python host calls this entry point.
    // Leaving stack_size unset also honors Rust's RUST_MIN_STACK setting.
    let worker = std::thread::Builder::new()
        .name("nxrt-cli".into())
        .spawn(move || run_command(args))
        .map_err(|error| anyhow::anyhow!(
            "Could not start the CLI execution thread: {error}. Check available process/thread resources and retry."
        ))?;
    match worker.join() {
        Ok(result) => result,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

fn run_command(args: Vec<String>) -> anyhow::Result<()> {
    init_tracing();
    let matches = Cli::command().get_matches_from(normalize_server_args(
        &Cli::command(),
        args.into_iter().map(std::ffi::OsString::from),
    )?);
    let cli = Cli::from_arg_matches(&matches)?;
    cli.profiling.install();
    let profiling = cli.profiling;
    match cli.command {
        Commands::Serve(serve_args) => {
            let runtime = tokio::runtime::Runtime::new()?;
            runtime.block_on(run_serve(ServeInvocation::from_matches(
                *serve_args,
                matches
                    .subcommand_matches("serve")
                    .expect("parsed serve command retains its matches"),
            )?))
        }
        Commands::Generate(mut generate_args) => {
            let prompt = generate_args
                .take_prompt()
                .map_err(|message| anyhow::anyhow!(message))?;
            generate(*generate_args, prompt, &profiling)
        }
        Commands::Transcribe(transcribe_args) => transcribe(*transcribe_args, &profiling),
        Commands::Show(show_args) => show(&show_args.model),
        Commands::List(list_args) => list(&list_args.models_dir),
        Commands::Version => {
            version();
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn model_source_format_routing_preserves_gguf_and_package_references() {
        let root = tempfile::tempdir().unwrap();
        let gguf = root.path().join("arbitrary-source.data");
        std::fs::write(&gguf, b"GGUFdamaged-header").unwrap();
        assert_eq!(super::resolve_model_dir(&gguf).unwrap(), gguf);
        let config = root.path().join("looks-like-a-model.gguf");
        std::fs::write(&config, b"{}").unwrap();
        assert_eq!(super::resolve_model_dir(&config).unwrap(), root.path());
        let full_config = root.path().join("inference_metadata.json");
        std::fs::write(&full_config, b"{\"schema_version\":\"1.0\"}").unwrap();
        assert_eq!(super::resolve_model_dir(&full_config).unwrap(), root.path());
        assert_eq!(super::resolve_model_dir(root.path()).unwrap(), root.path());
    }
    #[test]
    fn model_source_format_read_refusal_keeps_the_named_path_and_cause() {
        struct Denied;
        impl std::io::Read for Denied {
            fn read(&mut self, destination: &mut [u8]) -> std::io::Result<usize> {
                assert!(destination.len() <= 4, "format probing stays bounded");
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "injected signature read refusal",
                ))
            }
        }
        let path = std::path::Path::new("named-private-source");
        let error = super::probe_gguf_signature(&mut Denied, path).unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("named-private-source")
                && message.contains("four-byte format signature"),
            "{message}"
        );
        assert!(
            error.chain().any(|cause| cause
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::PermissionDenied)),
            "{message}"
        );
    }
    use super::*;
    use std::fs;

    #[test]
    fn flush_guard_drains_buffered_diagnostics_when_a_turn_exits_early() {
        // Simulate a turn in progress: the streaming flag is set and diagnostics
        // have been buffered by the deferred tracing writer instead of reaching
        // stderr live.
        execution::GENERATING.store(true, Ordering::SeqCst);
        DEFERRED_TRACING
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .unwrap()
            .extend_from_slice(b"buffered diagnostic\n");

        // Reproduce a `?` early-return out of the finalization sequence while a
        // `FlushGuard` is live on the stack, exactly as a broken-pipe write error
        // from `emit_reasoning_segment` / `live.draw` / `live.finish` would.
        fn finalize_then_fail() -> io::Result<()> {
            let _flush_guard = FlushGuard;
            Err(io::Error::other("stdout write failed during finalization"))?;
            Ok(())
        }
        assert!(finalize_then_fail().is_err());

        // The guard must have drained the buffer (flushed it to the sink) and
        // cleared the streaming flag despite the early return, so diagnostics are
        // never silently lost.
        let buffered = DEFERRED_TRACING
            .get()
            .expect("buffer was initialized")
            .lock()
            .unwrap()
            .len();
        assert_eq!(
            buffered, 0,
            "FlushGuard left diagnostics buffered after an early return"
        );
        assert!(
            !execution::GENERATING.load(Ordering::SeqCst),
            "FlushGuard left the streaming flag set after an early return"
        );
    }

    #[test]
    fn generate_prompt_spellings_preserve_quoted_and_dash_leading_text() {
        let quoted = r#"say "hello world""#;
        let positional = take_generate_prompt(["onnx-genai", "generate", "./m", quoted]);
        let flag = take_generate_prompt(["onnx-genai", "generate", "./m", "--prompt", quoted]);

        assert_eq!(positional, quoted);
        assert_eq!(flag, quoted);
        assert_eq!(positional, flag);

        // `--` terminates option parsing for a positional prompt, while `=`
        // makes the dash-leading flag value unambiguously part of `--prompt`.
        let dash_positional =
            take_generate_prompt(["onnx-genai", "generate", "./m", "--", "-not-an-option"]);
        let dash_flag =
            take_generate_prompt(["onnx-genai", "generate", "./m", "--prompt=-not-an-option"]);

        assert_eq!(dash_positional, "-not-an-option");
        assert_eq!(dash_flag, "-not-an-option");
    }

    #[test]
    fn generate_prompt_spellings_render_identically_raw_or_templated() {
        let positional = take_generate_prompt(["onnx-genai", "generate", "./m", "hello there"]);
        let flag =
            take_generate_prompt(["onnx-genai", "generate", "./m", "--prompt", "hello there"]);
        assert_eq!(positional, flag);

        let positional_raw =
            build_turn_prompt(None, &[ChatMessage::user(positional.clone())]).unwrap();
        let flag_raw = build_turn_prompt(None, &[ChatMessage::user(flag.clone())]).unwrap();
        assert_eq!(positional_raw, flag_raw);
        assert_eq!(positional_raw, positional);

        let dir = temp_dir("prompt-spelling-template");
        fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template":"<|user|>\n{{ messages[0].content }}\n<|assistant|>"}"#,
        )
        .unwrap();
        let template = load_chat_template(&dir, false).expect("template should load");
        let positional_templated =
            build_turn_prompt(Some(&template), &[ChatMessage::user(positional)]).unwrap();
        let flag_templated =
            build_turn_prompt(Some(&template), &[ChatMessage::user(flag)]).unwrap();

        assert_eq!(positional_templated, flag_templated);
        assert_ne!(positional_templated, positional_raw);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn generate_prompt_absence_names_both_accepted_spellings() {
        let parsed_command_line = Cli::try_parse_from(["onnx-genai", "generate", "./m"]).unwrap();

        match parsed_command_line.command {
            Commands::Generate(mut args) => {
                let error = args.take_prompt().expect_err("no prompt was given");
                assert_eq!(
                    error,
                    "What: no prompt was given. Why: `generate` needs text to continue. \
                     How: use either `generate MODEL \"your prompt\"` or \
                     `generate MODEL --prompt \"your prompt\"`."
                );
            }
            _ => panic!("expected generate command"),
        }
    }

    #[test]
    fn generate_prompt_conflict_has_deterministic_guidance() {
        let parsed_command_line = Cli::try_parse_from([
            "onnx-genai",
            "generate",
            "./m",
            "positional",
            "--prompt",
            "flag",
        ])
        .unwrap();

        match parsed_command_line.command {
            Commands::Generate(mut args) => {
                let error = args
                    .take_prompt()
                    .expect_err("both prompt spellings were given");
                assert_eq!(
                    error,
                    "What: the prompt was given both positionally and with --prompt. \
                     Why: `generate` accepts exactly one prompt. \
                     How: use either `generate MODEL \"your prompt\"` or \
                     `generate MODEL --prompt \"your prompt\"`, but not both."
                );
            }
            _ => panic!("expected generate command"),
        }
    }

    fn take_generate_prompt<const N: usize>(arguments: [&str; N]) -> String {
        let parsed_command_line = Cli::try_parse_from(arguments).unwrap();

        match parsed_command_line.command {
            Commands::Generate(mut args) => {
                assert_eq!(args.model, PathBuf::from("./m"));
                args.take_prompt().expect("one prompt spelling was given")
            }
            _ => panic!("expected generate command"),
        }
    }

    #[test]
    fn cpu_cores_rejects_zero() {
        assert!(
            Cli::try_parse_from(["onnx-genai", "generate", "./m", "hi", "--cpu-cores", "0",])
                .is_err()
        );
    }

    #[test]
    fn cli_uses_finite_fallback_until_a_model_context_is_known() {
        let parsed = Cli::try_parse_from(["onnx-genai", "generate", "./m", "hi"]).unwrap();

        match parsed.command {
            Commands::Generate(args) => {
                assert_eq!(
                    args.sampling.to_options().max_new_tokens,
                    CLI_FALLBACK_MAX_NEW_TOKENS
                );
            }
            _ => panic!("expected generate command"),
        }
    }

    #[test]
    fn absent_max_new_tokens_fills_remaining_context_when_known() {
        let mut options = GenerateOptions::default();

        let used_fallback =
            apply_context_sized_max_new_tokens(&mut options, false, 128, Some(2048));

        assert!(!used_fallback);
        assert_eq!(options.max_new_tokens, 1921);
    }

    #[test]
    fn explicit_max_new_tokens_is_honored_exactly() {
        let mut options = GenerateOptions {
            max_new_tokens: 2,
            ..GenerateOptions::default()
        };

        let used_fallback = apply_context_sized_max_new_tokens(&mut options, true, 128, Some(2048));

        assert!(!used_fallback);
        assert_eq!(options.max_new_tokens, 2);
    }

    #[test]
    fn absent_max_new_tokens_uses_finite_fallback_when_context_is_unknown() {
        let mut options = GenerateOptions::default();

        let used_fallback = apply_context_sized_max_new_tokens(&mut options, false, 128, None);

        assert!(used_fallback);
        assert_eq!(options.max_new_tokens, CLI_FALLBACK_MAX_NEW_TOKENS);
    }

    #[test]
    fn context_exhaustion_one_shot_reports_actionable_error() {
        let limit = context_window_is_full(2048, Some(2048))
            .expect("equal limit should reject one-shot generation");
        let error = context_exhaustion_error(2048, limit).to_string();

        assert!(error.contains("2048/2048"), "{error}");
        assert!(error.contains("shorten the prompt"), "{error}");
        assert!(error.contains("larger context window"), "{error}");
    }

    #[test]
    fn max_context_rejects_zero() {
        assert!(
            Cli::try_parse_from(["onnx-genai", "generate", "./m", "hi", "--max-context", "0",])
                .is_err()
        );
    }

    #[test]
    fn transcribe_rejects_unknown_backend_loudly() {
        let error = Cli::try_parse_from(["onnx-genai", "transcribe", "./m", "--backend", "cuda"])
            .expect_err("cuda is an execution provider, not a decode backend")
            .to_string();

        assert!(error.contains("auto, ort, or native"), "{error}");
    }

    #[test]
    fn generate_context_reaches_cold_load_configuration() {
        let parsed =
            Cli::try_parse_from(["nxrt", "generate", "./m", "hi", "--max-context", "16"]).unwrap();
        let Commands::Generate(args) = parsed.command else {
            panic!("expected generate");
        };
        assert_eq!(
            super::generate::load_config(&args)
                .unwrap()
                .context_limit
                .map(NonZeroUsize::get),
            Some(16)
        );
    }

    #[test]
    fn backend_defaults_to_native() {
        let parsed = Cli::try_parse_from(["onnx-genai", "generate", "./m", "hi"]).unwrap();

        match parsed.command {
            Commands::Generate(args) => {
                assert_eq!(args.engine.backend, EngineDecodeBackend::Native);
                assert_eq!(
                    args.engine.to_config().unwrap().decode_backend,
                    EngineDecodeBackend::Native
                );
            }
            _ => panic!("expected generate command"),
        }
    }

    #[test]
    fn backend_rejection_explains_supported_values() {
        let error =
            Cli::try_parse_from(["onnx-genai", "generate", "./m", "hi", "--backend", "cuda"])
                .expect_err("cuda is an execution provider, not a decode backend")
                .to_string();

        assert!(
            error.contains("What: \"cuda\" is not a decode backend"),
            "{error}"
        );
        assert!(error.contains("How: use auto, ort, or native."), "{error}");
    }

    #[test]
    fn generate_rejects_model_flag() {
        assert!(Cli::try_parse_from(["onnx-genai", "generate", "--model", "./m", "hi"]).is_err());
    }

    #[test]
    fn generate_accepts_no_stats_opt_out() {
        let parsed_command_line =
            Cli::try_parse_from(["onnx-genai", "generate", "./m", "hi", "--no-stats"]).unwrap();

        match parsed_command_line.command {
            Commands::Generate(args) => assert!(args.no_stats),
            _ => panic!("expected generate command"),
        }
    }

    #[test]
    fn tty_split_keeps_pipes_plain_and_stats_tty_only() {
        assert_eq!(input_mode(true, true), InputMode::Tty);
        assert_eq!(input_mode(false, true), InputMode::Plain);
        assert_eq!(input_mode(true, false), InputMode::Plain);

        assert!(initial_show_stats(InputMode::Tty, false));
        assert!(!initial_show_stats(InputMode::Tty, true));
        assert!(!initial_show_stats(InputMode::Plain, false));
    }

    #[test]
    fn generate_accepts_repeated_image_and_audio_attachments() {
        let parsed = Cli::try_parse_from([
            "onnx-genai",
            "generate",
            "./m",
            "describe",
            "--image",
            "a.png",
            "--image",
            "b.png",
            "--audio",
            "c.wav",
        ])
        .unwrap();

        match parsed.command {
            Commands::Generate(args) => {
                assert_eq!(
                    args.attachments.images,
                    vec![PathBuf::from("a.png"), PathBuf::from("b.png")]
                );
                assert_eq!(args.attachments.audio, vec![PathBuf::from("c.wav")]);
            }
            _ => panic!("expected generate command"),
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::current_dir().unwrap().join(format!(
            "cli-test-{}-{}",
            std::process::id(),
            name
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn is_interrupt_error_detects_marker_and_rejects_others() {
        let interrupt: anyhow::Error = anyhow::Error::new(Interrupted);
        assert!(is_interrupt_error(&interrupt));

        let other = anyhow::anyhow!("model failed to load");
        assert!(!is_interrupt_error(&other));

        // The marker must remain detectable after being wrapped with context,
        // mirroring how it unwinds through the engine.
        let wrapped = interrupt.context("while generating");
        assert!(is_interrupt_error(&wrapped));
    }

    #[test]
    fn build_turn_prompt_applies_chat_template() {
        let dir = temp_dir("chat-template");
        fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template":"{% for m in messages %}<|{{ m.role }}|>\n{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}<|assistant|>\n{% endif %}"}"#,
        )
        .unwrap();

        let template = load_chat_template(&dir, false).expect("template should load");
        let history = vec![ChatMessage::user("hello there")];
        let rendered = build_turn_prompt(Some(&template), &history).unwrap();

        assert!(rendered.contains("<|user|>"), "rendered: {rendered}");
        assert!(rendered.contains("hello there"));
        assert!(
            rendered.contains("<|assistant|>"),
            "generation prompt marker missing: {rendered}"
        );
        assert_ne!(rendered, "hello there");

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn build_turn_prompt_renders_multi_turn_history() {
        let dir = temp_dir("multi-turn");
        fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template":"{% for m in messages %}<|{{ m.role }}|>\n{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}<|assistant|>\n{% endif %}"}"#,
        )
        .unwrap();

        let template = load_chat_template(&dir, false).unwrap();
        let history = vec![
            ChatMessage::user("first question"),
            ChatMessage::assistant("first answer"),
            ChatMessage::user("second question"),
        ];
        let rendered = build_turn_prompt(Some(&template), &history).unwrap();

        assert!(rendered.contains("first question"));
        assert!(rendered.contains("first answer"));
        assert!(rendered.contains("second question"));

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn raw_mode_bypasses_chat_template() {
        let dir = temp_dir("raw-mode");
        fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template":"<|user|>\n{{ messages[0].content }}"}"#,
        )
        .unwrap();

        // `raw = true` must yield no template regardless of what the model ships.
        let template = load_chat_template(&dir, true);
        assert!(template.is_none());

        let history = vec![ChatMessage::user("verbatim prompt")];
        let rendered = build_turn_prompt(template.as_ref(), &history).unwrap();
        assert_eq!(rendered, "verbatim prompt");

        fs::remove_dir_all(dir).unwrap();
    }
}

/// PyO3 extension module backing the `onnx-genai-server` wheel.
///
/// The console entry point discovers optional runtime paths without importing
/// their packages, then calls `_run_cli(sys.argv)`. Rust selects Native by
/// default; explicit ORT reference runs load the optional library on demand.
#[cfg(feature = "python")]
#[pyo3::pymodule]
fn _onnx_genai_server(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use pyo3::prelude::*;

    /// Run the CLI with `args` (an argv list including the program name) and
    /// return a process exit code. The GIL is released while the command runs.
    #[pyfunction]
    #[pyo3(name = "_run_cli")]
    fn run_cli(python: Python<'_>, args: Vec<String>) -> i32 {
        python.detach(|| match run(args) {
            Ok(()) => 0,
            Err(error) => {
                eprintln!("error: {error:#}");
                1
            }
        })
    }

    module.add_function(pyo3::wrap_pyfunction!(run_cli, module)?)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

#[cfg(test)]
mod webui_cli_tests {
    use super::*;
    #[test]
    fn generate_sampling_flags_preserve_explicit_greedy_choices() {
        for (flags, greedy) in [
            (vec!["--temperature", "0.8"], false),
            (vec!["--top-p", "0.9"], false),
            (vec!["--top-k", "4"], false),
            (vec!["--temperature", "0", "--top-k", "4"], true),
            (vec!["--greedy", "--temperature", "0.8"], true),
        ] {
            let args = [vec!["onnx-genai", "generate", "./model", "hello"], flags].concat();
            let cli = Cli::try_parse_from(args).unwrap();
            let Commands::Generate(args) = cli.command else {
                panic!("expected generate");
            };
            assert_eq!(args.sampling.to_options().greedy, greedy);
        }
    }
    #[test]
    fn removed_repl_is_not_a_cli_command() {
        assert!(Cli::try_parse_from(["onnx-genai", "run", "./model"]).is_err());
    }
    #[test]
    fn noninteractive_commands_keep_cpu_and_context_controls() {
        let cli = Cli::try_parse_from([
            "onnx-genai",
            "generate",
            "./model",
            "hello",
            "--cpu-cores",
            "4",
            "--max-context",
            "128",
        ])
        .unwrap();
        let Commands::Generate(args) = cli.command else {
            panic!("expected generate");
        };
        assert_eq!(args.cpu.cpu_cores.map(NonZeroUsize::get), Some(4));
        assert_eq!(args.sampling.max_context.map(NonZeroUsize::get), Some(128));
    }

    #[test]
    fn transcribe_files_keep_format_conditioning_and_cpu_controls() {
        let cli = Cli::try_parse_from([
            "onnx-genai",
            "transcribe",
            "./model",
            "first.wav",
            "second.mp3",
            "--language",
            "zh",
            "--prompt",
            "prior transcript",
            "--format",
            "json",
            "--sample-rate",
            "48000",
            "--channels",
            "2",
            "--max-new-tokens",
            "12",
            "--cpu-cores",
            "2",
            "--backend",
            "native",
        ])
        .unwrap();
        let Commands::Transcribe(args) = cli.command else {
            panic!("expected transcribe command");
        };
        assert_eq!(args.model, PathBuf::from("./model"));
        assert_eq!(
            args.audio,
            vec![PathBuf::from("first.wav"), PathBuf::from("second.mp3")]
        );
        assert_eq!(args.language.as_deref(), Some("zh"));
        assert_eq!(args.prompt.as_deref(), Some("prior transcript"));
        assert_eq!(args.format, TranscriptFormat::Json);
        assert_eq!(args.sample_rate, 48000);
        assert_eq!(args.channels, 2);
        assert_eq!(args.max_new_tokens, Some(12));
        assert_eq!(args.cpu.cpu_cores.map(NonZeroUsize::get), Some(2));
        assert_eq!(args.engine.backend, EngineDecodeBackend::Native);
        assert_eq!(
            args.engine.to_config().unwrap().decode_backend,
            EngineDecodeBackend::Native
        );
    }

    #[test]
    fn global_profiling_flags_are_retained_for_noninteractive_commands() {
        for command in [
            vec!["generate", "./model", "hello"],
            vec!["transcribe", "./model", "clip.wav"],
        ] {
            let mut argv = vec![
                "onnx-genai",
                "--profile",
                "--profile-json",
                "report.json",
                "--profile-trace",
                "trace.json",
            ];
            argv.extend(command);
            let cli = Cli::try_parse_from(argv).unwrap();
            assert!(cli.profiling.profile);
            assert!(cli.profiling.requested());
            assert_eq!(
                cli.profiling.profile_json,
                Some(PathBuf::from("report.json"))
            );
            assert_eq!(
                cli.profiling.profile_trace,
                Some(PathBuf::from("trace.json"))
            );
            assert!(matches!(
                cli.command,
                Commands::Generate(_) | Commands::Transcribe(_)
            ));
        }
    }
}
