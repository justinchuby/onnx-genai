#![forbid(unsafe_code)]

use clap::{CommandFactory, FromArgMatches, Parser};
use onnx_genai_server::{
    cli_support::ServeArgs, cli_support::ServeInvocation, cli_support::normalize_server_args,
    cli_support::run_serve,
};

/// Standalone entry point for the OpenAI-compatible server. The unified CLI
/// exposes the same flags via `onnx-genai serve`; both share [`ServeArgs`] and
/// [`run_serve`] from the library crate.
#[derive(Debug, Parser)]
#[command(
    name = "onnx-genai-server",
    about = "OpenAI-compatible HTTP server for onnx-genai"
)]
struct Cli {
    #[command(flatten)]
    serve: ServeArgs,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let matches = Cli::command()
        .get_matches_from(normalize_server_args(&Cli::command(), std::env::args_os())?);
    let cli = Cli::from_arg_matches(&matches)?;
    run_serve(ServeInvocation::from_matches(cli.serve, &matches)?).await
}
