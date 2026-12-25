//! PraisonAI CLI - Command-line interface for PraisonAI
//!
//! # Commands
//!
//! - `praisonai-rust chat` - Interactive chat session
//! - `praisonai-rust run <file>` - Run a workflow from YAML file
//! - `praisonai-rust "prompt"` - Single-shot prompt execution
//! - `praisonai-rust jobs` - Manage runs on a Jobs server
//!
//! Answers go to stdout; prompts, logs, warnings and errors go to stderr. The
//! exit code is 0 on success, 1 on failure, 2 for wrong usage.

mod commands;
mod output;

use std::io::{self, IsTerminal};
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Result;
use clap::{error::ErrorKind, CommandFactory, Parser, Subcommand};
use praisonai::llm::DEFAULT_MODEL;
use tracing_subscriber::EnvFilter;

use commands::jobs::JobAction;

/// PraisonAI - High-performance agentic AI framework
#[derive(Parser)]
#[command(name = "praisonai-rust")]
#[command(author = "PraisonAI <hello@praison.ai>")]
#[command(version = env!("CARGO_PKG_VERSION"))]
#[command(about = "High-performance, agentic AI framework for Rust")]
#[command(long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Single-shot prompt (when no subcommand is given)
    prompt: Vec<String>,

    /// Model to use. In a workflow, for agents that name none. Not for `jobs`,
    /// where the request names it
    #[arg(short, long, global = true, default_value = DEFAULT_MODEL)]
    model: String,

    /// Show steps, token usage and debug logs on stderr. RUST_LOG, if set,
    /// decides about the logs
    #[arg(short, long, global = true)]
    verbose: bool,

    /// JSON Schema file that the answer to a single prompt must match. Prints
    /// only the JSON
    #[arg(long, global = true, value_name = "FILE")]
    output_schema: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Commands {
    /// Submit and manage runs on a PraisonAI Jobs server
    Jobs {
        /// Jobs server URL, including any reverse-proxy path prefix
        #[arg(long, default_value = "http://127.0.0.1:8005")]
        base_url: String,

        /// HTTP request timeout in seconds, including the response body (default: 30).
        /// Set the submit JSON's timeout field to limit server-side job execution.
        #[arg(long, value_name = "SECONDS")]
        request_timeout: Option<NonZeroU64>,

        #[command(subcommand)]
        action: JobAction,
    },

    /// Start an interactive chat session
    Chat {
        /// System instructions
        #[arg(short, long)]
        instructions: Option<String>,
    },

    /// Run a workflow from YAML file
    Run {
        /// Path to the YAML workflow file
        file: String,
    },

    /// Execute a single prompt
    Prompt {
        /// The prompt to execute
        text: String,
    },
}

/// Log to stderr: warnings, or with `verbose` what this project's crates do.
fn init_logging(verbose: bool) {
    let default = if verbose {
        "warn,praisonai=debug"
    } else {
        "warn"
    };
    let filter = match std::env::var(EnvFilter::DEFAULT_ENV) {
        Ok(directives) if !directives.trim().is_empty() => EnvFilter::new(directives),
        _ => EnvFilter::new(default),
    };
    // Colours are for people: no escape codes in files, nor if NO_COLOR is set.
    let no_color = std::env::var_os("NO_COLOR").is_some_and(|value| !value.is_empty());
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(io::stderr)
        .with_ansi(io::stderr().is_terminal() && !no_color)
        // Reporting a failed write uses `eprintln!`, which panics on a closed stderr.
        .log_internal_errors(false)
        .init();
}

async fn run(cli: Cli) -> Result<ExitCode> {
    let Cli {
        command,
        prompt,
        model,
        verbose,
        output_schema,
    } = cli;
    if output_schema.is_some() && !matches!(command, None | Some(Commands::Prompt { .. })) {
        let message = "--output-schema works only with a single prompt";
        let error = Cli::command().error(ErrorKind::ArgumentConflict, message);
        output::note(error.to_string()).await;
        return Ok(ExitCode::from(2));
    }
    if output_schema.is_some() && command.is_none() && prompt.is_empty() {
        let message = "--output-schema needs a prompt";
        let error = Cli::command().error(ErrorKind::MissingRequiredArgument, message);
        output::note(error.to_string()).await;
        return Ok(ExitCode::from(2));
    }
    if command.is_some() && prompt.iter().any(|word| !word.is_empty()) {
        let message = "there is text before the subcommand; put a whole prompt in quotes";
        let error = Cli::command().error(ErrorKind::ArgumentConflict, message);
        output::note(error.to_string()).await;
        return Ok(ExitCode::from(2));
    }
    match command {
        Some(Commands::Jobs {
            base_url,
            request_timeout,
            action,
        }) => commands::jobs::run(&base_url, request_timeout, action).await?,
        Some(Commands::Chat { instructions }) => {
            return commands::chat::run(model, instructions, verbose).await
        }
        Some(Commands::Run { file }) => commands::run::run(file, model, verbose).await?,
        Some(Commands::Prompt { text }) => {
            commands::prompt::run(text, model, output_schema, verbose).await?
        }
        None if prompt.is_empty() => Cli::command().print_help().map_err(output::stdout_error)?,
        None => commands::prompt::run(prompt.join(" "), model, output_schema, verbose).await?,
    }
    Ok(ExitCode::SUCCESS)
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    init_logging(cli.verbose);
    match run(cli).await {
        Ok(code) => code,
        Err(error) if error.is::<output::StdoutClosed>() => ExitCode::SUCCESS,
        Err(error) => {
            let message = format!("Error: {error:?}");
            tokio::select! {
                () = output::note_line(&message) => ExitCode::FAILURE,
                // After a chat, Ctrl-C does not end the process by itself.
                Ok(()) = tokio::signal::ctrl_c() => ExitCode::from(commands::INTERRUPTED),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_default_models_are_gpt6_luna() {
        for args in [&["chat"][..], &["prompt", "hello"], &["run", "f.yaml"], &[]] {
            let cli = Cli::parse_from([&["praisonai-rust"], args].concat());
            assert_eq!(cli.model, "gpt-6-luna", "{args:?}");
        }
    }

    #[test]
    fn options_count_wherever_they_stand() {
        for args in [
            &["-m", "x", "-v", "prompt", "hello"][..],
            &["prompt", "-v", "hello", "-m", "x"],
            &["-m", "x", "chat", "-v"],
            &["-v", "hello", "there", "-m", "x"],
        ] {
            let cli = Cli::parse_from([&["praisonai-rust"], args].concat());
            assert_eq!((cli.model.as_str(), cli.verbose), ("x", true), "{args:?}");
        }
    }
}
