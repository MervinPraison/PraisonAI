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

use std::io::{self, IsTerminal, Write};
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Result;
use clap::{error::ErrorKind, CommandFactory, Parser, Subcommand};
use tracing_subscriber::EnvFilter;

use commands::jobs::JobAction;
use commands::ModelArgs;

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

    #[command(flatten)]
    model: ModelArgs,

    /// Show steps, token usage and debug logs on stderr. RUST_LOG, if set,
    /// decides about the logs
    #[arg(short, long, global = true)]
    verbose: bool,

    /// JSON Schema file that the answer to a single prompt must match. Prints
    /// only the JSON
    #[arg(long, global = true, value_name = "FILE")]
    output_schema: Option<PathBuf>,

    /// Image for a single prompt: a file, or a web address that the provider
    /// can open. Repeat it for more images
    #[arg(long, global = true, value_name = "FILE_OR_URL")]
    image: Vec<String>,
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

        /// Persist and resume conversation history under this session ID
        #[arg(long)]
        session: Option<String>,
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

fn validate_args(cli: &Cli) -> Option<clap::Error> {
    // The options that only a single prompt has.
    let for_prompt = match (cli.output_schema.is_some(), cli.image.is_empty()) {
        (true, _) => Some("--output-schema"),
        (false, false) => Some("--image"),
        (false, true) => None,
    };
    if let (Some(option), false) = (
        for_prompt,
        matches!(cli.command, None | Some(Commands::Prompt { .. })),
    ) {
        let message = format!("{option} works only with a single prompt");
        return Some(Cli::command().error(ErrorKind::ArgumentConflict, message));
    }
    if let (Some(option), None, true) = (for_prompt, &cli.command, cli.prompt.is_empty()) {
        let message = format!("{option} needs a prompt");
        return Some(Cli::command().error(ErrorKind::MissingRequiredArgument, message));
    }
    if cli.command.is_some() && cli.prompt.iter().any(|word| !word.is_empty()) {
        let message = "there is text before the subcommand; put a whole prompt in quotes";
        return Some(Cli::command().error(ErrorKind::ArgumentConflict, message));
    }
    if matches!(cli.command, Some(Commands::Jobs { .. })) && cli.model.has_settings() {
        let message = "--model, --reasoning-effort, --max-tokens and --http2 do not work with jobs: \
                       the Jobs server runs the model";
        return Some(Cli::command().error(ErrorKind::ArgumentConflict, message));
    }
    if matches!(
        &cli.command,
        Some(Commands::Chat { session: Some(id), .. }) if id.trim().is_empty()
    ) {
        let message = "--session must not be empty";
        return Some(Cli::command().error(ErrorKind::InvalidValue, message));
    }
    None
}

fn note_sync(text: &str) {
    let mut stderr = io::stderr().lock();
    let _ = stderr.write_all(text.as_bytes()).and_then(|()| stderr.flush());
}

async fn run(cli: Cli) -> Result<ExitCode> {
    let Cli {
        command,
        prompt,
        model,
        verbose,
        output_schema,
        image,
    } = cli;
    match command {
        Some(Commands::Jobs {
            base_url,
            request_timeout,
            action,
        }) => commands::jobs::run(&base_url, request_timeout, action).await?,
        Some(Commands::Chat {
            instructions,
            session,
        }) => {
            return commands::chat::run(
                model.llm_config(verbose).await?,
                instructions,
                session,
                verbose,
            )
            .await
        }
        Some(Commands::Run { file }) => {
            commands::run::run(file, model.llm_config(verbose).await?, verbose).await?
        }
        Some(Commands::Prompt { text }) => {
            let config = model.llm_config(verbose).await?;
            commands::prompt::run(text, config, output_schema, image, verbose).await?
        }
        None => {
            let config = model.llm_config(verbose).await?;
            commands::prompt::run(prompt.join(" "), config, output_schema, image, verbose).await?
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Some(error) = validate_args(&cli) {
        note_sync(&error.to_string());
        return ExitCode::from(2);
    }
    if cli.command.is_none() && cli.prompt.is_empty() {
        return match Cli::command().print_help().map_err(output::stdout_error) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) if error.is::<output::StdoutClosed>() => ExitCode::SUCCESS,
            Err(error) => {
                note_sync(&format!("Error: {error:?}\n"));
                ExitCode::FAILURE
            }
        };
    }

    init_logging(cli.verbose);
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            note_sync(&format!("Error: cannot start async runtime: {error}\n"));
            return ExitCode::FAILURE;
        }
    };
    runtime.block_on(async move {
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
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_help_names_the_default_model() {
        let help = Cli::command().render_long_help().to_string();
        assert!(help.contains("else gpt-6-luna"), "{help}");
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
            assert_eq!(
                (cli.model.model.as_deref(), cli.verbose),
                (Some("x"), true),
                "{args:?}"
            );
        }
    }
}
