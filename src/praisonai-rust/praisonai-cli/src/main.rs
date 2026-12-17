//! PraisonAI CLI - Command-line interface for PraisonAI
//!
//! # Commands
//!
//! - `praisonai chat` - Interactive chat session
//! - `praisonai run <file>` - Run a workflow from YAML file
//! - `praisonai "prompt"` - Single-shot prompt execution
//! - `praisonai --version` - Show version

mod commands;

use std::{num::NonZeroU64, time::Duration};

use anyhow::Result;
use clap::{Parser, Subcommand};
use praisonai::jobs::{JobListOptions, JobStatus, JobSubmitRequest, JobsClient};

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
    #[arg(trailing_var_arg = true)]
    prompt: Vec<String>,

    /// Model to use (e.g., gpt-6-luna, claude-3-sonnet)
    #[arg(short, long, default_value = "gpt-6-luna")]
    model: String,

    /// Enable verbose output
    #[arg(short, long)]
    verbose: bool,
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
        /// Model to use
        #[arg(short, long, default_value = "gpt-6-luna")]
        model: String,

        /// System instructions
        #[arg(short, long)]
        instructions: Option<String>,
    },

    /// Run a workflow from YAML file
    Run {
        /// Path to the YAML workflow file
        file: String,

        /// Enable verbose output
        #[arg(short, long)]
        verbose: bool,
    },

    /// Execute a single prompt
    Prompt {
        /// The prompt to execute
        text: String,

        /// Model to use
        #[arg(short, long, default_value = "gpt-6-luna")]
        model: String,
    },
}

#[derive(Subcommand)]
enum JobAction {
    /// Submit a run using a JSON request body
    Submit {
        /// Path to the JSON request body
        request: std::path::PathBuf,
        /// Optional Idempotency-Key header
        #[arg(long)]
        idempotency_key: Option<String>,
    },
    /// List runs
    List {
        /// Filter by queued, running, succeeded, failed, or cancelled
        #[arg(long)]
        status: Option<String>,
        /// Filter by session ID
        #[arg(long)]
        session_id: Option<String>,
        /// One-based page number
        #[arg(long)]
        page: Option<u64>,
        /// Number of runs per page
        #[arg(long)]
        page_size: Option<u64>,
    },
    /// Get the status of a run
    Status { job_id: String },
    /// Wait for a run to succeed, fail, or be cancelled
    Wait {
        job_id: String,
        /// Total local wait, including HTTP requests and polling delays
        #[arg(long, value_name = "SECONDS", default_value = "60")]
        timeout: NonZeroU64,
    },
    /// Get the result of a completed run
    Result { job_id: String },
    /// Cancel a pending or running job
    Cancel { job_id: String },
}

async fn run_jobs(
    base_url: &str,
    request_timeout: Option<NonZeroU64>,
    action: JobAction,
) -> Result<()> {
    let key = std::env::var("PRAISONAI_JOBS_API_KEY").ok();
    let client = match request_timeout {
        Some(seconds) => JobsClient::with_request_timeout(
            base_url,
            key.as_deref(),
            Duration::from_secs(seconds.get()),
        ),
        None => JobsClient::new(base_url, key.as_deref()),
    }?;
    let output = match action {
        JobAction::Submit {
            request,
            idempotency_key,
        } => {
            let body: JobSubmitRequest = serde_json::from_slice(&tokio::fs::read(request).await?)?;
            serde_json::to_value(client.submit(&body, idempotency_key.as_deref()).await?)?
        }
        JobAction::List {
            status,
            session_id,
            page,
            page_size,
        } => {
            let status = status
                .map(|value| serde_json::from_value(value.into()))
                .transpose()?;
            let options = JobListOptions {
                status,
                session_id,
                page,
                page_size,
            };
            serde_json::to_value(client.list(&options).await?)?
        }
        JobAction::Status { job_id } => serde_json::to_value(client.status(&job_id).await?)?,
        JobAction::Wait { job_id, timeout } => {
            let status = client
                .wait(&job_id, Duration::from_secs(timeout.get()))
                .await?
                .ok_or_else(|| anyhow::anyhow!("Timed out waiting for job {job_id}"))?;
            println!("{}", serde_json::to_string_pretty(&status)?);
            anyhow::ensure!(
                status.status == JobStatus::Succeeded,
                "Job {job_id} ended with status {:?}",
                status.status
            );
            return Ok(());
        }
        JobAction::Result { job_id } => serde_json::to_value(client.result(&job_id).await?)?,
        JobAction::Cancel { job_id } => serde_json::to_value(client.cancel(&job_id).await?)?,
    };
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::INFO.into()),
        )
        .init();

    let cli = Cli::parse();

    match cli.command {
        Some(Commands::Jobs {
            base_url,
            request_timeout,
            action,
        }) => run_jobs(&base_url, request_timeout, action).await,
        Some(Commands::Chat {
            model,
            instructions,
        }) => commands::chat::run(model, instructions).await,
        Some(Commands::Run { file, verbose }) => commands::run::run(file, verbose).await,
        Some(Commands::Prompt { text, model }) => commands::prompt::run(text, model).await,
        None => {
            // If no subcommand but prompt provided, run single-shot
            if !cli.prompt.is_empty() {
                let text = cli.prompt.join(" ");
                commands::prompt::run(text, cli.model).await
            } else {
                // No command and no prompt - show help
                println!("PraisonAI - High-performance agentic AI framework\n");
                println!("Usage:");
                println!("  praisonai chat              Start interactive chat");
                println!("  praisonai run <file>        Run workflow from YAML");
                println!("  praisonai jobs --help       Manage remote jobs");
                println!("  praisonai \"<prompt>\"        Single-shot prompt");
                println!("\nOptions:");
                println!("  -m, --model <MODEL>         Model to use [default: gpt-6-luna]");
                println!("  -v, --verbose               Enable verbose output");
                println!("  -h, --help                  Show help");
                println!("  -V, --version               Show version");
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_default_models_are_gpt6_luna() {
        let root = Cli::parse_from(["praisonai-rust"]);
        assert_eq!(root.model, "gpt-6-luna");

        let chat = Cli::parse_from(["praisonai-rust", "chat"]);
        match chat.command {
            Some(Commands::Chat { model, .. }) => assert_eq!(model, "gpt-6-luna"),
            _ => panic!("expected Chat subcommand"),
        }

        let prompt = Cli::parse_from(["praisonai-rust", "prompt", "hello"]);
        match prompt.command {
            Some(Commands::Prompt { model, .. }) => assert_eq!(model, "gpt-6-luna"),
            _ => panic!("expected Prompt subcommand"),
        }
    }
}
