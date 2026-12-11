//! PraisonAI CLI - Command-line interface for PraisonAI
//!
//! # Commands
//!
//! - `praisonai chat` - Interactive chat session
//! - `praisonai run <file>` - Run a workflow from YAML file
//! - `praisonai "prompt"` - Single-shot prompt execution
//! - `praisonai --version` - Show version

mod commands;

use anyhow::Result;
use clap::{Parser, Subcommand};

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
