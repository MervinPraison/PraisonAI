//! Single-shot prompt command

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use praisonai::{Agent, OutputSchema};

use super::{ask, Show};

/// Run a single prompt. With a schema, the answer is JSON that matches it.
pub async fn run(
    text: String,
    model: String,
    output_schema: Option<PathBuf>,
    verbose: bool,
) -> Result<()> {
    anyhow::ensure!(!text.trim().is_empty(), "the prompt is empty");
    let mut agent = Agent::new()
        .name("assistant")
        .instructions("You are a helpful AI assistant. Be concise and direct.")
        .model(model)
        .memory(false); // No memory needed for single-shot
    if let Some(file) = &output_schema {
        agent = agent.output_schema(read_schema(file)?);
    }
    let agent = agent.build()?;
    ask(&agent, &text, Show::Stream, verbose).await?;
    Ok(())
}

fn read_schema(file: &Path) -> Result<OutputSchema> {
    let text = std::fs::read_to_string(file)
        .with_context(|| format!("cannot read the output schema {}", file.display()))?;
    let schema = serde_json::from_str(&text)
        .with_context(|| format!("the output schema {} is not JSON", file.display()))?;
    Ok(OutputSchema::new("answer", schema))
}
