//! Single-shot prompt command

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use praisonai::{Agent, ImageInput, LlmConfig, OutputSchema};

use super::{ask_about, Show};

/// Run a single prompt. With a schema, the answer is JSON that matches it.
pub async fn run(
    text: String,
    config: LlmConfig,
    output_schema: Option<PathBuf>,
    images: Vec<String>,
    verbose: bool,
) -> Result<()> {
    anyhow::ensure!(!text.trim().is_empty(), "the prompt is empty");
    let mut agent = Agent::new()
        .name("assistant")
        .instructions("You are a helpful AI assistant. Be concise and direct.")
        .llm_config(config)
        .memory(false); // No memory needed for single-shot
    if let Some(file) = &output_schema {
        agent = agent.output_schema(read_schema(file)?);
    }
    let agent = agent.build()?;
    let mut loaded = Vec::with_capacity(images.len());
    for image in &images {
        loaded.push(ImageInput::load(image).await?);
    }
    ask_about(&agent, &text, loaded, Show::Stream, verbose).await?;
    Ok(())
}

fn read_schema(file: &Path) -> Result<OutputSchema> {
    let text = std::fs::read_to_string(file)
        .with_context(|| format!("cannot read the output schema {}", file.display()))?;
    let schema = serde_json::from_str(&text)
        .with_context(|| format!("the output schema {} is not JSON", file.display()))?;
    Ok(OutputSchema::new("answer", schema))
}
