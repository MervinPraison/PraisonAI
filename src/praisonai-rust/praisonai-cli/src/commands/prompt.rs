//! Single-shot prompt command

use anyhow::Result;
use praisonai::Agent;

use super::{ask, Show};

/// Run a single prompt
pub async fn run(text: String, model: String, verbose: bool) -> Result<()> {
    anyhow::ensure!(!text.trim().is_empty(), "the prompt is empty");
    let agent = Agent::new()
        .name("assistant")
        .instructions("You are a helpful AI assistant. Be concise and direct.")
        .model(model)
        .memory(false) // No memory needed for single-shot
        .build()?;
    ask(&agent, &text, Show::Stream, verbose).await?;
    Ok(())
}
