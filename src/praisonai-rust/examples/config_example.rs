//! Configuration options example
//!
//! Shows the settings an agent uses. Builds the agent without calling a model.
//!
//! Run with: cargo run -p praisonai --example config_example

use std::time::Duration;

use praisonai::{Agent, LlmConfig, MemoryConfig};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let agent = Agent::new()
        .name("configured-agent")
        .instructions("You are a configured assistant.")
        // The model and how to reach it
        .llm_config(
            LlmConfig::new("gpt-6-luna")
                .temperature(0.5)
                .max_tokens(1000)
                .timeout(Duration::from_secs(60))
                .max_retries(3),
        )
        // One run
        .max_iterations(3)
        .max_parallel_tools(2)
        .tool_timeout(Duration::from_secs(20))
        // `execute_stream` gets each reply in one piece
        .stream(false)
        // The conversation
        .memory_config(MemoryConfig::new().max_messages(20))
        .build()?;

    println!("Name: {}", agent.name());
    println!("Model: {}", agent.model());
    println!("Agent ID: {}", agent.id());

    // Settings that cannot work are refused here, not at the first model call.
    let error = Agent::new().max_iterations(0).build().unwrap_err();
    println!("Refused: {error}");

    Ok(())
}
