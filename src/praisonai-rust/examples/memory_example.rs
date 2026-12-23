//! Memory configuration example
//!
//! The conversation is kept in the process. See `Session` to keep it on disk.
//!
//! Run with: cargo run -p praisonai --example memory_example

use praisonai::{Agent, MemoryConfig};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Create memory config with custom settings
    let memory_config = MemoryConfig::new()
        .provider("memory") // Use in-memory provider
        .max_messages(50); // Keep last 50 messages

    println!("Memory Config:");
    println!("  - Short-term: {}", memory_config.use_short_term);
    println!("  - Long-term: {}", memory_config.use_long_term);
    println!("  - Provider: {}", memory_config.provider);
    println!("  - Max messages: {}", memory_config.max_messages);

    // Create agent with memory config
    let agent = Agent::new()
        .name("memory-agent")
        .instructions("You are a helpful assistant that remembers our conversation.")
        .model("gpt-6-luna")
        .memory_config(memory_config)
        .build()?;

    println!("\nAgent created: {}", agent.name());

    if std::env::var("OPENAI_API_KEY").is_err() {
        println!("Set OPENAI_API_KEY to see the agent use its memory");
        return Ok(());
    }

    agent.chat("My name is Alice.").await?;
    println!("Answer: {}", agent.chat("What is my name?").await?);
    println!("Messages kept: {}", agent.history().await?.len());

    agent.clear_memory().await?;
    println!("Messages after clearing: {}", agent.history().await?.len());

    Ok(())
}
