//! Agent with tools example
//!
//! Run with: cargo run -p praisonai --example with_tools
//! With OPENAI_API_KEY set, the agent also answers a question with the tools.

use praisonai::{tool, Agent, Tool};

// Define a tool using the #[tool] macro
#[tool(description = "Get the current weather for a location")]
async fn get_weather(location: String) -> String {
    // In a real app, this would call a weather API
    format!("The weather in {} is sunny, 72°F", location)
}

// Another tool
#[tool(description = "Calculate the sum of two numbers")]
async fn add_numbers(a: i32, b: i32) -> i32 {
    a + b
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Create tools
    let weather_tool = GetWeatherTool::new();
    let add_tool = AddNumbersTool::new();

    println!(
        "Tool: {} - {}",
        weather_tool.name(),
        weather_tool.description()
    );
    println!("Tool: {} - {}", add_tool.name(), add_tool.description());

    // Create an agent with tools
    let agent = Agent::new()
        .name("tool-agent")
        .instructions("You are a helpful assistant with access to tools.")
        .model("gpt-6-luna")
        .tool(weather_tool)
        .tool(add_tool)
        .build()?;

    println!("\nAgent created with {} tools", agent.tool_count().await);

    // Test tool execution directly
    let result = get_weather("San Francisco".to_string()).await;
    println!("Direct tool call: {}", result);

    let sum = add_numbers(5, 3).await;
    println!("Direct add call: {}", sum);

    if std::env::var("OPENAI_API_KEY").is_ok() {
        let run = agent
            .execute("What is the weather in Paris, and what is 19 + 23?")
            .await?;
        for call in &run.tool_calls {
            println!("Called {} with {}", call.result.name, call.arguments);
        }
        println!("Answer: {}", run.content);
    } else {
        println!("\nSet OPENAI_API_KEY to let the agent use the tools");
    }

    Ok(())
}
