//! Multi-agent workflow example
//!
//! Run with: cargo run --example multi_agent

use praisonai::{Agent, AgentTeam, Process};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Create specialized agents
    let researcher = Agent::new()
        .name("researcher")
        .instructions("You are a research specialist. Find and summarize information.")
        .model("gpt-6-luna")
        .build()?;

    let writer = Agent::new()
        .name("writer")
        .instructions("You are a skilled writer. Take research and create engaging content.")
        .model("gpt-6-luna")
        .build()?;

    let editor = Agent::new()
        .name("editor")
        .instructions("You are an editor. Review and polish the content for clarity.")
        .model("gpt-6-luna")
        .build()?;

    // Create a team with sequential process
    let team = AgentTeam::new()
        .agent(researcher)
        .agent(writer)
        .agent(editor)
        .process(Process::Sequential)
        .verbose(true)
        .build();

    println!("Team created with {} agents", team.len());
    println!("Process: Sequential (researcher -> writer -> editor)");

    if std::env::var("OPENAI_API_KEY").is_err() {
        println!("\nSet OPENAI_API_KEY to run it.");
        return Ok(());
    }
    // `start` returns only the final output. `execute` also returns what each
    // agent did, even if a later one failed.
    let run = team
        .execute("Write a blog post about Rust programming")
        .await;
    for step in &run.context.results {
        println!("{}: {} characters", step.agent, step.output.len());
    }
    println!("\nFinal output:\n{}", run.outcome?);

    Ok(())
}
