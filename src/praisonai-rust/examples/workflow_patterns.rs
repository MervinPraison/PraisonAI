//! Workflow patterns example. Uses a mock model, so it needs no API key.
//!
//! Run with: cargo run -p praisonai --example workflow_patterns

use std::sync::Arc;

use praisonai::workflows::FlowStep;
use praisonai::{
    Agent, AgentFlow, AgentTeam, Handoff, Loop, MockLlmProvider, Process, Repeat, Route, ToolCall,
    WorkflowContext,
};

/// An agent whose model gives these replies. Use `.model("...")` instead of
/// `.llm_provider(...)` for a real one.
fn agent(name: &str, replies: &[&str]) -> praisonai::Result<Agent> {
    let llm = MockLlmProvider::new();
    for reply in replies {
        llm.add_response(*reply);
    }
    Agent::new().name(name).llm_provider(Arc::new(llm)).build()
}

/// An agent whose model first calls this tool with a task, then answers.
fn delegating_agent(name: &str, tool: &str, task: &str, answer: &str) -> praisonai::Result<Agent> {
    let llm = MockLlmProvider::new();
    let arguments = format!(r#"{{"task": "{task}"}}"#);
    llm.add_tool_calls(vec![ToolCall::new("call_1", tool, arguments)]);
    llm.add_response("");
    llm.add_response(answer);
    Agent::new().name(name).llm_provider(Arc::new(llm)).build()
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    println!("1. Sequential: each agent gets the task and the previous output");
    let team = AgentTeam::new()
        .agent(agent("analyst", &["Sales grew 5%"])?)
        .agent(agent("summarizer", &["Growth is steady"])?)
        .process(Process::Sequential)
        .build();
    let mut context = WorkflowContext::new();
    context.set("topic", "sales");
    let run = team.execute_with("Analyze {{topic}}", context).await;
    for step in &run.context.results {
        println!("   {}: {}", step.agent, step.output);
    }
    println!("   Result: {}", run.outcome?);

    println!("\n2. Parallel: all agents get the task at the same time");
    let team = AgentTeam::new()
        .agent(agent("optimist", &["It will work"])?)
        .agent(agent("pessimist", &["It will not"])?)
        .process(Process::Parallel)
        .build();
    println!("{}", team.start("Will it work?").await?);

    println!("\n3. Hierarchical: a manager delegates to the agents");
    let manager = delegating_agent(
        "manager",
        "delegate_to_researcher",
        "Find facts about Rust",
        "Report: Rust is memory safe",
    )?;
    let team = AgentTeam::new()
        .agent(agent("researcher", &["Rust is memory safe"])?)
        .process(Process::Hierarchical)
        .manager(manager)
        .build();
    println!("   {}", team.start("Write a report about Rust").await?);

    println!("\n4. Flow: route, repeat and loop");
    let flow = AgentFlow::new()
        .step(FlowStep::Route(Route {
            condition: Box::new(|input| input.contains("urgent")),
            if_true: Arc::new(agent("urgent", &["Handled at once"])?),
            if_false: Some(Arc::new(agent("normal", &["Queued"])?)),
        }))
        .step(FlowStep::Repeat(Repeat {
            agent: Arc::new(agent("polisher", &["Draft 1", "Draft 2"])?),
            times: 2,
        }))
        .step(FlowStep::Loop(Loop {
            agent: Arc::new(agent("translator", &["Hallo", "Bonjour"])?),
            items: vec!["German".to_string(), "French".to_string()],
        }));
    println!("{}", flow.run("An urgent request").await?);

    println!("\n5. Handoff: an agent passes a task to another one");
    let triage = Arc::new(delegating_agent(
        "triage",
        "transfer_to_billing",
        "Refund order 7",
        "Your refund is on its way",
    )?);
    let billing = Arc::new(agent("billing", &["Refunded"])?);
    let handoff = Handoff::new("billing").bind(billing)?;
    triage.add_tool(handoff.to_tool(&triage)?).await;
    println!("   {}", triage.chat("I want my money back").await?);

    Ok(())
}
