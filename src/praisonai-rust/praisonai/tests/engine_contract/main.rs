//! What an agent run promises, checked over the wire through the public API.
//!
//! The counterpart of the Python SDK's `tests/unit/contract`: the same promises,
//! so that both engines can be held to one behaviour. As there, each promise is
//! checked in every way of running an agent, see [`Mode`].
//!
//! - `turns`: what is sent and stored when all goes well
//! - `faults`: broken servers, replies and tools
//! - `cancelling`: a dropped run leaves nothing behind
//! - `concurrency`: many runs, many runtimes
//! - `safeguards`: one bad part does not spoil the rest
//! - `structured`: answers that must match a JSON schema
//! - `orchestration`: teams, flows and sessions on top
//! - `anthropic`: the tool loop over Anthropic's Messages API

#[path = "../support/mod.rs"]
mod support;

mod anthropic;
mod cancelling;
mod concurrency;
mod faults;
mod orchestration;
mod safeguards;
mod structured;
mod turns;

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use praisonai::{
    async_trait, Agent, AgentBuilder, AgentEvent, LlmConfig, LlmErrorKind, OpenAiProvider, Result,
    RunOutput, Tool,
};
use serde_json::{json, Value};

use support::Server;

const INSTRUCTIONS: &str = "Be brief";

/// The ways to run an agent. They must not differ in anything but delivery.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Execute,
    Stream,
}

const MODES: [Mode; 2] = [Mode::Execute, Mode::Stream];

/// Client settings for tests: patient enough for a busy machine, no retries.
fn llm(server: &Server) -> LlmConfig {
    LlmConfig::new("gpt-4o-mini")
        .api_key("sk-local-fake")
        .base_url(&server.base_url)
        .timeout(Duration::from_secs(20))
        .stream_idle_timeout(Duration::from_secs(20))
        .max_retries(0)
}

fn with_llm(config: LlmConfig) -> AgentBuilder {
    Agent::new()
        .instructions(INSTRUCTIONS)
        .llm_provider(Arc::new(OpenAiProvider::new(config)))
}

fn agent(server: &Server) -> AgentBuilder {
    with_llm(llm(server))
}

/// Run one turn. A stream is also checked against its own promises.
async fn turn(agent: &Agent, mode: Mode, prompt: &str) -> Result<RunOutput> {
    match mode {
        Mode::Execute => agent.execute(prompt).await,
        Mode::Stream => streamed(agent, prompt).await.1,
    }
}

/// All text that was streamed, and how the stream ended.
async fn streamed(agent: &Agent, prompt: &str) -> (String, Result<RunOutput>) {
    let mut events = agent.execute_stream(prompt);
    let mut text = String::new();
    let mut end = None;
    let mut finished = Vec::new();
    while let Some(event) = events.next().await {
        assert!(end.is_none(), "an event after the end: {event:?}");
        match event {
            Ok(AgentEvent::TextDelta(delta)) => text.push_str(&delta),
            Ok(AgentEvent::ToolFinished(record)) => finished.push(record.id),
            Ok(AgentEvent::Completed(output)) => end = Some(Ok(output)),
            Ok(_) => {}
            Err(error) => end = Some(Err(error)),
        }
    }
    let end = end.expect("a stream ends with Completed or an error");
    if let Ok(output) = &end {
        assert!(text.ends_with(&output.content), "{text:?}, {output:?}");
        let mut recorded: Vec<_> = output.tool_calls.iter().map(|c| c.id.clone()).collect();
        recorded.sort_unstable();
        finished.sort_unstable();
        assert_eq!(finished, recorded, "one ToolFinished per recorded call");
    }
    (text, end)
}

fn kind(result: Result<RunOutput>) -> LlmErrorKind {
    let error = result.expect_err("the run should fail");
    let failure = error.llm_failure();
    failure.unwrap_or_else(|| panic!("not typed: {error}")).kind
}

type Work = Pin<Box<dyn Future<Output = Result<Value>> + Send>>;

/// A tool made of a closure, which remembers what it was called with.
struct TestTool {
    name: &'static str,
    calls: Mutex<Vec<Value>>,
    work: Box<dyn Fn(Value) -> Work + Send + Sync>,
}

impl TestTool {
    fn calls(&self) -> Vec<Value> {
        self.calls.lock().unwrap().clone()
    }
}

fn tool<F>(name: &'static str, work: impl Fn(Value) -> F + Send + Sync + 'static) -> Arc<TestTool>
where
    F: Future<Output = Result<Value>> + Send + 'static,
{
    Arc::new(TestTool {
        name,
        calls: Mutex::default(),
        work: Box::new(move |arguments| Box::pin(work(arguments))),
    })
}

/// The tool of the Python contract.
fn lookup() -> Arc<TestTool> {
    tool("lookup", |_| async { Ok(json!("found it")) })
}

#[async_trait]
impl Tool for TestTool {
    fn name(&self) -> &str {
        self.name
    }

    fn description(&self) -> &str {
        "Look something up"
    }

    fn parameters_schema(&self) -> Value {
        json!({"type": "object", "properties": {"query": {"type": "string"}}})
    }

    async fn execute(&self, arguments: Value) -> Result<Value> {
        self.calls.lock().unwrap().push(arguments.clone());
        (self.work)(arguments).await
    }
}
