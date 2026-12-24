//! An agent on OpenAI's Responses API, over the wire and through the public API.
//!
//! - `turns`: what is sent and stored when all goes well
//! - `replies`: what is made of a reply, whole or streamed
//! - `faults`: broken servers, replies and tools
//! - `structured`: answers that must match a JSON schema
//! - `switching`: a conversation that moves between providers
//! - `example`: the check that a person runs against OpenAI itself
//!
//! Single cases of what is read and written are unit tests, in `src/llm/responses`,
//! `src/llm/noted.rs` and `src/llm/route.rs`. What is the same for every model API
//! is in `engine_contract`.
//!
//! Every request to the mock is also checked against the rules of its API, see
//! [`server::Mock`].

#[path = "support/mod.rs"]
mod support;

#[path = "openai_responses/server.rs"]
mod server;

#[path = "openai_responses/example.rs"]
mod example;
#[path = "openai_responses/faults.rs"]
mod faults;
#[path = "openai_responses/replies.rs"]
mod replies;
#[path = "openai_responses/structured.rs"]
mod structured;
#[path = "openai_responses/switching.rs"]
mod switching;
#[path = "openai_responses/turns.rs"]
mod turns;

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use praisonai::{
    async_trait, Agent, AgentBuilder, AgentEvent, LlmConfig, LlmErrorKind, OpenAiResponsesProvider,
    Result, RunOutput, Tool,
};
use serde_json::{json, Value};

const INSTRUCTIONS: &str = "Be brief";
const MODEL: &str = "gpt-6-sol";
/// Arguments of the tool, as the model writes them.
const X: &str = r#"{"query":"x"}"#;
/// What the tool answers, as the model gets it.
const FOUND: &str = "\"found it\"";

/// Whether the agent streams. Nothing but delivery may depend on it.
const MODES: [bool; 2] = [false, true];

fn llm(base_url: &str) -> LlmConfig {
    LlmConfig::new(MODEL)
        .api_key("sk-local-fake")
        .base_url(base_url)
        .timeout(Duration::from_secs(20))
        .stream_idle_timeout(Duration::from_secs(20))
        .max_retries(0)
}

fn with_llm(config: LlmConfig) -> AgentBuilder {
    Agent::new()
        .instructions(INSTRUCTIONS)
        .llm_provider(Arc::new(OpenAiResponsesProvider::new(config)))
}

fn agent(server: &server::Mock) -> AgentBuilder {
    with_llm(llm(&server.base_url))
}

/// Run one turn.
async fn turn(agent: &Agent, streams: bool, prompt: &str) -> Result<RunOutput> {
    if streams {
        return watch(agent, prompt).await.1;
    }
    agent.execute(prompt).await
}

/// All events of a turn in short form, and how it ended.
async fn watch(agent: &Agent, prompt: &str) -> (Vec<String>, Result<RunOutput>) {
    let mut events = agent.execute_stream(prompt);
    let mut seen: Vec<String> = Vec::new();
    let mut end = None;
    while let Some(event) = events.next().await {
        assert!(end.is_none(), "an event after the end: {event:?}");
        match event {
            // Where a text is split says nothing.
            Ok(AgentEvent::TextDelta(delta)) => match seen.last_mut() {
                Some(last) if last.starts_with("text ") => last.push_str(&delta),
                _ => seen.push(format!("text {delta}")),
            },
            Ok(AgentEvent::ToolStarted { id, .. }) => seen.push(format!("started {id}")),
            Ok(AgentEvent::ToolFinished(record)) => seen.push(format!("finished {}", record.id)),
            Ok(AgentEvent::Completed(output)) => end = Some(Ok(output)),
            Ok(_) => {}
            Err(error) => end = Some(Err(error)),
        }
    }
    let end = end.expect("a stream ends with Completed or an error");
    (seen, end)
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
    fn runs(&self) -> usize {
        self.calls.lock().unwrap().len()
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
