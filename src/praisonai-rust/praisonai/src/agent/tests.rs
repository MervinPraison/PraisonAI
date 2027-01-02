use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, Weak};
use std::time::Duration;

use futures::StreamExt;
use serde_json::{json, Value};
use tokio::sync::{Barrier, Notify, Semaphore};

use super::*;
use crate::error::{Error, LlmErrorKind};
use crate::llm::{
    LlmEvent, LlmEventStream, LlmProvider, LlmResponse, MockLlmProvider, Role, ToolCall, Usage,
};
use crate::memory::{Memory, MemoryAdapter};
use crate::tools::{FunctionTool, ToolDefinition};
use crate::MemoryConfig;

#[test]
fn test_agent_builder() {
    let agent = Agent::new()
        .name("test")
        .instructions("Be helpful")
        .build()
        .unwrap();

    assert_eq!(agent.name(), "test");
    assert_eq!(agent.instructions(), "Be helpful");
}

#[tokio::test]
async fn chat_uses_the_injected_provider() {
    let provider = Arc::new(crate::llm::MockLlmProvider::with_response("hello"));
    let agent = Agent::new().llm_provider(provider.clone()).build().unwrap();

    assert_eq!(agent.chat("hi").await.unwrap(), "hello");
    assert_eq!(agent.model(), "mock-model");
    assert_eq!(provider.requests().len(), 1);
}

#[test]
fn test_default_agent() {
    let agent = Agent::default();
    assert!(!agent.id().is_empty());
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Plays back scripted replies, streaming the text word by word.
#[derive(Default)]
struct Script {
    replies: Mutex<VecDeque<LlmResponse>>,
    requests: Mutex<Vec<Vec<Message>>>,
    streamed: AtomicUsize,
    /// End streams without `Completed`.
    cut: bool,
}

impl Script {
    fn new(replies: impl IntoIterator<Item = LlmResponse>) -> Arc<Self> {
        Arc::new(Self {
            replies: Mutex::new(replies.into_iter().collect()),
            ..Default::default()
        })
    }

    fn next(&self, messages: &[Message]) -> Result<LlmResponse> {
        self.requests.lock().unwrap().push(messages.to_vec());
        let reply = self.replies.lock().unwrap().pop_front();
        reply.ok_or_else(|| Error::llm("script ended"))
    }

    fn request(&self, index: usize) -> Vec<Message> {
        self.requests.lock().unwrap()[index].clone()
    }
}

#[async_trait::async_trait]
impl LlmProvider for Script {
    async fn chat(&self, m: &[Message], _: Option<&[ToolDefinition]>) -> Result<LlmResponse> {
        self.next(m)
    }

    async fn chat_stream(
        &self,
        _: &[Message],
        _: Option<&[ToolDefinition]>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
        Err(Error::unsupported("not used by the loop"))
    }

    async fn chat_events(
        &self,
        m: &[Message],
        _: Option<&[ToolDefinition]>,
    ) -> Result<LlmEventStream> {
        self.streamed.fetch_add(1, Ordering::SeqCst);
        let reply = self.next(m)?;
        let mut events: Vec<_> = reply
            .content
            .split_inclusive(' ')
            .map(|word| Ok(LlmEvent::TextDelta(word.to_string())))
            .collect();
        if !self.cut {
            events.push(Ok(LlmEvent::Completed(reply)));
        }
        Ok(Box::pin(futures::stream::iter(events)))
    }

    fn model(&self) -> &str {
        "script"
    }
}

fn reply(content: &str, finish_reason: &str, calls: Vec<ToolCall>) -> LlmResponse {
    LlmResponse {
        content: content.to_string(),
        tool_calls: calls,
        finish_reason: Some(finish_reason.to_string()),
        usage: Some(Usage {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
        }),
        ..Default::default()
    }
}

fn text(content: &str) -> LlmResponse {
    reply(content, "stop", vec![])
}

fn calls(calls: &[(&str, &str, &str)]) -> LlmResponse {
    let calls = calls
        .iter()
        .map(|(id, name, arguments)| ToolCall::new(*id, *name, *arguments))
        .collect();
    reply("", "tool_calls", calls)
}

fn tool<F, Fut>(name: &str, func: F) -> impl Tool + 'static
where
    F: Fn(Value) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<Value>> + Send + 'static,
{
    FunctionTool::new(name, "test tool", json!({"type": "object"}), func)
}

/// Echoes its arguments and counts its runs.
fn echo(runs: &Arc<AtomicUsize>) -> impl Tool + 'static {
    let runs = runs.clone();
    tool("echo", move |args| {
        runs.fetch_add(1, Ordering::SeqCst);
        async move { Ok(args) }
    })
}

fn agent(provider: &Arc<Script>) -> AgentBuilder {
    Agent::new().llm_provider(provider.clone())
}

/// The tool messages at the end of a request, as `(id, content)`.
fn tool_messages(request: &[Message]) -> Vec<(String, String)> {
    request
        .iter()
        .filter(|m| m.role == Role::Tool)
        .map(|m| (m.tool_call_id.clone().unwrap(), m.content.clone()))
        .collect()
}

fn roles(messages: &[Message]) -> Vec<Role> {
    messages.iter().map(|m| m.role).collect()
}

async fn eventually(condition: impl Fn() -> bool) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !condition() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("condition was not met in time");
}

// ---------------------------------------------------------------------------
// Result object
// ---------------------------------------------------------------------------

#[tokio::test]
async fn execute_reports_usage_iterations_and_tool_calls() {
    let runs = Arc::new(AtomicUsize::new(0));
    let provider = Script::new([calls(&[("a", "echo", r#"{"x":1}"#)]), text("done")]);
    let agent = agent(&provider).tool(echo(&runs)).build().unwrap();

    let output = agent.execute("go").await.unwrap();

    assert_eq!(output.content, "done");
    assert_eq!(output.finish_reason.as_deref(), Some("stop"));
    assert_eq!(output.iterations, 2);
    assert_eq!(output.usage.unwrap().total_tokens, 30);
    assert_eq!(output.tool_calls.len(), 1);
    assert_eq!(output.tool_calls[0].arguments, json!({"x": 1}));
    assert_eq!(output.tool_calls[0].result.value, json!({"x": 1}));
}

#[tokio::test]
async fn a_truncated_answer_is_visible() {
    let provider = Script::new([reply("half an ans", "length", vec![])]);
    let output = agent(&provider).build().unwrap().execute("go").await;
    assert_eq!(output.unwrap().finish_reason.as_deref(), Some("length"));
}

#[tokio::test]
async fn unreported_usage_is_not_shown_as_zero() {
    let mut answer = text("x");
    answer.usage = None;
    let agent = agent(&Script::new([answer])).build().unwrap();
    assert!(agent.execute("go").await.unwrap().usage.is_none());
}

#[tokio::test]
async fn max_iterations_error_keeps_what_was_done() {
    let runs = Arc::new(AtomicUsize::new(0));
    let provider = Script::new([
        calls(&[("a", "echo", "{}")]),
        calls(&[("b", "echo", "{}")]),
        text("never reached"),
    ]);
    let agent = agent(&provider)
        .tool(echo(&runs))
        .max_iterations(2)
        .build()
        .unwrap();

    let error = agent.chat("go").await.unwrap_err();

    assert_eq!(
        error.to_string(),
        "Agent error: Max iterations (2) exceeded (tools had already run)"
    );
    let error = error.with_context("team");
    let partial = error.partial_run().unwrap();
    assert_eq!(partial.tool_calls.len(), 2);
    assert_eq!(partial.usage.as_ref().unwrap().total_tokens, 30);
    assert!(agent.history().await.unwrap().is_empty());
}

// ---------------------------------------------------------------------------
// Tool calls
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unusable_arguments_do_not_run_the_tool_and_are_reported() {
    for bad in [r#"{"path": "/tm"#, "[1]", "null", "\"é\"", "not json"] {
        let runs = Arc::new(AtomicUsize::new(0));
        let provider = Script::new([calls(&[("a", "echo", bad)]), text("ok")]);
        let agent = agent(&provider).tool(echo(&runs)).build().unwrap();

        let output = agent.execute("go").await.unwrap();

        assert_eq!(runs.load(Ordering::SeqCst), 0, "ran with {bad}");
        assert!(!output.tool_calls[0].result.success);
        assert_eq!(output.tool_calls[0].arguments, json!(bad));
        let sent = provider.request(1);
        let (id, content) = tool_messages(&sent).remove(0);
        assert_eq!(id, "a");
        assert!(
            content.contains("JSON") && content.contains(bad),
            "{content}"
        );
        // What goes back to the provider is always valid JSON.
        let call = &sent[2].tool_calls.as_ref().unwrap()[0];
        assert_eq!(call.arguments(), "{}");
    }
}

#[tokio::test]
async fn empty_arguments_mean_no_arguments() {
    let runs = Arc::new(AtomicUsize::new(0));
    let provider = Script::new([calls(&[("a", "echo", "")]), text("ok")]);
    let agent = agent(&provider).tool(echo(&runs)).build().unwrap();
    let output = agent.execute("go").await.unwrap();
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    assert_eq!(output.tool_calls[0].result.value, json!({}));
}

#[tokio::test]
async fn tools_of_a_cut_reply_are_not_run() {
    let runs = Arc::new(AtomicUsize::new(0));
    let cut = reply("", "length", vec![ToolCall::new("a", "echo", "{}")]);
    let provider = Script::new([cut, text("ok")]);
    let agent = agent(&provider).tool(echo(&runs)).build().unwrap();

    assert_eq!(agent.chat("go").await.unwrap(), "ok");

    assert_eq!(runs.load(Ordering::SeqCst), 0);
    assert!(tool_messages(&provider.request(1))[0].1.contains("cut off"));
}

#[tokio::test]
async fn every_call_gets_one_answer_with_its_own_id() {
    let runs = Arc::new(AtomicUsize::new(0));
    let provider = Script::new([
        calls(&[
            ("a", "echo", r#"{"n":1}"#),
            ("a", "echo", r#"{"n":2}"#),
            ("", "echo", r#"{"n":3}"#),
            ("b", "missing", "{}"),
        ]),
        text("ok"),
    ]);
    let agent = agent(&provider).tool(echo(&runs)).build().unwrap();
    agent.chat("go").await.unwrap();

    let sent = provider.request(1);
    let asked: Vec<_> = sent[2]
        .tool_calls
        .as_ref()
        .unwrap()
        .iter()
        .map(|c| c.id.clone())
        .collect();
    let answers = tool_messages(&sent);
    let answered: Vec<_> = answers.iter().map(|(id, _)| id.clone()).collect();
    assert_eq!(asked, answered);
    let unique: std::collections::HashSet<_> = asked.iter().collect();
    assert_eq!(unique.len(), 4);
    assert!(!asked.contains(&String::new()));
    assert_eq!(answers[1].1, r#"{"n":2}"#);
    assert!(answers[3].1.contains("'missing'") && answers[3].1.contains("echo"));
}

#[tokio::test]
async fn tools_run_together_and_answer_in_call_order() {
    // Each tool waits for the other, so this only ends if both are running.
    let barrier = Arc::new(Barrier::new(2));
    let meet = tool("meet", move |args| {
        let barrier = barrier.clone();
        async move {
            barrier.wait().await;
            if args["n"] == 1 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            Ok(args["n"].clone())
        }
    });
    let provider = Script::new([
        calls(&[("a", "meet", r#"{"n":1}"#), ("b", "meet", r#"{"n":2}"#)]),
        text("ok"),
    ]);
    let agent = agent(&provider).tool(meet).build().unwrap();
    tokio::time::timeout(Duration::from_secs(5), agent.chat("go"))
        .await
        .expect("tools ran one after another")
        .unwrap();
    assert_eq!(
        tool_messages(&provider.request(1)),
        [("a".into(), "1".into()), ("b".into(), "2".into())]
    );
}

#[tokio::test]
async fn tool_concurrency_is_bounded() {
    for limit in [1, 2] {
        let running = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let (r, p) = (running.clone(), peak.clone());
        let busy = tool("busy", move |_| {
            let (r, p) = (r.clone(), p.clone());
            async move {
                p.fetch_max(r.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(5)).await;
                r.fetch_sub(1, Ordering::SeqCst);
                Ok(Value::Null)
            }
        });
        let provider = Script::new([
            calls(&[("a", "busy", ""), ("b", "busy", ""), ("c", "busy", "")]),
            text("ok"),
        ]);
        let agent = agent(&provider)
            .tool(busy)
            .max_parallel_tools(limit)
            .build()
            .unwrap();
        agent.chat("go").await.unwrap();
        assert_eq!(peak.load(Ordering::SeqCst), limit);
    }
}

#[tokio::test]
async fn slow_and_panicking_tools_become_tool_errors() {
    let slow = tool("slow", |_| async {
        futures::future::pending::<()>().await;
        Ok(Value::Null)
    });
    let broken = tool("broken", |_| async { panic!("boom {}", 1) });
    let provider = Script::new([
        calls(&[("a", "slow", "{}"), ("b", "broken", "{}")]),
        text("recovered"),
    ]);
    let agent = agent(&provider)
        .tool(slow)
        .tool(broken)
        .tool_timeout(Duration::from_millis(30))
        .build()
        .unwrap();

    assert_eq!(agent.chat("go").await.unwrap(), "recovered");

    let answers = tool_messages(&provider.request(1));
    assert!(answers[0].1.contains("timed out"), "{answers:?}");
    assert!(answers[1].1.contains("panicked: boom 1"), "{answers:?}");
}

/// Uses the agent it belongs to, as handoff-style tools do.
struct SelfTool {
    agent: Arc<Mutex<Weak<Agent>>>,
}

#[async_trait::async_trait]
impl Tool for SelfTool {
    fn name(&self) -> &str {
        "myself"
    }
    fn description(&self) -> &str {
        "asks its own agent"
    }
    fn parameters_schema(&self) -> Value {
        json!({"type": "object"})
    }
    async fn execute(&self, _: Value) -> Result<Value> {
        let agent = self.agent.lock().unwrap().upgrade().unwrap();
        agent
            .add_tool(tool("late", |_| async { Ok(json!(1)) }))
            .await;
        Ok(json!(agent.chat("inner").await?))
    }
}

#[tokio::test]
async fn a_tool_may_change_and_call_its_own_agent() {
    let slot = Arc::new(Mutex::new(Weak::new()));
    let provider = Script::new([
        calls(&[("a", "myself", "{}")]),
        text("inner answer"),
        calls(&[("b", "late", "{}")]),
        text("outer answer"),
    ]);
    let agent = agent(&provider)
        .tool(SelfTool {
            agent: slot.clone(),
        })
        .build()
        .unwrap();
    let agent = Arc::new(agent);
    *slot.lock().unwrap() = Arc::downgrade(&agent);

    let output = tokio::time::timeout(Duration::from_secs(5), agent.execute("outer"))
        .await
        .expect("deadlock")
        .unwrap();

    assert_eq!(output.content, "outer answer");
    assert!(output.tool_calls.iter().all(|c| c.result.success));
    let history = agent.history().await.unwrap();
    assert_eq!(history[0].content, "inner");
    assert_eq!(history[2].content, "outer");
}

// ---------------------------------------------------------------------------
// History
// ---------------------------------------------------------------------------

#[tokio::test]
async fn the_whole_turn_is_stored_and_replayed() {
    let runs = Arc::new(AtomicUsize::new(0));
    let provider = Script::new([calls(&[("a", "echo", "{}")]), text("first"), text("second")]);
    let agent = agent(&provider).tool(echo(&runs)).build().unwrap();
    agent.chat("one").await.unwrap();
    agent.chat("two").await.unwrap();

    use Role::*;
    let sent = provider.request(2);
    assert_eq!(
        roles(&sent),
        [System, User, Assistant, Tool, Assistant, User]
    );
    assert_eq!(sent[2].tool_calls.as_ref().unwrap()[0].id, "a");
    assert_eq!(sent[3].tool_call_id.as_deref(), Some("a"));
}

#[tokio::test]
async fn images_are_part_of_every_call_of_their_run_and_not_of_the_history() {
    let image = ImageInput::url("https://example.com/a.png").unwrap();
    let seen = |request: Vec<Message>| -> Vec<usize> {
        let users = request.iter().filter(|m| m.role == Role::User);
        users.map(|m| m.images.len()).collect()
    };
    for streamed in [false, true] {
        let runs = Arc::new(AtomicUsize::new(0));
        let provider = Script::new([calls(&[("a", "echo", "{}")]), text("a cat"), text("ok")]);
        let agent = agent(&provider).tool(echo(&runs)).build().unwrap();
        let images = [image.clone(), image.clone()];
        let answer = if streamed {
            let mut events = agent.execute_stream_with_images("What is this?", images);
            loop {
                if let AgentEvent::Completed(output) = events.next().await.unwrap().unwrap() {
                    break output.content;
                }
            }
        } else {
            let output = agent.execute_with_images("What is this?", images).await;
            output.unwrap().content
        };
        assert_eq!(answer, "a cat");
        assert_eq!(seen(provider.request(0)), [2]);
        assert_eq!(seen(provider.request(1)), [2], "after the tool call");

        let history = agent.history().await.unwrap();
        assert_eq!(history[0].content, "What is this?");
        assert!(history[0].images.is_empty());
        agent.chat("Thanks").await.unwrap();
        assert_eq!(seen(provider.request(2)), [0, 0]);
    }
}

#[tokio::test]
async fn an_empty_answer_is_not_stored_as_a_message() {
    // Providers reject empty messages, so it would break every later run.
    let runs = Arc::new(AtomicUsize::new(0));
    let empty = reply("", "stop", vec![]);
    let provider = Script::new([calls(&[("a", "echo", "{}")]), empty, text("second")]);
    let agent = agent(&provider).tool(echo(&runs)).build().unwrap();
    assert_eq!(agent.chat("one").await.unwrap(), "");
    agent.chat("two").await.unwrap();

    use Role::*;
    let sent = provider.request(2);
    assert_eq!(roles(&sent), [System, User, Assistant, Tool, User]);
}

#[tokio::test]
async fn an_invented_tool_name_is_sent_back_in_a_form_providers_accept() {
    let runs = Arc::new(AtomicUsize::new(0));
    let provider = Script::new([
        calls(&[("a", "multi_tool_use.parallel", "{}"), ("b", "echo", "{}")]),
        text("ok"),
    ]);
    let agent = agent(&provider).tool(echo(&runs)).build().unwrap();
    let output = agent.execute("go").await.unwrap();

    assert_eq!(output.tool_calls[0].result.name, "multi_tool_use.parallel");
    let sent = provider.request(1);
    let names: Vec<_> = sent[2]
        .tool_calls
        .iter()
        .flatten()
        .map(|c| c.name())
        .collect();
    assert_eq!(names, ["multi_tool_use_parallel", "echo"]);
}

#[tokio::test]
async fn a_failed_run_stores_nothing() {
    let provider = Arc::new(MockLlmProvider::new());
    provider.add_error(Error::llm("down"));
    let agent = Agent::new().llm_provider(provider).build().unwrap();
    assert!(agent.chat("lost").await.is_err());
    assert!(agent.history().await.unwrap().is_empty());
    agent.chat("kept").await.unwrap();
    assert_eq!(agent.history().await.unwrap()[0].content, "kept");
}

/// A tool that never ends, and reports when it starts and when it is dropped.
fn endless(started: &Arc<Notify>, dropped: &Arc<AtomicUsize>) -> impl Tool + 'static {
    struct OnDrop(Arc<AtomicUsize>);
    impl Drop for OnDrop {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let (started, dropped) = (started.clone(), dropped.clone());
    tool("endless", move |_| {
        let (started, guard) = (started.clone(), OnDrop(dropped.clone()));
        async move {
            let _guard = guard;
            started.notify_one();
            futures::future::pending::<Result<Value>>().await
        }
    })
}

#[tokio::test]
async fn dropping_the_future_or_the_stream_cancels_the_run() {
    for streamed in [false, true] {
        let (started, dropped) = (Arc::new(Notify::new()), Arc::new(AtomicUsize::new(0)));
        let provider = Script::new([calls(&[("a", "endless", "{}")]), text("no")]);
        let agent = agent(&provider)
            .tool(endless(&started, &dropped))
            .build()
            .unwrap();

        let run: futures::future::BoxFuture<'_, ()> = if streamed {
            Box::pin(agent.execute_stream("go").for_each(|_| async {}))
        } else {
            Box::pin(async {
                let _ = agent.execute("go").await;
            })
        };
        tokio::select! {
            _ = run => panic!("the run ended"),
            _ = started.notified() => {}
        }

        eventually(|| dropped.load(Ordering::SeqCst) == 1).await;
        assert!(agent.history().await.unwrap().is_empty());
        assert_eq!(provider.requests.lock().unwrap().len(), 1);
    }
}

/// Memory that announces each write, then waits for permission to finish it.
struct GatedMemory {
    inner: crate::memory::InMemoryAdapter,
    stored: Arc<Notify>,
    permits: Arc<Semaphore>,
}

#[async_trait::async_trait]
impl MemoryAdapter for GatedMemory {
    async fn store_short_term(&mut self, message: Message) -> Result<()> {
        self.inner.store_short_term(message).await?;
        self.stored.notify_one();
        self.permits.acquire().await.unwrap().forget();
        Ok(())
    }
    async fn search_short_term(&self, query: &str, limit: usize) -> Result<Vec<Message>> {
        self.inner.search_short_term(query, limit).await
    }
    async fn get_short_term(&self) -> Result<Vec<Message>> {
        self.inner.get_short_term().await
    }
    async fn clear_short_term(&mut self) -> Result<()> {
        self.inner.clear_short_term().await
    }
}

fn gated_agent() -> (Agent, Arc<Notify>, Arc<Semaphore>) {
    let (stored, permits) = (Arc::new(Notify::new()), Arc::new(Semaphore::new(0)));
    let memory = GatedMemory {
        inner: Default::default(),
        stored: stored.clone(),
        permits: permits.clone(),
    };
    let agent = Agent::new()
        .llm_provider(Arc::new(MockLlmProvider::new()))
        .with_memory(Memory::new(memory, MemoryConfig::default()))
        .build()
        .unwrap();
    (agent, stored, permits)
}

#[tokio::test]
async fn concurrent_chats_do_not_mix_their_turns() {
    let (agent, _, permits) = gated_agent();
    let chats = futures::future::join_all(["a", "b", "c"].map(|prompt| agent.chat(prompt)));
    // Grant writes one at a time, so that every chat gets its chance to cut in.
    let grant = async {
        for _ in 0..6 {
            tokio::time::sleep(Duration::from_millis(2)).await;
            permits.add_permits(1);
        }
    };
    let (results, ()) = tokio::join!(chats, grant);
    assert!(results.iter().all(|r| r.is_ok()));
    use Role::*;
    assert_eq!(
        roles(&agent.history().await.unwrap()),
        [User, Assistant, User, Assistant, User, Assistant]
    );
}

#[tokio::test]
async fn cancelling_while_storing_does_not_leave_half_a_turn() {
    let (agent, stored, permits) = gated_agent();
    tokio::select! {
        _ = agent.chat("go") => panic!("finished without permission"),
        _ = stored.notified() => {}
    }
    permits.add_permits(2);
    assert_eq!(agent.history().await.unwrap().len(), 2);
}

#[tokio::test]
async fn cancelling_before_storing_leaves_nothing_to_come_back() {
    let agent = agent(&Script::new([])).build().unwrap();
    let writing = agent.engine.memory.write().await;
    let mut commit = Box::pin(agent.engine.commit(vec![Message::user("late")]));
    assert!(futures::poll!(&mut commit).is_pending());
    drop(commit);
    drop(writing);

    agent.clear_memory().await.unwrap();
    // A task left behind would write now.
    tokio::time::sleep(Duration::from_millis(5)).await;
    assert!(agent.history().await.unwrap().is_empty());
}

#[tokio::test]
async fn broken_tool_groups_in_the_history_are_not_sent() {
    let mut unanswered = Message::assistant("thinking");
    unanswered.tool_calls = Some(vec![
        ToolCall::new("x", "echo", "{}"),
        ToolCall::new("y", "echo", "{}"),
    ]);
    let mut memory = Memory::in_memory(MemoryConfig::default());
    for message in [
        Message::tool("gone", "orphan"),
        Message::assistant("old answer"),
        Message::user("q"),
        unanswered,
        Message::tool("x", "only one of two"),
        Message::user("again"),
    ] {
        memory.store(message).await.unwrap();
    }
    let provider = Script::new([text("ok")]);
    let agent = agent(&provider).with_memory(memory).build().unwrap();
    agent.chat("now").await.unwrap();

    let sent = provider.request(0);
    let contents: Vec<_> = sent.iter().skip(1).map(|m| m.content.as_str()).collect();
    assert_eq!(contents, ["old answer", "q", "thinking", "again", "now"]);
    assert!(sent.iter().all(|m| m.tool_calls.is_none()));
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

/// Events in a compact form that keeps their order.
async fn trace(agent: &Agent) -> Vec<String> {
    agent
        .execute_stream("go")
        .map(|event| match event {
            Ok(AgentEvent::TextDelta(text)) => format!("text:{text}"),
            Ok(AgentEvent::ToolStarted { id, .. }) => format!("start:{id}"),
            Ok(AgentEvent::ToolFinished(call)) => {
                format!("finish:{}:{}", call.id, call.result.success)
            }
            Ok(AgentEvent::Completed(output)) => format!("done:{}", output.content),
            Err(error) => format!("error:{:?}", error.llm_failure().map(|f| f.kind)),
        })
        .collect()
        .await
}

#[tokio::test]
async fn stream_reports_the_run_in_order() {
    for (stream, expected_text) in [
        (true, vec!["text:all ", "text:done"]),
        (false, vec!["text:all done"]),
    ] {
        let runs = Arc::new(AtomicUsize::new(0));
        let provider = Script::new([
            calls(&[("a", "echo", "{}"), ("b", "missing", "{}")]),
            text("all done"),
        ]);
        let agent = agent(&provider)
            .tool(echo(&runs))
            .max_parallel_tools(1)
            .stream(stream)
            .build()
            .unwrap();

        let mut expected = vec!["start:a", "finish:a:true", "finish:b:false"];
        expected.extend(expected_text);
        expected.push("done:all done");
        assert_eq!(trace(&agent).await, expected);

        let streamed_calls = provider.streamed.load(Ordering::SeqCst);
        assert_eq!(streamed_calls, if stream { 2 } else { 0 });
        assert_eq!(agent.history().await.unwrap().len(), 5);
    }
}

#[tokio::test]
async fn a_cut_stream_is_an_error_and_stores_nothing() {
    let provider = Arc::new(Script {
        replies: Mutex::new([text("half")].into()),
        cut: true,
        ..Default::default()
    });
    let agent = agent(&provider).build().unwrap();
    let expected = format!("error:{:?}", Some(LlmErrorKind::Connection));
    assert_eq!(trace(&agent).await, ["text:half".to_string(), expected]);
    assert!(agent.history().await.unwrap().is_empty());
}

#[test]
fn running_without_a_tokio_runtime_is_an_error_not_a_panic() {
    let agent = agent(&Script::new([text("x")])).build().unwrap();
    let error = futures::executor::block_on(agent.chat("go")).unwrap_err();
    assert!(matches!(error, Error::Config(_)), "{error}");
}

// ---------------------------------------------------------------------------
// Agents as tools
// ---------------------------------------------------------------------------

/// Registers `to` as the tool `delegate` of `from`.
async fn delegates(from: &Agent, to: &Arc<Agent>) {
    from.add_tool(to.clone().as_tool("delegate", "ask the other one"))
        .await;
}

#[tokio::test]
async fn an_agent_can_be_a_tool_of_another() {
    let helper = Script::new([text("42")]);
    let helper = Arc::new(agent(&helper).name("helper").build().unwrap());
    let provider = Script::new([
        calls(&[
            ("a", "delegate", r#"{"prompt":"compute"}"#),
            ("b", "delegate", "{}"),
        ]),
        text("it is 42"),
    ]);
    let boss = agent(&provider).max_parallel_tools(1).build().unwrap();
    delegates(&boss, &helper).await;

    assert_eq!(boss.chat("go").await.unwrap(), "it is 42");

    let answers = tool_messages(&provider.request(1));
    assert_eq!(answers[0].1, r#""42""#);
    assert!(answers[1].1.contains("`prompt`"), "{answers:?}");
    assert_eq!(helper.history().await.unwrap()[0].content, "compute");
    assert!(delegation_chain().is_empty());
}

#[tokio::test]
async fn a_failing_or_truncated_delegate_is_visible_to_the_caller() {
    let helper = Script::new([reply("half", "length", vec![])]);
    let helper = Arc::new(agent(&helper).name("helper").build().unwrap());
    let tool = helper.as_tool("delegate", "d");
    let prompt = json!({"prompt": "x"});
    let cut = tool.execute(prompt.clone()).await.unwrap();
    assert!(cut.as_str().unwrap().contains("cut off"), "{cut}");
    // The script has ended, so the next call fails.
    let error = tool.execute(prompt).await.unwrap_err().to_string();
    assert!(error.contains("agent 'helper'"), "{error}");
}

/// Always delegates, until told that it cannot.
struct Delegator;

#[async_trait::async_trait]
impl LlmProvider for Delegator {
    async fn chat(&self, m: &[Message], _: Option<&[ToolDefinition]>) -> Result<LlmResponse> {
        let last = m.last().unwrap();
        Ok(if last.role == Role::Tool {
            text(&last.content)
        } else {
            calls(&[("a", "delegate", r#"{"prompt":"you do it"}"#)])
        })
    }
    async fn chat_stream(
        &self,
        _: &[Message],
        _: Option<&[ToolDefinition]>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
        Err(Error::unsupported("not used"))
    }
    fn model(&self) -> &str {
        "delegator"
    }
}

#[tokio::test]
async fn mutual_delegation_ends_at_the_depth_limit() {
    let build = || {
        let builder = Agent::new().llm_provider(Arc::new(Delegator));
        Arc::new(builder.build().unwrap())
    };
    let (ping, pong) = (build(), build());
    ping.add_tool(pong.clone().as_tool("delegate", "d").max_depth(4))
        .await;
    pong.add_tool(ping.clone().as_tool("delegate", "d").max_depth(4))
        .await;

    for streamed in [false, true] {
        ping.clear_memory().await.unwrap();
        pong.clear_memory().await.unwrap();
        let run = async {
            if streamed {
                let events: Vec<_> = ping.execute_stream("go").collect().await;
                match events.into_iter().last().unwrap().unwrap() {
                    AgentEvent::Completed(output) => output.content,
                    other => panic!("{other:?}"),
                }
            } else {
                ping.chat("go").await.unwrap()
            }
        };
        let answer = tokio::time::timeout(Duration::from_secs(5), run)
            .await
            .expect("delegation did not end");
        assert!(answer.contains("nested 4 deep"), "{answer}");
        // ping, pong, ping, pong: four turns of four messages.
        assert_eq!(ping.history().await.unwrap().len(), 8);
        assert_eq!(pong.history().await.unwrap().len(), 8);
    }
}

#[tokio::test]
async fn the_builder_rejects_tools_that_could_not_be_called() {
    let runs = Arc::new(AtomicUsize::new(0));
    let duplicate = Agent::new().tool(echo(&runs)).tool(echo(&runs)).build();
    assert!(duplicate.unwrap_err().to_string().contains("already"));
    let bad_name = tool("not a name", |a| async { Ok(a) });
    assert!(Agent::new().tool(bad_name).build().is_err());
    let long_term = MemoryConfig::new().with_long_term();
    assert!(Agent::new().memory_config(long_term).build().is_err());
}

#[tokio::test]
async fn session_store_auto_persists_and_restores_across_agents() {
    use crate::hooks::{HookEvent, HookRegistry, HookResult};
    use crate::session::{FileSessionStore, InMemorySessionStore, SessionStore};

    // Fail-fast on invalid combinations.
    let mem_store: Arc<dyn SessionStore> = Arc::new(InMemorySessionStore::new());
    assert!(Agent::new()
        .memory(false)
        .session_store(Arc::clone(&mem_store))
        .build()
        .is_err());
    assert!(Agent::new()
        .session_id("   ")
        .session_store(Arc::clone(&mem_store))
        .build()
        .is_err());

    // Round-trip through a real FileSessionStore across two separate Agent instances.
    let dir = std::env::temp_dir().join(format!("praisonai-session-wire-{}", uuid::Uuid::new_v4()));
    let file_store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::with_dir(&dir));
    let starts = Arc::new(AtomicUsize::new(0));
    let starts_seen = Arc::clone(&starts);
    let mut hooks = HookRegistry::new();
    hooks.add_hook(HookEvent::SessionStart, move |_| {
        starts_seen.fetch_add(1, Ordering::SeqCst);
        HookResult::allow()
    });

    let first_provider = Script::new([text("Remembered blue."), text("Still here.")]);
    let first = agent(&first_provider)
        .name("persisted")
        .session_id("sess-1")
        .session_store(Arc::clone(&file_store))
        .hooks(Arc::new(hooks))
        .build()
        .unwrap();
    assert_eq!(first.chat("My color is blue").await.unwrap(), "Remembered blue.");
    assert_eq!(first.chat("Second turn").await.unwrap(), "Still here.");
    // SessionStart fires once per agent session initialization, not on every turn.
    assert_eq!(starts.load(Ordering::SeqCst), 1);

    // A brand-new Agent with the same session_id + store restores prior history automatically.
    let second_provider = Script::new([text("Your color is blue.")]);
    let second = agent(&second_provider)
        .name("persisted")
        .session_id("sess-1")
        .session_store(Arc::clone(&file_store))
        .build()
        .unwrap();
    assert_eq!(
        second.chat("What is my color?").await.unwrap(),
        "Your color is blue."
    );
    let seen = second_provider.request(0);
    assert!(
        seen.iter().any(|m| m.content.contains("My color is blue")),
        "{seen:?}"
    );
    assert!(
        seen.iter().any(|m| m.content.contains("Remembered blue.")),
        "{seen:?}"
    );

    // clear_memory clears both in-memory and persisted session history.
    second.clear_memory().await.unwrap();
    assert!(file_store.load("sess-1").unwrap().messages.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn session_store_commit_cancellation_and_clear_memory_invariants() {
    use crate::hooks::{HookEvent, HookRegistry, HookResult};
    use crate::session::{InMemorySessionStore, SessionData, SessionInfo, SessionStore};
    use std::sync::{Barrier, Mutex as StdMutex};

    // 1. Cancelling commit while waiting for the memory write lock writes
    //    neither to disk nor to memory.
    let store: Arc<dyn SessionStore> = Arc::new(InMemorySessionStore::new());
    let a = agent(&Script::new([]))
        .session_id("cancel-before-lock")
        .session_store(Arc::clone(&store))
        .build()
        .unwrap();
    let writing = a.engine.memory.write().await;
    let mut commit = Box::pin(a.engine.commit(vec![Message::user("late")]));
    assert!(futures::poll!(&mut commit).is_pending());
    drop(commit);
    drop(writing);
    tokio::time::sleep(Duration::from_millis(5)).await;
    assert!(a.history().await.unwrap().is_empty());
    assert!(!store.exists("cancel-before-lock"));

    // 2. Cancelling while SessionStore::update is in flight finishes both the
    //    store update and memory.store_turn atomically (no disk/RAM desync).
    struct GatedStore {
        inner: InMemorySessionStore,
        entered: Arc<Barrier>,
        release: Arc<Barrier>,
    }
    impl SessionStore for GatedStore {
        fn load(&self, id: &str) -> Result<SessionData> {
            self.inner.load(id)
        }
        fn save(&self, data: &SessionData) -> Result<()> {
            self.inner.save(data)
        }
        fn update(
            &self,
            id: &str,
            mutate: &mut dyn FnMut(&mut SessionData),
        ) -> Result<SessionData> {
            self.entered.wait();
            self.release.wait();
            self.inner.update(id, mutate)
        }
        fn delete(&self, id: &str) -> Result<()> {
            self.inner.delete(id)
        }
        fn exists(&self, id: &str) -> bool {
            self.inner.exists(id)
        }
        fn list(&self, limit: usize) -> Result<Vec<SessionInfo>> {
            self.inner.list(limit)
        }
    }
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let gated = Arc::new(GatedStore {
        inner: InMemorySessionStore::new(),
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
    });
    let gated_dyn: Arc<dyn SessionStore> = gated.clone();
    let b = agent(&Script::new([text("done")]))
        .session_id("cancel-mid-update")
        .session_store(gated_dyn)
        .build()
        .unwrap();
    let mut chat_fut = Box::pin(b.chat("hello"));
    let entered_clone = Arc::clone(&entered);
    let waiter = tokio::task::spawn_blocking(move || entered_clone.wait());
    tokio::select! {
        _ = &mut chat_fut => panic!("chat finished while store was gated"),
        _ = waiter => {}
    }
    // Cancel the caller future right while store.update is running.
    drop(chat_fut);
    let release_clone = Arc::clone(&release);
    tokio::task::spawn_blocking(move || release_clone.wait())
        .await
        .unwrap();
    // Waiting on memory read synchronizes with the spawned commit finishing.
    assert_eq!(b.history().await.unwrap().len(), 2);
    assert_eq!(gated.load("cancel-mid-update").unwrap().messages.len(), 2);

    // 3. clear_memory on a nonexistent session does not create a spurious entry
    //    and still allows SessionStart to fire BEFORE BeforeAgent on first chat.
    let order = Arc::new(StdMutex::new(Vec::<HookEvent>::new()));
    let mut hooks = HookRegistry::new();
    for event in [HookEvent::SessionStart, HookEvent::BeforeAgent] {
        let seen = Arc::clone(&order);
        hooks.add_hook(event, move |_| {
            seen.lock().unwrap().push(event);
            HookResult::allow()
        });
    }
    let fresh_store: Arc<dyn SessionStore> = Arc::new(InMemorySessionStore::new());
    let c = agent(&Script::new([text("hi")]))
        .session_id("fresh-clear")
        .session_store(Arc::clone(&fresh_store))
        .hooks(Arc::new(hooks))
        .build()
        .unwrap();
    c.clear_memory().await.unwrap();
    assert!(!fresh_store.exists("fresh-clear"));
    assert_eq!(c.chat("yo").await.unwrap(), "hi");
    assert_eq!(
        *order.lock().unwrap(),
        vec![HookEvent::SessionStart, HookEvent::BeforeAgent]
    );

    // 4. Failing store on clear_memory leaves in-memory history intact.
    struct FailClearStore {
        inner: InMemorySessionStore,
    }
    impl SessionStore for FailClearStore {
        fn load(&self, id: &str) -> Result<SessionData> {
            self.inner.load(id)
        }
        fn save(&self, data: &SessionData) -> Result<()> {
            self.inner.save(data)
        }
        fn update(
            &self,
            id: &str,
            mutate: &mut dyn FnMut(&mut SessionData),
        ) -> Result<SessionData> {
            let mut probe = self.inner.load(id)?;
            let before = probe.messages.len();
            mutate(&mut probe);
            if before > 0 && probe.messages.is_empty() {
                return Err(Error::memory("simulated disk clear failure"));
            }
            self.inner.save(&probe)?;
            Ok(probe)
        }
        fn delete(&self, id: &str) -> Result<()> {
            self.inner.delete(id)
        }
        fn exists(&self, id: &str) -> bool {
            self.inner.exists(id)
        }
        fn list(&self, limit: usize) -> Result<Vec<SessionInfo>> {
            self.inner.list(limit)
        }
    }
    let failing: Arc<dyn SessionStore> = Arc::new(FailClearStore {
        inner: InMemorySessionStore::new(),
    });
    let d = agent(&Script::new([text("kept")]))
        .session_id("fail-clear")
        .session_store(failing)
        .build()
        .unwrap();
    assert_eq!(d.chat("save me").await.unwrap(), "kept");
    assert!(d.clear_memory().await.is_err());
    assert_eq!(d.history().await.unwrap().len(), 2);
}

#[tokio::test]
async fn history_and_bound_handoff_load_persisted_session_before_first_turn() {
    use crate::handoff::{ContextPolicy, Handoff, HandoffConfig};
    use crate::hooks::{HookEvent, HookRegistry, HookResult};
    use crate::session::{InMemorySessionStore, SessionStore};
    use std::sync::Mutex as StdMutex;

    let store: Arc<dyn SessionStore> = Arc::new(InMemorySessionStore::new());
    let first = agent(&Script::new([text("Remembered violet.")]))
        .name("source")
        .session_id("resumed-before-turn-1")
        .session_store(Arc::clone(&store))
        .build()
        .unwrap();
    assert_eq!(
        first.chat("My favorite color is violet.").await.unwrap(),
        "Remembered violet."
    );

    let events = Arc::new(StdMutex::new(Vec::<HookEvent>::new()));
    let mut hooks = HookRegistry::new();
    for event in [HookEvent::SessionStart, HookEvent::BeforeAgent] {
        let seen = Arc::clone(&events);
        hooks.add_hook(event, move |_| {
            seen.lock().unwrap().push(event);
            HookResult::allow()
        });
    }

    // Fresh agent on the same session: history() before any chat sees persisted messages.
    let resumed = agent(&Script::new([text("Still violet.")]))
        .name("source")
        .session_id("resumed-before-turn-1")
        .session_store(Arc::clone(&store))
        .hooks(Arc::new(hooks))
        .build()
        .unwrap();
    let history = resumed.history().await.unwrap();
    assert_eq!(history.len(), 2);
    assert!(history[0].content.contains("violet"));
    assert!(history[1].content.contains("Remembered violet."));

    // BoundHandoff::prompt() also sees persisted history before turn 1.
    let target_provider = Script::new([text("Handled with context.")]);
    let target = Arc::new(
        agent(&target_provider)
            .name("specialist")
            .build()
            .unwrap(),
    );
    let handoff = Handoff::new("specialist")
        .config(HandoffConfig::new().context_policy(ContextPolicy::Full))
        .bind(target)
        .unwrap();
    let result = handoff.execute(&resumed, "Help the user").await.unwrap();
    assert!(result.success);
    let target_prompt = target_provider.request(0);
    assert!(
        target_prompt
            .iter()
            .any(|m| m.content.contains("My favorite color is violet.")),
        "{target_prompt:?}"
    );

    // First chat on `resumed` still fires SessionStart before BeforeAgent.
    assert_eq!(resumed.chat("Confirm?").await.unwrap(), "Still violet.");
    assert_eq!(
        *events.lock().unwrap(),
        vec![HookEvent::SessionStart, HookEvent::BeforeAgent]
    );
}

#[test]
fn clear_memory_and_history_do_not_panic_outside_tokio_runtime() {
    use crate::session::{InMemorySessionStore, SessionData, SessionMessage, SessionStore};

    let store: Arc<dyn SessionStore> = Arc::new(InMemorySessionStore::new());
    let mut data = SessionData::new("outside-tokio");
    data.add_message(SessionMessage::user("persisted question"));
    data.add_message(SessionMessage::assistant("persisted answer"));
    store.save(&data).unwrap();

    let a = agent(&Script::new([]))
        .session_id("outside-tokio")
        .session_store(Arc::clone(&store))
        .build()
        .unwrap();

    let history = futures::executor::block_on(a.history()).unwrap();
    assert_eq!(history.len(), 2);
    futures::executor::block_on(a.clear_memory()).unwrap();
    assert!(store.load("outside-tokio").unwrap().messages.is_empty());
    assert!(futures::executor::block_on(a.history()).unwrap().is_empty());
}

#[tokio::test]
async fn commit_memory_failure_does_not_write_to_session_store() {
    use crate::config::MemoryConfig;
    use crate::memory::{Memory, MemoryAdapter};
    use crate::session::{InMemorySessionStore, SessionStore};

    struct FailingStoreTurnMemory;

    #[async_trait::async_trait]
    impl MemoryAdapter for FailingStoreTurnMemory {
        async fn store_short_term(&mut self, _message: Message) -> Result<()> {
            Err(Error::memory("simulated memory write failure"))
        }
        async fn store_turn(&mut self, _messages: Vec<Message>) -> Result<()> {
            Err(Error::memory("simulated memory write failure"))
        }
        async fn search_short_term(&self, _query: &str, _limit: usize) -> Result<Vec<Message>> {
            Ok(Vec::new())
        }
        async fn get_short_term(&self) -> Result<Vec<Message>> {
            Ok(Vec::new())
        }
        async fn clear_short_term(&mut self) -> Result<()> {
            Ok(())
        }
    }

    let store: Arc<dyn SessionStore> = Arc::new(InMemorySessionStore::new());
    let a = agent(&Script::new([text("reply")]))
        .session_id("no-split-brain")
        .session_store(Arc::clone(&store))
        .with_memory(Memory::new(FailingStoreTurnMemory, MemoryConfig::default()))
        .build()
        .unwrap();

    let err = a.chat("hello").await.unwrap_err();
    assert!(
        err.to_string().contains("simulated memory write failure"),
        "{err}"
    );
    assert!(
        !store.exists("no-split-brain"),
        "failing memory commit must not persist to session store"
    );
}

#[tokio::test]
async fn commit_session_store_failure_does_not_mutate_in_memory_history() {
    use crate::session::{SessionData, SessionInfo, SessionStore};

    struct FailingUpdateStore;

    impl SessionStore for FailingUpdateStore {
        fn save(&self, _data: &SessionData) -> Result<()> {
            Err(Error::memory("simulated disk write failure"))
        }
        fn load(&self, session_id: &str) -> Result<SessionData> {
            Ok(SessionData::new(session_id))
        }
        fn delete(&self, _session_id: &str) -> Result<()> {
            Ok(())
        }
        fn exists(&self, _session_id: &str) -> bool {
            false
        }
        fn list(&self, _limit: usize) -> Result<Vec<SessionInfo>> {
            Ok(Vec::new())
        }
        fn update(
            &self,
            _session_id: &str,
            _mutate: &mut dyn FnMut(&mut SessionData),
        ) -> Result<SessionData> {
            Err(Error::memory("simulated disk write failure"))
        }
    }

    let store: Arc<dyn SessionStore> = Arc::new(FailingUpdateStore);
    let a = agent(&Script::new([text("reply")]))
        .session_id("disk-fail")
        .session_store(store)
        .build()
        .unwrap();

    let err = a.chat("hello").await.unwrap_err();
    assert!(
        err.to_string().contains("simulated disk write failure"),
        "{err}"
    );
    assert!(
        a.history().await.unwrap().is_empty(),
        "failing session store commit must not leave partial turn in RAM"
    );
}
