//! The agent loop: call the model, run the tools it asks for, repeat.
//!
//! There is one loop, [`Engine::run`]. `chat`, `start`, `run`, `execute` and
//! `execute_stream` all use it; they differ only in who watches the events.
//!
//! # Concurrency and history
//!
//! A run reads the history when it starts and stores its whole turn (user
//! message, tool calls, tool results, answer) when it succeeds. No lock is held
//! while the model or a tool works. Runs on one agent therefore never mix their
//! turns, do not wait for each other, and cannot deadlock, even when an agent is
//! a tool of itself. The price: overlapping runs do not see each other's turn,
//! and turns are stored in the order in which the runs finish.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use serde_json::Value;
use tokio::sync::RwLock;
use tokio::task::JoinSet;
use tracing::Instrument;

use super::events::{AgentEvent, Emitter, RunOutput, ToolCallRecord};
use super::{as_tool, AgentConfig};
use crate::error::{Error, LlmErrorKind, LlmFailure, Result};
use crate::llm::{LlmEvent, LlmProvider, LlmResponse, Message, Role, ToolCall, Usage};
use crate::memory::Memory;
use crate::tools::{Tool, ToolDefinition, ToolRegistry, ToolResult};

/// How the tools of one reply are run.
#[derive(Debug, Clone)]
pub(super) struct ToolLimits {
    /// Most tools running at once within one reply.
    pub(super) max_parallel: usize,
    /// How long one tool may take.
    pub(super) timeout: Option<Duration>,
}

impl Default for ToolLimits {
    fn default() -> Self {
        // The same defaults as the Python SDK's parallel tool executor.
        Self {
            max_parallel: 5,
            timeout: None,
        }
    }
}

/// What a run needs. Shared by all runs of an agent.
pub(super) struct Engine {
    pub(super) id: String,
    pub(super) name: String,
    pub(super) instructions: String,
    pub(super) llm: Arc<dyn LlmProvider>,
    pub(super) tools: RwLock<ToolRegistry>,
    pub(super) memory: Arc<RwLock<Memory>>,
    pub(super) config: AgentConfig,
    pub(super) limits: ToolLimits,
}

/// Seams. Everything that inspects, changes or blocks a run (hooks, guardrails,
/// policy, approval) belongs in these four functions, not in the loop.
impl Engine {
    /// Before each model call. May change what is sent; the stored turn is not
    /// affected. An error ends the run.
    async fn before_model(&self, _request: &mut Vec<Message>) -> Result<()> {
        Ok(())
    }

    /// After each model reply, before it is used. May change the reply. An
    /// error ends the run. Streamed text has already been delivered by then.
    async fn after_model(&self, _reply: &mut LlmResponse) -> Result<()> {
        Ok(())
    }

    /// Before a known tool runs with valid arguments. Returns the arguments to
    /// use. An error denies the call and is reported to the model.
    async fn before_tool(&self, _call: &ToolCall, arguments: Value) -> Result<Value> {
        Ok(arguments)
    }

    /// After every tool call, also failed and denied ones. May change the result.
    async fn after_tool(&self, _call: &ToolCall, _arguments: &Value, _result: &mut ToolResult) {}
}

impl Engine {
    /// Run one turn. Dropping the returned future cancels it, including tools
    /// that are running, and leaves the history as it was.
    pub(super) async fn run(self: Arc<Self>, prompt: String, events: Emitter) -> Result<RunOutput> {
        // Tools and the history commit run as Tokio tasks, which panic without
        // a runtime. Say so before any model call is paid for.
        tokio::runtime::Handle::try_current()
            .map_err(|_| Error::config("an agent must be run inside a Tokio runtime"))?;

        let id = self.id.clone();
        as_tool::within(&id, self.drive(prompt, events)).await
    }

    async fn drive(self: Arc<Self>, prompt: String, events: Emitter) -> Result<RunOutput> {
        let mut context = vec![Message::system(&self.instructions)];
        context.extend(replayable(self.memory.read().await.history().await?));
        let mut turn = vec![Message::user(prompt)];
        let mut output = RunOutput::default();

        while output.iterations < self.config.max_iterations {
            // Read each time: a tool may have added another one.
            let definitions = self.tools.read().await.definitions();
            let mut request: Vec<Message> = context.iter().chain(&turn).cloned().collect();
            self.before_model(&mut request).await?;

            let mut reply = self.call_model(&request, &definitions, &events).await?;
            output.iterations += 1;
            add_usage(&mut output.usage, reply.usage.as_ref());
            self.after_model(&mut reply).await?;

            output.content = reply.content.clone();
            output.finish_reason = reply.finish_reason;

            let mut answer = Message::assistant(reply.content);
            if reply.tool_calls.is_empty() {
                turn.push(answer);
                self.commit(turn).await?;
                return Ok(output);
            }

            let calls = with_unique_ids(reply.tool_calls);
            answer.tool_calls = Some(calls.iter().map(replay_form).collect());
            turn.push(answer);

            let was_cut = is_cut(output.finish_reason.as_deref());
            let records: Vec<ToolCallRecord> = futures::stream::iter(calls)
                .map(|call| Arc::clone(&self).call_tool(call, was_cut, events.clone()))
                .buffered(self.limits.max_parallel)
                .collect()
                .await;
            turn.extend(
                records
                    .iter()
                    .map(|record| Message::tool(&record.id, result_text(&record.result))),
            );
            output.tool_calls.extend(records);
        }

        Err(Error::MaxIterations(Box::new(output)))
    }

    /// Get one model reply, passing its text on as it arrives if someone watches.
    async fn call_model(
        &self,
        request: &[Message],
        definitions: &[ToolDefinition],
        events: &Emitter,
    ) -> Result<LlmResponse> {
        let tools = (!definitions.is_empty()).then_some(definitions);

        if !(events.is_watched() && self.config.stream) {
            let reply = self.llm.chat(request, tools).await?;
            if !reply.content.is_empty() {
                events
                    .emit(|| AgentEvent::TextDelta(reply.content.clone()))
                    .await;
            }
            return Ok(reply);
        }

        let mut stream = self.llm.chat_events(request, tools).await?;
        while let Some(event) = stream.next().await {
            match event? {
                LlmEvent::TextDelta(text) => events.emit(|| AgentEvent::TextDelta(text)).await,
                LlmEvent::Completed(reply) => return Ok(reply),
                // Calls are run from the complete reply, never from fragments.
                _ => {}
            }
        }
        Err(LlmFailure::new(
            LlmErrorKind::Connection,
            "the reply stream ended before the reply was complete",
        )
        .into())
    }

    /// Settle one tool call. Never fails: whatever goes wrong becomes the
    /// result, so that the model gets exactly one answer per call.
    async fn call_tool(
        self: Arc<Self>,
        call: ToolCall,
        was_cut: bool,
        events: Emitter,
    ) -> ToolCallRecord {
        let (arguments, outcome) = match self.prepare_tool(&call, was_cut).await {
            Ok((tool, arguments)) => {
                events
                    .emit(|| AgentEvent::ToolStarted {
                        id: call.id.clone(),
                        name: call.name().to_string(),
                        arguments: arguments.clone(),
                    })
                    .await;
                let outcome = self.run_tool(tool, arguments.clone()).await;
                (arguments, outcome)
            }
            Err(reason) => (
                parse_arguments(call.arguments())
                    .unwrap_or_else(|_| Value::String(call.arguments().to_string())),
                Err(reason),
            ),
        };

        let mut result = match outcome {
            Ok(value) => ToolResult::success(call.name(), value),
            Err(error) => ToolResult::failure(call.name(), error.to_string()),
        };
        self.after_tool(&call, &arguments, &mut result).await;

        let record = ToolCallRecord {
            id: call.id,
            arguments,
            result,
        };
        events
            .emit(|| AgentEvent::ToolFinished(record.clone()))
            .await;
        record
    }

    /// Decide whether a call may run, and with what. An error says why not.
    async fn prepare_tool(&self, call: &ToolCall, was_cut: bool) -> Result<(Arc<dyn Tool>, Value)> {
        if was_cut {
            // Even arguments that parse may be incomplete, and calls may be missing.
            return Err(Error::tool(
                "the reply was cut off while calling tools, so none of its tools were run. \
                 Call again with fewer or shorter calls",
            ));
        }
        // The lock is released before the tool runs, so tools may use the agent.
        let tool = {
            let tools = self.tools.read().await;
            tools
                .get(call.name())
                .ok_or_else(|| unknown_tool(call.name(), &tools))?
        };
        let arguments = parse_arguments(call.arguments())?;
        let arguments = self.before_tool(call, arguments).await?;
        Ok((tool, arguments))
    }

    /// Run a tool in its own task: a panic stays inside it, and a tool that
    /// blocks its thread does not hold up the others on a multi-thread runtime.
    async fn run_tool(&self, tool: Arc<dyn Tool>, arguments: Value) -> Result<Value> {
        // A JoinSet aborts its task when dropped, i.e. on timeout or cancellation.
        let mut task = JoinSet::new();
        let work = as_tool::carry(async move { tool.execute(arguments).await });
        task.spawn(crate::handoff::inherit_scope(work).in_current_span());

        let joined = match self.limits.timeout {
            Some(limit) => tokio::time::timeout(limit, task.join_next())
                .await
                .map_err(|_| Error::tool(format!("the tool timed out after {limit:?}")))?,
            None => task.join_next().await,
        };
        match joined {
            Some(Ok(outcome)) => outcome,
            Some(Err(error)) if error.is_panic() => {
                let panic = error.into_panic();
                let detail = panic
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("no message");
                Err(Error::tool(format!("the tool panicked: {detail}")))
            }
            _ => Err(Error::tool("the tool was stopped before it finished")),
        }
    }

    /// Store a finished turn as one unit.
    ///
    /// It runs as its own task so that a run cancelled at this very moment
    /// still stores all of it. Only a memory backend that fails halfway can
    /// leave part of a turn; [`replayable`] keeps that from breaking later runs.
    async fn commit(&self, turn: Vec<Message>) -> Result<()> {
        let memory = Arc::clone(&self.memory);
        tokio::spawn(async move { memory.write().await.store_turn(turn).await })
            .await
            .map_err(|e| Error::memory(format!("storing the turn failed: {e}")))?
    }
}

/// Whether the provider stopped the reply before the model was done.
pub(super) fn is_cut(finish_reason: Option<&str>) -> bool {
    matches!(
        finish_reason,
        Some("length" | "max_tokens" | "content_filter")
    )
}

fn add_usage(total: &mut Option<Usage>, usage: Option<&Usage>) {
    if let Some(usage) = usage {
        let total = total.get_or_insert_with(Usage::default);
        total.prompt_tokens = total.prompt_tokens.saturating_add(usage.prompt_tokens);
        total.completion_tokens = total
            .completion_tokens
            .saturating_add(usage.completion_tokens);
        total.total_tokens = total.total_tokens.saturating_add(usage.total_tokens);
    }
}

/// Parse tool arguments. Models send an empty string for "no arguments".
fn parse_arguments(raw: &str) -> Result<Value> {
    if raw.trim().is_empty() {
        return Ok(Value::Object(Default::default()));
    }
    let problem = match serde_json::from_str(raw) {
        Ok(value @ Value::Object(_)) => return Ok(value),
        Ok(_) => "not a JSON object".to_string(),
        Err(error) => format!("not valid JSON ({error})"),
    };
    let received: String = raw.chars().take(200).collect();
    Err(Error::tool(format!(
        "the arguments are {problem}, so the tool was not run. \
         Call it again with a JSON object. Received: {received}"
    )))
}

/// The call as it is sent back to the provider. Some reject a conversation
/// whose tool arguments are not JSON, which would make the bad call fatal; the
/// tool message tells the model what was wrong with it.
fn replay_form(call: &ToolCall) -> ToolCall {
    let mut call = call.clone();
    if call.arguments().trim().is_empty() || parse_arguments(call.arguments()).is_err() {
        call.function.arguments = "{}".to_string();
    }
    call
}

/// Give calls with a missing or repeated ID a new one, because results are
/// matched to calls by ID.
fn with_unique_ids(mut calls: Vec<ToolCall>) -> Vec<ToolCall> {
    let mut seen = HashSet::new();
    for call in &mut calls {
        if call.id.trim().is_empty() || !seen.insert(call.id.clone()) {
            call.id = format!("call_{}", uuid::Uuid::new_v4().simple());
        }
    }
    calls
}

fn unknown_tool(name: &str, tools: &ToolRegistry) -> Error {
    let mut available = tools.list();
    available.sort_unstable();
    Error::tool(format!(
        "there is no tool named '{name}'. Available tools: {}",
        if available.is_empty() {
            "none".to_string()
        } else {
            available.join(", ")
        }
    ))
}

/// What the model reads as the result of a call.
fn result_text(result: &ToolResult) -> String {
    if result.success {
        result.value.to_string()
    } else {
        format!(
            "Error: {}",
            result.error.as_deref().unwrap_or("unknown error")
        )
    }
}

/// The part of a history that providers accept: tool messages only directly
/// after the calls they answer, and calls only with all their answers.
///
/// Trimming, a failing store or a hand-made history can break such groups, and
/// a provider would then reject every later request.
fn replayable(history: Vec<Message>) -> Vec<Message> {
    let mut kept = Vec::with_capacity(history.len());
    let mut history = history.into_iter().peekable();
    while let Some(mut message) = history.next() {
        if message.role == Role::Tool {
            continue;
        }
        let mut results = Vec::new();
        while let Some(result) = history.next_if(|next| next.role == Role::Tool) {
            results.push(result);
        }
        let calls = message.tool_calls.take().unwrap_or_default();
        if calls.is_empty() {
            kept.push(message);
            continue;
        }
        let asked: HashSet<&str> = calls.iter().map(|call| call.id.as_str()).collect();
        let answered: HashSet<&str> = results
            .iter()
            .filter_map(|result| result.tool_call_id.as_deref())
            .collect();
        if results.len() == calls.len() && asked == answered {
            message.tool_calls = Some(calls);
            kept.push(message);
            kept.append(&mut results);
        } else if !message.content.is_empty() {
            kept.push(message);
        }
    }
    kept
}
