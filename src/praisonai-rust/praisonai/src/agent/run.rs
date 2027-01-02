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

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use serde_json::Value;
use tokio::sync::RwLock;
use tokio::task::JoinSet;
use tracing::Instrument;

use super::controls::{self, Controls};
use super::events::{AgentEvent, Emitter, Progress, RunOutput, ToolCallRecord};
use super::{as_tool, AgentConfig};
use crate::context::complete_tool_turns;
use crate::error::{Error, LlmErrorKind, LlmFailure, Result};
use crate::guardrails::GuardrailVerdict;
use crate::hooks::{HookEvent, HookInput, IS_REASONING};
use crate::llm::{
    forget_context, without_fence, ImageInput, LlmEvent, LlmProvider, LlmRequest, LlmResponse,
    Message, OutputSchema, ToolCall, Usage,
};
use crate::memory::Memory;
use crate::session::{SessionMessage, SessionStore};
use crate::tools::{validate_tool_name, Tool, ToolDefinition, ToolRegistry, ToolResult};

/// How the tools of one reply are run.
#[derive(Debug, Clone)]
pub(super) struct ToolLimits {
    /// Most tools running at once within one reply.
    pub(super) max_parallel: usize,
    /// How long one tool may take.
    pub(super) timeout: Option<Duration>,
    /// Most characters of one tool result shown to the model.
    pub(super) output: usize,
}

impl Default for ToolLimits {
    fn default() -> Self {
        // The same defaults as the Python SDK's parallel tool executor.
        Self {
            max_parallel: 5,
            timeout: None,
            output: 16_000,
        }
    }
}

/// Optional persistent session attachment. Zero cost when `Engine.session` is `None`.
pub(super) struct SessionLink {
    pub(super) store: Arc<dyn SessionStore>,
    loaded: Arc<AtomicBool>,
    started: AtomicBool,
}

impl SessionLink {
    pub(super) fn new(store: Arc<dyn SessionStore>) -> Self {
        Self {
            store,
            loaded: Arc::new(AtomicBool::new(false)),
            started: AtomicBool::new(false),
        }
    }

    /// Restore prior session messages into memory once (without blocking the
    /// Tokio worker thread when running inside Tokio). Coordinated under the
    /// `memory` write lock so it cannot race with [`Agent::clear_memory`] or
    /// [`Engine::commit`].
    async fn ensure_loaded(&self, session_id: &str, memory: &Arc<RwLock<Memory>>) -> Result<()> {
        if self.loaded.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut mem = Arc::clone(memory).write_owned().await;
        if self.loaded.load(Ordering::Acquire) {
            return Ok(());
        }
        if !mem.history().await?.is_empty() {
            self.loaded.store(true, Ordering::Release);
            return Ok(());
        }
        let in_tokio = tokio::runtime::Handle::try_current().is_ok();
        let data = if in_tokio {
            let store = Arc::clone(&self.store);
            let id = session_id.to_string();
            tokio::task::spawn_blocking(move || store.load(&id))
                .await
                .map_err(|e| Error::memory(format!("loading session failed: {e}")))??
        } else {
            self.store.load(session_id)?
        };
        if data.messages.is_empty() {
            self.loaded.store(true, Ordering::Release);
            return Ok(());
        }
        let max = mem.config().max_messages;
        let restored = complete_tool_turns(data.get_chat_history(Some(max)));
        let loaded = Arc::clone(&self.loaded);
        if in_tokio {
            tokio::spawn(async move {
                if let Err(err) = mem.store_turn(restored).await {
                    let _ = mem.clear().await;
                    return Err(err);
                }
                loaded.store(true, Ordering::Release);
                Ok(())
            })
            .await
            .map_err(|e| Error::memory(format!("restoring session failed: {e}")))??;
        } else {
            if let Err(err) = mem.store_turn(restored).await {
                let _ = mem.clear().await;
                return Err(err);
            }
            loaded.store(true, Ordering::Release);
        }
        Ok(())
    }
}

/// What a run needs. Shared by all runs of an agent.
pub(super) struct Engine {
    pub(super) id: String,
    pub(super) name: Cow<'static, str>,
    pub(super) instructions: Cow<'static, str>,
    pub(super) llm: Arc<dyn LlmProvider>,
    pub(super) tools: RwLock<ToolRegistry>,
    pub(super) memory: Arc<RwLock<Memory>>,
    pub(super) config: AgentConfig,
    pub(super) limits: ToolLimits,
    pub(super) controls: Controls,
    pub(super) session_id: Option<String>,
    pub(super) session: Option<SessionLink>,
    /// For runs that bring none of their own.
    pub(super) output_schema: Option<Arc<OutputSchema>>,
}

/// Seams. Everything that inspects, changes or blocks a run belongs in
/// [`Controls`] and is called from these functions, not from the loop.
impl Engine {
    pub(super) fn session_id(&self) -> &str {
        self.session_id.as_deref().unwrap_or(&self.id)
    }

    pub(super) async fn ensure_session_loaded(&self) -> Result<()> {
        if let Some(session) = &self.session {
            session.ensure_loaded(self.session_id(), &self.memory).await?;
        }
        Ok(())
    }

    fn about(&self, event: HookEvent) -> HookInput {
        HookInput::new(event, self.session_id()).with_agent(self.name.as_ref())
    }

    /// Before a run: the prompt to use, or the answer to give without a run.
    async fn before_run(&self, prompt: String, output: &Progress) -> Result<Option<String>> {
        let event = HookEvent::BeforeAgent;
        let prompt = self
            .controls
            .check_text(event, || self.about(event), prompt)
            .await?;
        let checked = prompt.clone();
        // A prompt cannot be produced again, so there is no retry.
        let chain = &self.controls.input_guardrails;
        match controls::guard(chain, "input", prompt, usize::MAX).await? {
            GuardrailVerdict::Accept { content, ignored } => {
                output.lock().guardrail_failures.extend(ignored);
                self.controls
                    .check_replaced(event, || self.about(event), &checked, content)
                    .await
                    .map(Some)
            }
            GuardrailVerdict::Fallback { content, error } => {
                output.lock().guardrail_failures.push(error);
                let event = HookEvent::AfterAgent;
                let content = self
                    .controls
                    .check_replaced(event, || self.about(event), "", content)
                    .await?;
                output.lock().content = content;
                Ok(None)
            }
            GuardrailVerdict::Retry { error } | GuardrailVerdict::Reject { error } => {
                Err(Error::agent(error))
            }
        }
    }

    /// Before each model call. Returns what to send; the stored turn is not
    /// affected. The last `turn` messages are those of this run. An error ends it.
    async fn before_model<'a>(
        &self,
        messages: &'a [Message],
        tools: &[ToolDefinition],
        schema: Option<&OutputSchema>,
        turn: usize,
    ) -> Result<Cow<'a, [Message]>> {
        let about = || self.about(HookEvent::BeforeLlm);
        let controls = &self.controls;
        controls
            .check_request(about, messages, tools, schema, turn)
            .await
    }

    /// After each model reply, before it is used. May change its text and its
    /// reasoning, which is stored and sent again too. An error ends the run.
    async fn after_model(&self, reply: &mut LlmResponse) -> Result<()> {
        let event = HookEvent::AfterLlm;
        let about = || self.about(event);
        let text = std::mem::take(&mut reply.content);
        reply.content = self.controls.check_text(event, about, text).await?;
        if let Some(reasoning) = reply.reasoning_content.take().filter(|r| !r.is_empty()) {
            let about = || about().with_extra(IS_REASONING, true.into());
            let checked = self
                .controls
                .check_text(event, about, reasoning.clone())
                .await?;
            if checked != reasoning {
                // The calls can hold the original too.
                forget_context(&mut reply.tool_calls);
            }
            reply.reasoning_content = Some(checked);
        }
        Ok(())
    }

    /// Before a final answer is used: accept it, replace it, or have the model
    /// try again. An error ends the run.
    ///
    /// The schema comes first, so that guardrails and hooks are only bothered
    /// with answers that match, and again if one of them changed the answer.
    async fn before_answer(
        &self,
        answer: &str,
        schema: Option<&OutputSchema>,
        retries: usize,
        output: &Progress,
    ) -> Result<Answer> {
        if let Some(schema) = schema {
            let finish_reason = output.lock().finish_reason.clone();
            if is_cut(finish_reason.as_deref()) {
                // Asking again would most likely end in the same way.
                let problem = match finish_reason.as_deref() {
                    Some("content_filter") => {
                        "the provider's content filter stopped the JSON answer before its end"
                    }
                    _ => "the JSON answer was cut off at the token limit; raise max_tokens",
                };
                return Err(self.invalid_output(problem, answer, output));
            }
            if let Err(problem) = schema.validate(answer, false) {
                let shown = self.shown_problem(schema, answer, &problem);
                let is_last = output.lock().iterations >= self.config.max_iterations;
                if is_last || retries >= self.controls.output_guardrails.max_retries() {
                    return Err(self.invalid_output(shown, answer, output));
                }
                output.lock().guardrail_failures.push(shown);
                // Some servers ignore a schema instead of refusing it. Then the
                // model hears of it only here.
                let instruction = schema.instruction();
                return Ok(Answer::Retry(format!("{problem}\n{instruction}")));
            }
        }
        let chain = &self.controls.output_guardrails;
        let content = match controls::guard(chain, "answer", answer.to_string(), retries).await? {
            GuardrailVerdict::Accept { content, ignored } => {
                output.lock().guardrail_failures.extend(ignored);
                content
            }
            GuardrailVerdict::Fallback { content, error } => {
                output.lock().guardrail_failures.push(error);
                content
            }
            GuardrailVerdict::Retry { error } => {
                output.lock().guardrail_failures.push(error.clone());
                return Ok(Answer::Retry(error));
            }
            GuardrailVerdict::Reject { error } => return Err(Error::agent(error)),
        };
        let event = HookEvent::AfterAgent;
        let about = || self.about(event);
        let content = self.controls.check_text(event, about, content).await?;
        let content = self
            .controls
            .check_replaced(event, about, answer, content)
            .await?;
        if content != answer {
            self.check_replacement(schema, &content, output)?;
        }
        Ok(Answer::Use(content))
    }

    /// Check an answer that a guardrail or hook has made. The model cannot
    /// correct that, so there is no retry.
    fn check_replacement(
        &self,
        schema: Option<&OutputSchema>,
        answer: &str,
        output: &Progress,
    ) -> Result<()> {
        let hide_names = self.controls.checks_answers();
        let checked = schema.map_or(Ok(()), |schema| schema.validate(answer, hide_names));
        checked.map_err(|problem| {
            let problem = format!("a guardrail or hook replaced the answer: {problem}");
            self.invalid_output(problem, answer, output)
        })
    }

    /// `problem` as the caller may see it. Property names are part of the answer,
    /// so where answers are checked first, only the model is told all of them.
    fn shown_problem(&self, schema: &OutputSchema, answer: &str, problem: &str) -> String {
        let hidden = (self.controls.checks_answers())
            .then(|| schema.validate(answer, true).err())
            .flatten();
        hidden.unwrap_or_else(|| problem.to_string())
    }

    fn invalid_output(&self, problem: impl Into<String>, answer: &str, output: &Progress) -> Error {
        let mut run = output.lock().clone();
        run.content.clear();
        // What the checks of answers have not accepted is not shown.
        if !self.controls.checks_answers() {
            run.content = answer.to_string();
        }
        Error::InvalidOutput {
            problem: problem.into(),
            run: Box::new(run),
        }
    }

    /// Before a known tool runs with valid arguments. May change them, also when
    /// it denies the call: an error, which is reported to the model.
    async fn before_tool(
        &self,
        call: &ToolCall,
        version: u64,
        arguments: &mut Value,
        notes: &mut Vec<String>,
    ) -> Result<()> {
        let about = || self.about(HookEvent::BeforeTool);
        self.controls
            .check_call(about, (call.name(), version), arguments, notes)
            .await
    }

    /// After a tool ran, also if it failed. May change the result.
    async fn after_tool(
        &self,
        version: u64,
        arguments: &Value,
        result: &mut ToolResult,
        notes: &mut Vec<String>,
    ) {
        let about = || self.about(HookEvent::AfterTool);
        self.controls
            .check_result(about, version, arguments, result, notes)
            .await;
    }

    /// After a run failed.
    async fn on_error(&self, error: &Error) {
        let event = HookEvent::OnError;
        let about = || self.about(event).with_error(error.to_string());
        self.controls.observe(event, about).await;
    }
}

/// What to do with a final answer.
enum Answer {
    Use(String),
    /// Ask again and tell the model what was wrong.
    Retry(String),
}

impl Engine {
    /// Run one turn. Dropping the returned future cancels it, including tools
    /// that are running, and leaves the history as it was. `schema`, if any, has
    /// passed its own check.
    pub(super) async fn run(
        self: Arc<Self>,
        prompt: String,
        images: Vec<ImageInput>,
        schema: Option<Arc<OutputSchema>>,
        events: Emitter,
        output: Progress,
    ) -> Result<RunOutput> {
        // Tools and the history commit run as Tokio tasks, which panic without
        // a runtime. Say so before any model call is paid for.
        tokio::runtime::Handle::try_current()
            .map_err(|_| Error::config("an agent must be run inside a Tokio runtime"))?;

        let engine = Arc::clone(&self);
        as_tool::within(&engine.id, async move {
            let run = Arc::clone(&self).drive(prompt, images, schema, events, &output);
            match run.await {
                Ok(()) => Ok(output.take()),
                Err(error) => {
                    let error = output.interrupted(error);
                    self.on_error(&error).await;
                    Err(error)
                }
            }
        })
        .await
    }

    async fn drive(
        self: Arc<Self>,
        prompt: String,
        images: Vec<ImageInput>,
        schema: Option<Arc<OutputSchema>>,
        events: Emitter,
        output: &Progress,
    ) -> Result<()> {
        let schema = schema.as_deref();

        // Restore persisted session history once before running hooks or reading memory.
        if let Some(session) = &self.session {
            session
                .ensure_loaded(self.session_id(), &self.memory)
                .await?;
            if !session.started.swap(true, Ordering::AcqRel) {
                let event = HookEvent::SessionStart;
                self.controls.observe(event, || self.about(event)).await;
            }
        }

        let Some(prompt) = self.before_run(prompt, output).await? else {
            let content = output.lock().content.clone();
            self.check_replacement(schema, &content, output)?;
            emit_text(&events, &content).await;
            return Ok(());
        };

        // Everything that is sent. The part from `turn` on is stored at the end,
        // except `drafts`: rejected answers and what was said about them.
        let history = self.memory.read().await.history().await?;
        // With room for the prompt and the answer.
        let mut messages = Vec::with_capacity(history.len() + 3);
        messages.push(Message::system(self.instructions.as_ref()));
        messages.extend(complete_tool_turns(history));
        let turn = messages.len();
        messages.push(Message::user(prompt).with_images(images));
        let mut drafts = Vec::new();
        let mut retries = 0;

        // Text that a check may still change or refuse is not shown before.
        let held = self.controls.holds_text() || schema.is_some();
        let checks_answers = self.controls.checks_answers() || schema.is_some();
        let use_stream = events.is_watched() && self.config.stream;

        while output.lock().iterations < self.config.max_iterations {
            // Read each time: a tool may have added another one.
            let definitions = self
                .controls
                .filter_definitions(self.tools.read().await.definitions_shared());
            let native = schema.filter(|schema| {
                let tools = (!definitions.is_empty()).then_some(&definitions[..]);
                let request = LlmRequest::new(&messages, tools).with_output(schema);
                self.llm.supports_output_schema(&request)
            });
            if let Some(schema) = schema {
                messages[0].content = self.instructions.as_ref().to_string();
                if native.is_none() {
                    let instruction = schema.instruction();
                    messages[0].content = format!("{}\n\n{instruction}", self.instructions);
                }
            }
            let in_turn = messages.len() - turn;
            let request = self.before_model(&messages, &definitions, native, in_turn);
            let request = request.await?;
            let mut reply = {
                let tools = (!definitions.is_empty()).then_some(&definitions[..]);
                let mut request = LlmRequest::new(&request, tools);
                request.output = native;
                let silent = Emitter::silent();
                let watcher = if held { &silent } else { &events };
                self.call_model(request, watcher, use_stream).await?
            };
            drop(request);
            let was_cut = is_cut(reply.finish_reason.as_deref());
            {
                let mut output = output.lock();
                output.iterations += 1;
                add_usage(&mut output.usage, reply.usage.as_ref());
                output.finish_reason = reply.finish_reason.take();
            }
            self.after_model(&mut reply).await?;

            if reply.tool_calls.is_empty() {
                if schema.is_some() {
                    reply.content = without_fence(reply.content);
                }
                let answer = self.before_answer(&reply.content, schema, retries, output);
                match answer.await? {
                    Answer::Use(content) => {
                        if held {
                            emit_text(&events, &content).await;
                        }
                        output.lock().content = content.clone();
                        // Providers reject an empty message, and once stored it
                        // would be part of every later request.
                        if !content.trim().is_empty() {
                            // Checks of the answer do not see the reasoning,
                            // which may repeat what they took out.
                            let unchanged = content == reply.content;
                            let mut answer = Message::assistant(content);
                            answer.reasoning_content =
                                reply.reasoning_content.filter(|_| unchanged);
                            messages.push(answer);
                        }
                        let first_draft = drafts.first().copied().unwrap_or(usize::MAX);
                        let stored = (messages.into_iter().enumerate().skip(turn))
                            .filter(|(index, _)| !drafts.contains(index))
                            .map(|(index, mut message)| {
                                message.images.clear();
                                if index > first_draft {
                                    forget_context(message.tool_calls.iter_mut().flatten());
                                }
                                message
                            })
                            .collect();
                        self.commit(stored).await?;
                        return Ok(());
                    }
                    Answer::Retry(error) => {
                        retries += 1;
                        if !reply.content.is_empty() {
                            drafts.push(messages.len());
                            messages.push(Message::assistant(reply.content));
                        }
                        drafts.push(messages.len());
                        messages.push(Message::user(format!(
                            "Your answer was not accepted: {error}\nAnswer again without this problem."
                        )));
                        continue;
                    }
                }
            }

            // Text beside tool calls is not an answer. Where answers are
            // checked it stays in the conversation and is not shown.
            if checks_answers {
                output.lock().content.clear();
            } else {
                if held {
                    emit_text(&events, &reply.content).await;
                }
                output.lock().content = reply.content.clone();
            }

            let calls = with_unique_ids(reply.tool_calls);
            let mut asked: Vec<ToolCall> = {
                let tools = self.tools.read().await;
                calls.iter().map(|call| replay_form(call, &tools)).collect()
            };
            let first = {
                let records = &mut output.lock().tool_calls;
                let first = records.len();
                records.extend(calls.iter().map(ToolCallRecord::pending));
                first
            };
            let answers: Vec<Message> = futures::stream::iter(calls.into_iter().zip(first..))
                .map(|(call, index)| {
                    let engine = Arc::clone(&self);
                    engine.call_tool(call, was_cut, events.clone(), output.clone(), index)
                })
                .buffered(self.limits.max_parallel)
                .collect()
                .await;

            if self.controls.has(HookEvent::BeforeTool) {
                let records = &output.lock().tool_calls[first..];
                for (call, record) in asked.iter_mut().zip(records) {
                    show_changed_arguments(call, &record.arguments);
                }
            }
            let mut answer = Message::assistant(reply.content);
            answer.tool_calls = Some(asked);
            answer.reasoning_content = reply.reasoning_content;
            messages.push(answer);
            messages.extend(answers);
        }

        Err(Error::MaxIterations(Box::new(output.lock().clone())))
    }

    /// Get one model reply, passing its text on as it arrives if someone watches.
    async fn call_model(
        &self,
        request: LlmRequest<'_>,
        events: &Emitter,
        use_stream: bool,
    ) -> Result<LlmResponse> {
        if !use_stream {
            let reply = self.llm.respond(request).await?;
            emit_text(events, &reply.content).await;
            return Ok(reply);
        }

        let mut stream = self.llm.respond_events(request).await?;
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
    /// result, so that the model gets exactly one answer per call. Returns that
    /// answer and keeps the record of the call at `index` in `output` current.
    async fn call_tool(
        self: Arc<Self>,
        call: ToolCall,
        was_cut: bool,
        events: Emitter,
        output: Progress,
        index: usize,
    ) -> Message {
        // What hooks want the model to read beside the result.
        let mut notes = Vec::new();
        let mut arguments = parse_arguments(call.arguments())
            .unwrap_or_else(|_| Value::String(call.arguments().to_string()));
        let prepared = self.prepare_tool(&call, was_cut, &mut arguments, &mut notes);
        let prepared = prepared.await;
        let started = prepared.is_ok();
        let result = match prepared {
            Ok((tool, version)) => {
                events
                    .emit(|| AgentEvent::ToolStarted {
                        id: call.id.clone(),
                        name: call.name().to_string(),
                        arguments: arguments.clone(),
                    })
                    .await;
                // Before it runs, as nothing may be left to say so afterwards.
                {
                    let record = &mut output.lock().tool_calls[index];
                    record.arguments = arguments.clone();
                    record.started = true;
                }
                let mut result = match self.run_tool(tool, arguments.clone()).await {
                    Ok(value) => ToolResult::success(call.name(), value),
                    Err(error) => ToolResult::failure(call.name(), error.to_string()),
                };
                self.after_tool(version, &arguments, &mut result, &mut notes)
                    .await;
                result
            }
            Err(reason) => ToolResult::failure(call.name(), reason.to_string()),
        };

        let mut text = shortened(result_text(&result), self.limits.output);
        for note in notes {
            text.push_str("\n\n");
            text.push_str(&note);
        }
        let message = Message::tool(&call.id, text);
        output.lock().tool_calls[index] = ToolCallRecord {
            id: call.id,
            arguments,
            started,
            result,
        };
        events
            .emit(|| AgentEvent::ToolFinished(output.lock().tool_calls[index].clone()))
            .await;
        message
    }

    /// Decide whether a call may run, and with what `arguments`. Returns the tool
    /// and which one of its name it is. An error says why not.
    async fn prepare_tool(
        &self,
        call: &ToolCall,
        was_cut: bool,
        arguments: &mut Value,
        notes: &mut Vec<String>,
    ) -> Result<(Arc<dyn Tool>, u64)> {
        if was_cut {
            self.controls.redact_refused(arguments);
            // Even arguments that parse may be incomplete, and calls may be missing.
            return Err(Error::tool(
                "the reply was cut off while calling tools, so none of its tools were run. \
                 Call again with fewer or shorter calls",
            ));
        }
        if !self.controls.is_tool_allowed(call.name()) {
            self.controls.redact_refused(arguments);
            let mut name = Value::from(call.name());
            self.controls.redact_refused(&mut name);
            return Err(Error::tool(format!(
                "tool '{}' is not allowed by the configured skills",
                name.as_str().unwrap_or_default()
            )));
        }
        // The lock is released before the tool runs, so tools may use the agent.
        let (tool, version) = {
            let tools = self.tools.read().await;
            match tools.get(call.name()) {
                // Under the same lock, so that the two belong together.
                Some(tool) => (tool, self.controls.gate.version(call.name())),
                None => {
                    self.controls.redact_refused(arguments);
                    let mut name = Value::from(call.name());
                    self.controls.redact_refused(&mut name);
                    return Err(unknown_tool(
                        name.as_str().unwrap_or_default(),
                        &tools,
                        &self.controls,
                    ));
                }
            }
        };
        if !arguments.is_object() {
            self.controls.redact_refused(arguments);
            // Says what is wrong, and quotes them.
            parse_arguments(arguments.as_str().unwrap_or_default())?;
            return Err(Error::tool(
                "the arguments are not a JSON object, so the tool was not run",
            ));
        }
        self.before_tool(call, version, arguments, notes).await?;
        Ok((tool, version))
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
                .map_err(|_| {
                    Error::tool(format!(
                        "the tool timed out after {limit:?}; it may have done part of its work"
                    ))
                })?,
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
    /// A run cancelled while it waits for its turn to write stores nothing, so
    /// what is cleared afterwards stays cleared. Once writing has begun, all of
    /// it is stored. Only a memory backend that fails halfway can leave part of a
    /// turn; [`complete_tool_turns`] keeps that from breaking later runs.
    pub(super) async fn commit(&self, turn: Vec<Message>) -> Result<()> {
        let mut memory = Arc::clone(&self.memory).write_owned().await;
        if let Some(session) = &self.session {
            let store = Arc::clone(&session.store);
            let id = self.session_id().to_string();
            let name = self.name.as_ref().to_string();
            return tokio::spawn(async move {
                let entries: Vec<SessionMessage> =
                    turn.iter().map(SessionMessage::from).collect();
                let mut previous: Option<(bool, Vec<SessionMessage>, Option<String>, String)> = None;
                if !entries.is_empty() {
                    let store_save = Arc::clone(&store);
                    let id_save = id.clone();
                    let name_save = name.clone();
                    let entries_save = entries.clone();
                    let prev = tokio::task::spawn_blocking(move || {
                        let existed = store_save.exists(&id_save);
                        let mut snapshot = None;
                        store_save.update(&id_save, &mut |data| {
                            snapshot = Some((
                                existed,
                                data.messages.clone(),
                                data.agent_name.clone(),
                                data.updated_at.clone(),
                            ));
                            if data.agent_name.is_none() {
                                data.agent_name = Some(name_save.clone());
                            }
                            for entry in &entries_save {
                                data.add_message(entry.clone());
                            }
                        })?;
                        Ok::<_, Error>(snapshot)
                    })
                    .await
                    .map_err(|e| Error::memory(format!("saving session failed: {e}")))??;
                    previous = prev;
                }
                if let Err(mem_err) = memory.store_turn(turn).await {
                    if let Some((existed, prev_messages, prev_agent, prev_updated)) = previous {
                        let rollback = tokio::task::spawn_blocking(move || {
                            if !existed {
                                store.delete(&id)
                            } else {
                                store
                                    .update(&id, &mut |data| {
                                        data.messages = prev_messages.clone();
                                        data.agent_name = prev_agent.clone();
                                        data.updated_at = prev_updated.clone();
                                    })
                                    .map(|_| ())
                            }
                        })
                        .await;
                        if let Ok(Err(rb_err)) = rollback {
                            tracing::warn!(
                                error = %rb_err,
                                "failed to roll back session store after memory store_turn error"
                            );
                        }
                    }
                    return Err(mem_err);
                }
                Ok(())
            })
            .await
            .map_err(|e| Error::memory(format!("storing the turn failed: {e}")))?;
        }
        let mut storing = Box::pin(async move { memory.store_turn(turn).await });
        // In-process memory finishes at once. Only a store that has to wait can
        // be cancelled halfway, and only that is worth a task of its own.
        if let std::task::Poll::Ready(stored) = futures::poll!(&mut storing) {
            return stored;
        }
        tokio::spawn(storing)
            .await
            .map_err(|e| Error::memory(format!("storing the turn failed: {e}")))?
    }
}

/// Whether the provider stopped the reply before the model was done.
pub(crate) fn is_cut(finish_reason: Option<&str>) -> bool {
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
/// whose tool arguments are not JSON, or whose tool names they would not accept
/// in a definition (models make up names like `multi_tool_use.parallel`). That
/// would make the bad call fatal; the tool message tells the model what was
/// wrong with it.
fn replay_form(call: &ToolCall, tools: &ToolRegistry) -> ToolCall {
    let mut call = call.clone();
    if !tools.has(call.name()) && validate_tool_name(call.name()).is_err() {
        let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-');
        let name = call.name().chars().take(64);
        call.function.name = name.map(|c| if allowed(c) { c } else { '_' }).collect();
    }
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

fn unknown_tool(name: &str, tools: &ToolRegistry, controls: &Controls) -> Error {
    let mut available: Vec<&str> = tools
        .list()
        .into_iter()
        .filter(|tool| controls.is_tool_allowed(tool))
        .collect();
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

/// Cut the middle out of a long result: the start says what it is, and errors
/// and totals tend to be at the end.
fn shortened(text: String, limit: usize) -> String {
    // Bytes are never fewer than characters, so most results skip the count.
    if text.len() <= limit {
        return text;
    }
    let total = text.chars().count();
    if total <= limit {
        return text;
    }
    let tail = limit / 4;
    let at = |chars: usize| {
        text.char_indices()
            .nth(chars)
            .map_or(text.len(), |(i, _)| i)
    };
    let (head_end, tail_start) = (at(limit - tail), at(total - tail));
    format!(
        "{}\n[... {} characters left out ...]\n{}",
        &text[..head_end],
        total - limit,
        &text[tail_start..]
    )
}

/// Make a call in the conversation show the arguments it ran with. Otherwise
/// the model would see a result that does not match its call, and what a hook
/// redacted would stay in the history.
fn show_changed_arguments(call: &mut ToolCall, used: &Value) {
    let changed = parse_arguments(call.arguments()).is_ok_and(|asked| asked != *used);
    if changed && used.is_object() {
        call.function.arguments = used.to_string();
    }
}

async fn emit_text(events: &Emitter, text: &str) {
    if !text.is_empty() {
        events
            .emit(|| AgentEvent::TextDelta(text.to_string()))
            .await;
    }
}

#[cfg(test)]
mod shorten_tests {
    use super::shortened;

    #[test]
    fn long_results_keep_their_start_and_end() {
        assert_eq!(shortened("short".into(), 8), "short");
        // Eight characters, more than eight bytes.
        assert_eq!(shortened("éééééééé".into(), 8), "éééééééé");
        assert_eq!(
            shortened("aéééééébbbbbyz".into(), 8),
            "aééééé\n[... 6 characters left out ...]\nyz"
        );
    }
}
