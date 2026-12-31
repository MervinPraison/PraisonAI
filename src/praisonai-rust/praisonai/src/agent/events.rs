//! What a run reports: its final output, and typed events while it is going.

use std::future::Future;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::Poll;

use futures::stream::{self, BoxStream};
use serde_json::Value;
use tokio::sync::mpsc;

use crate::error::{Error, Result};
use crate::llm::{ToolCall, Usage};
use crate::tools::ToolResult;

/// Everything one agent run produced.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct RunOutput {
    /// The text of the last model reply.
    pub content: String,
    /// Why the last model reply ended, as the provider named it. `"length"`
    /// means `content` was cut off at the token limit.
    pub finish_reason: Option<String>,
    /// Tokens summed over the model calls that reported usage, or `None` if
    /// none did.
    pub usage: Option<Usage>,
    /// Number of model calls made.
    pub iterations: usize,
    /// Every tool call the model asked for, in order, including the ones that
    /// failed or were not run.
    pub tool_calls: Vec<ToolCallRecord>,
    /// What guardrails and the output schema objected to without ending the
    /// run: answers that were sent back, failures that were let through, and the reason if `content`
    /// is a fallback.
    pub guardrail_failures: Vec<String>,
}

impl RunOutput {
    /// Whether a tool was started, so that a repeat can do things twice.
    pub(crate) fn has_effects(&self) -> bool {
        self.tool_calls.iter().any(|call| call.started)
    }
}

/// A tool call the model asked for, and what came of it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ToolCallRecord {
    /// Call ID. Unique within one model reply, also when the provider sent
    /// none or repeated one.
    pub id: String,
    /// The arguments used. Arguments that could not be parsed are kept as the
    /// raw string. `Null` if the run ended before the call was checked.
    pub arguments: Value,
    /// Whether the tool was started. If so, it may have had effects even if
    /// `result` is a failure.
    pub started: bool,
    /// Tool name and outcome. A call that was not run is a failure that says why.
    pub result: ToolResult,
}

impl ToolCallRecord {
    /// A call that is not settled yet. This is what stays if the run ends first.
    pub(super) fn pending(call: &ToolCall) -> Self {
        Self {
            id: call.id.clone(),
            // Checks may still take secrets out of them.
            arguments: Value::Null,
            started: false,
            result: ToolResult::failure(call.name(), "the run ended before this call was finished"),
        }
    }
}

/// What a run has done so far. The caller keeps a clone, so it still knows after
/// a panic, or after a timeout dropped the run.
#[derive(Clone, Default)]
pub(crate) struct Progress(Arc<Mutex<RunOutput>>);

impl Progress {
    /// Hold this only within a statement: tools of one reply report side by side.
    pub(super) fn lock(&self) -> MutexGuard<'_, RunOutput> {
        // No change can panic halfway through, so poisoning is ignored.
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Take the result of a run that succeeded.
    pub(super) fn take(&self) -> RunOutput {
        std::mem::take(&mut self.lock())
    }

    /// `error` as the reason why the run ended, with what the run did.
    pub(crate) fn interrupted(&self, error: Error) -> Error {
        // A copy: the run may still be cancelled while it reports this error.
        let run = self.lock().clone();
        error.after_run(run)
    }
}

/// Progress of a streamed run. See [`Agent::execute_stream`](super::Agent::execute_stream).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum AgentEvent {
    /// More text from the model. Text can also come before tool calls.
    ///
    /// Not what the model marks as commentary, as OpenAI's models can do before
    /// they call tools. It is in `reasoning_content` of the message in the
    /// history. It is given as text if the reply has neither other text nor calls,
    /// or if the mark came after the text.
    ///
    /// With an output schema, an output guardrail, a policy, or a hook on
    /// `AfterLlm` or `AfterAgent`, text arrives in one piece once it passed them.
    TextDelta(String),
    /// A tool is about to run. Tools of one reply can run at the same time, so
    /// match events by `id`.
    ToolStarted {
        /// Call ID, the same as in the matching `ToolFinished`.
        id: String,
        /// Tool name.
        name: String,
        /// The arguments the tool receives.
        arguments: Value,
    },
    /// A tool call is settled. A call that was rejected without running
    /// (denied, unknown tool, unusable arguments) has no `ToolStarted`.
    ToolFinished(ToolCallRecord),
    /// The run succeeded. Always the last event of a successful stream.
    Completed(RunOutput),
}

/// Stream returned by [`Agent::execute_stream`](super::Agent::execute_stream).
pub type AgentEventStream = BoxStream<'static, Result<AgentEvent>>;

/// Where the loop reports progress: a stream's reader, or nobody.
#[derive(Clone)]
pub(super) struct Emitter(Option<mpsc::Sender<AgentEvent>>);

impl Emitter {
    /// For runs that nobody watches.
    pub(super) fn silent() -> Self {
        Self(None)
    }

    pub(super) fn is_watched(&self) -> bool {
        self.0.is_some()
    }

    /// Report an event, waiting until the reader has room for it. The event is
    /// only built when somebody is watching.
    pub(super) async fn emit(&self, event: impl FnOnce() -> AgentEvent + Send) {
        if let Some(sender) = &self.0 {
            // The reader and the run are dropped together, so this cannot fail
            // while the run is still being polled.
            let _ = sender.send(event()).await;
        }
    }
}

/// Turn a run into a stream of its events.
///
/// The run is polled by the stream itself, not by a background task, so it
/// advances only while it is read and dropping the stream cancels it.
pub(super) fn stream_run<F>(start: impl FnOnce(Emitter) -> F) -> AgentEventStream
where
    F: Future<Output = Result<RunOutput>> + Send + 'static,
{
    let (sender, mut events) = mpsc::channel(1);
    let mut run = Some(Box::pin(start(Emitter(Some(sender)))));
    let mut last = None;

    Box::pin(stream::poll_fn(move |cx| loop {
        // Deliver what was reported before the outcome of the run.
        match events.poll_recv(cx) {
            Poll::Ready(Some(event)) => return Poll::Ready(Some(Ok(event))),
            Poll::Ready(None) if run.is_none() => return Poll::Ready(last.take()),
            Poll::Pending if run.is_none() => return Poll::Pending,
            _ => {}
        }
        if let Some(active) = run.as_mut() {
            match active.as_mut().poll(cx) {
                Poll::Ready(outcome) => {
                    last = Some(outcome.map(AgentEvent::Completed));
                    run = None;
                }
                // It may have reported something before it had to wait.
                Poll::Pending => {
                    return match events.poll_recv(cx) {
                        Poll::Ready(Some(event)) => Poll::Ready(Some(Ok(event))),
                        // No more events, but the outcome is still to come: the
                        // run may be waiting for an `OnError` hook.
                        _ => Poll::Pending,
                    };
                }
            }
        }
    }))
}
