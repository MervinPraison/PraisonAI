//! Streaming Module
//!
//! This module provides streaming event handling for LLM responses:
//! - `StreamEvent` - Streaming event representation
//! - `StreamEventType` - Types of streaming events
//! - `StreamMetrics` - Timing metrics for streaming
//! - `StreamCallback` - Callback trait for handling events
//!
//! - `StreamHandler` - Runs an agent and reports its events to callbacks
//! - `StreamConverter` - Turns engine events into `StreamEvent`s
//!
//! The engine itself reports [`AgentEvent`]s and [`LlmEvent`]s. Use those for new
//! Rust code; use this module where one flat, serializable event is wanted, as in
//! the Python SDK.
//!
//! # Example
//!
//! ```
//! use praisonai::streaming::{StreamCollector, StreamHandler};
//! use praisonai::{Agent, MockLlmProvider};
//! use std::sync::{Arc, Mutex};
//!
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() -> praisonai::Result<()> {
//! let agent = Agent::new()
//!     .llm_provider(Arc::new(MockLlmProvider::with_response("Hello")))
//!     .build()?;
//! let collector = Arc::new(Mutex::new(StreamCollector::new()));
//! let mut handler = StreamHandler::new();
//! handler.add_callback(Arc::clone(&collector));
//!
//! let output = handler.run_agent(&agent, "Hi").await?;
//! assert_eq!(output.content, "Hello");
//! assert_eq!(collector.lock().unwrap().get_content(), "Hello");
//! # Ok(())
//! # }
//! ```

use async_trait::async_trait;
use futures::{FutureExt, Stream, StreamExt};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use crate::agent::{Agent, AgentEvent, RunOutput};
use crate::error::{Error, Result};
use crate::llm::{LlmEvent, ToolCall, Usage};
use crate::sync::catch_panic;

// =============================================================================
// STREAM EVENT TYPE
// =============================================================================

/// Types of streaming events emitted during LLM response streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamEventType {
    /// Before API call is made
    RequestStart,
    /// When HTTP headers arrive
    HeadersReceived,
    /// First content delta received (TTFT marker). Carries its text, which is
    /// not repeated in a `DeltaText`.
    FirstToken,
    /// Text content delta
    DeltaText,
    /// Tool call delta
    DeltaToolCall,
    /// Tool call complete
    ToolCallEnd,
    /// Final content delta
    LastToken,
    /// Stream completed successfully
    StreamEnd,
    /// Error during streaming
    Error,
}

impl std::fmt::Display for StreamEventType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RequestStart => write!(f, "request_start"),
            Self::HeadersReceived => write!(f, "headers_received"),
            Self::FirstToken => write!(f, "first_token"),
            Self::DeltaText => write!(f, "delta_text"),
            Self::DeltaToolCall => write!(f, "delta_tool_call"),
            Self::ToolCallEnd => write!(f, "tool_call_end"),
            Self::LastToken => write!(f, "last_token"),
            Self::StreamEnd => write!(f, "stream_end"),
            Self::Error => write!(f, "error"),
        }
    }
}

// =============================================================================
// TOOL CALL DATA
// =============================================================================

/// Tool call data for streaming events.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallData {
    /// Tool name. Empty in a delta that does not carry it.
    pub name: String,
    /// Tool arguments (partial JSON)
    pub arguments: String,
    /// Tool call ID
    pub id: Option<String>,
    /// Index in the tool calls array
    pub index: Option<usize>,
}

impl ToolCallData {
    /// Create new tool call data
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            arguments: String::new(),
            id: None,
            index: None,
        }
    }

    /// Set arguments
    pub fn arguments(mut self, args: impl Into<String>) -> Self {
        self.arguments = args.into();
        self
    }

    /// Set ID
    pub fn id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Set index
    pub fn index(mut self, index: usize) -> Self {
        self.index = Some(index);
        self
    }
}

// =============================================================================
// STREAM EVENT
// =============================================================================

fn epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// A single streaming event emitted during LLM response streaming.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamEvent {
    /// Event type
    pub event_type: StreamEventType,
    /// Timestamp (milliseconds since epoch)
    pub timestamp: u64,
    /// Text content for DeltaText events
    pub content: Option<String>,
    /// Tool call data for DeltaToolCall events
    pub tool_call: Option<ToolCallData>,
    /// Additional metadata
    pub metadata: HashMap<String, String>,
    /// Error message for Error events
    pub error: Option<String>,
    /// Whether this is reasoning/thinking content
    pub is_reasoning: bool,
    /// Agent ID for multi-agent scenarios
    pub agent_id: Option<String>,
    /// Session ID for tracking
    pub session_id: Option<String>,
    /// Run ID for correlation
    pub run_id: Option<String>,
}

impl StreamEvent {
    /// Create a new stream event
    pub fn new(event_type: StreamEventType) -> Self {
        Self {
            event_type,
            timestamp: epoch_ms(),
            content: None,
            tool_call: None,
            metadata: HashMap::new(),
            error: None,
            is_reasoning: false,
            agent_id: None,
            session_id: None,
            run_id: None,
        }
    }

    /// Set content
    pub fn content(mut self, content: impl Into<String>) -> Self {
        self.content = Some(content.into());
        self
    }

    /// Set tool call
    pub fn tool_call(mut self, tool_call: ToolCallData) -> Self {
        self.tool_call = Some(tool_call);
        self
    }

    /// Set error
    pub fn error(mut self, error: impl Into<String>) -> Self {
        self.error = Some(error.into());
        self
    }

    /// Set as reasoning content
    pub fn reasoning(mut self, is_reasoning: bool) -> Self {
        self.is_reasoning = is_reasoning;
        self
    }

    /// Set agent ID
    pub fn agent_id(mut self, id: impl Into<String>) -> Self {
        self.agent_id = Some(id.into());
        self
    }

    /// Set session ID
    pub fn session_id(mut self, id: impl Into<String>) -> Self {
        self.session_id = Some(id.into());
        self
    }

    /// Set run ID
    pub fn run_id(mut self, id: impl Into<String>) -> Self {
        self.run_id = Some(id.into());
        self
    }

    /// Add metadata
    pub fn metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Create a request start event
    pub fn request_start() -> Self {
        Self::new(StreamEventType::RequestStart)
    }

    /// Create a first token event
    pub fn first_token(content: impl Into<String>) -> Self {
        Self::new(StreamEventType::FirstToken).content(content)
    }

    /// Create a delta text event
    pub fn delta_text(content: impl Into<String>) -> Self {
        Self::new(StreamEventType::DeltaText).content(content)
    }

    /// Create a stream end event
    pub fn stream_end() -> Self {
        Self::new(StreamEventType::StreamEnd)
    }

    /// Create an error event
    pub fn error_event(message: impl Into<String>) -> Self {
        Self::new(StreamEventType::Error).error(message)
    }
}

// =============================================================================
// STREAM METRICS
// =============================================================================

/// Timing metrics for a streaming response.
///
/// A time of 0 means that it did not happen. Durations that are unknown, or
/// negative because the system clock was set back, are 0.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StreamMetrics {
    /// Request start time (ms)
    pub request_start: u64,
    /// Headers received time (ms)
    pub headers_received: u64,
    /// First token time (ms)
    pub first_token: u64,
    /// Last token time (ms)
    pub last_token: u64,
    /// Stream end time (ms)
    pub stream_end: u64,
    /// Number of text deltas. Providers often send one token per delta, but
    /// not always; the exact count is in the usage they report.
    pub token_count: usize,
    /// Internal start instant for precise timing
    #[serde(skip)]
    start_instant: Option<Instant>,
}

impl StreamMetrics {
    /// Create new metrics
    pub fn new() -> Self {
        Self {
            start_instant: Some(Instant::now()),
            ..Default::default()
        }
    }

    /// Time To First Token in milliseconds
    pub fn ttft_ms(&self) -> u64 {
        if self.first_token > 0 && self.request_start > 0 {
            self.first_token.saturating_sub(self.request_start)
        } else {
            0
        }
    }

    /// Stream duration in milliseconds
    pub fn stream_duration_ms(&self) -> u64 {
        if self.last_token > 0 && self.first_token > 0 {
            self.last_token.saturating_sub(self.first_token)
        } else {
            0
        }
    }

    /// Total time in milliseconds
    pub fn total_time_ms(&self) -> u64 {
        if self.stream_end > 0 && self.request_start > 0 {
            self.stream_end.saturating_sub(self.request_start)
        } else {
            0
        }
    }

    /// Text deltas per second (see `token_count`)
    pub fn tokens_per_second(&self) -> f64 {
        let duration_ms = self.stream_duration_ms();
        if duration_ms > 0 && self.token_count > 0 {
            (self.token_count as f64 * 1000.0) / duration_ms as f64
        } else {
            0.0
        }
    }

    /// Update metrics from a stream event
    pub fn update_from_event(&mut self, event: &StreamEvent) {
        match event.event_type {
            StreamEventType::RequestStart => {
                self.request_start = event.timestamp;
            }
            StreamEventType::HeadersReceived => {
                self.headers_received = event.timestamp;
            }
            StreamEventType::FirstToken => {
                self.first_token = event.timestamp;
                self.last_token = event.timestamp;
                self.token_count = 1;
            }
            StreamEventType::DeltaText => {
                // The marker events are optional: a cut stream has no
                // `LastToken`, and some producers send no `FirstToken`.
                if self.first_token == 0 {
                    self.first_token = event.timestamp;
                }
                self.last_token = event.timestamp;
                self.increment_tokens();
            }
            StreamEventType::LastToken => {
                self.last_token = event.timestamp;
            }
            StreamEventType::StreamEnd => {
                self.stream_end = event.timestamp;
            }
            _ => {}
        }
    }

    /// Mark request start
    pub fn mark_request_start(&mut self) {
        self.request_start = epoch_ms();
        self.start_instant = Some(Instant::now());
    }

    /// Mark first token
    pub fn mark_first_token(&mut self) {
        self.first_token = self.now_ms();
        self.token_count = 1;
    }

    /// Mark last token
    pub fn mark_last_token(&mut self) {
        self.last_token = self.now_ms();
    }

    /// Mark stream end
    pub fn mark_stream_end(&mut self) {
        self.stream_end = self.now_ms();
    }

    /// Increment token count
    pub fn increment_tokens(&mut self) {
        self.token_count = self.token_count.saturating_add(1);
    }

    /// Now, measured from the marked start so that a change of the system
    /// clock does not distort the durations.
    fn now_ms(&self) -> u64 {
        match self.start_instant {
            Some(start) if self.request_start > 0 => self
                .request_start
                .saturating_add(start.elapsed().as_millis() as u64),
            _ => epoch_ms(),
        }
    }
}

// =============================================================================
// STREAM CALLBACK
// =============================================================================

/// Trait for synchronous stream event callbacks.
pub trait StreamCallback: Send + Sync {
    /// Called when a stream event is emitted
    fn on_event(&self, event: &StreamEvent);
}

/// Lets a callback be shared, so that its owner can read what it gathered.
impl<T: StreamCallback + ?Sized> StreamCallback for Arc<T> {
    fn on_event(&self, event: &StreamEvent) {
        (**self).on_event(event);
    }
}

/// Trait for asynchronous stream event callbacks.
#[async_trait]
pub trait AsyncStreamCallback: Send + Sync {
    /// Called when a stream event is emitted (async)
    async fn on_event(&self, event: &StreamEvent);
}

// =============================================================================
// STREAM HANDLER
// =============================================================================

enum Callback {
    Sync(Box<dyn StreamCallback>),
    Async(Box<dyn AsyncStreamCallback>),
}

/// Handler for managing stream callbacks.
///
/// Callbacks run in the order they were added, one after another. One that
/// panics is logged and does not affect the others or the run.
#[derive(Default)]
pub struct StreamHandler {
    callbacks: Vec<Callback>,
}

impl StreamHandler {
    /// Create a new stream handler
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a callback. It runs on the thread that runs the agent, so it should
    /// not block; use an async callback to wait for something.
    pub fn add_callback(&mut self, callback: impl StreamCallback + 'static) {
        self.callbacks.push(Callback::Sync(Box::new(callback)));
    }

    /// Add an async callback. The run waits for it, so a slow one slows the
    /// run down instead of letting events pile up.
    pub fn add_async_callback(&mut self, callback: impl AsyncStreamCallback + 'static) {
        self.callbacks.push(Callback::Async(Box::new(callback)));
    }

    /// Emit an event to all callbacks. Async callbacks cannot run here and are
    /// skipped with a warning; see [`emit_async`](Self::emit_async).
    pub fn emit(&self, event: &StreamEvent) {
        for callback in &self.callbacks {
            match callback {
                Callback::Sync(callback) => {
                    log_panic(catch_panic(|| callback.on_event(event)));
                }
                Callback::Async(_) => {
                    tracing::warn!("async stream callback skipped; use StreamHandler::emit_async");
                }
            }
        }
    }

    /// Emit an event to all callbacks, and wait for the async ones.
    pub async fn emit_async(&self, event: &StreamEvent) {
        for callback in &self.callbacks {
            log_panic(match callback {
                Callback::Sync(callback) => catch_panic(|| callback.on_event(event)),
                Callback::Async(callback) => AssertUnwindSafe(callback.on_event(event))
                    .catch_unwind()
                    .await
                    .map_err(|_| "it panicked".to_string()),
            });
        }
    }

    /// Run an agent and report its progress to the callbacks.
    ///
    /// The same run as [`Agent::execute`], which it returns the output of. All
    /// events carry the agent's ID and one run ID.
    pub async fn run_agent(&self, agent: &Agent, prompt: &str) -> Result<RunOutput> {
        let converter = StreamConverter::new()
            .agent_id(agent.id())
            .run_id(uuid::Uuid::new_v4().to_string());
        self.drive(agent.execute_stream(prompt), converter).await
    }

    /// Report the events of a stream to the callbacks, for example one from
    /// [`Agent::execute_stream`] with something else attached to it.
    ///
    /// The callbacks see `RequestStart` first, and `StreamEnd` or `Error` last.
    pub async fn drive(
        &self,
        events: impl Stream<Item = Result<AgentEvent>>,
        mut converter: StreamConverter,
    ) -> Result<RunOutput> {
        let mut events = std::pin::pin!(events);
        self.emit_async(&converter.event(StreamEventType::RequestStart))
            .await;
        let error = loop {
            match events.next().await {
                Some(Ok(event)) => {
                    for event in converter.agent_event(&event) {
                        self.emit_async(&event).await;
                    }
                    if let AgentEvent::Completed(output) = event {
                        return Ok(output);
                    }
                }
                Some(Err(error)) => break error,
                None => break Error::agent("the event stream ended before the run completed"),
            }
        };
        let event = converter.event(StreamEventType::Error);
        self.emit_async(&event.error(error.to_string())).await;
        Err(error)
    }

    /// Get callback count
    pub fn callback_count(&self) -> usize {
        self.callbacks.len()
    }
}

fn log_panic(result: std::result::Result<(), String>) {
    if let Err(error) = result {
        tracing::error!(%error, "stream callback failed");
    }
}

// =============================================================================
// STREAM CONVERTER
// =============================================================================

/// Turns the engine's events into [`StreamEvent`]s, for one run or reply.
///
/// | Engine event | Stream events |
/// |---|---|
/// | first text delta | `FirstToken` |
/// | more text | `DeltaText` |
/// | [`LlmEvent::ToolCallDelta`], [`AgentEvent::ToolStarted`] | `DeltaToolCall` |
/// | tool call in [`LlmEvent::Completed`], [`AgentEvent::ToolFinished`] | `ToolCallEnd` |
/// | `Completed` | `LastToken` if there was text, then `StreamEnd` |
///
/// The end of a tool that an agent ran has `success`, and `error` if it failed,
/// in its metadata. `StreamEnd` has `finish_reason`, `prompt_tokens`,
/// `completion_tokens` and `total_tokens` there, as far as they are known.
#[derive(Debug, Clone, Default)]
pub struct StreamConverter {
    agent_id: Option<String>,
    run_id: Option<String>,
    /// When the latest text arrived.
    last_text: Option<u64>,
}

impl StreamConverter {
    /// Create a new converter
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the agent ID of every event
    pub fn agent_id(mut self, id: impl Into<String>) -> Self {
        self.agent_id = Some(id.into());
        self
    }

    /// Set the run ID of every event
    pub fn run_id(mut self, id: impl Into<String>) -> Self {
        self.run_id = Some(id.into());
        self
    }

    /// Convert an event of an agent run
    pub fn agent_event(&mut self, event: &AgentEvent) -> Vec<StreamEvent> {
        match event {
            AgentEvent::TextDelta(text) => vec![self.text(text)],
            AgentEvent::ToolStarted {
                id,
                name,
                arguments,
            } => {
                let call = ToolCallData::new(name)
                    .arguments(arguments.to_string())
                    .id(id);
                vec![self.event(StreamEventType::DeltaToolCall).tool_call(call)]
            }
            AgentEvent::ToolFinished(record) => {
                let call = ToolCallData::new(&record.result.name)
                    .arguments(record.arguments.to_string())
                    .id(&record.id);
                let mut event = self
                    .event(StreamEventType::ToolCallEnd)
                    .tool_call(call)
                    .metadata("success", record.result.success.to_string());
                if let Some(error) = &record.result.error {
                    event = event.metadata("error", error);
                }
                vec![event]
            }
            AgentEvent::Completed(output) => self.end(&output.finish_reason, &output.usage),
        }
    }

    /// Convert an event of a single model reply
    pub fn llm_event(&mut self, event: &LlmEvent) -> Vec<StreamEvent> {
        match event {
            LlmEvent::TextDelta(text) => vec![self.text(text)],
            LlmEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments,
            } => {
                let mut call = ToolCallData::new(name.clone().unwrap_or_default())
                    .arguments(arguments)
                    .index(*index);
                call.id = id.clone();
                vec![self.event(StreamEventType::DeltaToolCall).tool_call(call)]
            }
            LlmEvent::Completed(reply) => {
                let ended = |(index, call): (usize, &ToolCall)| {
                    let data = ToolCallData::new(&call.function.name)
                        .arguments(&call.function.arguments)
                        .id(&call.id)
                        .index(index);
                    self.event(StreamEventType::ToolCallEnd).tool_call(data)
                };
                let mut events: Vec<_> = reply.tool_calls.iter().enumerate().map(ended).collect();
                events.extend(self.end(&reply.finish_reason, &reply.usage));
                events
            }
        }
    }

    /// An event of this run
    fn event(&self, event_type: StreamEventType) -> StreamEvent {
        StreamEvent {
            agent_id: self.agent_id.clone(),
            run_id: self.run_id.clone(),
            ..StreamEvent::new(event_type)
        }
    }

    fn text(&mut self, text: &str) -> StreamEvent {
        let event = self.event(match self.last_text {
            None => StreamEventType::FirstToken,
            Some(_) => StreamEventType::DeltaText,
        });
        self.last_text = Some(event.timestamp);
        event.content(text)
    }

    fn end(&self, finish_reason: &Option<String>, usage: &Option<Usage>) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if let Some(timestamp) = self.last_text {
            events.push(StreamEvent {
                timestamp,
                ..self.event(StreamEventType::LastToken)
            });
        }
        let mut end = self.event(StreamEventType::StreamEnd);
        if let Some(reason) = finish_reason {
            end = end.metadata("finish_reason", reason);
        }
        if let Some(usage) = usage {
            end = end
                .metadata("prompt_tokens", usage.prompt_tokens.to_string())
                .metadata("completion_tokens", usage.completion_tokens.to_string())
                .metadata("total_tokens", usage.total_tokens.to_string());
        }
        events.push(end);
        events
    }
}

// =============================================================================
// STREAM COLLECTOR
// =============================================================================

/// Collects stream events and accumulated content.
///
/// To use it as a callback, add an `Arc<Mutex<StreamCollector>>` to a
/// [`StreamHandler`]. It keeps every event, so use one per run.
#[derive(Debug, Default)]
pub struct StreamCollector {
    /// Collected events
    pub events: Vec<StreamEvent>,
    /// Accumulated answer text, without reasoning
    pub content: String,
    /// Metrics
    pub metrics: StreamMetrics,
}

impl StreamCollector {
    /// Create a new collector
    pub fn new() -> Self {
        Self {
            metrics: StreamMetrics::new(),
            ..Default::default()
        }
    }

    /// Process an event
    pub fn process(&mut self, event: StreamEvent) {
        // Update metrics
        self.metrics.update_from_event(&event);

        // Accumulate content
        if let (Some(content), false) = (&event.content, event.is_reasoning) {
            self.content.push_str(content);
        }

        // Store event
        self.events.push(event);
    }

    /// Get final content
    pub fn get_content(&self) -> &str {
        &self.content
    }

    /// Get event count
    pub fn event_count(&self) -> usize {
        self.events.len()
    }

    /// Check if streaming completed successfully
    pub fn is_complete(&self) -> bool {
        self.events
            .iter()
            .any(|e| e.event_type == StreamEventType::StreamEnd)
    }

    /// Check if there was an error
    pub fn has_error(&self) -> bool {
        self.events
            .iter()
            .any(|e| e.event_type == StreamEventType::Error)
    }

    /// Get error message if any
    pub fn get_error(&self) -> Option<&str> {
        self.events
            .iter()
            .find(|e| e.event_type == StreamEventType::Error)
            .and_then(|e| e.error.as_deref())
    }
}

impl StreamCallback for Mutex<StreamCollector> {
    fn on_event(&self, event: &StreamEvent) {
        self.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .process(event.clone());
    }
}

/// Does nothing, because a callback cannot change what it is not allowed to
/// lock. Use `Mutex<StreamCollector>` instead.
impl StreamCallback for StreamCollector {
    fn on_event(&self, _event: &StreamEvent) {
        tracing::warn!("a StreamCollector without a Mutex collects nothing as a callback");
    }
}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stream_event_type_display() {
        assert_eq!(StreamEventType::RequestStart.to_string(), "request_start");
        assert_eq!(StreamEventType::DeltaText.to_string(), "delta_text");
        assert_eq!(StreamEventType::StreamEnd.to_string(), "stream_end");
    }

    #[test]
    fn test_stream_event_creation() {
        let event = StreamEvent::new(StreamEventType::DeltaText)
            .content("Hello")
            .agent_id("agent-1")
            .session_id("session-1");

        assert_eq!(event.event_type, StreamEventType::DeltaText);
        assert_eq!(event.content, Some("Hello".to_string()));
        assert_eq!(event.agent_id, Some("agent-1".to_string()));
        assert_eq!(event.session_id, Some("session-1".to_string()));
    }

    #[test]
    fn test_stream_event_helpers() {
        let start = StreamEvent::request_start();
        assert_eq!(start.event_type, StreamEventType::RequestStart);

        let delta = StreamEvent::delta_text("content");
        assert_eq!(delta.event_type, StreamEventType::DeltaText);
        assert_eq!(delta.content, Some("content".to_string()));

        let end = StreamEvent::stream_end();
        assert_eq!(end.event_type, StreamEventType::StreamEnd);

        let error = StreamEvent::error_event("Something went wrong");
        assert_eq!(error.event_type, StreamEventType::Error);
        assert_eq!(error.error, Some("Something went wrong".to_string()));
    }

    #[test]
    fn test_tool_call_data() {
        let tool_call = ToolCallData::new("search")
            .arguments(r#"{"query": "test"}"#)
            .id("call-123");

        assert_eq!(tool_call.name, "search");
        assert_eq!(tool_call.arguments, r#"{"query": "test"}"#);
        assert_eq!(tool_call.id, Some("call-123".to_string()));
    }

    #[test]
    fn test_stream_metrics() {
        let mut metrics = StreamMetrics::new();

        // Simulate events
        let start = StreamEvent::new(StreamEventType::RequestStart);
        metrics.update_from_event(&start);

        let first = StreamEvent::new(StreamEventType::FirstToken);
        metrics.update_from_event(&first);

        for _ in 0..10 {
            let delta = StreamEvent::new(StreamEventType::DeltaText);
            metrics.update_from_event(&delta);
        }

        let last = StreamEvent::new(StreamEventType::LastToken);
        metrics.update_from_event(&last);

        let end = StreamEvent::new(StreamEventType::StreamEnd);
        metrics.update_from_event(&end);

        assert_eq!(metrics.token_count, 11); // 1 first + 10 deltas
        assert!(metrics.request_start > 0);
        assert!(metrics.stream_end > 0);
    }

    #[test]
    fn test_stream_collector() {
        let mut collector = StreamCollector::new();

        collector.process(StreamEvent::request_start());
        collector.process(StreamEvent::first_token("Hello"));
        collector.process(StreamEvent::delta_text(" "));
        collector.process(StreamEvent::delta_text("World"));
        collector.process(StreamEvent::stream_end());

        assert_eq!(collector.get_content(), "Hello World");
        assert_eq!(collector.event_count(), 5);
        assert!(collector.is_complete());
        assert!(!collector.has_error());
    }

    #[test]
    fn test_stream_collector_with_error() {
        let mut collector = StreamCollector::new();

        collector.process(StreamEvent::request_start());
        collector.process(StreamEvent::error_event("Connection failed"));

        assert!(collector.has_error());
        assert_eq!(collector.get_error(), Some("Connection failed"));
        assert!(!collector.is_complete());
    }

    #[test]
    fn test_stream_handler() {
        struct TestCallback {
            count: std::sync::atomic::AtomicUsize,
        }

        impl StreamCallback for TestCallback {
            fn on_event(&self, _event: &StreamEvent) {
                self.count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }

        let mut handler = StreamHandler::new();
        let callback = TestCallback {
            count: std::sync::atomic::AtomicUsize::new(0),
        };

        // We need to use Arc for shared ownership
        use std::sync::Arc;
        let callback = Arc::new(callback);

        struct ArcCallback(Arc<TestCallback>);
        impl StreamCallback for ArcCallback {
            fn on_event(&self, event: &StreamEvent) {
                self.0.on_event(event);
            }
        }

        handler.add_callback(ArcCallback(callback.clone()));

        handler.emit(&StreamEvent::request_start());
        handler.emit(&StreamEvent::delta_text("test"));
        handler.emit(&StreamEvent::stream_end());

        assert_eq!(callback.count.load(std::sync::atomic::Ordering::SeqCst), 3);
    }

    #[test]
    fn test_metrics_calculations() {
        let mut metrics = StreamMetrics::default();
        metrics.request_start = 1000;
        metrics.first_token = 1100;
        metrics.last_token = 2000;
        metrics.stream_end = 2100;
        metrics.token_count = 100;

        assert_eq!(metrics.ttft_ms(), 100);
        assert_eq!(metrics.stream_duration_ms(), 900);
        assert_eq!(metrics.total_time_ms(), 1100);
        assert!((metrics.tokens_per_second() - 111.11).abs() < 1.0);
    }

    use crate::llm::{LlmResponse, MockLlmProvider};
    use crate::tools::Tool;
    use serde_json::{json, Value};

    struct Echo;

    #[async_trait]
    impl Tool for Echo {
        fn name(&self) -> &str {
            "echo"
        }
        fn description(&self) -> &str {
            "Echo"
        }
        fn parameters_schema(&self) -> Value {
            json!({"type": "object"})
        }
        async fn execute(&self, args: Value) -> Result<Value> {
            Ok(args)
        }
    }

    fn agent(provider: MockLlmProvider) -> Agent {
        Agent::new()
            .tool(Echo)
            .llm_provider(Arc::new(provider))
            .build()
            .unwrap()
    }

    fn collecting() -> (StreamHandler, Arc<Mutex<StreamCollector>>) {
        let collector = Arc::new(Mutex::new(StreamCollector::new()));
        let mut handler = StreamHandler::new();
        handler.add_callback(collector.clone());
        (handler, collector)
    }

    fn types(events: &[StreamEvent]) -> Vec<StreamEventType> {
        events.iter().map(|event| event.event_type).collect()
    }

    #[tokio::test]
    async fn an_agent_run_reaches_the_callbacks() {
        use StreamEventType::*;
        let provider = MockLlmProvider::new();
        provider.add_tool_calls(vec![ToolCall::new("c1", "echo", r#"{"x":1}"#)]);
        provider.add_response("Let me see. ");
        provider.add_response("Done");
        let agent = agent(provider);

        struct Slow(Arc<Mutex<usize>>);
        #[async_trait]
        impl AsyncStreamCallback for Slow {
            async fn on_event(&self, event: &StreamEvent) {
                tokio::task::yield_now().await;
                *self.0.lock().unwrap() += 1;
                assert_ne!(event.event_type, FirstToken, "panics are isolated");
            }
        }
        let count = Arc::new(Mutex::new(0));
        let (mut handler, collector) = collecting();
        handler.add_async_callback(Slow(count.clone()));

        let output = handler.run_agent(&agent, "hi").await.unwrap();
        assert_eq!(output.content, "Done");
        let collector = collector.lock().unwrap();
        assert_eq!(
            types(&collector.events),
            [
                RequestStart,
                FirstToken,
                DeltaToolCall,
                ToolCallEnd,
                DeltaText,
                LastToken,
                StreamEnd
            ]
        );
        assert_eq!(*count.lock().unwrap(), 7);
        assert_eq!(collector.content, "Let me see. Done");
        assert!(collector.metrics.first_token > 0 && collector.metrics.stream_end > 0);
        let tool = collector.events[3].tool_call.as_ref().unwrap();
        assert_eq!(
            (tool.name.as_str(), tool.id.as_deref()),
            ("echo", Some("c1"))
        );
        assert_eq!(collector.events[3].metadata["success"], "true");
        assert_eq!(collector.events[6].metadata["finish_reason"], "stop");
        assert_eq!(collector.events[6].metadata["total_tokens"], "60");
        let run = &collector.events[0].run_id;
        assert!(run.is_some() && collector.events.iter().all(|e| e.run_id == *run));
        assert_eq!(collector.events[0].agent_id.as_deref(), Some(agent.id()));
    }

    #[tokio::test]
    async fn a_failed_or_cut_run_ends_with_an_error_event() {
        let provider = MockLlmProvider::new();
        provider.add_error(Error::llm("down"));
        let (handler, collector) = collecting();
        let error = handler.run_agent(&agent(provider), "hi").await.unwrap_err();
        assert!(error.to_string().contains("down"));
        assert!(collector
            .lock()
            .unwrap()
            .get_error()
            .unwrap()
            .contains("down"));

        let (handler, collector) = collecting();
        let cut = futures::stream::iter([Ok(AgentEvent::TextDelta("Hel".into()))]);
        assert!(handler.drive(cut, StreamConverter::new()).await.is_err());
        let collector = collector.lock().unwrap();
        assert!(collector.has_error() && !collector.is_complete());
        assert_eq!(collector.content, "Hel");
    }

    #[test]
    fn model_events_are_converted() {
        use StreamEventType::*;
        let mut converter = StreamConverter::new();
        let delta = converter.llm_event(&LlmEvent::ToolCallDelta {
            index: 1,
            id: None,
            name: None,
            arguments: "{\"q".into(),
        });
        let call = delta[0].tool_call.as_ref().unwrap();
        assert_eq!((call.index, call.arguments.as_str()), (Some(1), "{\"q"));

        let end = converter.llm_event(&LlmEvent::Completed(LlmResponse {
            content: String::new(),
            tool_calls: vec![ToolCall::new("c", "echo", "{}")],
            finish_reason: Some("tool_calls".into()),
            usage: None,
            ..Default::default()
        }));
        assert_eq!(
            types(&end),
            [ToolCallEnd, StreamEnd],
            "no text, so no LastToken"
        );
    }

    #[test]
    fn reasoning_is_not_part_of_the_answer() {
        let mut collector = StreamCollector::new();
        collector.process(StreamEvent::delta_text("hmm").reasoning(true));
        collector.process(StreamEvent::delta_text("42"));
        assert_eq!(collector.get_content(), "42");
    }
}
