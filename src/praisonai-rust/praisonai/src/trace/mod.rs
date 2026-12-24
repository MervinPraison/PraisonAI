//! Trace Module for PraisonAI Rust SDK.
//!
//! Provides tracing and observability for agent execution.
//!
//! - [`Tracer`] and [`TraceContext`] time nested spans and export them.
//! - [`ContextTraceEmitter`] records what happened as a list of events, and
//!   [`AgentRunRecorder`] feeds it from an agent run.
//!
//! # Example
//!
//! ```
//! use praisonai::trace::{SpanKind, TraceContext};
//!
//! let mut trace = TraceContext::new("my-trace");
//! let span = trace.start_span("agent-execution", SpanKind::Internal);
//! // ... do work ...
//! trace.end_span(&span);
//! ```

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant};

use crate::agent::{Agent, AgentEvent};
use crate::error::{Error, Result};
use crate::session::write_private_atomic;
use crate::sync::{catch_panic, read, write};

/// Spans a trace keeps. Later ones are only counted.
const MAX_SPANS: usize = 10_000;

/// Events a [`ContextListSink`] keeps by default.
const DEFAULT_MAX_EVENTS: usize = 10_000;

// =============================================================================
// SPAN KIND
// =============================================================================

/// Kind of span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanKind {
    /// Internal operation
    Internal,
    /// LLM call
    Llm,
    /// Tool call
    Tool,
    /// Agent execution
    Agent,
    /// Workflow execution
    Workflow,
    /// Memory operation
    Memory,
    /// Network/API call
    Network,
    /// Custom
    Custom,
}

impl Default for SpanKind {
    fn default() -> Self {
        SpanKind::Internal
    }
}

// =============================================================================
// SPAN STATUS
// =============================================================================

/// Status of a span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanStatus {
    /// Unset (default)
    Unset,
    /// Success
    Ok,
    /// Error
    Error,
}

impl Default for SpanStatus {
    fn default() -> Self {
        SpanStatus::Unset
    }
}

// =============================================================================
// SPAN
// =============================================================================

/// A span representing a unit of work.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Span {
    /// Span ID
    pub id: String,
    /// Parent span ID
    pub parent_id: Option<String>,
    /// Trace ID
    pub trace_id: String,
    /// Span name
    pub name: String,
    /// Span kind
    pub kind: SpanKind,
    /// Span status
    pub status: SpanStatus,
    /// Start time (as duration since trace start)
    pub start_offset: Duration,
    /// End time (as duration since trace start)
    pub end_offset: Option<Duration>,
    /// Duration
    pub duration: Option<Duration>,
    /// Attributes
    pub attributes: HashMap<String, serde_json::Value>,
    /// Events
    pub events: Vec<SpanEvent>,
    /// Error message (if status is Error)
    pub error_message: Option<String>,
}

impl Span {
    /// Create a new span.
    pub fn new(
        trace_id: impl Into<String>,
        name: impl Into<String>,
        kind: SpanKind,
        start_offset: Duration,
    ) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            parent_id: None,
            trace_id: trace_id.into(),
            name: name.into(),
            kind,
            status: SpanStatus::Unset,
            start_offset,
            end_offset: None,
            duration: None,
            attributes: HashMap::new(),
            events: Vec::new(),
            error_message: None,
        }
    }

    /// Set parent span.
    pub fn with_parent(mut self, parent_id: impl Into<String>) -> Self {
        self.parent_id = Some(parent_id.into());
        self
    }

    /// Add an attribute.
    pub fn set_attribute(&mut self, key: impl Into<String>, value: impl Serialize) {
        self.attributes.insert(key.into(), serde_json::to_value(value).unwrap_or_default());
    }

    /// Add an event.
    pub fn add_event(&mut self, event: SpanEvent) {
        self.events.push(event);
    }

    /// End the span. Its status becomes `Ok`, unless one was set before.
    pub fn end(&mut self, end_offset: Duration) {
        self.end_offset = Some(end_offset);
        self.duration = Some(end_offset.saturating_sub(self.start_offset));
        if self.status == SpanStatus::Unset {
            self.status = SpanStatus::Ok;
        }
    }

    /// Mark as error.
    pub fn set_error(&mut self, message: impl Into<String>) {
        self.status = SpanStatus::Error;
        self.error_message = Some(message.into());
    }

    /// Check if span is ended.
    pub fn is_ended(&self) -> bool {
        self.end_offset.is_some()
    }
}

// =============================================================================
// SPAN EVENT
// =============================================================================

/// An event within a span.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpanEvent {
    /// Event name
    pub name: String,
    /// Timestamp (as duration since trace start)
    pub timestamp: Duration,
    /// Attributes
    pub attributes: HashMap<String, serde_json::Value>,
}

impl SpanEvent {
    /// Create a new event.
    pub fn new(name: impl Into<String>, timestamp: Duration) -> Self {
        Self {
            name: name.into(),
            timestamp,
            attributes: HashMap::new(),
        }
    }

    /// Add an attribute.
    pub fn with_attribute(mut self, key: impl Into<String>, value: impl Serialize) -> Self {
        self.attributes.insert(key.into(), serde_json::to_value(value).unwrap_or_default());
        self
    }
}

// =============================================================================
// TRACE CONTEXT
// =============================================================================

/// Context for a trace.
#[derive(Debug)]
pub struct TraceContext {
    /// Trace ID
    pub id: String,
    /// Trace name
    pub name: String,
    /// Wall-clock start, to compare traces with each other and with logs. Span
    /// times are offsets from it, measured with a monotonic clock.
    pub started_at: chrono::DateTime<chrono::Utc>,
    /// Start time
    start_time: Instant,
    /// All spans
    spans: Vec<Span>,
    /// Current span stack, with the IDs of open spans that were not kept
    span_stack: Vec<String>,
    /// Spans that were not kept
    dropped_spans: usize,
    /// Attributes
    pub attributes: HashMap<String, serde_json::Value>,
}

impl TraceContext {
    /// Create a new trace context.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            name: name.into(),
            started_at: chrono::Utc::now(),
            start_time: Instant::now(),
            spans: Vec::new(),
            span_stack: Vec::new(),
            dropped_spans: 0,
            attributes: HashMap::new(),
        }
    }

    /// Get elapsed time since trace start.
    pub fn elapsed(&self) -> Duration {
        self.start_time.elapsed()
    }

    /// Start a new span.
    ///
    /// Its parent is the most recently started span that has not ended. For
    /// spans that run at the same time, set `parent_id` through
    /// [`get_span_mut`](Self::get_span_mut).
    ///
    /// A trace keeps 10,000 spans. After that, the returned ID belongs to no
    /// span, and `dropped_spans` in the JSON counts it. Until such a span ends,
    /// events and attributes for the current span are dropped too.
    pub fn start_span(&mut self, name: impl Into<String>, kind: SpanKind) -> String {
        let mut span = Span::new(&self.id, name, kind, self.elapsed());
        
        // Set parent if there's a current span
        if let Some(parent_id) = self.span_stack.last() {
            span = span.with_parent(parent_id);
        }

        let span_id = span.id.clone();
        if self.spans.len() >= MAX_SPANS {
            self.dropped_spans += 1;
            // It is the current span all the same, or its data would go to its
            // parent. Bounded, for callers that never end their spans.
            if self.span_stack.len() < 2 * MAX_SPANS {
                self.span_stack.push(span_id.clone());
            }
            return span_id;
        }
        self.spans.push(span);
        self.span_stack.push(span_id.clone());
        span_id
    }

    /// End a span. Ending it again changes nothing.
    pub fn end_span(&mut self, span_id: &str) {
        let end_offset = self.elapsed();

        match self.get_span_mut(span_id) {
            Some(span) if !span.is_ended() => span.end(end_offset),
            Some(_) => {}
            None => tracing::debug!(span_id, "no such span to end"),
        }
        self.span_stack.retain(|id| id != span_id);
    }

    /// Close the spans that were never ended, for example because of an early
    /// return. They get the attribute `unfinished`, and keep the status `Unset`
    /// because nobody said how they went.
    fn close(&mut self) {
        let end_offset = self.elapsed();
        for span in self.spans.iter_mut().filter(|span| !span.is_ended()) {
            let status = span.status;
            span.end(end_offset);
            span.status = status;
            span.set_attribute("unfinished", true);
        }
        self.span_stack.clear();
    }

    /// Get current span ID.
    pub fn current_span_id(&self) -> Option<&str> {
        self.span_stack.last().map(|s| s.as_str())
    }

    /// Get a span by ID.
    pub fn get_span(&self, span_id: &str) -> Option<&Span> {
        self.spans.iter().rev().find(|s| s.id == span_id)
    }

    /// Get mutable span by ID.
    pub fn get_span_mut(&mut self, span_id: &str) -> Option<&mut Span> {
        self.spans.iter_mut().rev().find(|s| s.id == span_id)
    }

    /// Add event to current span.
    pub fn add_event(&mut self, name: impl Into<String>) {
        if let Some(span_id) = self.current_span_id().map(|s| s.to_string()) {
            let event = SpanEvent::new(name, self.elapsed());
            if let Some(span) = self.get_span_mut(&span_id) {
                span.add_event(event);
            }
        }
    }

    /// Set attribute on current span.
    pub fn set_attribute(&mut self, key: impl Into<String>, value: impl Serialize) {
        if let Some(span_id) = self.current_span_id().map(|s| s.to_string()) {
            if let Some(span) = self.get_span_mut(&span_id) {
                span.set_attribute(key, value);
            }
        }
    }

    /// Get all spans.
    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    /// Get span count.
    pub fn span_count(&self) -> usize {
        self.spans.len()
    }

    /// Export to JSON.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "trace_id": self.id,
            "name": self.name,
            "started_at": self.started_at,
            "dropped_spans": self.dropped_spans,
            "spans": self.spans,
            "attributes": self.attributes
        })
    }
}

// =============================================================================
// TRACE EXPORTER
// =============================================================================

/// Trait for trace exporters.
pub trait TraceExporter: Send + Sync {
    /// Export a trace.
    fn export(&self, trace: &TraceContext) -> std::result::Result<(), Box<dyn std::error::Error>>;
}

/// Console exporter (prints to stdout). Attributes are not printed.
#[derive(Debug, Default)]
pub struct ConsoleExporter;

impl TraceExporter for ConsoleExporter {
    fn export(&self, trace: &TraceContext) -> std::result::Result<(), Box<dyn std::error::Error>> {
        // `println!` would panic when stdout is closed. Names can come from a
        // model, so control characters are escaped.
        let mut out = std::io::stdout().lock();
        let name = |name: &str| name.escape_debug().to_string();
        writeln!(out, "=== Trace: {} ({}) ===", name(&trace.name), trace.id)?;
        for span in &trace.spans {
            let status = match span.status {
                SpanStatus::Ok => "✓",
                SpanStatus::Error => "✗",
                SpanStatus::Unset => "?",
            };
            let duration = span.duration.map(|d| format!("{:.2}ms", d.as_secs_f64() * 1000.0))
                .unwrap_or_else(|| "ongoing".to_string());
            writeln!(
                out,
                "  {} [{:?}] {} ({})",
                status,
                span.kind,
                name(&span.name),
                duration
            )?;
        }
        Ok(())
    }
}

/// JSON file exporter.
///
/// The file holds one trace, so each export replaces the one before. It is
/// replaced as a whole and readable by its owner only, because a trace can hold
/// prompts and tool data. Missing directories are created.
#[derive(Debug)]
pub struct JsonFileExporter {
    path: std::path::PathBuf,
}

impl JsonFileExporter {
    /// Create a new JSON file exporter.
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        Self { path: path.into() }
    }
}

impl TraceExporter for JsonFileExporter {
    fn export(&self, trace: &TraceContext) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let json = serde_json::to_string_pretty(&trace.to_json())?;
        write_private_atomic(&self.path, json.as_bytes())?;
        Ok(())
    }
}

// =============================================================================
// GLOBAL TRACER
// =============================================================================

/// Global tracer for convenience.
#[derive(Default)]
pub struct Tracer {
    /// Active traces
    traces: Arc<RwLock<HashMap<String, TraceContext>>>,
    /// Exporters
    exporters: Arc<RwLock<Vec<Arc<dyn TraceExporter>>>>,
}

impl std::fmt::Debug for Tracer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tracer")
            // Counts only: attributes can be private.
            .field("traces", &self.trace_count())
            .field("exporters", &read(&self.exporters).len())
            .finish()
    }
}

impl Tracer {
    /// Create a new tracer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an exporter.
    pub fn add_exporter(&self, exporter: impl TraceExporter + 'static) {
        write(&self.exporters).push(Arc::new(exporter));
    }

    /// Start a new trace.
    pub fn start_trace(&self, name: impl Into<String>) -> String {
        let trace = TraceContext::new(name);
        let id = trace.id.clone();
        write(&self.traces).insert(id.clone(), trace);
        id
    }

    /// End a trace and export. Export failures are logged;
    /// [`try_end_trace`](Self::try_end_trace) returns them.
    pub fn end_trace(&self, trace_id: &str) {
        if let Err(error) = self.try_end_trace(trace_id) {
            tracing::error!(trace_id, %error, "trace not exported");
        }
    }

    /// End a trace and give it to every exporter. Spans that are still open
    /// are closed and marked `unfinished`.
    ///
    /// All exporters run, also if one fails; the error names each failure.
    pub fn try_end_trace(&self, trace_id: &str) -> Result<()> {
        // No lock is held during an export: it can be slow, or use the tracer.
        let mut trace = write(&self.traces)
            .remove(trace_id)
            .ok_or_else(|| Error::config(format!("no active trace '{trace_id}'")))?;
        trace.close();
        let exporters = read(&self.exporters).clone();
        let failures: Vec<String> = exporters
            .iter()
            .filter_map(|exporter| {
                catch_panic(|| exporter.export(&trace).map_err(|e| e.to_string()))
                    .unwrap_or_else(Err)
                    .err()
            })
            .collect();
        if failures.is_empty() {
            Ok(())
        } else {
            Err(Error::io(format!(
                "trace export failed: {}",
                failures.join("; ")
            )))
        }
    }

    /// Start a span in a trace.
    pub fn start_span(&self, trace_id: &str, name: impl Into<String>, kind: SpanKind) -> Option<String> {
        write(&self.traces).get_mut(trace_id).map(|t| t.start_span(name, kind))
    }

    /// End a span in a trace.
    pub fn end_span(&self, trace_id: &str, span_id: &str) {
        if let Some(trace) = write(&self.traces).get_mut(trace_id) {
            trace.end_span(span_id);
        }
    }

    /// Get trace count.
    pub fn trace_count(&self) -> usize {
        read(&self.traces).len()
    }
}

// =============================================================================
// CONTEXT EVENT TYPES (for replay)
// =============================================================================

/// Type of context event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextEventType {
    /// Agent started
    AgentStart,
    /// Agent completed
    AgentEnd,
    /// Tool call started
    ToolStart,
    /// Tool call completed
    ToolEnd,
    /// LLM request started
    LlmStart,
    /// LLM response received
    LlmEnd,
    /// Memory operation
    MemoryOp,
    /// Workflow step
    WorkflowStep,
    /// Error occurred
    Error,
    /// Custom event
    Custom,
}

impl Default for ContextEventType {
    fn default() -> Self {
        Self::Custom
    }
}

/// A context event for replay/debugging.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextEvent {
    /// Event type
    pub event_type: ContextEventType,
    /// Event name
    pub name: String,
    /// Timestamp (milliseconds since epoch)
    pub timestamp_ms: u64,
    /// Agent ID (if applicable)
    pub agent_id: Option<String>,
    /// Agent name (if applicable)
    pub agent_name: Option<String>,
    /// Tool name (if applicable)
    pub tool_name: Option<String>,
    /// Input data
    pub input: Option<serde_json::Value>,
    /// Output data
    pub output: Option<serde_json::Value>,
    /// Error message (if applicable)
    pub error: Option<String>,
    /// Duration in milliseconds (if applicable)
    pub duration_ms: Option<u64>,
    /// Additional metadata
    pub metadata: HashMap<String, serde_json::Value>,
}

impl ContextEvent {
    /// Create a new context event.
    pub fn new(event_type: ContextEventType, name: impl Into<String>) -> Self {
        use std::time::{SystemTime, UNIX_EPOCH};
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        Self {
            event_type,
            name: name.into(),
            timestamp_ms,
            agent_id: None,
            agent_name: None,
            tool_name: None,
            input: None,
            output: None,
            error: None,
            duration_ms: None,
            metadata: HashMap::new(),
        }
    }

    /// Set agent info.
    pub fn agent(mut self, id: impl Into<String>, name: impl Into<String>) -> Self {
        self.agent_id = Some(id.into());
        self.agent_name = Some(name.into());
        self
    }

    /// Set tool name.
    pub fn tool(mut self, name: impl Into<String>) -> Self {
        self.tool_name = Some(name.into());
        self
    }

    /// Set input.
    pub fn input(mut self, input: serde_json::Value) -> Self {
        self.input = Some(input);
        self
    }

    /// Set output.
    pub fn output(mut self, output: serde_json::Value) -> Self {
        self.output = Some(output);
        self
    }

    /// Set error.
    pub fn error(mut self, error: impl Into<String>) -> Self {
        self.error = Some(error.into());
        self
    }

    /// Set duration.
    pub fn duration_ms(mut self, ms: u64) -> Self {
        self.duration_ms = Some(ms);
        self
    }

    /// Add metadata.
    pub fn metadata(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }
}

/// Protocol trait for context trace sinks.
pub trait ContextTraceSinkProtocol: Send + Sync {
    /// Record a context event.
    fn record(&mut self, event: ContextEvent);
    
    /// Get all recorded events.
    fn events(&self) -> &[ContextEvent];
    
    /// Clear all events.
    fn clear(&mut self);
}

/// No-op sink (does nothing, zero overhead).
#[derive(Debug, Default)]
pub struct ContextNoOpSink;

impl ContextTraceSinkProtocol for ContextNoOpSink {
    fn record(&mut self, _event: ContextEvent) {}
    fn events(&self) -> &[ContextEvent] { &[] }
    fn clear(&mut self) {}
}

/// List sink (stores the most recent events in memory, 10,000 by default).
#[derive(Debug)]
pub struct ContextListSink {
    events: Vec<ContextEvent>,
    max_events: usize,
}

impl Default for ContextListSink {
    fn default() -> Self {
        Self {
            events: Vec::new(),
            max_events: DEFAULT_MAX_EVENTS,
        }
    }
}

impl ContextListSink {
    /// Create a new list sink.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set how many events to keep. The oldest are dropped first.
    pub fn with_max_events(mut self, max_events: usize) -> Self {
        self.max_events = max_events;
        self
    }
}

impl ContextTraceSinkProtocol for ContextListSink {
    fn record(&mut self, event: ContextEvent) {
        self.events.push(event);
        // Let it grow to twice the limit, so that not every event moves all
        // the others. `events` hides the surplus.
        if self.events.len() >= self.max_events.saturating_mul(2) {
            let surplus = self.events.len() - self.max_events;
            self.events.drain(..surplus);
        }
    }

    fn events(&self) -> &[ContextEvent] {
        &self.events[self.events.len().saturating_sub(self.max_events)..]
    }
    
    fn clear(&mut self) {
        self.events.clear();
    }
}

const REDACTED: &str = "[REDACTED]";

/// Names whose values are secret. Same list as the Python SDK's trace, except
/// that `auth` must be a whole word, so that `author` is kept. The boundary is
/// an ASCII one: a Unicode `\b` makes the regex engine about 90 times slower on
/// text with a single other character in it.
const SECRET_NAMES: &str = "api[_ -]?key|secret|private[_ -]?key|passwd|password|pwd|token|bearer\
    |authorization|(?-u:\\b)auth(?-u:\\b)|cookie|session|credential|connection[_ -]?string|database_url|db_?url\
    |db_pass|azure_key|gcp_key";

struct Redactor {
    name: regex::Regex,
    pair: regex::Regex,
    userinfo: regex::Regex,
}

/// The patterns are constants, and a test compiles them.
fn redactor() -> Option<&'static Redactor> {
    static REDACTOR: OnceLock<Option<Redactor>> = OnceLock::new();
    REDACTOR
        .get_or_init(|| {
            let regex = |pattern: &str| regex::Regex::new(&format!("(?i){pattern}")).ok();
            Some(Redactor {
                name: regex(SECRET_NAMES)?,
                // `name=value` and `"name": "value"`, with the scheme of an
                // `Authorization: Bearer value` header. What follows can be the
                // next name, as in `auth: api_key = value`. That goes too, since
                // a secret can look like a name (`password=token1=`).
                pair: {
                    let name = format!(r#"(?:{SECRET_NAMES})\w*["']?\s*[:=]\s*["']?"#);
                    let scheme = r"(?:(?:Bearer|Basic|Token|Digest)\s+)?";
                    regex(&format!(
                        r#"({name})(?:{scheme}{name})*{scheme}[^"'\s,}}\]&]+"#
                    ))?
                },
                userinfo: regex(r"\b([a-z][a-z0-9+.\-]*://)[^/?#\s@]+@")?,
            })
        })
        .as_ref()
}

fn redact_text(text: &str) -> String {
    let Some(redactor) = redactor() else {
        return REDACTED.to_string();
    };
    let text = redactor.pair.replace_all(text, format!("${{1}}{REDACTED}"));
    redactor
        .userinfo
        .replace_all(&text, format!("${{1}}{REDACTED}@"))
        .into_owned()
}

/// Replace what looks secret in a value that is about to be shown or logged.
pub(crate) fn redact(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::String(text) => *text = redact_text(text),
        serde_json::Value::Array(items) => items.iter_mut().for_each(redact),
        serde_json::Value::Object(fields) => redact_fields(fields.iter_mut()),
        _ => {}
    }
}

fn redact_fields<'a>(fields: impl Iterator<Item = (&'a String, &'a mut serde_json::Value)>) {
    for (name, value) in fields {
        // `max_tokens: 100` is a count, not a credential.
        let is_count = value.is_number() && name.ends_with("tokens");
        if !is_count && redactor().is_none_or(|r| r.name.is_match(name)) {
            *value = REDACTED.into();
        } else {
            redact(value);
        }
    }
}

/// Context trace emitter.
///
/// Values that look secret are replaced by `[REDACTED]` before they reach the
/// sink: fields named like a credential, `key=value` pairs in text and logins in
/// URLs. This cannot find every secret, so treat a trace as private.
pub struct ContextTraceEmitter {
    sink: Box<dyn ContextTraceSinkProtocol>,
    redact: bool,
}

impl std::fmt::Debug for ContextTraceEmitter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContextTraceEmitter")
            .field("events_count", &self.sink.events().len())
            .finish()
    }
}

impl Default for ContextTraceEmitter {
    fn default() -> Self {
        Self {
            sink: Box::new(ContextNoOpSink),
            // Nothing is kept, so there is nothing to redact.
            redact: false,
        }
    }
}

impl ContextTraceEmitter {
    /// Create with a specific sink.
    pub fn new(sink: impl ContextTraceSinkProtocol + 'static) -> Self {
        Self {
            sink: Box::new(sink),
            redact: true,
        }
    }

    /// Set whether to redact values that look secret. On by default.
    pub fn with_redaction(mut self, redact: bool) -> Self {
        self.redact = redact;
        self
    }

    /// Create with no-op sink (zero overhead).
    pub fn noop() -> Self {
        Self::default()
    }

    /// Create with list sink.
    pub fn with_list_sink() -> Self {
        Self::new(ContextListSink::new())
    }

    /// Emit an event.
    pub fn emit(&mut self, mut event: ContextEvent) {
        if self.redact {
            event.input.iter_mut().for_each(redact);
            event.output.iter_mut().for_each(redact);
            redact_fields(event.metadata.iter_mut());
            if let Some(error) = &mut event.error {
                *error = redact_text(error);
            }
        }
        self.sink.record(event);
    }

    /// Get events.
    pub fn events(&self) -> &[ContextEvent] {
        self.sink.events()
    }

    /// Clear events.
    pub fn clear(&mut self) {
        self.sink.clear();
    }

    /// Emit agent start event.
    pub fn agent_start(&mut self, agent_id: &str, agent_name: &str, input: &str) {
        self.emit(
            ContextEvent::new(ContextEventType::AgentStart, "agent_start")
                .agent(agent_id, agent_name)
                .input(serde_json::json!(input))
        );
    }

    /// Emit agent end event.
    pub fn agent_end(&mut self, agent_id: &str, agent_name: &str, output: &str, duration_ms: u64) {
        self.emit(
            ContextEvent::new(ContextEventType::AgentEnd, "agent_end")
                .agent(agent_id, agent_name)
                .output(serde_json::json!(output))
                .duration_ms(duration_ms)
        );
    }

    /// Emit tool start event.
    pub fn tool_start(&mut self, tool_name: &str, args: serde_json::Value) {
        self.emit(
            ContextEvent::new(ContextEventType::ToolStart, "tool_start")
                .tool(tool_name)
                .input(args)
        );
    }

    /// Emit tool end event.
    pub fn tool_end(&mut self, tool_name: &str, result: serde_json::Value, duration_ms: u64) {
        self.emit(
            ContextEvent::new(ContextEventType::ToolEnd, "tool_end")
                .tool(tool_name)
                .output(result)
                .duration_ms(duration_ms)
        );
    }
}

// =============================================================================
// AGENT RUN RECORDER
// =============================================================================

/// Records an agent run in a [`ContextTraceEmitter`].
///
/// It only watches the event stream, so it combines with anything else that
/// reads it. A run that is dropped before its end has no `AgentEnd` event.
///
/// ```
/// use futures::StreamExt;
/// use praisonai::trace::{AgentRunRecorder, ContextEventType, ContextTraceEmitter};
/// use praisonai::{Agent, MockLlmProvider, StreamConverter, StreamHandler};
///
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> praisonai::Result<()> {
/// let agent = Agent::new()
///     .llm_provider(std::sync::Arc::new(MockLlmProvider::with_response("Hello")))
///     .build()?;
/// let mut recorder =
///     AgentRunRecorder::start(ContextTraceEmitter::with_list_sink(), &agent, "Hi");
/// let events = agent.execute_stream("Hi").inspect(|event| recorder.observe(event));
/// StreamHandler::new().drive(events, StreamConverter::new()).await?;
///
/// let trace = recorder.into_emitter();
/// assert_eq!(trace.events()[1].event_type, ContextEventType::AgentEnd);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct AgentRunRecorder {
    emitter: ContextTraceEmitter,
    agent_id: String,
    agent_name: String,
    started: Instant,
    /// Start of each running tool, by call ID
    tools: HashMap<String, Instant>,
}

fn millis_since(start: Instant) -> u64 {
    start.elapsed().as_millis() as u64
}

impl AgentRunRecorder {
    /// Record the start of a run of `agent`.
    pub fn start(mut emitter: ContextTraceEmitter, agent: &Agent, prompt: &str) -> Self {
        emitter.agent_start(agent.id(), agent.name(), prompt);
        Self {
            emitter,
            agent_id: agent.id().to_string(),
            agent_name: agent.name().to_string(),
            started: Instant::now(),
            tools: HashMap::new(),
        }
    }

    /// Record one item of [`Agent::execute_stream`]. Tool events have the call
    /// ID in their metadata, because tools can overlap.
    pub fn observe(&mut self, event: &Result<AgentEvent>) {
        let event = match event {
            Ok(AgentEvent::TextDelta(_)) => return,
            Ok(AgentEvent::ToolStarted {
                id,
                name,
                arguments,
            }) => {
                self.tools.insert(id.clone(), Instant::now());
                ContextEvent::new(ContextEventType::ToolStart, "tool_start")
                    .tool(name)
                    .input(arguments.clone())
                    .metadata("call_id", id.as_str().into())
            }
            Ok(AgentEvent::ToolFinished(record)) => {
                let mut event = ContextEvent::new(ContextEventType::ToolEnd, "tool_end")
                    .tool(&record.result.name)
                    .output(record.result.value.clone())
                    .metadata("call_id", record.id.as_str().into());
                event.error = record.result.error.clone();
                // A call that was refused never started.
                event.duration_ms = self.tools.remove(&record.id).map(millis_since);
                event
            }
            Ok(AgentEvent::Completed(output)) => self
                .end()
                .output(output.content.as_str().into())
                .metadata("iterations", output.iterations.into())
                .metadata("finish_reason", output.finish_reason.clone().into())
                .metadata(
                    "usage",
                    serde_json::to_value(&output.usage).unwrap_or_default(),
                ),
            Err(error) => self.end().error(error.to_string()),
        };
        self.emitter
            .emit(event.agent(&self.agent_id, &self.agent_name));
    }

    fn end(&self) -> ContextEvent {
        ContextEvent::new(ContextEventType::AgentEnd, "agent_end")
            .duration_ms(millis_since(self.started))
    }

    /// Get the emitter back, with what was recorded.
    pub fn into_emitter(self) -> ContextTraceEmitter {
        self.emitter
    }
}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_span_new() {
        let span = Span::new("trace-1", "test-span", SpanKind::Internal, Duration::ZERO);
        assert_eq!(span.name, "test-span");
        assert_eq!(span.kind, SpanKind::Internal);
        assert!(!span.is_ended());
    }

    #[test]
    fn test_span_end() {
        let mut span = Span::new("trace-1", "test-span", SpanKind::Internal, Duration::ZERO);
        span.end(Duration::from_millis(100));
        
        assert!(span.is_ended());
        assert_eq!(span.status, SpanStatus::Ok);
        assert_eq!(span.duration, Some(Duration::from_millis(100)));
    }

    #[test]
    fn test_span_error() {
        let mut span = Span::new("trace-1", "test-span", SpanKind::Internal, Duration::ZERO);
        span.set_error("Something went wrong");
        
        assert_eq!(span.status, SpanStatus::Error);
        assert_eq!(span.error_message, Some("Something went wrong".to_string()));
    }

    #[test]
    fn test_span_attributes() {
        let mut span = Span::new("trace-1", "test-span", SpanKind::Internal, Duration::ZERO);
        span.set_attribute("key", "value");
        
        assert!(span.attributes.contains_key("key"));
    }

    #[test]
    fn test_trace_context() {
        let mut ctx = TraceContext::new("test-trace");
        
        let span_id = ctx.start_span("span-1", SpanKind::Agent);
        assert_eq!(ctx.span_count(), 1);
        assert_eq!(ctx.current_span_id(), Some(span_id.as_str()));
        
        ctx.end_span(&span_id);
        assert!(ctx.current_span_id().is_none());
    }

    #[test]
    fn test_trace_context_nested_spans() {
        let mut ctx = TraceContext::new("test-trace");
        
        let parent_id = ctx.start_span("parent", SpanKind::Workflow);
        let child_id = ctx.start_span("child", SpanKind::Agent);
        
        // Child should have parent
        let child = ctx.get_span(&child_id).unwrap();
        assert_eq!(child.parent_id, Some(parent_id.clone()));
        
        ctx.end_span(&child_id);
        ctx.end_span(&parent_id);
        
        assert_eq!(ctx.span_count(), 2);
    }

    #[test]
    fn test_span_event() {
        let event = SpanEvent::new("test-event", Duration::from_millis(50))
            .with_attribute("key", "value");
        
        assert_eq!(event.name, "test-event");
        assert!(event.attributes.contains_key("key"));
    }

    #[test]
    fn test_tracer() {
        let tracer = Tracer::new();
        
        let trace_id = tracer.start_trace("test");
        assert_eq!(tracer.trace_count(), 1);
        
        let span_id = tracer.start_span(&trace_id, "span-1", SpanKind::Internal);
        assert!(span_id.is_some());
        
        tracer.end_span(&trace_id, &span_id.unwrap());
        tracer.end_trace(&trace_id);
        
        assert_eq!(tracer.trace_count(), 0);
    }

    #[test]
    fn test_console_exporter() {
        let mut ctx = TraceContext::new("test-trace");
        let span_id = ctx.start_span("test-span", SpanKind::Internal);
        ctx.end_span(&span_id);
        
        let exporter = ConsoleExporter;
        assert!(exporter.export(&ctx).is_ok());
    }

    #[test]
    fn test_trace_to_json() {
        let mut ctx = TraceContext::new("test-trace");
        let span_id = ctx.start_span("test-span", SpanKind::Internal);
        ctx.end_span(&span_id);
        
        let json = ctx.to_json();
        assert!(json.get("trace_id").is_some());
        assert!(json.get("spans").is_some());
    }

    use crate::llm::{MockLlmProvider, ToolCall};
    use futures::StreamExt;
    use serde_json::json;

    #[test]
    fn export_failures_are_reported_and_do_not_stop_other_exporters() {
        struct Fails(bool);
        impl TraceExporter for Fails {
            fn export(
                &self,
                _: &TraceContext,
            ) -> std::result::Result<(), Box<dyn std::error::Error>> {
                if self.0 {
                    panic!("bug");
                }
                Err("disk full".into())
            }
        }
        let dir = crate::fsutil::TempDir::new();
        let path = dir.0.join("new/trace.json");
        let tracer = Tracer::new();
        tracer.add_exporter(Fails(true));
        tracer.add_exporter(Fails(false));
        tracer.add_exporter(JsonFileExporter::new(&path));
        let id = tracer.start_trace("t");
        let error = tracer.try_end_trace(&id).unwrap_err().to_string();
        assert!(
            error.contains("bug") && error.contains("disk full"),
            "{error}"
        );
        assert!(path.exists());
        assert!(tracer.try_end_trace(&id).is_err(), "already ended");
    }

    #[test]
    fn overlapping_spans_keep_a_live_parent() {
        let mut trace = TraceContext::new("t");
        let a = trace.start_span("a", SpanKind::Agent);
        let b = trace.start_span("b", SpanKind::Tool);
        trace.end_span(&a);
        assert_eq!(trace.current_span_id(), Some(b.as_str()));
        trace.end_span(&b);
        let c = trace.start_span("c", SpanKind::Tool);
        assert_eq!(trace.get_span(&c).unwrap().parent_id, None);
    }

    #[test]
    fn spans_and_events_are_bounded() {
        let mut trace = TraceContext::new("t");
        for _ in 0..MAX_SPANS + 2 {
            let id = trace.start_span("s", SpanKind::Internal);
            trace.span_stack.clear();
            trace.end_span(&id);
        }
        assert_eq!(trace.span_count(), MAX_SPANS);
        assert_eq!(trace.to_json()["dropped_spans"], 2);

        for _ in 0..3 * MAX_SPANS {
            trace.start_span("never ended", SpanKind::Internal);
        }
        assert_eq!(trace.span_stack.len(), 2 * MAX_SPANS);

        for max in [0, 1, 3] {
            let mut sink = ContextListSink::new().with_max_events(max);
            for i in 0..10 {
                sink.record(ContextEvent::new(ContextEventType::Custom, i.to_string()));
                assert!(sink.events().len() <= max && sink.events.len() <= 2 * max.max(1));
            }
            assert_eq!(sink.events().len(), max);
            assert_eq!(
                sink.events().last().map(|e| e.name.as_str()),
                (max > 0).then_some("9")
            );
        }
    }

    #[test]
    fn data_of_a_dropped_span_does_not_go_to_its_parent() {
        let mut trace = TraceContext::new("t");
        let root = trace.start_span("root", SpanKind::Agent);
        for _ in 1..MAX_SPANS {
            let id = trace.start_span("s", SpanKind::Internal);
            trace.end_span(&id);
        }
        let dropped = trace.start_span("dropped", SpanKind::Tool);
        trace.set_attribute("tool", "x");
        trace.add_event("called");
        trace.end_span(&dropped);
        trace.set_attribute("own", true);
        let root = trace.get_span(&root).unwrap();
        assert!(root.events.is_empty());
        assert_eq!(root.attributes, HashMap::from([("own".to_string(), json!(true))]));
    }

    #[test]
    fn secrets_are_redacted_before_the_sink() {
        // Put in at run time, so that scanners do not take this for a real one.
        let secret = "REDACT-ME";
        let mut emitter = ContextTraceEmitter::with_list_sink();
        let args = json!({
            "apiKey": secret, "nested": [{"db_password": secret}], "author": "Ann",
            "url": format!("https://user:{secret}@host/?access_token={secret}&page=2"),
            "header": format!("Authorization: Bearer {secret}"), "body": json!({"client_secret": secret}).to_string(),
        });
        emitter.tool_start("http", args.clone());
        emitter.emit(
            ContextEvent::new(ContextEventType::Error, "e")
                .error(format!("login failed: password={secret}"))
                .metadata("token", json!(secret)),
        );
        let shown = serde_json::to_string(emitter.events()).unwrap();
        assert!(!shown.contains(secret), "{shown}");
        assert!(shown.contains("Ann") && shown.contains("page=2"), "{shown}");

        let mut raw = ContextTraceEmitter::with_list_sink().with_redaction(false);
        raw.tool_start("http", args.clone());
        assert_eq!(raw.events()[0].input, Some(args));
    }

    #[test]
    fn auth_is_found_as_a_word_beside_any_script() {
        for text in [
            "“auth: x9”",
            "é auth=x9",
            "éauth=x9",
            "Auth: Bearer x9",
            "auth: x9 é",
            "auth: api_key = x9",
            "使用auth: api_key = x9",
            "请求auth: token: x9",
            "password=tokenx9=",
            "password=token: x9",
        ] {
            assert!(!redact_text(text).contains("x9"), "{text}");
        }
        for text in ["author=x9", "é author: x9", "oauth=x9"] {
            assert_eq!(redact_text(text), text);
        }
    }

    #[tokio::test]
    async fn an_agent_run_is_recorded() {
        let provider = MockLlmProvider::new();
        provider.add_tool_calls(vec![ToolCall::new("c1", "missing", "{}")]);
        provider.add_error(crate::error::Error::llm("down"));
        let agent = Agent::new()
            .name("writer")
            .llm_provider(Arc::new(provider))
            .build()
            .unwrap();

        // The queued error comes first: a failed run.
        let mut trace = ContextTraceEmitter::with_list_sink();
        for _ in 0..2 {
            let mut recorder = AgentRunRecorder::start(trace, &agent, "hi");
            let events = agent.execute_stream("hi");
            events
                .for_each(|e| std::future::ready(recorder.observe(&e)))
                .await;
            trace = recorder.into_emitter();
        }
        use ContextEventType::*;
        let types: Vec<_> = trace.events().iter().map(|e| e.event_type).collect();
        assert_eq!(types, [AgentStart, AgentEnd, AgentStart, ToolEnd, AgentEnd]);
        let events = trace.events();
        assert!(events[1].error.as_ref().unwrap().contains("down"));
        assert!(events[3].error.is_some() && events[3].duration_ms.is_none());
        assert_eq!(events[3].metadata["call_id"], "c1");
        assert_eq!(events[4].output, Some(json!("Mock response")));
        assert_eq!(events[4].metadata["iterations"], 2);
        assert_eq!(events[4].metadata["usage"]["total_tokens"], 60);
        assert!(events
            .iter()
            .all(|e| e.agent_name.as_deref() == Some("writer")));
    }
}
