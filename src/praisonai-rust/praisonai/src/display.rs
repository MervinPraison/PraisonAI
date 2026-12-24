//! Display and callback system for PraisonAI
//!
//! This module provides display functions and callback registration matching the Python SDK's
//! main.py display system.
//!
//! # Features
//!
//! - Display functions for various output types (interaction, tool calls, errors, etc.)
//! - Callback registration for custom display handling
//! - Approval callback for dangerous operations
//! - Color palette for consistent UI
//!
//! # Example
//!
//! ```rust,ignore
//! use praisonai::display::{register_display_callback, display_interaction, DisplayType};
//!
//! // Register a custom callback
//! register_display_callback(DisplayType::Interaction, |event| {
//!     println!("Agent: {} said: {}", event.agent_name, event.content);
//! });
//!
//! // Display an interaction
//! display_interaction("assistant", "Hello!", None);
//! ```

use crate::error::{Error, Result};
use async_trait::async_trait;
use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{self, Write};
use std::sync::{Arc, Mutex, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

// =============================================================================
// COLOR PALETTE
// =============================================================================

/// PraisonAI color palette for consistent UI
#[derive(Debug, Clone)]
pub struct ColorPalette {
    /// Agent identity color
    pub agent: &'static str,
    /// Agent text color
    pub agent_text: &'static str,
    /// Task/Question color
    pub task: &'static str,
    /// Task text color
    pub task_text: &'static str,
    /// Working/Processing color
    pub working: &'static str,
    /// Working text color
    pub working_text: &'static str,
    /// Response/Output color
    pub response: &'static str,
    /// Response text color
    pub response_text: &'static str,
    /// Tool calls color
    pub tool: &'static str,
    /// Tool text color
    pub tool_text: &'static str,
    /// Reasoning color
    pub reasoning: &'static str,
    /// Reasoning text color
    pub reasoning_text: &'static str,
    /// Error/Warning color
    pub error: &'static str,
    /// Error text color
    pub error_text: &'static str,
    /// Metrics color
    pub metrics: &'static str,
    /// Metrics text color
    pub metrics_text: &'static str,
}

/// Default PraisonAI color palette
pub static PRAISON_COLORS: Lazy<ColorPalette> = Lazy::new(|| ColorPalette {
    agent: "#86A789",
    agent_text: "#D2E3C8",
    task: "#FF9B9B",
    task_text: "#FFE5E5",
    working: "#FFB347",
    working_text: "#FFF3E0",
    response: "#4A90D9",
    response_text: "#E3F2FD",
    tool: "#9B7EDE",
    tool_text: "#EDE7F6",
    reasoning: "#78909C",
    reasoning_text: "#ECEFF1",
    error: "#E57373",
    error_text: "#FFEBEE",
    metrics: "#B4B4B3",
    metrics_text: "#FAFAFA",
});

/// Working animation frames
pub static WORKING_FRAMES: &[&str] = &["●○○", "○●○", "○○●", "○●○"];

/// Working animation phases
pub static WORKING_PHASES: &[&str] = &[
    "Analyzing query...",
    "Processing context...",
    "Generating response...",
    "Finalizing output...",
];

// =============================================================================
// DISPLAY TYPES
// =============================================================================

/// Types of display events
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplayType {
    /// Agent interaction (prompt/response)
    Interaction,
    /// Self-reflection output
    SelfReflection,
    /// Tool call execution
    ToolCall,
    /// Error message
    Error,
    /// Generating/working status
    Generating,
    /// Instruction display
    Instruction,
    /// Reasoning steps
    Reasoning,
    /// Working status animation
    Working,
}

impl std::fmt::Display for DisplayType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DisplayType::Interaction => write!(f, "interaction"),
            DisplayType::SelfReflection => write!(f, "self_reflection"),
            DisplayType::ToolCall => write!(f, "tool_call"),
            DisplayType::Error => write!(f, "error"),
            DisplayType::Generating => write!(f, "generating"),
            DisplayType::Instruction => write!(f, "instruction"),
            DisplayType::Reasoning => write!(f, "reasoning"),
            DisplayType::Working => write!(f, "working"),
        }
    }
}

// =============================================================================
// DISPLAY EVENT
// =============================================================================

/// Event data passed to display callbacks
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DisplayEvent {
    /// Type of display event
    pub display_type: DisplayType,
    /// Agent name (if applicable)
    pub agent_name: Option<String>,
    /// Content to display
    pub content: String,
    /// Tool name (for tool calls)
    pub tool_name: Option<String>,
    /// Tool arguments (for tool calls)
    pub tool_args: Option<serde_json::Value>,
    /// Tool result (for tool calls)
    pub tool_result: Option<String>,
    /// Error message (for errors)
    pub error_message: Option<String>,
    /// Additional metadata
    pub metadata: HashMap<String, serde_json::Value>,
}

impl DisplayEvent {
    /// Create a new display event
    pub fn new(display_type: DisplayType, content: impl Into<String>) -> Self {
        Self {
            display_type,
            agent_name: None,
            content: content.into(),
            tool_name: None,
            tool_args: None,
            tool_result: None,
            error_message: None,
            metadata: HashMap::new(),
        }
    }

    /// Set agent name
    pub fn agent(mut self, name: impl Into<String>) -> Self {
        self.agent_name = Some(name.into());
        self
    }

    /// Set tool name
    pub fn tool(mut self, name: impl Into<String>) -> Self {
        self.tool_name = Some(name.into());
        self
    }

    /// Set tool arguments
    pub fn args(mut self, args: serde_json::Value) -> Self {
        self.tool_args = Some(args);
        self
    }

    /// Set tool result
    pub fn result(mut self, result: impl Into<String>) -> Self {
        self.tool_result = Some(result.into());
        self
    }

    /// Set error message
    pub fn error(mut self, error: impl Into<String>) -> Self {
        self.error_message = Some(error.into());
        self
    }

    /// Add metadata
    pub fn meta(mut self, key: impl Into<String>, value: impl Into<serde_json::Value>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }
}

// =============================================================================
// CALLBACK TYPES
// =============================================================================

/// Synchronous display callback function type
pub type SyncDisplayCallback = Box<dyn Fn(&DisplayEvent) + Send + Sync>;

/// Asynchronous display callback function type
pub type AsyncDisplayCallback = Box<
    dyn Fn(&DisplayEvent) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>
        + Send
        + Sync,
>;

/// Approval decision for dangerous operations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    /// Approve the operation
    Approve,
    /// Deny the operation
    Deny,
    /// Approve all similar operations
    ApproveAll,
    /// Deny all similar operations
    DenyAll,
}

/// Risk level for operations requiring approval, in ascending order
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskLevel {
    /// Low risk operation
    Low,
    /// Medium risk operation
    Medium,
    /// High risk operation
    High,
    /// Critical risk operation
    Critical,
}

/// Approval callback function type
pub type ApprovalCallback =
    Box<dyn Fn(&str, &serde_json::Value, RiskLevel) -> ApprovalDecision + Send + Sync>;

// =============================================================================
// APPROVAL
// =============================================================================

/// An operation that needs someone's approval.
///
/// Not `Debug` on purpose: the arguments may hold secrets.
#[derive(Clone)]
#[non_exhaustive]
pub struct ApprovalRequest {
    /// The tool, or the hook event when it is not about a tool
    pub tool_name: String,
    /// The exact arguments it will run with. If `event` is set, what is to be
    /// let through instead: a message, a tool's result.
    pub arguments: serde_json::Value,
    /// How dangerous it is
    pub risk_level: RiskLevel,
    /// Why approval is needed
    pub reason: Option<String>,
    /// The agent that wants to do it
    pub agent_name: Option<String>,
    /// The session it belongs to
    pub session_id: Option<String>,
    /// The hook event that asks, such as `after_tool`. `None` when the question
    /// is whether the tool may run.
    pub event: Option<String>,
    /// Texts that hooks want the model to read, if a policy demands approval for
    /// them. Approving lets them through too, this once: such a request is never
    /// answered by an earlier "approve all", nor does its answer become one.
    pub notes: Vec<String>,
    /// Which tool of this name it is about, see [`ApprovalGate::version`].
    /// `None` for the current one.
    pub(crate) tool_version: Option<u64>,
}

impl ApprovalRequest {
    /// Create a request
    pub fn new(
        tool_name: impl Into<String>,
        arguments: serde_json::Value,
        risk_level: RiskLevel,
    ) -> Self {
        Self {
            tool_name: tool_name.into(),
            arguments,
            risk_level,
            reason: None,
            agent_name: None,
            session_id: None,
            event: None,
            notes: Vec::new(),
            tool_version: None,
        }
    }

    /// What "all" means in an answer to this request.
    fn scope(&self) -> Scope {
        (self.event.clone(), self.tool_name.clone())
    }
}

/// The asking event and the tool. Letting a tool run says nothing about letting
/// its results through.
type Scope = (Option<String>, String);

/// Decides about operations that need approval.
///
/// Implementations may wait as long as they need, e.g. for a person.
#[async_trait]
pub trait Approver: Send + Sync {
    /// Decide about one operation.
    async fn approve(&self, request: &ApprovalRequest) -> ApprovalDecision;
}

/// Lets agents share one approver.
#[async_trait]
impl<T: Approver + ?Sized> Approver for Arc<T> {
    async fn approve(&self, request: &ApprovalRequest) -> ApprovalDecision {
        (**self).approve(request).await
    }
}

/// The approver that uses the callback set with [`register_approval_callback`].
/// Denies when none is set.
#[derive(Debug, Clone, Copy, Default)]
pub struct CallbackApprover;

#[async_trait]
impl Approver for CallbackApprover {
    async fn approve(&self, request: &ApprovalRequest) -> ApprovalDecision {
        let request = request.clone();
        // The callback may wait for keyboard input, which would stall the
        // runtime. A panic in it denies.
        tokio::task::spawn_blocking(move || {
            let ask = |what: &serde_json::Value| {
                request_approval(&request.tool_name, what, request.risk_level)
            };
            let decision = ask(&request.arguments);
            let denied = matches!(decision, ApprovalDecision::Deny | ApprovalDecision::DenyAll);
            if denied || request.notes.is_empty() {
                return decision;
            }
            // The callback has no parameter for notes, so they are a question of
            // their own.
            ask(&serde_json::json!({ "notes": request.notes }))
        })
        .await
        .unwrap_or(ApprovalDecision::Deny)
    }
}

/// One agent's approver, together with its "approve all" and "deny all"
/// answers.
///
/// Those answers apply to later calls of the same tool, but not to its results,
/// which are a question of their own. "Approve all" covers calls up to the risk
/// level it was given for; riskier ones are asked again.
pub struct ApprovalGate {
    approver: Arc<dyn Approver>,
    remembered: Mutex<Remembered>,
}

#[derive(Default)]
struct Remembered {
    /// The highest approved risk, or `None` when always denied.
    answers: HashMap<Scope, Option<RiskLevel>>,
    /// How often another tool has taken a name.
    versions: HashMap<String, u64>,
}

impl Remembered {
    fn version(&self, tool: &str) -> u64 {
        self.versions.get(tool).copied().unwrap_or_default()
    }
}

impl ApprovalGate {
    /// Create a gate for one agent
    pub fn new(approver: impl Approver + 'static) -> Self {
        Self {
            approver: Arc::new(approver),
            remembered: Mutex::default(),
        }
    }

    /// `Ok` if the operation may go ahead, otherwise an error saying that it
    /// was denied.
    pub async fn authorize(&self, request: &ApprovalRequest) -> Result<()> {
        let tool = &request.tool_name;
        let scope = request.scope();
        let (version, known) = {
            let remembered = self.remembered();
            let current = remembered.version(tool);
            let version = request.tool_version.unwrap_or(current);
            let applies = version == current && request.notes.is_empty();
            let known = remembered.answers.get(&scope).copied();
            // A "deny all" always applies.
            (version, known.filter(|risk| applies || risk.is_none()))
        };
        let approved = match known {
            Some(None) => false,
            Some(Some(risk)) if request.risk_level <= risk => true,
            _ => match self.approver.approve(request).await {
                ApprovalDecision::Approve => true,
                ApprovalDecision::Deny => false,
                ApprovalDecision::ApproveAll => {
                    let mut remembered = self.remembered();
                    // Not if another tool took the name while this was decided.
                    if request.notes.is_empty() && remembered.version(tool) == version {
                        let answers = &mut remembered.answers;
                        let entry = answers.entry(scope).or_insert(Some(request.risk_level));
                        // A "deny all" given meanwhile stands.
                        *entry = entry.map(|risk| risk.max(request.risk_level));
                    }
                    true
                }
                ApprovalDecision::DenyAll => {
                    self.remembered().answers.insert(scope, None);
                    false
                }
            },
        };
        if approved {
            return Ok(());
        }
        let reason = match &request.reason {
            Some(reason) => format!(" ({reason})"),
            None => String::new(),
        };
        Err(Error::tool(format!(
            "approval for '{tool}' was denied{reason}"
        )))
    }

    /// Ask again about `tool`, because another one has taken its name. A "deny
    /// all" stands.
    pub(crate) fn forget_approvals(&self, tool: &str) {
        let mut remembered = self.remembered();
        *remembered.versions.entry(tool.to_string()).or_default() += 1;
        remembered
            .answers
            .retain(|(_, name), approved| name != tool || approved.is_none());
    }

    /// Tells the tools apart that have had this name. Read it together with the
    /// tool: a decision about an earlier one must not count for a later one.
    pub(crate) fn version(&self, tool: &str) -> u64 {
        self.remembered().version(tool)
    }

    fn remembered(&self) -> std::sync::MutexGuard<'_, Remembered> {
        self.remembered
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

impl Default for ApprovalGate {
    fn default() -> Self {
        Self::new(CallbackApprover)
    }
}

// =============================================================================
// CALLBACK REGISTRY
// =============================================================================

/// Global callback registry.
///
/// Callbacks are `Arc`s so that they can be called after the lock is released:
/// one may register or clear callbacks, or wait for a person.
struct CallbackRegistry {
    sync_callbacks: HashMap<DisplayType, Vec<Arc<SyncDisplayCallback>>>,
    async_callbacks: HashMap<DisplayType, Vec<Arc<AsyncDisplayCallback>>>,
    approval_callback: Option<Arc<ApprovalCallback>>,
}

impl CallbackRegistry {
    fn new() -> Self {
        Self {
            sync_callbacks: HashMap::new(),
            async_callbacks: HashMap::new(),
            approval_callback: None,
        }
    }
}

static CALLBACK_REGISTRY: Lazy<RwLock<CallbackRegistry>> =
    Lazy::new(|| RwLock::new(CallbackRegistry::new()));

fn read_registry() -> RwLockReadGuard<'static, CallbackRegistry> {
    CALLBACK_REGISTRY
        .read()
        .unwrap_or_else(PoisonError::into_inner)
}

fn write_registry() -> RwLockWriteGuard<'static, CallbackRegistry> {
    CALLBACK_REGISTRY
        .write()
        .unwrap_or_else(PoisonError::into_inner)
}

// =============================================================================
// CALLBACK REGISTRATION
// =============================================================================

/// Register a synchronous display callback
pub fn register_display_callback<F>(display_type: DisplayType, callback: F)
where
    F: Fn(&DisplayEvent) + Send + Sync + 'static,
{
    let mut registry = write_registry();
    registry
        .sync_callbacks
        .entry(display_type)
        .or_default()
        .push(Arc::new(Box::new(callback)));
}

/// Register an asynchronous display callback.
///
/// The `display_*` functions and verbose teams call only synchronous callbacks.
/// These here run when you call [`execute_async_callbacks`] or
/// [`execute_callbacks`].
pub fn register_async_display_callback<F, Fut>(display_type: DisplayType, callback: F)
where
    F: Fn(&DisplayEvent) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let mut registry = write_registry();
    registry
        .async_callbacks
        .entry(display_type)
        .or_default()
        .push(Arc::new(Box::new(move |event| Box::pin(callback(event)))));
}

/// Register an approval callback for dangerous operations
pub fn register_approval_callback<F>(callback: F)
where
    F: Fn(&str, &serde_json::Value, RiskLevel) -> ApprovalDecision + Send + Sync + 'static,
{
    let mut registry = write_registry();
    registry.approval_callback = Some(Arc::new(Box::new(callback)));
}

/// Alias for register_display_callback (consistent naming)
pub fn add_display_callback<F>(display_type: DisplayType, callback: F)
where
    F: Fn(&DisplayEvent) + Send + Sync + 'static,
{
    register_display_callback(display_type, callback);
}

/// Alias for register_approval_callback (consistent naming)
pub fn add_approval_callback<F>(callback: F)
where
    F: Fn(&str, &serde_json::Value, RiskLevel) -> ApprovalDecision + Send + Sync + 'static,
{
    register_approval_callback(callback);
}

/// Remove the approval callback. Every request that would reach it is denied
/// until one is set again.
///
/// This does not take back an earlier `ApproveAll`: an [`ApprovalGate`] answers
/// from it without asking. Create a new gate (or agent) to revoke those.
pub fn remove_approval_callback() {
    write_registry().approval_callback = None;
}

/// Clear all callbacks for a display type
pub fn clear_display_callbacks(display_type: DisplayType) {
    let mut registry = write_registry();
    registry.sync_callbacks.remove(&display_type);
    registry.async_callbacks.remove(&display_type);
}

/// Clear all callbacks
pub fn clear_all_callbacks() {
    let mut registry = write_registry();
    registry.sync_callbacks.clear();
    registry.async_callbacks.clear();
    registry.approval_callback = None;
}

// =============================================================================
// CALLBACK EXECUTION
// =============================================================================

/// Execute synchronous callbacks for a display event
pub fn execute_sync_callbacks(event: &DisplayEvent) {
    run_sync_callbacks(event);
}

/// Whether there were any. The registry is read once, so a callback that is
/// removed meanwhile cannot leave the event with nobody.
fn run_sync_callbacks(event: &DisplayEvent) -> bool {
    let callbacks = read_registry()
        .sync_callbacks
        .get(&event.display_type)
        .cloned();
    let handled = callbacks.is_some();
    for callback in callbacks.into_iter().flatten() {
        callback(event);
    }
    handled
}

/// Execute asynchronous callbacks for a display event
pub async fn execute_async_callbacks(event: &DisplayEvent) {
    let callbacks = read_registry()
        .async_callbacks
        .get(&event.display_type)
        .cloned()
        .unwrap_or_default();
    for callback in callbacks {
        callback(event).await;
    }
}

/// Execute all callbacks (sync and async) for a display event
pub async fn execute_callbacks(event: &DisplayEvent) {
    execute_sync_callbacks(event);
    execute_async_callbacks(event).await;
}

/// Request approval for a dangerous operation from the registered callback.
///
/// Denies if there is none. `ApproveAll` and `DenyAll` are returned as given;
/// [`ApprovalGate`] is what remembers them.
pub fn request_approval(
    function_name: &str,
    arguments: &serde_json::Value,
    risk_level: RiskLevel,
) -> ApprovalDecision {
    let callback = read_registry().approval_callback.clone();
    match callback {
        Some(callback) => callback(function_name, arguments, risk_level),
        None => ApprovalDecision::Deny,
    }
}

// =============================================================================
// DISPLAY FUNCTIONS
// =============================================================================

/// Pass the event to the callbacks, or print it if there are none.
///
/// A failed write is ignored: `println!` would panic on a closed pipe.
fn emit(event: &DisplayEvent, print: impl FnOnce(&mut dyn Write) -> io::Result<()>) {
    if run_sync_callbacks(event) {
        return;
    }
    if event.display_type == DisplayType::Error {
        let _ = print(&mut io::stderr().lock());
    } else {
        let _ = print(&mut io::stdout().lock());
    }
}

/// Display an agent interaction
pub fn display_interaction(agent_name: &str, content: &str, response_type: Option<&str>) {
    let event = DisplayEvent::new(DisplayType::Interaction, content)
        .agent(agent_name)
        .meta("response_type", response_type.unwrap_or("response"));

    emit(&event, |out| writeln!(out, "[{}] {}", agent_name, content));
}

/// Display an instruction
pub fn display_instruction(agent_name: &str, instruction: &str) {
    let event = DisplayEvent::new(DisplayType::Instruction, instruction).agent(agent_name);

    emit(&event, |out| {
        writeln!(out, "📋 [{}] Instruction: {}", agent_name, instruction)
    });
}

/// Display a tool call
pub fn display_tool_call(
    agent_name: &str,
    tool_name: &str,
    arguments: &serde_json::Value,
    result: Option<&str>,
) {
    let mut event = DisplayEvent::new(DisplayType::ToolCall, format!("Calling {}", tool_name))
        .agent(agent_name)
        .tool(tool_name)
        .args(arguments.clone());

    if let Some(r) = result {
        event = event.result(r);
    }

    emit(&event, |out| {
        writeln!(
            out,
            "🔧 [{}] Tool: {} with args: {}",
            agent_name, tool_name, arguments
        )?;
        if let Some(r) = result {
            writeln!(out, "   Result: {}", r)?;
        }
        Ok(())
    });
}

/// Display an error
pub fn display_error(agent_name: Option<&str>, error_message: &str) {
    let mut event = DisplayEvent::new(DisplayType::Error, error_message).error(error_message);

    if let Some(name) = agent_name {
        event = event.agent(name);
    }

    emit(&event, |out| {
        if let Some(name) = agent_name {
            writeln!(out, "❌ [{}] Error: {}", name, error_message)?;
        } else {
            writeln!(out, "❌ Error: {}", error_message)?;
        }
        Ok(())
    });
}

/// Display generating/working status
pub fn display_generating(agent_name: &str, status: &str) {
    let event = DisplayEvent::new(DisplayType::Generating, status).agent(agent_name);

    emit(&event, |out| {
        writeln!(out, "⏳ [{}] {}", agent_name, status)
    });
}

/// Display reasoning steps
pub fn display_reasoning_steps(agent_name: &str, steps: &[String]) {
    let content = steps.join("\n");
    let event = DisplayEvent::new(DisplayType::Reasoning, &content)
        .agent(agent_name)
        .meta("step_count", steps.len());

    emit(&event, |out| {
        writeln!(out, "🧠 [{}] Reasoning:", agent_name)?;
        for (i, step) in steps.iter().enumerate() {
            writeln!(out, "   {}. {}", i + 1, step)?;
        }
        Ok(())
    });
}

/// Display working status with animation frame
pub fn display_working_status(agent_name: &str, phase_index: usize, frame_index: usize) {
    let phase = WORKING_PHASES
        .get(phase_index % WORKING_PHASES.len())
        .unwrap_or(&"Working...");
    let frame = WORKING_FRAMES
        .get(frame_index % WORKING_FRAMES.len())
        .unwrap_or(&"...");

    let event = DisplayEvent::new(DisplayType::Working, format!("{} {}", frame, phase))
        .agent(agent_name)
        .meta("phase_index", phase_index)
        .meta("frame_index", frame_index);

    emit(&event, |out| {
        write!(out, "\r{} [{}] {}", frame, agent_name, phase)?;
        out.flush()
    });
}

/// Display self-reflection output
pub fn display_self_reflection(agent_name: &str, reflection: &str, iteration: usize) {
    let event = DisplayEvent::new(DisplayType::SelfReflection, reflection)
        .agent(agent_name)
        .meta("iteration", iteration);

    emit(&event, |out| {
        writeln!(
            out,
            "🔄 [{}] Reflection (iteration {}): {}",
            agent_name, iteration, reflection
        )
    });
}

// =============================================================================
// HELPER FUNCTIONS
// =============================================================================

/// Clean content for display (truncate if longer than `max_length` characters)
pub fn clean_display_content(content: &str, max_length: usize) -> String {
    if content.chars().count() <= max_length {
        return content.to_string();
    }
    let dots = &"..."[..max_length.min(3)];
    let kept: String = content.chars().take(max_length - dots.len()).collect();
    kept + dots
}

/// Check if callbacks are registered for a display type
pub fn has_callbacks(display_type: DisplayType) -> bool {
    let registry = read_registry();
    registry.sync_callbacks.contains_key(&display_type)
        || registry.async_callbacks.contains_key(&display_type)
}

/// Get the number of registered callbacks for a display type
pub fn callback_count(display_type: DisplayType) -> usize {
    let registry = read_registry();
    let sync_count = registry
        .sync_callbacks
        .get(&display_type)
        .map(|v| v.len())
        .unwrap_or(0);
    let async_count = registry
        .async_callbacks
        .get(&display_type)
        .map(|v| v.len())
        .unwrap_or(0);
    sync_count + async_count
}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    // The callback registry is process-global and cargo runs tests in parallel:
    // without this, one test's clear_all_callbacks() can wipe the other's
    // registration mid-test (seen in CI: test_callback_registration failing).
    static REGISTRY_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_display_event_builder() {
        let event = DisplayEvent::new(DisplayType::Interaction, "Hello")
            .agent("assistant")
            .tool("search")
            .args(serde_json::json!({"query": "test"}))
            .result("Found 5 results")
            .meta("custom", "value");

        assert_eq!(event.display_type, DisplayType::Interaction);
        assert_eq!(event.content, "Hello");
        assert_eq!(event.agent_name, Some("assistant".to_string()));
        assert_eq!(event.tool_name, Some("search".to_string()));
        assert!(event.tool_args.is_some());
        assert_eq!(event.tool_result, Some("Found 5 results".to_string()));
        assert!(event.metadata.contains_key("custom"));
    }

    #[test]
    fn test_display_type_display() {
        assert_eq!(DisplayType::Interaction.to_string(), "interaction");
        assert_eq!(DisplayType::ToolCall.to_string(), "tool_call");
        assert_eq!(DisplayType::Error.to_string(), "error");
    }

    #[test]
    fn test_clean_display_content() {
        let short = "Hello";
        assert_eq!(clean_display_content(short, 100), "Hello");

        let long = "a".repeat(100);
        let cleaned = clean_display_content(&long, 50);
        assert_eq!(cleaned.len(), 50);
        assert!(cleaned.ends_with("..."));
    }

    #[test]
    fn test_callback_registration() {
        let _guard = REGISTRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Clear any existing callbacks first
        clear_all_callbacks();

        static CALL_COUNT: AtomicUsize = AtomicUsize::new(0);

        register_display_callback(DisplayType::Interaction, |_event| {
            CALL_COUNT.fetch_add(1, Ordering::SeqCst);
        });

        assert!(has_callbacks(DisplayType::Interaction));
        assert_eq!(callback_count(DisplayType::Interaction), 1);

        let event = DisplayEvent::new(DisplayType::Interaction, "test");
        execute_sync_callbacks(&event);

        assert!(CALL_COUNT.load(Ordering::SeqCst) >= 1);

        clear_display_callbacks(DisplayType::Interaction);
        assert!(!has_callbacks(DisplayType::Interaction));
    }

    #[test]
    fn an_event_is_handled_once_while_callbacks_come_and_go() {
        use std::sync::atomic::AtomicBool;

        let _guard = REGISTRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_all_callbacks();
        let (called, stop) = (Arc::new(AtomicUsize::new(0)), AtomicBool::new(false));
        let event = DisplayEvent::new(DisplayType::Instruction, "x");
        let (mut events, mut printed) = (0, 0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !stop.load(Ordering::SeqCst) {
                    let called = called.clone();
                    register_display_callback(DisplayType::Instruction, move |_| {
                        called.fetch_add(1, Ordering::SeqCst);
                    });
                    clear_display_callbacks(DisplayType::Instruction);
                }
            });
            // Time, not a number of events: the other thread needs a chance to
            // get in between.
            let start = std::time::Instant::now();
            while start.elapsed().as_millis() < 500 {
                events += 1;
                emit(&event, |_| {
                    printed += 1;
                    Ok(())
                });
            }
            stop.store(true, Ordering::SeqCst);
        });
        assert_eq!(called.load(Ordering::SeqCst) + printed, events);
    }

    #[tokio::test]
    async fn a_remembered_approval_outlives_the_callback() {
        let _guard = REGISTRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        register_approval_callback(|_, _, _| ApprovalDecision::ApproveAll);
        let gate = ApprovalGate::default();
        let known = request("write", RiskLevel::Low);
        assert!(gate.authorize(&known).await.is_ok());
        remove_approval_callback();
        assert!(gate.authorize(&known).await.is_ok());
        let new = request("delete", RiskLevel::Low);
        assert!(gate.authorize(&new).await.is_err());
        assert!(ApprovalGate::default().authorize(&known).await.is_err());
    }

    #[test]
    fn test_approval_decision() {
        let _guard = REGISTRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_all_callbacks();

        // Without callback, should deny
        let decision = request_approval("delete_file", &serde_json::json!({}), RiskLevel::High);
        assert_eq!(decision, ApprovalDecision::Deny);

        // With callback
        register_approval_callback(|_name, _args, _risk| ApprovalDecision::Approve);

        let decision = request_approval("delete_file", &serde_json::json!({}), RiskLevel::High);
        assert_eq!(decision, ApprovalDecision::Approve);

        clear_all_callbacks();
    }

    #[test]
    fn test_color_palette() {
        assert_eq!(PRAISON_COLORS.agent, "#86A789");
        assert_eq!(PRAISON_COLORS.error, "#E57373");
    }

    #[test]
    fn test_working_frames() {
        assert_eq!(WORKING_FRAMES.len(), 4);
        assert_eq!(WORKING_PHASES.len(), 4);
    }

    /// Gives the answers in order and fails if asked more often.
    struct Answers(Mutex<Vec<ApprovalDecision>>);

    #[async_trait]
    impl Approver for Answers {
        async fn approve(&self, _: &ApprovalRequest) -> ApprovalDecision {
            self.0.lock().unwrap().remove(0)
        }
    }

    fn gate(answers: &[ApprovalDecision]) -> ApprovalGate {
        ApprovalGate::new(Answers(Mutex::new(answers.to_vec())))
    }

    fn request(tool: &str, risk: RiskLevel) -> ApprovalRequest {
        ApprovalRequest::new(tool, serde_json::json!({}), risk)
    }

    #[tokio::test]
    async fn approve_all_covers_the_same_tool_up_to_its_risk() {
        use ApprovalDecision::*;
        let gate = gate(&[ApproveAll, Deny, Deny]);
        let medium = request("write", RiskLevel::Medium);
        assert!(gate.authorize(&medium).await.is_ok());
        assert!(gate.authorize(&medium).await.is_ok());
        assert!(gate
            .authorize(&request("write", RiskLevel::Low))
            .await
            .is_ok());
        assert!(gate
            .authorize(&request("write", RiskLevel::High))
            .await
            .is_err());
        assert!(gate
            .authorize(&request("delete", RiskLevel::Low))
            .await
            .is_err());
        // Another agent has its own gate.
        assert!(self::gate(&[Deny]).authorize(&medium).await.is_err());
    }

    #[tokio::test]
    async fn deny_all_is_remembered_and_approve_is_not() {
        use ApprovalDecision::*;
        let low = request("write", RiskLevel::Low);
        let denying = gate(&[DenyAll]);
        assert!(denying.authorize(&low).await.is_err());
        assert!(denying.authorize(&low).await.is_err());

        let once = gate(&[Approve, Deny]);
        assert!(once.authorize(&low).await.is_ok());
        assert!(once.authorize(&low).await.is_err());
    }

    #[tokio::test]
    async fn approve_all_is_only_for_the_tool_it_was_asked_about() {
        use ApprovalDecision::*;
        let gate = gate(&[ApproveAll, ApproveAll, Deny]);
        let mut old = request("write", RiskLevel::Low);
        old.tool_version = Some(gate.version("write"));
        gate.forget_approvals("write");
        // Asked about the old tool, answered after the new one took its name.
        assert!(gate.authorize(&old).await.is_ok());
        let new = request("write", RiskLevel::Low);
        assert!(gate.authorize(&new).await.is_ok());
        assert!(gate.authorize(&new).await.is_ok());
        // Nor does the approval of the new tool count for the old one.
        assert!(gate.authorize(&old).await.is_err());
    }

    #[tokio::test]
    async fn notes_are_always_asked_about() {
        use ApprovalDecision::*;
        let gate = gate(&[ApproveAll, ApproveAll, Deny, DenyAll]);
        let plain = request("write", RiskLevel::Low);
        let mut noted = plain.clone();
        noted.notes.push("note".into());
        assert!(gate.authorize(&noted).await.is_ok());
        assert!(gate.authorize(&plain).await.is_ok());
        assert!(gate.authorize(&noted).await.is_err());
        assert!(gate.authorize(&plain).await.is_ok());
        assert!(gate.authorize(&noted).await.is_err());
        assert!(gate.authorize(&noted).await.is_err());
    }

    #[test]
    fn the_default_gate_uses_the_callback_and_denies_without_one() {
        let _guard = REGISTRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let ask = || {
            let request = request("rm", RiskLevel::High);
            runtime.block_on(async { ApprovalGate::default().authorize(&request).await })
        };

        clear_all_callbacks();
        assert!(ask().is_err());
        register_approval_callback(|_, _, _| ApprovalDecision::Approve);
        assert!(ask().is_ok());
        register_approval_callback(|_, _, _| panic!("callback bug"));
        assert!(ask().is_err());

        register_approval_callback(|_, what, _| match what.get("notes") {
            Some(_) => ApprovalDecision::Deny,
            None => ApprovalDecision::Approve,
        });
        assert!(ask().is_ok());
        let mut noted = request("rm", RiskLevel::High);
        noted.notes.push("note".into());
        let answer = runtime.block_on(async { ApprovalGate::default().authorize(&noted).await });
        assert!(answer.is_err());
        clear_all_callbacks();
    }
}
