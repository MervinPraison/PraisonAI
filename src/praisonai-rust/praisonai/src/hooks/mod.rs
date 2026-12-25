//! Hooks Module for PraisonAI Rust SDK.
//!
//! Provides a powerful hook system for intercepting and modifying agent behavior
//! at various lifecycle points. Unlike callbacks (which are for UI events),
//! hooks can intercept, modify, or block tool execution.
//!
//! # Features
//!
//! - Event-based hook system (BeforeTool, AfterTool, BeforeAgent, etc.)
//! - Function hooks for in-process customization
//! - Matcher patterns for selective hook execution
//! - Decision outcomes (allow, deny, block, ask)
//! - Async hooks through the [`Hook`] trait
//!
//! # How a chain runs
//!
//! Hooks run in the order they were added. Each one sees the input as changed
//! by the hooks before it. `Deny` and `Block` stop the chain. `Ask` does not:
//! a later hook may still deny, and the approver should see the final input.
//!
//! On the before/after events ([`HookEvent::is_interception`]) a hook that
//! panics, fails or times out counts as a `Deny`. On the other events, which
//! only observe, the failure is logged and the chain goes on. (In a build with
//! `panic = "abort"`, a panic ends the process instead.)
//!
//! # Usage
//!
//! ```rust
//! use praisonai::display::{ApprovalGate, RiskLevel};
//! use praisonai::hooks::{HookEvent, HookInput, HookRegistry, HookResult};
//!
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() {
//! let mut registry = HookRegistry::new();
//! registry.add_hook(HookEvent::BeforeTool, |input| {
//!     if input.tool_name.as_deref() == Some("dangerous_tool") {
//!         return HookResult::deny("Tool blocked by policy");
//!     }
//!     HookResult::allow()
//! });
//!
//! let input = HookInput::new(HookEvent::BeforeTool, "session")
//!     .with_tool("dangerous_tool", serde_json::json!({}));
//! let outcome = registry.run(HookEvent::BeforeTool, input).await;
//! // `Ok(input)` holds the arguments to use; `Err` means do not run the tool.
//! let gate = ApprovalGate::default();
//! assert!(outcome.authorize(&gate, RiskLevel::High).await.is_err());
//! # }
//! ```

use crate::display::{ApprovalGate, ApprovalRequest, RiskLevel};
use crate::error::{Error, Result};
use async_trait::async_trait;
use futures::FutureExt;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Weak};
use std::time::Duration;

/// Key in [`HookInput::extra`] that holds a tool's result on `AfterTool`.
pub const TOOL_RESULT: &str = "tool_result";

/// Key in [`HookInput::extra`] that holds the message list on `BeforeLlm`.
pub const MESSAGES: &str = "messages";

/// Key in [`HookInput::extra`] that is `true` on `AfterLlm` when `message` is
/// not the text of the reply but the model's reasoning behind it. That is not
/// shown, but stored and sent back to the model.
pub const IS_REASONING: &str = "is_reasoning";

tokio::task_local! {
    /// Alive while someone waits for the sync hook that runs on this thread.
    static CALLER: Weak<()>;
}

/// Whether the sync hook on this thread runs on although its caller gave up, so
/// that it must not begin anything new.
pub(crate) fn caller_gave_up() -> bool {
    CALLER
        .try_with(|caller| caller.strong_count() == 0)
        .unwrap_or(false)
}

/// How long one hook may take unless [`HookRegistry::with_timeout`] says
/// otherwise. Same as the Python SDK.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);

/// Event names for the hook system
///
/// What each interception event carries, and what the keys of
/// [`HookResult::modified_input`] change:
///
/// | Event | Input | `modified_input` keys |
/// |---|---|---|
/// | `BeforeTool` | `tool_name`, `tool_args` | argument names, merged into `tool_args` |
/// | `AfterTool` | `tool_name`, `tool_args`, `extra["tool_result"]` | `tool_result` |
/// | `BeforeLlm` | `extra["messages"]` | `messages` |
/// | `AfterLlm` | `message` (the reply text, or its reasoning: see [`IS_REASONING`]) | `message` |
/// | `BeforeAgent` | `message` (the prompt) | `message` |
/// | `AfterAgent` | `message` (the answer) | `message` |
///
/// Any other key is stored in `extra`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookEvent {
    /// Before tool execution
    BeforeTool,
    /// After tool execution
    AfterTool,
    /// Before agent processes a message
    BeforeAgent,
    /// After agent processes a message
    AfterAgent,
    /// Before LLM call
    BeforeLlm,
    /// After LLM call
    AfterLlm,
    /// Session start
    SessionStart,
    /// Session end
    SessionEnd,
    /// On error
    OnError,
    /// On retry
    OnRetry,
    /// On initialization
    OnInit,
    /// On shutdown
    OnShutdown,
}

impl HookEvent {
    /// Whether hooks on this event decide if something may go ahead. The
    /// other events only observe.
    pub fn is_interception(self) -> bool {
        matches!(
            self,
            Self::BeforeTool
                | Self::AfterTool
                | Self::BeforeAgent
                | Self::AfterAgent
                | Self::BeforeLlm
                | Self::AfterLlm
        )
    }
}

impl std::fmt::Display for HookEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HookEvent::BeforeTool => write!(f, "before_tool"),
            HookEvent::AfterTool => write!(f, "after_tool"),
            HookEvent::BeforeAgent => write!(f, "before_agent"),
            HookEvent::AfterAgent => write!(f, "after_agent"),
            HookEvent::BeforeLlm => write!(f, "before_llm"),
            HookEvent::AfterLlm => write!(f, "after_llm"),
            HookEvent::SessionStart => write!(f, "session_start"),
            HookEvent::SessionEnd => write!(f, "session_end"),
            HookEvent::OnError => write!(f, "on_error"),
            HookEvent::OnRetry => write!(f, "on_retry"),
            HookEvent::OnInit => write!(f, "on_init"),
            HookEvent::OnShutdown => write!(f, "on_shutdown"),
        }
    }
}

/// Decision types for hook outputs
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum HookDecision {
    /// Allow the operation to proceed
    #[default]
    Allow,
    /// Deny the operation
    Deny,
    /// Block the operation (stronger than deny)
    Block,
    /// Ask for user confirmation
    Ask,
}

/// Input data for hooks
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookInput {
    /// Session ID
    pub session_id: String,
    /// Event name
    pub event_name: String,
    /// Timestamp (ISO 8601)
    pub timestamp: String,
    /// Agent name (optional)
    pub agent_name: Option<String>,
    /// Tool name (for tool events)
    pub tool_name: Option<String>,
    /// Tool arguments (for tool events)
    pub tool_args: Option<serde_json::Value>,
    /// Message content (for agent/LLM events)
    pub message: Option<String>,
    /// Error message (for error events)
    pub error: Option<String>,
    /// Additional data
    #[serde(default)]
    pub extra: HashMap<String, serde_json::Value>,
}

impl HookInput {
    /// Create a new hook input
    pub fn new(event: HookEvent, session_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            event_name: event.to_string(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            agent_name: None,
            tool_name: None,
            tool_args: None,
            message: None,
            error: None,
            extra: HashMap::new(),
        }
    }

    /// Set agent name
    pub fn with_agent(mut self, name: impl Into<String>) -> Self {
        self.agent_name = Some(name.into());
        self
    }

    /// Set tool info
    pub fn with_tool(mut self, name: impl Into<String>, args: serde_json::Value) -> Self {
        self.tool_name = Some(name.into());
        self.tool_args = Some(args);
        self
    }

    /// Set message
    pub fn with_message(mut self, message: impl Into<String>) -> Self {
        self.message = Some(message.into());
        self
    }

    /// Set error
    pub fn with_error(mut self, error: impl Into<String>) -> Self {
        self.error = Some(error.into());
        self
    }

    /// Add extra data
    pub fn with_extra(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.extra.insert(key.into(), value);
        self
    }

    /// Set the tool's result (for `AfterTool`), under [`TOOL_RESULT`]
    pub fn with_tool_result(self, result: serde_json::Value) -> Self {
        self.with_extra(TOOL_RESULT, result)
    }

    /// Everything the operation is about, for an approver to look at.
    fn content(&self) -> serde_json::Value {
        let mut content: serde_json::Map<_, _> = self.extra.clone().into_iter().collect();
        if let Some(message) = &self.message {
            content.insert("message".to_string(), message.clone().into());
        }
        if let Some(args) = &self.tool_args {
            content.insert("tool_args".to_string(), args.clone());
        }
        content.into()
    }

    /// Apply a hook's `modified_input`. See [`HookEvent`] for the keys.
    fn apply(
        &mut self,
        event: HookEvent,
        changes: &HashMap<String, serde_json::Value>,
    ) -> std::result::Result<(), &'static str> {
        if event == HookEvent::BeforeTool {
            let args = self.tool_args.get_or_insert(serde_json::Value::Null);
            if args.is_null() {
                *args = serde_json::json!({});
            }
            let args = args
                .as_object_mut()
                .ok_or("cannot modify tool arguments that are not an object")?;
            args.extend(changes.iter().map(|(k, v)| (k.clone(), v.clone())));
            return Ok(());
        }
        for (key, value) in changes {
            if key == "message" {
                let text = value.as_str().ok_or("modified message is not a string")?;
                self.message = Some(text.to_string());
                continue;
            }
            // `HookRunner::after_tool` also passes the result as `tool_args`.
            // Keep both the same, or a redaction would miss one of them.
            if key == TOOL_RESULT && self.tool_args.as_ref() == self.extra.get(TOOL_RESULT) {
                self.tool_args = Some(value.clone());
            }
            self.extra.insert(key.clone(), value.clone());
        }
        Ok(())
    }
}

/// Result from a hook execution
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookResult {
    /// Decision (allow, deny, block, ask)
    pub decision: HookDecision,
    /// Reason for the decision
    pub reason: Option<String>,
    /// Changes to the input (optional). See [`HookEvent`] for the keys.
    pub modified_input: Option<HashMap<String, serde_json::Value>>,
    /// Additional context
    pub additional_context: Option<String>,
    /// Whether to suppress output
    #[serde(default)]
    pub suppress_output: bool,
}

impl HookResult {
    /// Create an allow result
    pub fn allow() -> Self {
        Self {
            decision: HookDecision::Allow,
            reason: None,
            modified_input: None,
            additional_context: None,
            suppress_output: false,
        }
    }

    /// Create an allow result with reason
    pub fn allow_with_reason(reason: impl Into<String>) -> Self {
        Self {
            decision: HookDecision::Allow,
            reason: Some(reason.into()),
            modified_input: None,
            additional_context: None,
            suppress_output: false,
        }
    }

    /// Create a deny result
    pub fn deny(reason: impl Into<String>) -> Self {
        Self {
            decision: HookDecision::Deny,
            reason: Some(reason.into()),
            modified_input: None,
            additional_context: None,
            suppress_output: false,
        }
    }

    /// Create a block result
    pub fn block(reason: impl Into<String>) -> Self {
        Self {
            decision: HookDecision::Block,
            reason: Some(reason.into()),
            modified_input: None,
            additional_context: None,
            suppress_output: false,
        }
    }

    /// Create an ask result
    pub fn ask(reason: impl Into<String>) -> Self {
        Self {
            decision: HookDecision::Ask,
            reason: Some(reason.into()),
            modified_input: None,
            additional_context: None,
            suppress_output: false,
        }
    }

    /// Check if the result allows execution
    pub fn is_allowed(&self) -> bool {
        matches!(self.decision, HookDecision::Allow)
    }

    /// Check if the result denies execution
    pub fn is_denied(&self) -> bool {
        matches!(self.decision, HookDecision::Deny | HookDecision::Block)
    }

    /// Add modified input
    pub fn with_modified_input(mut self, input: HashMap<String, serde_json::Value>) -> Self {
        self.modified_input = Some(input);
        self
    }

    /// Add additional context
    pub fn with_context(mut self, context: impl Into<String>) -> Self {
        self.additional_context = Some(context.into());
        self
    }

    /// Note that the output should not be shown. The crate itself does not read
    /// this.
    pub fn suppress(mut self) -> Self {
        self.suppress_output = true;
        self
    }
}

impl Default for HookResult {
    fn default() -> Self {
        Self::allow()
    }
}

/// Hook function type
pub type HookFn = Arc<dyn Fn(&HookInput) -> HookResult + Send + Sync>;

/// A hook that can wait (call a service, ask a model) and can fail.
///
/// An `Err` on a before/after event denies the operation.
#[async_trait]
pub trait Hook: Send + Sync {
    /// Decide about, or change, the operation described by `input`.
    async fn run(&self, input: &HookInput) -> Result<HookResult>;
}

/// Lets one hook be shared between events or agents.
#[async_trait]
impl<T: Hook + ?Sized> Hook for Arc<T> {
    async fn run(&self, input: &HookInput) -> Result<HookResult> {
        (**self).run(input).await
    }
}

/// A compiled matcher pattern. `None` matches everything.
struct Matcher(Option<regex::Regex>);

impl Matcher {
    fn new(pattern: Option<&str>) -> Self {
        // An empty pattern matches everything, as in Python.
        let Some(pattern) = pattern.filter(|pattern| !pattern.is_empty()) else {
            return Self(None);
        };
        const REGEX_SYNTAX: &[char] =
            &['|', '(', ')', '[', ']', '{', '}', '^', '$', '+', '?', '\\'];
        let source = if pattern.contains(".*") || pattern.contains(REGEX_SYNTAX) {
            // Anchored at the start only, like Python's `re.match`.
            format!("^(?:{pattern})")
        } else {
            let parts: Vec<_> = pattern.split('*').map(regex::escape).collect();
            format!("(?s)^{}$", parts.join(".*"))
        };
        match regex::Regex::new(&source) {
            Ok(regex) => Self(Some(regex)),
            // Running the hook too often is safer than never running it.
            Err(e) => {
                tracing::error!(pattern, error = %e, "invalid hook matcher; the hook will run for every target");
                Self(None)
            }
        }
    }

    /// An event without a target runs every hook, so that a matcher cannot
    /// silently switch a hook off.
    fn matches(&self, target: Option<&str>) -> bool {
        match (&self.0, target) {
            (Some(regex), Some(target)) => regex.is_match(target),
            _ => true,
        }
    }
}

fn new_id() -> String {
    let mut id = uuid::Uuid::new_v4().simple().to_string();
    id.truncate(8);
    id
}

/// Hook definition
pub struct HookDefinition {
    /// Unique ID
    pub id: String,
    /// Event to hook
    pub event: HookEvent,
    /// Optional matcher for the tool name: an exact name, a glob (`write_*`),
    /// or a regular expression matched from the start (`write_|delete_`). A dot
    /// alone does not make it a regular expression, `.*` does.
    pub matcher: Option<String>,
    /// Hook function
    pub func: HookFn,
    /// Whether hook is enabled
    pub enabled: bool,
    /// Hook name (for debugging)
    pub name: Option<String>,
}

impl HookDefinition {
    /// Create a new hook definition
    pub fn new(
        event: HookEvent,
        func: impl Fn(&HookInput) -> HookResult + Send + Sync + 'static,
    ) -> Self {
        Self {
            id: new_id(),
            event,
            matcher: None,
            func: Arc::new(func),
            enabled: true,
            name: None,
        }
    }

    /// Set matcher pattern
    pub fn with_matcher(mut self, pattern: impl Into<String>) -> Self {
        self.matcher = Some(pattern.into());
        self
    }

    /// Set name
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Check if this hook matches the target
    pub fn matches(&self, target: &str) -> bool {
        Matcher::new(self.matcher.as_deref()).matches(Some(target))
    }

    /// Execute the hook
    pub fn execute(&self, input: &HookInput) -> HookResult {
        if !self.enabled {
            return HookResult::allow();
        }
        (self.func)(input)
    }
}

enum Handler {
    Sync(HookFn),
    Async(Arc<dyn Hook>),
}

/// A hook as the registry keeps it, with its matcher compiled once.
struct Registered {
    id: String,
    name: Option<String>,
    enabled: bool,
    matcher: Matcher,
    handler: Handler,
}

impl Registered {
    fn label(&self) -> &str {
        self.name.as_deref().unwrap_or(&self.id)
    }
}

/// What a hook chain decided, together with the input it ended up with.
#[must_use = "the operation may only go ahead if the outcome allows it"]
#[derive(Debug, Clone)]
pub struct HookOutcome {
    /// The combined decision. `modified_input` holds the changes of all hooks.
    pub result: HookResult,
    /// The input with those changes applied.
    pub input: HookInput,
}

/// What an approver must know beside the outcome of the hooks.
pub(crate) struct Asking {
    pub(crate) risk: RiskLevel,
    /// See [`ApprovalRequest::notes`].
    pub(crate) notes: Vec<String>,
    /// The version of the tool the call is for, see [`ApprovalGate::version`].
    pub(crate) tool_version: Option<u64>,
}

impl Asking {
    pub(crate) fn with_risk(risk: RiskLevel) -> Self {
        Self {
            risk,
            notes: Vec::new(),
            tool_version: None,
        }
    }
}

impl HookOutcome {
    /// Turn the outcome into permission to go ahead.
    ///
    /// `Ok` carries the input to use from here on. `Ask` is put to the gate's
    /// approver and is denied when there is none. `risk` is how dangerous the
    /// caller considers the operation.
    pub async fn authorize(self, gate: &ApprovalGate, risk: RiskLevel) -> Result<HookInput> {
        self.check(gate, Asking::with_risk(risk)).await?;
        Ok(self.input)
    }

    /// Like [`authorize`](Self::authorize), for callers that need the input of
    /// a denied operation too.
    pub(crate) async fn check(&self, gate: &ApprovalGate, asking: Asking) -> Result<()> {
        let Self { result, input } = self;
        match result.decision {
            HookDecision::Allow => Ok(()),
            HookDecision::Ask => {
                let Asking {
                    risk,
                    notes,
                    tool_version,
                } = asking;
                let subject = input.tool_name.as_ref().unwrap_or(&input.event_name);
                let may_run = input.tool_name.is_some()
                    && input.event_name == HookEvent::BeforeTool.to_string();
                let mut request = if may_run {
                    let arguments = input.tool_args.clone().unwrap_or_default();
                    ApprovalRequest::new(subject, arguments, risk)
                } else {
                    ApprovalRequest::new(subject, input.content(), risk)
                };
                request.event = (!may_run).then(|| input.event_name.clone());
                request.reason = result.reason.clone();
                request.agent_name = input.agent_name.clone();
                request.session_id = Some(input.session_id.clone());
                request.notes = notes;
                request.tool_version = tool_version;
                gate.authorize(&request).await
            }
            HookDecision::Deny | HookDecision::Block => {
                let what = input.tool_name.as_deref().unwrap_or(&input.event_name);
                let reason = result.reason.as_deref().unwrap_or("no reason given");
                let message = format!("'{what}' was denied by a hook: {reason}");
                Err(if input.tool_name.is_some() {
                    Error::tool(message)
                } else {
                    Error::agent(message)
                })
            }
        }
    }
}

/// Combines the results of a chain. Shared by the sync and async runners.
struct Fold {
    event: HookEvent,
    // Shared so that handing the input to a blocking thread doesn't copy it.
    input: Arc<HookInput>,
    result: HookResult,
}

impl Fold {
    fn new(event: HookEvent, mut input: HookInput) -> Self {
        // Hooks shared between events tell them apart by this name.
        input.event_name = event.to_string();
        Self {
            event,
            input: Arc::new(input),
            result: HookResult::allow(),
        }
    }

    /// Take in one hook's result, or the reason it has none.
    fn add(
        &mut self,
        hook: &Registered,
        outcome: std::result::Result<HookResult, String>,
    ) -> ControlFlow<()> {
        let outcome = outcome.and_then(|result| {
            if let Some(changes) = &result.modified_input {
                Arc::make_mut(&mut self.input).apply(self.event, changes)?;
            }
            Ok(result)
        });
        let next = match outcome {
            Ok(result) => result,
            Err(error) if self.event.is_interception() => {
                tracing::error!(hook = hook.label(), event = %self.event, %error, "hook failed; denying");
                HookResult::deny(format!("hook '{}' failed: {error}", hook.label()))
            }
            Err(error) => {
                tracing::warn!(hook = hook.label(), event = %self.event, %error, "hook failed");
                return ControlFlow::Continue(());
            }
        };

        let total = &mut self.result;
        if let Some(changes) = next.modified_input {
            total
                .modified_input
                .get_or_insert_with(HashMap::new)
                .extend(changes);
        }
        if let Some(context) = next.additional_context {
            append(&mut total.additional_context, context, "\n");
        }
        total.suppress_output |= next.suppress_output;

        match next.decision {
            HookDecision::Deny | HookDecision::Block => {
                total.decision = next.decision;
                total.reason = next.reason;
                return ControlFlow::Break(());
            }
            HookDecision::Ask => {
                if total.decision != HookDecision::Ask {
                    total.decision = HookDecision::Ask;
                    total.reason = None;
                }
                if let Some(reason) = next.reason {
                    append(&mut total.reason, reason, "; ");
                }
            }
            HookDecision::Allow => {
                if total.decision == HookDecision::Allow && next.reason.is_some() {
                    total.reason = next.reason;
                }
            }
        }
        ControlFlow::Continue(())
    }

    fn finish(self) -> HookOutcome {
        HookOutcome {
            result: self.result,
            input: Arc::unwrap_or_clone(self.input),
        }
    }
}

fn append(to: &mut Option<String>, text: String, separator: &str) {
    match to {
        Some(existing) => {
            existing.push_str(separator);
            existing.push_str(&text);
        }
        None => *to = Some(text),
    }
}

/// Hook registry for managing hooks
pub struct HookRegistry {
    hooks: HashMap<HookEvent, Vec<Registered>>,
    timeout: Duration,
}

impl HookRegistry {
    /// Create a new hook registry
    pub fn new() -> Self {
        Self {
            hooks: HashMap::new(),
            timeout: DEFAULT_TIMEOUT,
        }
    }

    /// Set how long each hook may take in [`run`](Self::run). Default 60s.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Add a hook
    pub fn add_hook(
        &mut self,
        event: HookEvent,
        func: impl Fn(&HookInput) -> HookResult + Send + Sync + 'static,
    ) -> &mut Self {
        self.add_definition(HookDefinition::new(event, func))
    }

    /// Add a hook with matcher
    pub fn add_hook_with_matcher(
        &mut self,
        event: HookEvent,
        matcher: impl Into<String>,
        func: impl Fn(&HookInput) -> HookResult + Send + Sync + 'static,
    ) -> &mut Self {
        self.add_definition(HookDefinition::new(event, func).with_matcher(matcher))
    }

    /// Add a hook definition
    pub fn add_definition(&mut self, hook: HookDefinition) -> &mut Self {
        self.hooks.entry(hook.event).or_default().push(Registered {
            matcher: Matcher::new(hook.matcher.as_deref()),
            id: hook.id,
            name: hook.name,
            enabled: hook.enabled,
            handler: Handler::Sync(hook.func),
        });
        self
    }

    /// Add an async hook. It only runs through [`run`](Self::run) and
    /// [`execute_async`](Self::execute_async).
    pub fn add_async_hook(&mut self, event: HookEvent, hook: impl Hook + 'static) -> &mut Self {
        self.add_async(event, None, hook)
    }

    /// Add an async hook with matcher
    pub fn add_async_hook_with_matcher(
        &mut self,
        event: HookEvent,
        matcher: impl AsRef<str>,
        hook: impl Hook + 'static,
    ) -> &mut Self {
        self.add_async(event, Some(matcher.as_ref()), hook)
    }

    fn add_async(
        &mut self,
        event: HookEvent,
        matcher: Option<&str>,
        hook: impl Hook + 'static,
    ) -> &mut Self {
        self.hooks.entry(event).or_default().push(Registered {
            id: new_id(),
            name: None,
            enabled: true,
            matcher: Matcher::new(matcher),
            handler: Handler::Async(Arc::new(hook)),
        });
        self
    }

    /// Remove a hook by ID
    pub fn remove_hook(&mut self, id: &str) -> bool {
        for hooks in self.hooks.values_mut() {
            if let Some(pos) = hooks.iter().position(|h| h.id == id) {
                hooks.remove(pos);
                return true;
            }
        }
        false
    }

    /// Check if any hooks exist for an event
    pub fn has_hooks(&self, event: HookEvent) -> bool {
        self.hooks.get(&event).is_some_and(|h| !h.is_empty())
    }

    /// Get hook count for an event
    pub fn hook_count(&self, event: HookEvent) -> usize {
        self.hooks.get(&event).map_or(0, |h| h.len())
    }

    fn matching<'a>(
        &'a self,
        event: HookEvent,
        target: Option<&'a str>,
    ) -> impl Iterator<Item = &'a Registered> {
        self.hooks
            .get(&event)
            .into_iter()
            .flatten()
            .filter(move |hook| hook.enabled && hook.matcher.matches(target))
    }

    /// Execute all hooks for an event, without async support or timeouts.
    ///
    /// Async code should call [`run`](Self::run). An async hook cannot run
    /// here, so on a before/after event it denies.
    pub fn execute(&self, event: HookEvent, input: &HookInput) -> HookResult {
        let mut fold = Fold::new(event, input.clone());
        for hook in self.matching(event, input.tool_name.as_deref()) {
            let outcome = match &hook.handler {
                Handler::Sync(func) => catch_unwind(AssertUnwindSafe(|| func(&fold.input)))
                    .map_err(|_| "it panicked".to_string()),
                Handler::Async(_) => Err("it is async; use HookRegistry::run".to_string()),
            };
            if fold.add(hook, outcome).is_break() {
                break;
            }
        }
        fold.finish().result
    }

    /// Execute all hooks for an event and return the decision together with
    /// the changed input. This is the entry point for the agent loop.
    ///
    /// Must run inside a Tokio runtime. Sync hooks run on its blocking
    /// threads, so that a slow one neither stalls the runtime nor escapes the
    /// timeout. (A thread cannot be killed: a sync hook that never returns
    /// keeps its thread after the timeout.)
    pub async fn run(&self, event: HookEvent, input: HookInput) -> HookOutcome {
        let target = input.tool_name.clone();
        let mut fold = Fold::new(event, input);
        for hook in self.matching(event, target.as_deref()) {
            let call = async {
                match &hook.handler {
                    Handler::Sync(func) => {
                        let (func, input) = (func.clone(), fold.input.clone());
                        // Dropped with this future, also on a timeout.
                        let waiting = Arc::new(());
                        let caller = Arc::downgrade(&waiting);
                        tokio::task::spawn_blocking(move || {
                            CALLER.sync_scope(caller, || func(&input))
                        })
                        .await
                        .map_err(|_| "it panicked".to_string())
                    }
                    Handler::Async(hook) => AssertUnwindSafe(hook.run(&fold.input))
                        .catch_unwind()
                        .await
                        .map_err(|_| "it panicked".to_string())?
                        .map_err(|e| e.to_string()),
                }
            };
            let outcome = tokio::time::timeout(self.timeout, call)
                .await
                .unwrap_or_else(|_| Err(format!("it took longer than {:?}", self.timeout)));
            if fold.add(hook, outcome).is_break() {
                break;
            }
        }
        fold.finish()
    }

    /// Like [`run`](Self::run), returning only the combined result.
    pub async fn execute_async(&self, event: HookEvent, input: &HookInput) -> HookResult {
        self.run(event, input.clone()).await.result
    }
}

impl Default for HookRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Hook runner for executing hooks in a workflow, from synchronous code.
///
/// It uses [`HookRegistry::execute`], so async hooks deny and `Ask` is
/// returned to the caller. Async code should call [`HookRegistry::run`].
pub struct HookRunner {
    registry: Arc<HookRegistry>,
}

impl HookRunner {
    /// Create a new hook runner
    pub fn new(registry: HookRegistry) -> Self {
        Self {
            registry: Arc::new(registry),
        }
    }

    /// Run before-tool hooks
    pub fn before_tool(
        &self,
        session_id: &str,
        tool_name: &str,
        args: serde_json::Value,
    ) -> Result<HookResult> {
        let input = HookInput::new(HookEvent::BeforeTool, session_id).with_tool(tool_name, args);
        Ok(self.registry.execute(HookEvent::BeforeTool, &input))
    }

    /// Run after-tool hooks. The result is passed both as `tool_args` and as
    /// `extra["tool_result"]`; prefer the latter.
    pub fn after_tool(
        &self,
        session_id: &str,
        tool_name: &str,
        result: serde_json::Value,
    ) -> Result<HookResult> {
        let input = HookInput::new(HookEvent::AfterTool, session_id)
            .with_tool(tool_name, result.clone())
            .with_tool_result(result);
        Ok(self.registry.execute(HookEvent::AfterTool, &input))
    }

    /// Run before-agent hooks
    pub fn before_agent(
        &self,
        session_id: &str,
        agent_name: &str,
        message: &str,
    ) -> Result<HookResult> {
        let input = HookInput::new(HookEvent::BeforeAgent, session_id)
            .with_agent(agent_name)
            .with_message(message);
        Ok(self.registry.execute(HookEvent::BeforeAgent, &input))
    }

    /// Run after-agent hooks
    pub fn after_agent(
        &self,
        session_id: &str,
        agent_name: &str,
        response: &str,
    ) -> Result<HookResult> {
        let input = HookInput::new(HookEvent::AfterAgent, session_id)
            .with_agent(agent_name)
            .with_message(response);
        Ok(self.registry.execute(HookEvent::AfterAgent, &input))
    }

    /// Run on-error hooks
    pub fn on_error(&self, session_id: &str, error: &str) -> Result<HookResult> {
        let input = HookInput::new(HookEvent::OnError, session_id).with_error(error);
        Ok(self.registry.execute(HookEvent::OnError, &input))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hook_result_creation() {
        let allow = HookResult::allow();
        assert!(allow.is_allowed());
        assert!(!allow.is_denied());

        let deny = HookResult::deny("Not allowed");
        assert!(!deny.is_allowed());
        assert!(deny.is_denied());
        assert_eq!(deny.reason, Some("Not allowed".to_string()));
    }

    #[test]
    fn test_hook_registry() {
        let mut registry = HookRegistry::new();

        registry.add_hook(HookEvent::BeforeTool, |_| HookResult::allow());

        assert!(registry.has_hooks(HookEvent::BeforeTool));
        assert!(!registry.has_hooks(HookEvent::AfterTool));
        assert_eq!(registry.hook_count(HookEvent::BeforeTool), 1);
    }

    #[test]
    fn test_hook_execution() {
        let mut registry = HookRegistry::new();

        registry.add_hook(HookEvent::BeforeTool, |input| {
            if input.tool_name.as_deref() == Some("dangerous") {
                HookResult::deny("Dangerous tool blocked")
            } else {
                HookResult::allow()
            }
        });

        // Safe tool should be allowed
        let input = HookInput::new(HookEvent::BeforeTool, "session-1")
            .with_tool("safe_tool", serde_json::json!({}));
        let result = registry.execute(HookEvent::BeforeTool, &input);
        assert!(result.is_allowed());

        // Dangerous tool should be denied
        let input = HookInput::new(HookEvent::BeforeTool, "session-1")
            .with_tool("dangerous", serde_json::json!({}));
        let result = registry.execute(HookEvent::BeforeTool, &input);
        assert!(result.is_denied());
    }

    #[test]
    fn test_hook_matcher() {
        let mut registry = HookRegistry::new();

        // Only match tools starting with "write_"
        registry.add_hook_with_matcher(HookEvent::BeforeTool, "write_*", |_| {
            HookResult::deny("Write operations blocked")
        });

        // Read tool should be allowed
        let input = HookInput::new(HookEvent::BeforeTool, "session-1")
            .with_tool("read_file", serde_json::json!({}));
        let result = registry.execute(HookEvent::BeforeTool, &input);
        assert!(result.is_allowed());

        // Write tool should be denied
        let input = HookInput::new(HookEvent::BeforeTool, "session-1")
            .with_tool("write_file", serde_json::json!({}));
        let result = registry.execute(HookEvent::BeforeTool, &input);
        assert!(result.is_denied());
    }

    #[test]
    fn an_empty_matcher_matches_every_tool() {
        let mut registry = HookRegistry::new();
        registry.add_hook_with_matcher(HookEvent::BeforeTool, "", |_| HookResult::deny("no"));
        let input = HookInput::new(HookEvent::BeforeTool, "session-1")
            .with_tool("read_file", serde_json::json!({}));
        assert!(registry.execute(HookEvent::BeforeTool, &input).is_denied());
    }

    #[test]
    fn test_hook_input_builder() {
        let input = HookInput::new(HookEvent::BeforeTool, "session-123")
            .with_agent("my-agent")
            .with_tool("search", serde_json::json!({"query": "rust"}))
            .with_extra("custom", serde_json::json!("value"));

        assert_eq!(input.session_id, "session-123");
        assert_eq!(input.agent_name, Some("my-agent".to_string()));
        assert_eq!(input.tool_name, Some("search".to_string()));
        assert!(input.extra.contains_key("custom"));
    }

    struct Waits(Duration, HookDecision);

    #[async_trait]
    impl Hook for Waits {
        async fn run(&self, _: &HookInput) -> Result<HookResult> {
            tokio::time::sleep(self.0).await;
            Ok(HookResult {
                decision: self.1,
                ..HookResult::allow()
            })
        }
    }

    struct Fails;

    #[async_trait]
    impl Hook for Fails {
        async fn run(&self, _: &HookInput) -> Result<HookResult> {
            Err(Error::agent("policy server is down"))
        }
    }

    fn tool_input() -> HookInput {
        HookInput::new(HookEvent::BeforeTool, "s").with_tool("t", serde_json::json!({"a": 1}))
    }

    async fn decide(registry: &HookRegistry) -> HookResult {
        registry
            .run(HookEvent::BeforeTool, tool_input())
            .await
            .result
    }

    #[tokio::test]
    async fn async_hooks_run_in_order_with_sync_ones() {
        let mut registry = HookRegistry::new();
        registry.add_hook(HookEvent::BeforeTool, |_| {
            HookResult::allow()
                .with_modified_input(HashMap::from([("b".to_string(), serde_json::json!(2))]))
        });
        registry.add_async_hook(
            HookEvent::BeforeTool,
            Waits(Duration::ZERO, HookDecision::Allow),
        );
        registry.add_hook(HookEvent::BeforeTool, |input| {
            HookResult::allow().with_context(input.tool_args.as_ref().unwrap().to_string())
        });

        let outcome = registry.run(HookEvent::BeforeTool, tool_input()).await;
        let expected = serde_json::json!({"a": 1, "b": 2});
        assert!(outcome.result.is_allowed());
        assert_eq!(outcome.input.tool_args, Some(expected.clone()));
        assert_eq!(
            outcome.result.additional_context,
            Some(expected.to_string())
        );
    }

    #[tokio::test]
    async fn failing_slow_and_panicking_hooks_deny() {
        let mut failing = HookRegistry::new();
        failing.add_async_hook(HookEvent::BeforeTool, Fails);
        let result = decide(&failing).await;
        assert!(result.is_denied());
        assert!(result.reason.unwrap().contains("policy server is down"));

        let short = Duration::from_millis(20);
        let mut slow = HookRegistry::new().with_timeout(short);
        slow.add_async_hook(
            HookEvent::BeforeTool,
            Waits(Duration::from_secs(30), HookDecision::Allow),
        );
        assert!(decide(&slow).await.is_denied());

        let mut slow_sync = HookRegistry::new().with_timeout(short);
        slow_sync.add_hook(HookEvent::BeforeTool, |_| {
            std::thread::sleep(Duration::from_millis(300));
            HookResult::allow()
        });
        assert!(decide(&slow_sync).await.is_denied());

        let mut panicking = HookRegistry::new();
        panicking.add_hook(HookEvent::BeforeTool, |_| panic!("hook bug"));
        assert!(decide(&panicking).await.is_denied());
    }

    #[tokio::test]
    async fn a_failing_observer_does_not_stop_the_others() {
        let mut registry = HookRegistry::new();
        registry.add_async_hook(HookEvent::OnError, Fails);
        registry.add_hook(HookEvent::OnError, |_| {
            HookResult::allow().with_context("ran")
        });
        let input = HookInput::new(HookEvent::OnError, "s").with_error("x");
        let result = registry.execute_async(HookEvent::OnError, &input).await;
        assert!(result.is_allowed());
        assert_eq!(result.additional_context.as_deref(), Some("ran"));
    }

    #[test]
    fn hooks_are_told_the_event_that_really_runs() {
        let mut registry = HookRegistry::new();
        registry.add_hook(HookEvent::AfterTool, |input| {
            HookResult::allow().with_context(&input.event_name)
        });
        let result = registry.execute(HookEvent::AfterTool, &tool_input());
        assert_eq!(result.additional_context.as_deref(), Some("after_tool"));
    }

    #[test]
    fn an_async_hook_denies_in_the_sync_runner() {
        let mut registry = HookRegistry::new();
        registry.add_async_hook_with_matcher(
            HookEvent::BeforeTool,
            "t*",
            Waits(Duration::ZERO, HookDecision::Allow),
        );
        let result = registry.execute(HookEvent::BeforeTool, &tool_input());
        assert!(result.is_denied());
    }

    #[tokio::test]
    async fn changes_that_cannot_be_applied_deny() {
        let changes = |key: &str, value| {
            HookResult::allow().with_modified_input(HashMap::from([(key.to_string(), value)]))
        };

        let mut registry = HookRegistry::new();
        registry.add_hook(HookEvent::BeforeTool, move |_| changes("a", 1.into()));
        registry.add_hook(HookEvent::BeforeAgent, move |_| {
            changes("message", 1.into())
        });

        let input = HookInput::new(HookEvent::BeforeTool, "s").with_tool("t", "text".into());
        let outcome = registry.run(HookEvent::BeforeTool, input).await;
        assert!(outcome.result.is_denied());

        let input = HookInput::new(HookEvent::BeforeAgent, "s").with_message("hi");
        let outcome = registry.run(HookEvent::BeforeAgent, input).await;
        assert!(outcome.result.is_denied());
    }

    #[test]
    fn a_redacted_result_is_not_readable_from_tool_args() {
        let mut registry = HookRegistry::new();
        registry.add_hook(HookEvent::AfterTool, |_| {
            HookResult::allow().with_modified_input(HashMap::from([(
                TOOL_RESULT.to_string(),
                "redacted".into(),
            )]))
        });
        registry.add_hook(HookEvent::AfterTool, |input| {
            HookResult::allow().with_context(serde_json::to_string(input).unwrap())
        });
        let result = HookRunner::new(registry)
            .after_tool("s", "t", "secret".into())
            .unwrap();
        assert!(!result.additional_context.unwrap().contains("secret"));
    }

    #[tokio::test]
    async fn authorize_asks_about_the_final_arguments() {
        use crate::display::{ApprovalDecision, Approver};

        struct OnlyIfRewritten;
        #[async_trait]
        impl Approver for OnlyIfRewritten {
            async fn approve(&self, request: &ApprovalRequest) -> ApprovalDecision {
                assert_eq!(request.reason.as_deref(), Some("sure?"));
                if request.arguments["a"] == 2 {
                    ApprovalDecision::Approve
                } else {
                    ApprovalDecision::Deny
                }
            }
        }
        let gate = ApprovalGate::new(OnlyIfRewritten);
        let mut registry = HookRegistry::new();
        registry.add_hook(HookEvent::BeforeTool, |_| HookResult::ask("sure?"));

        let outcome = registry.run(HookEvent::BeforeTool, tool_input()).await;
        assert!(outcome.authorize(&gate, RiskLevel::High).await.is_err());

        registry.add_hook(HookEvent::BeforeTool, |_| {
            HookResult::allow().with_modified_input(HashMap::from([("a".to_string(), 2.into())]))
        });
        let outcome = registry.run(HookEvent::BeforeTool, tool_input()).await;
        let input = outcome.authorize(&gate, RiskLevel::High).await.unwrap();
        assert_eq!(input.tool_args, Some(serde_json::json!({"a": 2})));
    }
}
