//! Handoff functionality for agent-to-agent delegation.
//!
//! This module provides handoff capabilities that allow agents to delegate tasks
//! to other agents, similar to the Python SDK implementation.
//!
//! # Features
//!
//! - **Handoff**: describes a transfer to a named agent
//! - **BoundHandoff**: a handoff joined to its target agent, which can run
//! - **HandoffTool**: a bound handoff as a [`Tool`] of the source agent
//! - **HandoffConfig**: Configuration for context policy, timeouts, safety
//! - **HandoffResult**: Result of a handoff operation
//! - **ContextPolicy**: Policy for context sharing during handoff
//!
//! # Example
//!
//! ```no_run
//! use praisonai::{Agent, ContextPolicy, Handoff, HandoffConfig};
//! use std::sync::Arc;
//!
//! # async fn demo() -> praisonai::Result<()> {
//! let billing = Arc::new(Agent::new().name("billing").build()?);
//! let triage = Arc::new(Agent::new().name("triage").build()?);
//!
//! let handoff = Handoff::new("billing")
//!     .config(HandoffConfig::new().context_policy(ContextPolicy::Full))
//!     .bind(billing)?;
//! // The model of `triage` can now call `transfer_to_billing`.
//! triage.add_tool(handoff.to_tool(&triage)?).await;
//! # Ok(())
//! # }
//! ```

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::future::Future;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, PoisonError, RwLock, Weak};
use std::time::{Duration, Instant};

use futures::FutureExt;
use tokio::sync::Semaphore;

use crate::agent::{answer_for_model, delegation_chain, Agent, Progress, RunOutput};
use crate::context::estimate_messages_tokens;
use crate::error::{Error, Result};
use crate::parity::HandoffError;
use crate::tools::{validate_tool_name, Tool};

// =============================================================================
// CONTEXT POLICY
// =============================================================================

/// Policy for context sharing during handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ContextPolicy {
    /// Share the conversation history, as far as it fits `max_context_tokens`
    Full,
    /// Share the first user message and the last three messages (default -
    /// safe). No model is asked to write a summary.
    #[default]
    Summary,
    /// No context sharing
    None,
    /// Share last N messages
    // The Python SDK writes this one as "last_n".
    #[serde(alias = "last_n")]
    LastN,
}

// =============================================================================
// HANDOFF CONFIG
// =============================================================================

/// Configuration for handoff behavior.
///
/// This consolidates all handoff-related settings including context policy,
/// timeouts, concurrency control, and safety features.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandoffConfig {
    /// How to share context during handoff (default: summary for safety)
    #[serde(default)]
    pub context_policy: ContextPolicy,

    /// Maximum tokens (estimated) to include in context. Older messages are
    /// left out first; preserved system messages are always kept.
    #[serde(default = "default_max_context_tokens")]
    pub max_context_tokens: usize,

    /// Maximum messages to include (for LastN policy)
    #[serde(default = "default_max_context_messages")]
    pub max_context_messages: usize,

    /// Whether to preserve system messages in context. The instructions of the
    /// source agent are not among the messages and are never passed on
    #[serde(default = "default_true")]
    pub preserve_system: bool,

    /// Timeout for handoff execution in seconds, waiting for a free slot
    /// included (0 = no timeout)
    #[serde(default = "default_timeout")]
    pub timeout_seconds: f64,

    /// Maximum concurrent handoffs (0 = unlimited). A handoff nested in one
    /// that already has a slot uses that one, since the outer one only waits.
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,

    /// Enable cycle detection to prevent infinite loops
    #[serde(default = "default_true")]
    pub detect_cycles: bool,

    /// Maximum handoff chain depth
    #[serde(default = "default_max_depth")]
    pub max_depth: usize,

    /// Accepted for compatibility. Handoffs are always async, so this has no
    /// effect.
    #[serde(default)]
    pub async_mode: bool,
}

fn default_max_context_tokens() -> usize {
    4000
}

fn default_max_context_messages() -> usize {
    10
}

fn default_true() -> bool {
    true
}

fn default_timeout() -> f64 {
    300.0
}

fn default_max_concurrent() -> usize {
    3
}

fn default_max_depth() -> usize {
    10
}

impl Default for HandoffConfig {
    fn default() -> Self {
        Self {
            context_policy: ContextPolicy::Summary,
            max_context_tokens: 4000,
            max_context_messages: 10,
            preserve_system: true,
            timeout_seconds: 300.0,
            max_concurrent: 3,
            detect_cycles: true,
            max_depth: 10,
            async_mode: false,
        }
    }
}

impl HandoffConfig {
    /// Create a new handoff config with defaults
    pub fn new() -> Self {
        Self::default()
    }

    /// Set context policy
    pub fn context_policy(mut self, policy: ContextPolicy) -> Self {
        self.context_policy = policy;
        self
    }

    /// Set max context tokens
    pub fn max_context_tokens(mut self, tokens: usize) -> Self {
        self.max_context_tokens = tokens;
        self
    }

    /// Set max context messages
    pub fn max_context_messages(mut self, messages: usize) -> Self {
        self.max_context_messages = messages;
        self
    }

    /// Set preserve system messages
    pub fn preserve_system(mut self, preserve: bool) -> Self {
        self.preserve_system = preserve;
        self
    }

    /// Set timeout in seconds
    pub fn timeout_seconds(mut self, timeout: f64) -> Self {
        self.timeout_seconds = timeout;
        self
    }

    /// Set max concurrent handoffs
    pub fn max_concurrent(mut self, max: usize) -> Self {
        self.max_concurrent = max;
        self
    }

    /// Enable/disable cycle detection
    pub fn detect_cycles(mut self, detect: bool) -> Self {
        self.detect_cycles = detect;
        self
    }

    /// Set max handoff depth
    pub fn max_depth(mut self, depth: usize) -> Self {
        self.max_depth = depth;
        self
    }

    /// Enable async mode
    pub fn async_mode(mut self) -> Self {
        self.async_mode = true;
        self
    }

    /// The timeout to use, or why these settings cannot work.
    fn validate(&self) -> std::result::Result<Option<Duration>, HandoffError> {
        let invalid = |message: String| HandoffError::InvalidConfig { message };
        if self.max_depth == 0 {
            return Err(invalid("max_depth 0 forbids every handoff".to_string()));
        }
        let timeout = Duration::try_from_secs_f64(self.timeout_seconds)
            .map_err(|e| invalid(format!("timeout_seconds {}: {e}", self.timeout_seconds)))?;
        Ok((!timeout.is_zero()).then_some(timeout))
    }

    /// Convert to dictionary/map
    pub fn to_map(&self) -> HashMap<String, Value> {
        let mut map = HashMap::new();
        map.insert(
            "context_policy".to_string(),
            serde_json::to_value(self.context_policy).unwrap_or_default(),
        );
        map.insert(
            "max_context_tokens".to_string(),
            serde_json::Value::Number(self.max_context_tokens.into()),
        );
        map.insert(
            "max_context_messages".to_string(),
            serde_json::Value::Number(self.max_context_messages.into()),
        );
        map.insert(
            "preserve_system".to_string(),
            serde_json::Value::Bool(self.preserve_system),
        );
        map.insert(
            "timeout_seconds".to_string(),
            serde_json::json!(self.timeout_seconds),
        );
        map.insert(
            "max_concurrent".to_string(),
            serde_json::Value::Number(self.max_concurrent.into()),
        );
        map.insert(
            "detect_cycles".to_string(),
            serde_json::Value::Bool(self.detect_cycles),
        );
        map.insert(
            "max_depth".to_string(),
            serde_json::Value::Number(self.max_depth.into()),
        );
        map.insert(
            "async_mode".to_string(),
            serde_json::Value::Bool(self.async_mode),
        );
        map
    }
}

// =============================================================================
// HANDOFF INPUT DATA
// =============================================================================

/// Data passed to a handoff target agent.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HandoffInputData {
    /// Messages to pass to target agent
    pub messages: Vec<Value>,
    /// Additional context data
    pub context: HashMap<String, Value>,
    /// Name of the source agent
    pub source_agent: Option<String>,
    /// Current handoff depth
    pub handoff_depth: usize,
    /// Chain of agents in the handoff
    pub handoff_chain: Vec<String>,
}

impl HandoffInputData {
    /// Create new handoff input data
    pub fn new() -> Self {
        Self::default()
    }

    /// Set messages
    pub fn messages(mut self, messages: Vec<Value>) -> Self {
        self.messages = messages;
        self
    }

    /// Add context
    pub fn context(mut self, key: impl Into<String>, value: Value) -> Self {
        self.context.insert(key.into(), value);
        self
    }

    /// Set source agent
    pub fn source_agent(mut self, agent: impl Into<String>) -> Self {
        self.source_agent = Some(agent.into());
        self
    }
}

// =============================================================================
// HANDOFF RESULT
// =============================================================================

/// Result of a handoff operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandoffResult {
    /// Whether the handoff succeeded
    pub success: bool,
    /// Response from target agent
    pub response: Option<String>,
    /// Name of the target agent
    pub target_agent: Option<String>,
    /// Name of the source agent
    pub source_agent: Option<String>,
    /// Duration of the handoff in seconds
    pub duration_seconds: f64,
    /// Error message if failed
    pub error: Option<String>,
    /// Handoff depth at completion
    pub handoff_depth: usize,
}

impl HandoffResult {
    /// Create a successful result
    pub fn success(response: impl Into<String>) -> Self {
        Self {
            success: true,
            response: Some(response.into()),
            target_agent: None,
            source_agent: None,
            duration_seconds: 0.0,
            error: None,
            handoff_depth: 0,
        }
    }

    /// Create a failed result
    pub fn failure(error: impl Into<String>) -> Self {
        Self {
            success: false,
            response: None,
            target_agent: None,
            source_agent: None,
            duration_seconds: 0.0,
            error: Some(error.into()),
            handoff_depth: 0,
        }
    }

    /// Set target agent
    pub fn with_target(mut self, agent: impl Into<String>) -> Self {
        self.target_agent = Some(agent.into());
        self
    }

    /// Set source agent
    pub fn with_source(mut self, agent: impl Into<String>) -> Self {
        self.source_agent = Some(agent.into());
        self
    }

    /// Set duration
    pub fn with_duration(mut self, seconds: f64) -> Self {
        self.duration_seconds = seconds;
        self
    }

    /// Set handoff depth
    pub fn with_depth(mut self, depth: usize) -> Self {
        self.handoff_depth = depth;
        self
    }
}

impl Default for HandoffResult {
    fn default() -> Self {
        Self {
            success: false,
            response: None,
            target_agent: None,
            source_agent: None,
            duration_seconds: 0.0,
            error: None,
            handoff_depth: 0,
        }
    }
}

// =============================================================================
// HANDOFF ERRORS
// =============================================================================

/// Error when a cycle is detected in handoff chain.
#[derive(Debug, Clone)]
pub struct HandoffCycleError {
    /// The chain of agents that formed the cycle
    pub chain: Vec<String>,
}

impl std::fmt::Display for HandoffCycleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Handoff cycle detected: {}", self.chain.join(" -> "))
    }
}

impl std::error::Error for HandoffCycleError {}

/// Error when max handoff depth is exceeded.
#[derive(Debug, Clone)]
pub struct HandoffDepthError {
    /// Current depth
    pub depth: usize,
    /// Maximum allowed depth
    pub max_depth: usize,
}

impl std::fmt::Display for HandoffDepthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Max handoff depth exceeded: {} > {}",
            self.depth, self.max_depth
        )
    }
}

impl std::error::Error for HandoffDepthError {}

/// Error when handoff times out.
#[derive(Debug, Clone)]
pub struct HandoffTimeoutError {
    /// Timeout duration
    pub timeout: f64,
    /// Agent that timed out
    pub agent_name: String,
}

impl std::fmt::Display for HandoffTimeoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Handoff to {} timed out after {}s",
            self.agent_name, self.timeout
        )
    }
}

impl std::error::Error for HandoffTimeoutError {}

// =============================================================================
// HANDOFF CHAIN TRACKING
// =============================================================================

/// Thread-safe handoff chain tracker.
///
/// One chain describes one line of handoffs. Runs that overlap need a chain
/// each: on a shared one, `pop` could remove another run's agent. Handoffs that
/// run through [`BoundHandoff`] get their own chain automatically.
#[derive(Debug, Default)]
pub struct HandoffChain {
    chain: RwLock<Vec<String>>,
}

impl HandoffChain {
    /// Create a new handoff chain
    pub fn new() -> Self {
        Self::default()
    }

    // A panic elsewhere cannot leave a Vec<String> half changed here, so
    // poisoning is ignored.
    fn read(&self) -> std::sync::RwLockReadGuard<'_, Vec<String>> {
        self.chain.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Vec<String>> {
        self.chain.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// A new chain with one more agent; this one stays as it is.
    fn extended(&self, agent_name: &str) -> Self {
        let mut chain = self.get();
        chain.push(agent_name.to_string());
        Self {
            chain: RwLock::new(chain),
        }
    }

    /// Get current chain
    pub fn get(&self) -> Vec<String> {
        self.read().clone()
    }

    /// Get current depth
    pub fn depth(&self) -> usize {
        self.read().len()
    }

    /// Push agent to chain
    pub fn push(&self, agent_name: impl Into<String>) {
        let agent_name = agent_name.into();
        self.write().push(agent_name);
    }

    /// Pop agent from chain
    pub fn pop(&self) -> Option<String> {
        self.write().pop()
    }

    /// Check if agent is in chain (cycle detection)
    pub fn contains(&self, agent_name: &str) -> bool {
        self.read().iter().any(|a| a == agent_name)
    }

    /// Clear the chain
    pub fn clear(&self) {
        self.write().clear();
    }
}

// =============================================================================
// HANDOFF
// =============================================================================

/// Describes a handoff to another agent, by name.
///
/// Join it to the agent with [`bind`](Self::bind) or
/// [`resolve`](Self::resolve) to run it or to give it to an agent as a tool.
#[derive(Debug, Clone)]
pub struct Handoff {
    /// Target agent name
    pub target_agent_name: String,
    /// Custom tool name override
    pub tool_name_override: Option<String>,
    /// Custom tool description override
    pub tool_description_override: Option<String>,
    /// Handoff configuration
    pub config: HandoffConfig,
}

impl Handoff {
    /// Create a new handoff to a target agent
    pub fn new(target_agent_name: impl Into<String>) -> Self {
        Self {
            target_agent_name: target_agent_name.into(),
            tool_name_override: None,
            tool_description_override: None,
            config: HandoffConfig::default(),
        }
    }

    /// Set custom tool name
    pub fn tool_name(mut self, name: impl Into<String>) -> Self {
        self.tool_name_override = Some(name.into());
        self
    }

    /// Set custom tool description
    pub fn tool_description(mut self, description: impl Into<String>) -> Self {
        self.tool_description_override = Some(description.into());
        self
    }

    /// Set handoff configuration
    pub fn config(mut self, config: HandoffConfig) -> Self {
        self.config = config;
        self
    }

    /// Get the tool name for this handoff
    pub fn get_tool_name(&self) -> String {
        if let Some(ref name) = self.tool_name_override {
            name.clone()
        } else {
            self.default_tool_name()
        }
    }

    /// Get the tool description for this handoff
    pub fn get_tool_description(&self) -> String {
        if let Some(ref desc) = self.tool_description_override {
            desc.clone()
        } else {
            self.default_tool_description()
        }
    }

    /// Generate default tool name based on agent name
    fn default_tool_name(&self) -> String {
        agent_tool_name("transfer_to_", &self.target_agent_name)
    }

    /// Generate default tool description
    fn default_tool_description(&self) -> String {
        format!("Transfer task to {}", self.target_agent_name)
    }

    /// Check safety constraints before handoff
    ///
    /// `chain` holds the agents that have already handed off, oldest first.
    ///
    /// # Errors
    ///
    /// [`HandoffError::Cycle`] or [`HandoffError::DepthExceeded`], inside
    /// [`Error::Handoff`].
    pub fn check_safety(&self, source_agent_name: &str, chain: &HandoffChain) -> Result<()> {
        let target = &self.target_agent_name;
        if self.config.detect_cycles && (target == source_agent_name || chain.contains(target)) {
            let mut agents = chain.get();
            if agents.last().map(String::as_str) != Some(source_agent_name) {
                agents.push(source_agent_name.to_string());
            }
            agents.push(target.clone());
            return Err(HandoffError::Cycle { agents }.into());
        }
        let max_depth = self.config.max_depth;
        if chain.depth() >= max_depth {
            return Err(HandoffError::DepthExceeded { max_depth }.into());
        }
        Ok(())
    }

    /// Prepare context data for handoff based on context policy
    pub fn prepare_context(
        &self,
        messages: Vec<Value>,
        source_agent: &str,
        chain: &HandoffChain,
        extra_context: HashMap<String, Value>,
    ) -> HandoffInputData {
        let mut context = extra_context;
        context.insert("source_agent".to_string(), source_agent.into());

        HandoffInputData {
            messages: self.select_messages(messages),
            context,
            source_agent: Some(source_agent.to_string()),
            handoff_depth: chain.depth(),
            handoff_chain: chain.get(),
        }
    }

    /// The messages that the context policy lets through, in their order.
    fn select_messages(&self, messages: Vec<Value>) -> Vec<Value> {
        /// How many of the newest messages the summary policy shares.
        const SUMMARY_TAIL: usize = 3;
        let config = &self.config;
        let max_messages = match config.context_policy {
            ContextPolicy::None => return Vec::new(),
            ContextPolicy::Full => usize::MAX,
            ContextPolicy::LastN => config.max_context_messages,
            ContextPolicy::Summary => SUMMARY_TAIL,
        };
        let tokens = |message: &Value| estimate_messages_tokens(std::slice::from_ref(message));
        let mut budget = config.max_context_tokens;
        let mut keep = vec![false; messages.len()];

        for (message, keep) in messages.iter().zip(&mut keep) {
            if config.preserve_system && role(message) == "system" {
                *keep = true;
                budget = budget.saturating_sub(tokens(message));
            }
        }
        // The first question says what the conversation is about.
        if config.context_policy == ContextPolicy::Summary {
            if let Some(goal) = messages.iter().position(|m| role(m) == "user") {
                let cost = tokens(&messages[goal]);
                if cost <= budget {
                    keep[goal] = true;
                    budget -= cost;
                }
            }
        }
        // Then the newest ones that fit, without gaps.
        let mut newest = Vec::new();
        for (index, message) in messages.iter().enumerate().rev() {
            if keep[index] {
                continue;
            }
            let cost = tokens(message);
            if newest.len() == max_messages || cost > budget {
                break;
            }
            budget -= cost;
            newest.push(index);
        }
        // A tool result whose call was left out says nothing and is rejected by
        // providers.
        while newest.last().is_some_and(|&i| role(&messages[i]) == "tool") {
            newest.pop();
        }
        for index in newest {
            keep[index] = true;
        }

        let selected = messages.into_iter().zip(keep);
        selected
            .filter_map(|(message, keep)| keep.then_some(message))
            .collect()
    }

    /// Join this handoff to its target agent, so that it can run.
    ///
    /// # Errors
    ///
    /// [`HandoffError::InvalidConfig`] if the agent has another name than the
    /// handoff's target, or for settings that cannot work.
    pub fn bind(self, target: Arc<Agent>) -> Result<BoundHandoff> {
        if target.name() != self.target_agent_name {
            let message = format!(
                "the handoff is to {:?}, but the agent is named {:?}",
                self.target_agent_name,
                target.name()
            );
            return Err(HandoffError::InvalidConfig { message }.into());
        }
        let timeout = self.config.validate()?;
        // More permits than the maximum would panic; they mean the same.
        let slots = self.config.max_concurrent.min(Semaphore::MAX_PERMITS);
        Ok(BoundHandoff {
            timeout,
            slots: (slots > 0).then(|| Arc::new(Semaphore::new(slots))),
            handoff: self,
            target,
            input_filters: Vec::new(),
            on_handoff: None,
        })
    }

    /// Find the target by name among `agents` and [`bind`](Self::bind) to it.
    ///
    /// # Errors
    ///
    /// [`HandoffError::AgentNotFound`], or [`HandoffError::InvalidConfig`] if
    /// several agents have that name.
    pub fn resolve(self, agents: &[Arc<Agent>]) -> Result<BoundHandoff> {
        let name = &self.target_agent_name;
        let mut matches = agents.iter().filter(|agent| agent.name() == name);
        match (matches.next(), matches.next()) {
            (Some(target), None) => {
                let target = Arc::clone(target);
                self.bind(target)
            }
            (None, _) => Err(HandoffError::AgentNotFound { name: name.clone() }.into()),
            _ => {
                let message = format!("several agents are named {name:?}");
                Err(HandoffError::InvalidConfig { message }.into())
            }
        }
    }
}

fn role(message: &Value) -> &str {
    message.get("role").and_then(Value::as_str).unwrap_or("")
}

/// A tool name for an agent that providers accept.
///
/// A name that would lose information gets a hash, so that two agents do not
/// end up with the same tool. Same scheme as the Python and TypeScript SDKs.
pub(crate) fn agent_tool_name(prefix: &str, agent_name: &str) -> String {
    const MAX_LEN: usize = 64;
    const HASH_LEN: usize = 10; // "_H" and 8 hex digits
    let room = MAX_LEN.saturating_sub(prefix.len());
    let normalized = agent_name.to_lowercase().replace([' ', '-'], "_");
    let is_safe = |c: char| c.is_ascii_alphanumeric() || c == '_';
    if normalized.len() <= room && normalized.chars().all(is_safe) {
        return format!("{prefix}{normalized}");
    }

    // FNV-1a
    let digest = normalized.bytes().fold(0x811C_9DC5_u32, |digest, byte| {
        (digest ^ u32::from(byte)).wrapping_mul(0x0100_0193)
    });
    let stem: String = normalized
        .chars()
        .map(|c| if is_safe(c) { c } else { '_' })
        .take(room.saturating_sub(HASH_LEN))
        .collect();
    let stem = stem.trim_matches('_');
    let separator = if stem.is_empty() { "" } else { "_" };
    format!("{prefix}{stem}{separator}H{digest:08x}")
}

// =============================================================================
// RUNNING HANDOFFS
// =============================================================================

/// The handoffs of one agent run, in the order in which they started.
///
/// Each is entered as failed when it starts. A tool timeout drops a handoff
/// without running any more of it, so there may be no other chance.
#[derive(Clone, Default)]
struct HandoffLog(Arc<Mutex<Vec<HandoffResult>>>);

impl HandoffLog {
    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<HandoffResult>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Enter a handoff that starts now, and return its place.
    fn start(&self, unfinished: HandoffResult) -> usize {
        let mut entries = self.lock();
        entries.push(unfinished);
        entries.len() - 1
    }

    fn finish(&self, place: usize, result: HandoffResult) {
        // Gone if the run ended first.
        if let Some(entry) = self.lock().get_mut(place) {
            *entry = result;
        }
    }
}

/// What a handoff knows about the run it happens in.
#[derive(Clone, Default)]
struct Scope {
    /// The agents that handed off to get here.
    chain: Arc<HandoffChain>,
    /// Where the handoffs of this agent are recorded, if anybody asked.
    log: Option<HandoffLog>,
    /// The `max_concurrent` limits in which this run already has a slot.
    held: Vec<Arc<Semaphore>>,
}

tokio::task_local! {
    // Per task and not in a shared tracker, so that overlapping runs of the
    // same agents each see only their own chain.
    static SCOPE: Scope;
}

impl Scope {
    fn current() -> Self {
        SCOPE.try_with(Clone::clone).unwrap_or_default()
    }
}

/// Keep the current handoff chain in a future that is about to be spawned as
/// its own task. The agent loop needs it for tools; without it cycles and depth
/// would go unnoticed.
pub(crate) fn inherit_scope<F: Future>(future: F) -> impl Future<Output = F::Output> {
    SCOPE.scope(Scope::current(), future)
}

/// Run a future and return the handoffs made directly by it, in the order in
/// which they started. One that was cancelled is a failure with duration 0.
pub(crate) async fn record_handoffs<F: Future>(future: F) -> (F::Output, Vec<HandoffResult>) {
    let log = HandoffLog::default();
    let scope = Scope {
        log: Some(log.clone()),
        ..Scope::current()
    };
    let output = SCOPE.scope(scope, future).await;
    let results = std::mem::take(&mut *log.lock());
    (output, results)
}

/// Run an agent for a workflow or handoff: a panic, for example in a custom
/// provider, becomes an error instead of ending the other agents too. The error
/// says which tools had run.
pub(crate) async fn run_contained(agent: &Agent, prompt: &str) -> Result<RunOutput> {
    run_tracked(agent, prompt, &Progress::default()).await
}

/// [`run_contained`] for a caller that may drop the run and then reads `progress`.
async fn run_tracked(agent: &Agent, prompt: &str, progress: &Progress) -> Result<RunOutput> {
    AssertUnwindSafe(agent.execute_tracked(prompt, progress))
        .catch_unwind()
        .await
        .unwrap_or_else(|_| {
            let error = Error::agent(format!("agent {:?} panicked", agent.name()));
            Err(progress.interrupted(error))
        })
}

type InputFilter = Arc<dyn Fn(HandoffInputData) -> HandoffInputData + Send + Sync>;
type HandoffCallback = Arc<dyn Fn(&HandoffInputData) + Send + Sync>;

/// A handoff that can run, made by [`Handoff::bind`] or [`Handoff::resolve`].
///
/// The target is a normal agent and remembers the tasks it was handed. Build it
/// with `.memory(false)` if every handoff should start fresh.
///
/// Clones share the `max_concurrent` limit. A bound handoff keeps its target
/// alive, so two agents that hold handoffs to each other are never freed.
#[derive(Clone)]
pub struct BoundHandoff {
    handoff: Handoff,
    target: Arc<Agent>,
    timeout: Option<Duration>,
    slots: Option<Arc<Semaphore>>,
    input_filters: Vec<InputFilter>,
    on_handoff: Option<HandoffCallback>,
}

impl BoundHandoff {
    /// Change what the target receives, after the context policy was applied.
    /// Filters run in the order in which they were added. The task is
    /// `context["task"]`. See [`HandoffFilters`] for ready-made ones. The target
    /// sees the task, the messages and, beside messages, the `source_agent`; the
    /// rest of the context goes only to later filters and
    /// [`on_handoff`](Self::on_handoff).
    ///
    /// A filter may be what keeps private data back, so one that panics fails
    /// the handoff.
    pub fn input_filter(
        mut self,
        filter: impl Fn(HandoffInputData) -> HandoffInputData + Send + Sync + 'static,
    ) -> Self {
        self.input_filters.push(Arc::new(filter));
        self
    }

    /// Be told about every handoff just before the target runs, with the data
    /// it receives. A panic in the callback is logged and does not stop the
    /// handoff.
    pub fn on_handoff(
        mut self,
        callback: impl Fn(&HandoffInputData) + Send + Sync + 'static,
    ) -> Self {
        self.on_handoff = Some(Arc::new(callback));
        self
    }

    /// The agent that receives the task
    pub fn target(&self) -> &Arc<Agent> {
        &self.target
    }

    /// Hand a task from `source` to the target and wait for its answer.
    ///
    /// The target gets the task and, as text, the messages of `source`'s stored
    /// history that the context policy selects. A turn that is still running is
    /// not in the history yet, so `task` must say all that matters from it.
    ///
    /// # Errors
    ///
    /// [`Error::Handoff`] for a cycle, too many handoffs in a row or a timeout.
    /// The timeout covers everything from reading the history on. If the target
    /// had started tools by then, the error is an [`Error::RunInterrupted`] that
    /// says which; [`Error::handoff_error`] finds the timeout in both.
    /// An error of the target keeps its type, with context added.
    pub async fn execute(&self, source: &Agent, task: &str) -> Result<HandoffResult> {
        Ok(self.hand_off(source, task).await?.0)
    }

    async fn hand_off(&self, source: &Agent, task: &str) -> Result<(HandoffResult, RunOutput)> {
        let scope = Scope::current();
        let started = Instant::now();
        let describe = |result: HandoffResult| {
            result
                .with_source(source.name())
                .with_target(self.target.name())
                .with_depth(scope.chain.depth() + 1)
        };
        let entry = scope.log.as_ref().map(|log| {
            let unfinished = HandoffResult::failure("the handoff was stopped before it finished");
            (log, log.start(describe(unfinished)))
        });
        let outcome = self.run(source, task, &scope).await;

        let result = describe(match &outcome {
            Ok(output) => HandoffResult::success(&output.content),
            Err(error) => HandoffResult::failure(error.to_string()),
        })
        .with_duration(started.elapsed().as_secs_f64());
        if let Some((log, place)) = entry {
            log.finish(place, result.clone());
        }
        outcome.map(|output| (result, output))
    }

    async fn run(&self, source: &Agent, task: &str, outer: &Scope) -> Result<RunOutput> {
        let chain = &outer.chain;
        self.handoff.check_safety(source.name(), chain)?;
        // `chain` knows only handoffs. The target may also be running because it
        // called an agent as a tool.
        let is_running = delegation_chain().iter().any(|id| id == self.target.id());
        if self.handoff.config.detect_cycles && is_running {
            let mut agents = chain.get();
            agents.extend([source.name().to_string(), self.target.name().to_string()]);
            return Err(HandoffError::Cycle { agents }.into());
        }
        let chain = Arc::new(chain.extended(source.name()));

        // Waiting for a slot that this very run holds would never end.
        let is_held = |slots: &&Arc<Semaphore>| outer.held.iter().any(|h| Arc::ptr_eq(h, slots));
        let slots = self.slots.as_ref().filter(|slots| !is_held(slots));
        let scope = Scope {
            chain: Arc::clone(&chain),
            log: None,
            held: outer.held.iter().chain(slots).cloned().collect(),
        };
        let progress = Progress::default();
        let work = async {
            // Reads the history, which a custom memory may take long for.
            let prompt = self.prompt(source, task, &chain).await?;
            let target_run = async {
                let _slot = match slots {
                    Some(slots) => Some(
                        slots
                            .acquire()
                            .await
                            .map_err(|e| Error::handoff(e.to_string()))?,
                    ),
                    None => None,
                };
                run_tracked(&self.target, &prompt, &progress).await
            };
            SCOPE.scope(scope, target_run).await.map_err(|error| {
                error.with_context(format!(
                    "handoff from {} to {}",
                    source.name(),
                    self.target.name()
                ))
            })
        };
        match self.timeout {
            Some(timeout) => tokio::time::timeout(timeout, work).await.map_err(|_| {
                let timeout_ms = timeout.as_millis().try_into().unwrap_or(u64::MAX);
                progress.interrupted(HandoffError::Timeout { timeout_ms }.into())
            })?,
            None => work.await,
        }
    }

    /// What the target is asked.
    async fn prompt(&self, source: &Agent, task: &str, chain: &HandoffChain) -> Result<String> {
        let mut history = match self.handoff.config.context_policy {
            ContextPolicy::None => Vec::new(),
            _ => source.history().await?,
        };
        // The target sees neither reasoning nor the notes of a provider. They
        // can be long, and would leave less room for what it can read.
        for message in &mut history {
            message.reasoning_content = None;
            for call in message.tool_calls.iter_mut().flatten() {
                call.extra_content = None;
            }
        }
        let messages = history
            .iter()
            .map(serde_json::to_value)
            .collect::<std::result::Result<_, _>>()?;
        let context = HashMap::from([("task".to_string(), Value::from(task))]);
        let mut input = self
            .handoff
            .prepare_context(messages, source.name(), chain, context);

        for filter in &self.input_filters {
            input = catch_unwind(AssertUnwindSafe(|| filter(input)))
                .map_err(|_| Error::handoff("an input filter panicked"))?;
        }
        if let Some(callback) = &self.on_handoff {
            if catch_unwind(AssertUnwindSafe(|| callback(&input))).is_err() {
                tracing::error!(
                    target_agent = self.target.name(),
                    "on_handoff callback panicked"
                );
            }
        }

        let task = input
            .context
            .get("task")
            .and_then(Value::as_str)
            .filter(|task| !task.trim().is_empty())
            .ok_or_else(|| Error::handoff("there is no task to hand off"))?;
        if input.messages.is_empty() {
            return Ok(task.to_string());
        }
        let conversation: Vec<String> = input.messages.iter().map(as_text).collect();
        let from = match input.source_agent.as_deref() {
            Some(name) if !name.is_empty() => format!("Handoff from {name}"),
            _ => "Handoff".to_string(),
        };
        Ok(format!(
            "[{from}]\n\nConversation so far:\n{}\n\nYour task:\n{task}",
            conversation.join("\n")
        ))
    }

    /// This handoff as a tool for `source`. Add it with
    /// [`Agent::add_tool`].
    ///
    /// The model passes the task as the `task` argument. If the handoff fails,
    /// it is told why and can go on. The tool does not keep `source` alive.
    ///
    /// # Errors
    ///
    /// If `source` is the target itself, or if the tool name is one that
    /// providers refuse.
    pub fn to_tool(&self, source: &Arc<Agent>) -> Result<HandoffTool> {
        self.handoff
            .check_safety(source.name(), &HandoffChain::new())?;
        let name = self.handoff.get_tool_name();
        validate_tool_name(&name)?;
        Ok(HandoffTool {
            name,
            description: self.handoff.get_tool_description(),
            source: Arc::downgrade(source),
            handoff: self.clone(),
        })
    }
}

impl std::fmt::Debug for BoundHandoff {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundHandoff")
            .field("handoff", &self.handoff)
            .field("target", &self.target)
            .field("input_filters", &self.input_filters.len())
            .finish_non_exhaustive()
    }
}

/// A message as a line of text for the target. The messages are not passed on
/// as messages, because the target would take the source's replies for its own.
fn as_text(message: &Value) -> String {
    let content = match message.get("content") {
        Some(Value::String(text)) => text.clone(),
        None | Some(Value::Null) => String::new(),
        Some(other) => other.to_string(),
    };
    let calls = message.get("tool_calls").and_then(Value::as_array);
    let calls = calls.into_iter().flatten().map(|call| {
        let part = |name| call.pointer(name).and_then(Value::as_str).unwrap_or("?");
        format!(
            " [called {}({})]",
            part("/function/name"),
            part("/function/arguments")
        )
    });
    format!("{}: {content}{}", role(message), calls.collect::<String>())
}

/// A handoff offered to the model of the source agent. Made by
/// [`BoundHandoff::to_tool`].
#[derive(Debug, Clone)]
pub struct HandoffTool {
    name: String,
    description: String,
    source: Weak<Agent>,
    handoff: BoundHandoff,
}

#[async_trait::async_trait]
impl Tool for HandoffTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "What the other agent should do, with all the details it needs"
                }
            },
            "required": ["task"]
        })
    }

    async fn execute(&self, args: Value) -> Result<Value> {
        let task = args
            .get("task")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::tool("the argument `task` must be a string"))?;
        let source = self
            .source
            .upgrade()
            .ok_or_else(|| Error::handoff("the agent that owns this tool no longer exists"))?;
        let (_, output) = self.handoff.hand_off(&source, task).await?;
        Ok(answer_for_model(output).into())
    }
}

// =============================================================================
// HANDOFF FILTERS
// =============================================================================

/// Common handoff input filters.
pub struct HandoffFilters;

impl HandoffFilters {
    /// Remove all tool calls from the message history
    pub fn remove_all_tools(mut data: HandoffInputData) -> HandoffInputData {
        data.messages.retain(|msg| {
            let has_tool_calls = msg.get("tool_calls").is_some();
            let is_tool_role = msg
                .get("role")
                .and_then(|r| r.as_str())
                .map(|r| r == "tool")
                .unwrap_or(false);
            !has_tool_calls && !is_tool_role
        });
        data
    }

    /// Keep only the last n messages
    pub fn keep_last_n(n: usize) -> impl Fn(HandoffInputData) -> HandoffInputData + Send + Sync {
        move |mut data: HandoffInputData| {
            let len = data.messages.len();
            if len > n {
                data.messages = data.messages.into_iter().skip(len - n).collect();
            }
            data
        }
    }

    /// Remove all system messages
    pub fn remove_system_messages(mut data: HandoffInputData) -> HandoffInputData {
        data.messages.retain(|msg| {
            msg.get("role")
                .and_then(|r| r.as_str())
                .map(|r| r != "system")
                .unwrap_or(true)
        });
        data
    }
}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn test_handoff_config_defaults() {
        let config = HandoffConfig::new();
        assert_eq!(config.context_policy, ContextPolicy::Summary);
        assert_eq!(config.max_context_tokens, 4000);
        assert_eq!(config.max_depth, 10);
        assert!(config.detect_cycles);
    }

    #[test]
    fn test_handoff_config_builder() {
        let config = HandoffConfig::new()
            .context_policy(ContextPolicy::Full)
            .timeout_seconds(60.0)
            .max_depth(5)
            .detect_cycles(false);

        assert_eq!(config.context_policy, ContextPolicy::Full);
        assert_eq!(config.timeout_seconds, 60.0);
        assert_eq!(config.max_depth, 5);
        assert!(!config.detect_cycles);
    }

    #[test]
    fn test_handoff_result_success() {
        let result = HandoffResult::success("Task completed")
            .with_target("billing_agent")
            .with_source("triage_agent")
            .with_duration(1.5);

        assert!(result.success);
        assert_eq!(result.response, Some("Task completed".to_string()));
        assert_eq!(result.target_agent, Some("billing_agent".to_string()));
        assert_eq!(result.source_agent, Some("triage_agent".to_string()));
        assert_eq!(result.duration_seconds, 1.5);
    }

    #[test]
    fn test_handoff_result_failure() {
        let result = HandoffResult::failure("Connection timeout").with_target("billing_agent");

        assert!(!result.success);
        assert_eq!(result.error, Some("Connection timeout".to_string()));
        assert!(result.response.is_none());
    }

    #[test]
    fn test_handoff_tool_name() {
        let handoff = Handoff::new("Billing Agent");
        assert_eq!(handoff.get_tool_name(), "transfer_to_billing_agent");

        let handoff_custom = Handoff::new("Billing Agent").tool_name("custom_transfer");
        assert_eq!(handoff_custom.get_tool_name(), "custom_transfer");
    }

    #[test]
    fn test_handoff_chain() {
        let chain = HandoffChain::new();
        assert_eq!(chain.depth(), 0);

        chain.push("agent_a");
        chain.push("agent_b");
        assert_eq!(chain.depth(), 2);
        assert!(chain.contains("agent_a"));
        assert!(chain.contains("agent_b"));
        assert!(!chain.contains("agent_c"));

        let popped = chain.pop();
        assert_eq!(popped, Some("agent_b".to_string()));
        assert_eq!(chain.depth(), 1);
    }

    #[test]
    fn test_handoff_cycle_detection() {
        let handoff = Handoff::new("agent_a").config(HandoffConfig::new().detect_cycles(true));

        let chain = HandoffChain::new();
        chain.push("agent_a");

        let result = handoff.check_safety("agent_b", &chain);
        assert!(result.is_err());
    }

    #[test]
    fn test_handoff_depth_check() {
        let handoff = Handoff::new("agent_c").config(HandoffConfig::new().max_depth(2));

        let chain = HandoffChain::new();
        chain.push("agent_a");
        chain.push("agent_b");

        let result = handoff.check_safety("agent_b", &chain);
        assert!(result.is_err());
    }

    #[test]
    fn test_context_policy_none() {
        let handoff =
            Handoff::new("target").config(HandoffConfig::new().context_policy(ContextPolicy::None));

        let messages = vec![
            serde_json::json!({"role": "system", "content": "You are helpful"}),
            serde_json::json!({"role": "user", "content": "Hello"}),
        ];

        let chain = HandoffChain::new();
        let data = handoff.prepare_context(messages, "source", &chain, HashMap::new());

        assert!(data.messages.is_empty());
    }

    #[test]
    fn test_context_policy_last_n() {
        let handoff = Handoff::new("target").config(
            HandoffConfig::new()
                .context_policy(ContextPolicy::LastN)
                .max_context_messages(2)
                .preserve_system(false),
        );

        let messages = vec![
            serde_json::json!({"role": "user", "content": "msg1"}),
            serde_json::json!({"role": "assistant", "content": "msg2"}),
            serde_json::json!({"role": "user", "content": "msg3"}),
            serde_json::json!({"role": "assistant", "content": "msg4"}),
        ];

        let chain = HandoffChain::new();
        let data = handoff.prepare_context(messages, "source", &chain, HashMap::new());

        assert_eq!(data.messages.len(), 2);
    }

    #[test]
    fn test_handoff_filters_remove_tools() {
        let data = HandoffInputData {
            messages: vec![
                serde_json::json!({"role": "user", "content": "Hello"}),
                serde_json::json!({"role": "assistant", "tool_calls": []}),
                serde_json::json!({"role": "tool", "content": "result"}),
                serde_json::json!({"role": "assistant", "content": "Done"}),
            ],
            ..Default::default()
        };

        let filtered = HandoffFilters::remove_all_tools(data);
        assert_eq!(filtered.messages.len(), 2);
    }

    #[test]
    fn test_handoff_input_data_builder() {
        let data = HandoffInputData::new()
            .source_agent("source_agent")
            .context("key", serde_json::json!("value"));

        assert_eq!(data.source_agent, Some("source_agent".to_string()));
        assert!(data.context.contains_key("key"));
    }

    use crate::error::{LlmErrorKind, LlmFailure};
    use crate::llm::{LlmProvider, LlmResponse, Message, MockLlmProvider, ToolCall};
    use crate::memory::Memory;
    use crate::tools::ToolDefinition;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn agent(name: &str, llm: &Arc<MockLlmProvider>) -> Arc<Agent> {
        let agent = Agent::new().name(name).llm_provider(llm.clone());
        Arc::new(agent.build().unwrap())
    }

    fn mock(replies: &[&str]) -> Arc<MockLlmProvider> {
        let llm = MockLlmProvider::new();
        for reply in replies {
            llm.add_response(*reply);
        }
        Arc::new(llm)
    }

    fn transfer(target: &str, task: &str) -> Vec<ToolCall> {
        let arguments = json!({ "task": task }).to_string();
        vec![ToolCall::new(
            "1",
            format!("transfer_to_{target}"),
            arguments,
        )]
    }

    async fn connect(source: &Arc<Agent>, target: &Arc<Agent>, config: HandoffConfig) {
        let handoff = Handoff::new(target.name()).config(config);
        let tool = handoff.bind(target.clone()).unwrap().to_tool(source);
        source.add_tool(tool.unwrap()).await;
    }

    fn last_prompt(llm: &MockLlmProvider) -> String {
        llm.requests()
            .last()
            .unwrap()
            .last()
            .unwrap()
            .content
            .clone()
    }

    /// Answers after a while or panics. Counts how many calls overlap.
    pub(crate) struct SlowProvider {
        pub(crate) delay: Duration,
        pub(crate) panics: bool,
        /// The most calls that were running at once.
        pub(crate) most: AtomicUsize,
        pub(crate) running: AtomicUsize,
    }

    impl Default for SlowProvider {
        fn default() -> Self {
            Self {
                delay: Duration::from_millis(20),
                panics: false,
                most: AtomicUsize::new(0),
                running: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait::async_trait]
    impl LlmProvider for SlowProvider {
        async fn chat(&self, _: &[Message], _: Option<&[ToolDefinition]>) -> Result<LlmResponse> {
            assert!(!self.panics, "provider bug");
            let running = self.running.fetch_add(1, Ordering::SeqCst) + 1;
            self.most.fetch_max(running, Ordering::SeqCst);
            tokio::time::sleep(self.delay).await;
            self.running.fetch_sub(1, Ordering::SeqCst);
            MockLlmProvider::with_response("done").chat(&[], None).await
        }

        async fn chat_stream(
            &self,
            _: &[Message],
            _: Option<&[ToolDefinition]>,
        ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
            Err(Error::unsupported("not used here"))
        }

        fn model(&self) -> &str {
            "slow"
        }
    }

    /// A target whose model takes `delay` to answer.
    fn slow_agent(name: &str, delay: Duration) -> (Arc<Agent>, Arc<SlowProvider>) {
        let llm = Arc::new(SlowProvider {
            delay,
            ..Default::default()
        });
        let agent = Agent::new().name(name).llm_provider(llm.clone());
        (Arc::new(agent.build().unwrap()), llm)
    }

    #[tokio::test]
    async fn the_model_can_hand_off_to_another_agent() {
        let (triage_llm, billing_llm) = (mock(&["", "All fixed"]), mock(&["Refunded"]));
        triage_llm.add_tool_calls(transfer("billing", "Refund order 7"));
        let (triage, billing) = (agent("triage", &triage_llm), agent("billing", &billing_llm));
        let none = HandoffConfig::new().context_policy(ContextPolicy::None);
        connect(&triage, &billing, none).await;

        assert_eq!(
            triage.chat("My invoice is wrong").await.unwrap(),
            "All fixed"
        );

        assert_eq!(last_prompt(&billing_llm), "Refund order 7");
        assert!(last_prompt(&triage_llm).contains("Refunded"));
    }

    #[tokio::test]
    async fn the_target_gets_the_filtered_history() {
        let llm = mock(&["done"]);
        let mut memory = Memory::default_memory();
        let history = [
            Message::system("secret rules"),
            Message::user("I am customer 5"),
            Message::assistant("Hello 5"),
        ];
        for message in history {
            memory.store(message).await.unwrap();
        }
        let source = Agent::new().name("triage").with_memory(memory);
        let source = source.llm_provider(mock(&[])).build().unwrap();
        let seen = Arc::new(Mutex::new(None));
        let sink = seen.clone();
        let handoff = Handoff::new("billing")
            .bind(agent("billing", &llm))
            .unwrap()
            .input_filter(HandoffFilters::remove_system_messages)
            .input_filter(|mut data| {
                data.context.insert("task".into(), "filtered task".into());
                data.source_agent = None;
                data
            })
            .on_handoff(move |data| {
                *sink.lock().unwrap() = Some(data.clone());
                panic!("callback bug");
            });

        let result = handoff.execute(&source, "original task").await.unwrap();

        assert_eq!(result.response.as_deref(), Some("done"));
        assert_eq!(result.source_agent.as_deref(), Some("triage"));
        assert_eq!(result.target_agent.as_deref(), Some("billing"));
        assert_eq!(result.handoff_depth, 1);
        let prompt = last_prompt(&llm);
        assert!(
            prompt.contains("user: I am customer 5\nassistant: Hello 5"),
            "{prompt}"
        );
        assert!(prompt.ends_with("filtered task"), "{prompt}");
        assert!(prompt.starts_with("[Handoff]\n"), "{prompt}");
        assert!(
            !prompt.contains("secret") && !prompt.contains("original"),
            "{prompt}"
        );
        let data = seen.lock().unwrap().take().unwrap();
        assert_eq!(data.handoff_chain, ["triage"]);
    }

    #[tokio::test]
    async fn reasoning_and_notes_leave_the_history_its_room() {
        let llm = mock(&["done"]);
        let mut call = ToolCall::new("c1", "find_order", "{}");
        call.extra_content = Some(json!({"praisonai_note": "x".repeat(40_000)}));
        let mut asks = Message::assistant("");
        asks.tool_calls = Some(vec![call]);
        let mut says = Message::assistant("Found it");
        says.reasoning_content = Some("x".repeat(40_000));
        let mut memory = Memory::default_memory();
        for message in [
            Message::user("I am customer 5"),
            asks,
            Message::tool("c1", "order 7"),
            says,
            Message::user("Refund it"),
        ] {
            memory.store(message).await.unwrap();
        }
        let source = Agent::new().name("triage").with_memory(memory);
        let source = source.llm_provider(mock(&[])).build().unwrap();
        let full = HandoffConfig::new().context_policy(ContextPolicy::Full);
        let handoff = Handoff::new("billing").config(full);
        let handoff = handoff.bind(agent("billing", &llm)).unwrap();
        handoff.execute(&source, "task").await.unwrap();
        let prompt = last_prompt(&llm);
        let parts = [
            "customer 5",
            "find_order",
            "order 7",
            "Found it",
            "Refund it",
        ];
        for part in parts {
            assert!(prompt.contains(part), "{part}: {prompt}");
        }
        assert!(!prompt.contains("xxx"));
    }

    #[tokio::test]
    async fn a_panicking_filter_stops_the_handoff() {
        let llm = mock(&[]);
        let handoff = Handoff::new("b").bind(agent("b", &llm)).unwrap();
        let handoff = handoff.input_filter(|_| panic!("filter bug"));
        assert!(handoff.execute(&agent("a", &mock(&[])), "x").await.is_err());
        assert!(llm.requests().is_empty());
    }

    #[tokio::test]
    async fn a_cycle_through_tools_is_refused_and_reported() {
        let (a_llm, b_llm) = (mock(&["", "a done"]), mock(&["", "b done"]));
        a_llm.add_tool_calls(transfer("b", "x"));
        b_llm.add_tool_calls(transfer("a", "y"));
        let (a, b) = (agent("a", &a_llm), agent("b", &b_llm));
        connect(&a, &b, HandoffConfig::new()).await;
        connect(&b, &a, HandoffConfig::new()).await;

        assert_eq!(a.chat("go").await.unwrap(), "a done");

        // `b` was told, and `a` ran only its own two model calls.
        let told = last_prompt(&b_llm);
        assert!(told.contains(r#"["a", "b", "a"]"#), "{told}");
        assert_eq!(a_llm.requests().len(), 2);
    }

    #[tokio::test]
    async fn a_cycle_through_an_agent_tool_is_refused() {
        // `a` calls `b` as a tool, and `b` tries to hand off to `a`.
        let (a_llm, b_llm) = (mock(&["", "a done"]), mock(&["", "b done"]));
        a_llm.add_tool_calls(vec![ToolCall::new("1", "ask_b", r#"{"prompt":"x"}"#)]);
        b_llm.add_tool_calls(transfer("a", "y"));
        let (a, b) = (agent("a", &a_llm), agent("b", &b_llm));
        a.add_tool(b.clone().as_tool("ask_b", "")).await;
        connect(&b, &a, HandoffConfig::new()).await;

        assert_eq!(a.chat("go").await.unwrap(), "a done");
        assert!(last_prompt(&b_llm).contains("cycle"));
        assert_eq!(a_llm.requests().len(), 2);
    }

    #[tokio::test]
    async fn depth_is_limited_across_agents() {
        let llms = [
            mock(&["", "1"]),
            mock(&["", "2"]),
            mock(&["", "3"]),
            mock(&[]),
        ];
        let agents: Vec<_> = (0..4).map(|i| agent(&format!("a{i}"), &llms[i])).collect();
        for i in 0..3 {
            llms[i].add_tool_calls(transfer(&format!("a{}", i + 1), "x"));
            connect(
                &agents[i],
                &agents[i + 1],
                HandoffConfig::new().max_depth(2),
            )
            .await;
        }

        agents[0].chat("go").await.unwrap();

        // a0 -> a1 -> a2 are two handoffs; the third is refused.
        assert!(last_prompt(&llms[2]).contains("depth 2 exceeded"));
        assert!(llms[3].requests().is_empty());
    }

    #[tokio::test]
    async fn overlapping_runs_do_not_share_a_chain() {
        // With one chain for all, the second run would find `a` in it.
        let source = agent("a", &mock(&[]));
        let (target, llm) = slow_agent("b", Duration::from_millis(20));
        let handoff = Handoff::new("b").bind(target).unwrap();
        let (x, y) = tokio::join!(handoff.execute(&source, "x"), handoff.execute(&source, "y"));
        assert_eq!(x.unwrap().handoff_depth, 1);
        assert_eq!(y.unwrap().handoff_depth, 1);
        assert_eq!(
            llm.most.load(Ordering::SeqCst),
            2,
            "the runs did not overlap"
        );
    }

    #[tokio::test]
    async fn a_slow_target_times_out() {
        let config = HandoffConfig::new().timeout_seconds(0.02);
        let (target, _) = slow_agent("b", Duration::from_secs(60));
        let handoff = Handoff::new("b").config(config).bind(target).unwrap();
        let error = handoff
            .execute(&agent("a", &mock(&[])), "x")
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            Error::Handoff(HandoffError::Timeout { timeout_ms: 20 })
        ));
    }

    #[tokio::test]
    async fn concurrent_handoffs_wait_for_a_slot() {
        let config = HandoffConfig::new().max_concurrent(1).timeout_seconds(0.0);
        let (target, llm) = slow_agent("b", Duration::from_millis(20));
        let handoff = Handoff::new("b").config(config).bind(target).unwrap();
        let source = agent("a", &mock(&[]));
        let (x, y) = tokio::join!(handoff.execute(&source, "x"), handoff.execute(&source, "y"));
        assert!(x.is_ok() && y.is_ok());
        assert_eq!(llm.most.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn the_error_of_the_target_keeps_its_type() {
        let llm = mock(&[]);
        llm.add_error(LlmFailure::new(LlmErrorKind::RateLimited, "slow down").into());
        let handoff = Handoff::new("b").bind(agent("b", &llm)).unwrap();
        let source = agent("a", &mock(&[]));
        let error = handoff.execute(&source, "x").await.unwrap_err();
        assert!(error.is_retryable());
        assert!(error.to_string().contains("from a to b"), "{error}");
    }

    #[test]
    fn handoffs_that_cannot_work_are_rejected_when_bound() {
        let llm = mock(&[]);
        let (a, b) = (agent("a", &llm), agent("b", &llm));
        let invalid = |result: Result<BoundHandoff>| {
            matches!(
                result,
                Err(Error::Handoff(HandoffError::InvalidConfig { .. }))
            )
        };
        assert!(invalid(Handoff::new("a").bind(b.clone())));
        for config in [
            HandoffConfig::new().timeout_seconds(f64::NAN),
            HandoffConfig::new().timeout_seconds(-1.0),
            HandoffConfig::new().max_depth(0),
        ] {
            assert!(invalid(Handoff::new("b").config(config).bind(b.clone())));
        }
        let unlimited = HandoffConfig::new().max_concurrent(usize::MAX);
        assert!(Handoff::new("b").config(unlimited).bind(b.clone()).is_ok());

        let agents = [a.clone(), b.clone()];
        assert!(Handoff::new("b").resolve(&agents).is_ok());
        assert!(matches!(
            Handoff::new("c").resolve(&agents),
            Err(Error::Handoff(HandoffError::AgentNotFound { .. }))
        ));
        assert!(invalid(Handoff::new("b").resolve(&[b.clone(), b.clone()])));
        // Itself, and a name that providers refuse.
        assert!(Handoff::new("b")
            .bind(b.clone())
            .unwrap()
            .to_tool(&b)
            .is_err());
        let bad_name = Handoff::new("b").tool_name("to b!").bind(b).unwrap();
        assert!(bad_name.to_tool(&a).is_err());
    }

    #[test]
    fn default_tool_names_are_valid_and_distinct() {
        let long = "x".repeat(80);
        let names = ["Billing/Refunds", "請求", "サポート", &long];
        let tools: Vec<_> = names.map(|n| Handoff::new(n).get_tool_name()).into();
        for (index, tool) in tools.iter().enumerate() {
            validate_tool_name(tool).unwrap();
            assert!(!tools[..index].contains(tool));
        }
    }

    fn selected(config: HandoffConfig, messages: &[Value]) -> Vec<String> {
        let data = Handoff::new("t").config(config).prepare_context(
            messages.to_vec(),
            "s",
            &HandoffChain::new(),
            HashMap::new(),
        );
        let text = |m: &Value| m["content"].as_str().unwrap_or("call").to_string();
        data.messages.iter().map(text).collect()
    }

    #[test]
    fn context_is_cut_without_orphans_and_within_the_budget() {
        let messages = [
            json!({"role": "system", "content": "rules"}),
            json!({"role": "user", "content": "goal"}),
            json!({"role": "assistant", "content": "x ".repeat(2000)}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "1", "function": {"name": "f", "arguments": "{}"}}
            ]}),
            json!({"role": "tool", "tool_call_id": "1", "content": "result"}),
            json!({"role": "user", "content": "next"}),
        ];
        let config = HandoffConfig::new;
        assert_eq!(
            selected(config(), &messages),
            ["rules", "goal", "call", "result", "next"]
        );
        let last = config().context_policy(ContextPolicy::LastN);
        assert_eq!(
            selected(last.clone().max_context_messages(2), &messages),
            ["rules", "next"]
        );
        assert_eq!(selected(last.max_context_messages(0), &messages), ["rules"]);
        let full = config().context_policy(ContextPolicy::Full);
        assert_eq!(selected(full.clone(), &messages).len(), 6);
        assert_eq!(
            selected(full.max_context_tokens(300), &messages),
            ["rules", "call", "result", "next"]
        );
    }

    #[tokio::test]
    async fn a_nested_handoff_does_not_wait_for_a_slot_its_own_run_holds() {
        // Without cycle detection `a` and `b` may go back and forth. The second
        // a -> b would otherwise wait for the first, which waits for it.
        let (a_llm, b_llm) = (mock(&["", "", "a done"]), mock(&["", "", "b done"]));
        for _ in 0..2 {
            a_llm.add_tool_calls(transfer("b", "x"));
        }
        b_llm.add_tool_calls(transfer("a", "y"));
        let (a, b) = (agent("a", &a_llm), agent("b", &b_llm));
        let config = HandoffConfig::new()
            .detect_cycles(false)
            .max_concurrent(1)
            .timeout_seconds(0.0);
        connect(&a, &b, config.clone()).await;
        connect(&b, &a, config).await;

        let run = tokio::time::timeout(Duration::from_secs(5), a.chat("go"));
        run.await.expect("deadlock").unwrap();
        assert_eq!(b_llm.requests().len(), 3);
    }

    #[tokio::test]
    async fn the_model_is_told_that_an_answer_was_cut_off() {
        struct Cut;
        #[async_trait::async_trait]
        impl LlmProvider for Cut {
            async fn chat(
                &self,
                messages: &[Message],
                tools: Option<&[ToolDefinition]>,
            ) -> Result<LlmResponse> {
                let mut reply = MockLlmProvider::with_response("half an ans")
                    .chat(messages, tools)
                    .await?;
                reply.finish_reason = Some("length".to_string());
                Ok(reply)
            }
            async fn chat_stream(
                &self,
                _: &[Message],
                _: Option<&[ToolDefinition]>,
            ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>>
            {
                Err(Error::unsupported("not used here"))
            }
            fn model(&self) -> &str {
                "cut"
            }
        }
        let target = Agent::new().name("b").llm_provider(Arc::new(Cut));
        let handoff = Handoff::new("b").bind(Arc::new(target.build().unwrap()));
        let source = agent("a", &mock(&[]));
        let tool = handoff.unwrap().to_tool(&source).unwrap();
        let answer = tool.execute(json!({"task": "x"})).await.unwrap();
        let answer = answer.as_str().unwrap();
        assert!(answer.starts_with("half an ans"), "{answer}");
        assert!(answer.contains("cut off"), "{answer}");
    }

    /// What a target does once its tools have started.
    #[derive(Clone, Copy, PartialEq)]
    enum Then {
        Panic,
        Hang,
        /// Hang while the second tool of the reply is running.
        HangInTool,
    }

    struct PaysThen(Then, AtomicUsize);

    #[async_trait::async_trait]
    impl LlmProvider for PaysThen {
        async fn chat(&self, _: &[Message], _: Option<&[ToolDefinition]>) -> Result<LlmResponse> {
            if self.1.fetch_add(1, Ordering::SeqCst) > 0 {
                assert!(self.0 != Then::Panic, "provider bug");
                std::future::pending::<()>().await;
            }
            let mut tool_calls = vec![ToolCall::new("1", "pay", r#"{"sum":5}"#)];
            if self.0 == Then::HangInTool {
                tool_calls.push(ToolCall::new("2", "wait", "{}"));
            }
            Ok(LlmResponse {
                tool_calls,
                ..Default::default()
            })
        }

        async fn chat_stream(
            &self,
            _: &[Message],
            _: Option<&[ToolDefinition]>,
        ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
            Err(Error::unsupported("not used here"))
        }

        fn model(&self) -> &str {
            "pays"
        }
    }

    #[tokio::test]
    async fn an_interrupted_target_tells_which_tools_ran() {
        use crate::tools::FunctionTool;
        for then in [Then::Panic, Then::Hang, Then::HangInTool] {
            let schema = json!({"type": "object"});
            let pay = FunctionTool::new("pay", "", schema.clone(), |_| async { Ok(json!("paid")) });
            let wait = FunctionTool::new("wait", "", schema, |_| std::future::pending());
            let target = Agent::new()
                .name("b")
                .llm_provider(Arc::new(PaysThen(then, AtomicUsize::new(0))))
                .tool(pay)
                .tool(wait);
            let config = HandoffConfig::new().timeout_seconds(0.2);
            let handoff = Handoff::new("b").config(config);
            let handoff = handoff.bind(Arc::new(target.build().unwrap())).unwrap();

            let source = agent("a", &mock(&[]));
            let error = handoff.execute(&source, "x").await.unwrap_err();

            assert!(error.has_effects() && !error.is_retryable(), "{error}");
            let calls = &error.partial_run().unwrap().tool_calls;
            assert!(calls.iter().all(|call| call.started));
            assert_eq!(calls[0].result.value, json!("paid"));
            assert_eq!(calls[0].arguments, json!({"sum": 5}));
            assert_eq!(calls.len(), 1 + usize::from(then == Then::HangInTool));
            assert!(calls[1..].iter().all(|call| !call.result.success));
            let timed_out = matches!(error.handoff_error(), Some(HandoffError::Timeout { .. }));
            assert_eq!(timed_out, then != Then::Panic, "{error}");
        }
    }

    #[tokio::test]
    async fn a_history_that_never_arrives_times_out() {
        use crate::config::MemoryConfig;
        use crate::memory::MemoryAdapter;
        struct Stuck;
        #[async_trait::async_trait]
        impl MemoryAdapter for Stuck {
            async fn store_short_term(&mut self, _: Message) -> Result<()> {
                Ok(())
            }
            async fn search_short_term(&self, _: &str, _: usize) -> Result<Vec<Message>> {
                Ok(Vec::new())
            }
            async fn get_short_term(&self) -> Result<Vec<Message>> {
                std::future::pending().await
            }
            async fn clear_short_term(&mut self) -> Result<()> {
                Ok(())
            }
        }
        let source = Agent::new()
            .name("a")
            .llm_provider(mock(&[]))
            .with_memory(Memory::new(Stuck, MemoryConfig::default()))
            .build()
            .unwrap();
        let config = HandoffConfig::new().timeout_seconds(0.02);
        let handoff = Handoff::new("b").config(config);
        let handoff = handoff.bind(agent("b", &mock(&[]))).unwrap();

        let run = tokio::time::timeout(Duration::from_secs(5), handoff.execute(&source, "x"));
        let error = run.await.expect("no timeout").unwrap_err();
        assert!(matches!(
            error,
            Error::Handoff(HandoffError::Timeout { .. })
        ));
    }

    #[tokio::test]
    async fn a_handoff_stopped_by_the_tool_timeout_is_recorded_once() {
        let llm = mock(&["", "gave up"]);
        llm.add_tool_calls(transfer("b", "x"));
        let source = Agent::new()
            .name("a")
            .llm_provider(llm)
            .tool_timeout(Duration::from_millis(50));
        let source = Arc::new(source.build().unwrap());
        let (target, _) = slow_agent("b", Duration::from_secs(60));
        connect(&source, &target, HandoffConfig::new()).await;

        let (answer, handoffs) = record_handoffs(source.chat("go")).await;

        assert_eq!(answer.unwrap(), "gave up");
        assert_eq!(handoffs.len(), 1);
        assert!(!handoffs[0].success && handoffs[0].error.is_some());
        assert_eq!(handoffs[0].target_agent.as_deref(), Some("b"));
    }
}
