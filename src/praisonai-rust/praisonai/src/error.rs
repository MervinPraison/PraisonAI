//! Error types for PraisonAI Core
//!
//! This module defines the error types used throughout the crate.

use std::time::Duration;

use thiserror::Error;

/// Why a model call failed.
///
/// Callers branch on this instead of matching on message text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LlmErrorKind {
    /// Missing or rejected credentials (HTTP 401).
    Authentication,
    /// The key is valid but may not do this (HTTP 403).
    PermissionDenied,
    /// Unknown model or endpoint (HTTP 404).
    NotFound,
    /// The provider rejected the request itself (other HTTP 4xx).
    InvalidRequest,
    /// The conversation does not fit the model's context window.
    ContextLength,
    /// Too many requests (HTTP 429).
    RateLimited,
    /// The account has no quota left. Reported as 429, but waiting does not help.
    QuotaExceeded,
    /// Provider-side failure (HTTP 5xx, 408, 409).
    Server,
    /// No answer within the configured time.
    Timeout,
    /// The connection could not be opened or was cut.
    Connection,
    /// The provider answered with something that cannot be used.
    InvalidResponse,
    /// The provider's content filter stopped the answer.
    ContentFilter,
    /// The model refused to answer.
    Refusal,
}

impl LlmErrorKind {
    /// Whether sending the same request again can succeed.
    pub fn is_retryable(self) -> bool {
        matches!(
            self,
            Self::RateLimited | Self::Server | Self::Timeout | Self::Connection
        )
    }
}

/// A failed model call, with what the provider said about it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct LlmFailure {
    /// The reason, for programmatic handling.
    pub kind: LlmErrorKind,
    /// Human-readable detail.
    pub message: String,
    /// HTTP status, when there was a response.
    pub status: Option<u16>,
    /// The provider's own error code (e.g. `context_length_exceeded`).
    pub code: Option<String>,
    /// How long the provider asked callers to wait.
    pub retry_after: Option<Duration>,
    /// Provider request ID, for support tickets.
    pub request_id: Option<String>,
    /// The provider said that repeating the request is of no use.
    pub(crate) no_retry: bool,
}

impl LlmFailure {
    /// Create a failure with only a kind and a message.
    pub fn new(kind: LlmErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            status: None,
            code: None,
            retry_after: None,
            request_id: None,
            no_retry: false,
        }
    }

    /// Whether sending the same request again can succeed: by the kind, unless
    /// the provider said no.
    pub(crate) fn is_retryable(&self) -> bool {
        self.kind.is_retryable() && !self.no_retry
    }
}

impl std::fmt::Display for LlmFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.kind)?;
        if let Some(status) = self.status {
            write!(f, " (HTTP {status})")?;
        }
        write!(f, ": {}", self.message)?;
        if let Some(id) = &self.request_id {
            write!(f, " [request {id}]")?;
        }
        Ok(())
    }
}

impl From<LlmFailure> for Error {
    fn from(failure: LlmFailure) -> Self {
        Self::LlmFailure(Box::new(failure))
    }
}

/// Result type alias using our Error type
pub type Result<T> = std::result::Result<T, Error>;

/// An agent of a workflow that failed, and why.
#[derive(Debug)]
#[non_exhaustive]
pub struct AgentFailure {
    /// Agent name.
    pub agent: String,
    /// The agent's own error.
    pub error: Error,
    /// Whether agents that succeeded in the same workflow run had started tools.
    /// Running the workflow again can then repeat what those did.
    pub others_had_effects: bool,
}

impl AgentFailure {
    /// Create a failure of the named agent
    pub fn new(agent: impl Into<String>, error: Error) -> Self {
        Self {
            agent: agent.into(),
            error,
            others_had_effects: false,
        }
    }
}

fn describe_failures(failures: &[AgentFailure]) -> String {
    let each: Vec<String> = failures
        .iter()
        .map(|f| format!("agent {} failed: {}", f.agent, f.error))
        .collect();
    let mut text = each.join("; ");
    if failures.iter().any(|f| f.others_had_effects) {
        text.push_str(" (tools of other agents had already run)");
    }
    text
}

/// Ends the text of an error after which a repeat can do things twice. The
/// manager of a team looks for it.
const TOOLS_HAD_RUN: &str = " (tools had already run)";

/// Main error type for PraisonAI Core
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum Error {
    /// Agent-related errors
    #[error("Agent error: {0}")]
    Agent(String),

    /// The model was still calling tools when the run reached its limit of
    /// model calls. Holds what was done so far. See [`Error::partial_run`].
    #[error(
        "Agent error: Max iterations ({}) exceeded{}",
        .0.iterations,
        if .0.has_effects() { TOOLS_HAD_RUN } else { "" }
    )]
    MaxIterations(Box<crate::agent::RunOutput>),

    /// The run ended without an answer that matches its
    /// [`OutputSchema`](crate::llm::OutputSchema): the model did not manage it
    /// within its retries, the answer was cut off, a guardrail or hook replaced
    /// it, or it does not fit the Rust type asked for.
    #[error(
        "Agent error: {problem}{}",
        if .run.has_effects() { TOOLS_HAD_RUN } else { "" }
    )]
    InvalidOutput {
        /// What is wrong with the answer.
        problem: String,
        /// What was done. See [`Error::partial_run`]. `content` is the last
        /// answer, or empty if output guardrails or hooks on `AfterAgent` have
        /// not accepted it.
        run: Box<crate::agent::RunOutput>,
    },

    /// An agent run failed, panicked or timed out after at least one of its tools
    /// had started, or its result could not be used. Running the prompt again can
    /// repeat their effects. `run` says what was done. [`Error::llm_failure`] and
    /// [`Error::handoff_error`] still give the reason.
    #[error("{source}{TOOLS_HAD_RUN}")]
    RunInterrupted {
        /// Why the run failed.
        #[source]
        source: Box<Error>,
        /// What it had done by then. See [`Error::partial_run`].
        run: Box<crate::agent::RunOutput>,
    },

    /// Tool execution errors
    #[error("Tool error: {0}")]
    Tool(String),

    /// LLM provider errors
    #[error("LLM error: {0}")]
    Llm(String),

    /// A failed model call with a typed reason. See [`Error::llm_failure`].
    #[error("LLM error: {0}")]
    LlmFailure(Box<LlmFailure>),

    /// The feature exists in the API but has no working implementation.
    /// Returned instead of an invented result.
    #[error("Not supported: {0}")]
    Unsupported(String),

    /// Memory errors
    #[error("Memory error: {0}")]
    Memory(String),

    /// Workflow errors
    #[error("Workflow error: {0}")]
    Workflow(String),

    /// Agents of a workflow failed, in the order of the agents.
    #[error("Workflow error: {}", describe_failures(.0))]
    AgentFailures(Vec<AgentFailure>),

    /// A handoff between agents was refused or did not finish in time.
    #[error("Handoff error: {0}")]
    Handoff(#[from] crate::parity::HandoffError),

    /// Configuration errors
    #[error("Config error: {0}")]
    Config(String),

    /// Embedding errors
    #[error("Embedding error: {0}")]
    Embedding(String),

    /// Serialization/deserialization errors
    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// YAML parsing errors
    #[error("YAML error: {0}")]
    Yaml(String),

    /// HTTP request errors
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    /// IO errors
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// Generic error with context
    #[error("{context}: {source}")]
    WithContext {
        context: String,
        #[source]
        source: Box<Error>,
    },
}

impl Error {
    /// Create an agent error
    pub fn agent(msg: impl Into<String>) -> Self {
        Self::Agent(msg.into())
    }

    /// Create a tool error
    pub fn tool(msg: impl Into<String>) -> Self {
        Self::Tool(msg.into())
    }

    /// Create an LLM error
    pub fn llm(msg: impl Into<String>) -> Self {
        Self::Llm(msg.into())
    }

    /// Create a memory error
    pub fn memory(msg: impl Into<String>) -> Self {
        Self::Memory(msg.into())
    }

    /// Create a workflow error
    pub fn workflow(msg: impl Into<String>) -> Self {
        Self::Workflow(msg.into())
    }

    /// Create a YAML error
    pub fn yaml(msg: impl Into<String>) -> Self {
        Self::Yaml(msg.into())
    }

    /// Create a config error
    pub fn config(msg: impl Into<String>) -> Self {
        Self::Config(msg.into())
    }

    /// Create an "unsupported" error
    pub fn unsupported(msg: impl Into<String>) -> Self {
        Self::Unsupported(msg.into())
    }

    /// The error of the agent, if exactly one agent of a workflow failed.
    fn only_agent_failure(failures: &[AgentFailure]) -> Option<&Error> {
        match failures {
            [failure] => Some(&failure.error),
            _ => None,
        }
    }

    /// The typed model failure behind this error, looking through added context
    /// and through a workflow in which one agent failed.
    pub fn llm_failure(&self) -> Option<&LlmFailure> {
        match self {
            Self::AgentFailures(f) => Self::only_agent_failure(f)?.llm_failure(),
            Self::LlmFailure(failure) => Some(failure),
            Self::WithContext { source, .. } | Self::RunInterrupted { source, .. } => {
                source.llm_failure()
            }
            _ => None,
        }
    }

    /// What an agent run had done when it hit its iteration limit, when its
    /// answer did not match its schema, or when it failed after tools had started, looking through added context and through
    /// a workflow in which one agent failed. For a workflow that failed outside
    /// an agent: the calls of all its agents, without the returned values.
    pub fn partial_run(&self) -> Option<&crate::agent::RunOutput> {
        match self {
            Self::AgentFailures(f) => Self::only_agent_failure(f)?.partial_run(),
            Self::MaxIterations(run)
            | Self::InvalidOutput { run, .. }
            | Self::RunInterrupted { run, .. } => Some(run),
            Self::WithContext { source, .. } => source.partial_run(),
            _ => None,
        }
    }

    /// The refusal or timeout of a handoff behind this error, looking through
    /// added context, through what the target had done, and through a workflow in
    /// which one agent failed.
    pub fn handoff_error(&self) -> Option<&crate::parity::HandoffError> {
        match self {
            Self::Handoff(error) => Some(error),
            Self::AgentFailures(f) => Self::only_agent_failure(f)?.handoff_error(),
            Self::WithContext { source, .. } | Self::RunInterrupted { source, .. } => {
                source.handoff_error()
            }
            _ => None,
        }
    }

    /// Say which tools `run` had started before this error, so that nobody
    /// repeats the prompt, and with it their effects, unaware.
    pub(crate) fn after_run(self, run: crate::agent::RunOutput) -> Self {
        // These hold their run already.
        let is_known = matches!(self, Self::MaxIterations(_) | Self::InvalidOutput { .. });
        if is_known || !run.has_effects() {
            return self;
        }
        Self::RunInterrupted {
            source: Box::new(self),
            run: Box::new(run),
        }
    }

    /// Whether an agent run, or any agent of a workflow, started tools before
    /// the failure. Repeating the prompt can then repeat what they did.
    pub fn has_effects(&self) -> bool {
        match self {
            Self::AgentFailures(failures) => failures
                .iter()
                .any(|f| f.others_had_effects || f.error.has_effects()),
            Self::WithContext { source, .. } => source.has_effects(),
            _ => self.partial_run().is_some_and(|run| run.has_effects()),
        }
    }

    /// Whether repeating the same model call can succeed. Never true for a run
    /// that [had effects](Self::has_effects).
    pub fn is_retryable(&self) -> bool {
        !self.has_effects() && self.llm_failure().is_some_and(LlmFailure::is_retryable)
    }

    /// Create an IO error from a string message
    pub fn io(msg: impl Into<String>) -> Self {
        Self::Io(std::io::Error::other(msg.into()))
    }

    /// A handoff that failed for another reason than those of
    /// [`HandoffError`](crate::parity::HandoffError), as [`Error::Workflow`].
    pub fn handoff(msg: impl Into<String>) -> Self {
        Self::Workflow(format!("Handoff error: {}", msg.into()))
    }

    /// Add context to an error
    pub fn with_context(self, context: impl Into<String>) -> Self {
        Self::WithContext {
            context: context.into(),
            source: Box::new(self),
        }
    }
}

/// Extension trait for adding context to Results
pub trait ResultExt<T> {
    /// Add context to an error
    fn context(self, context: impl Into<String>) -> Result<T>;
}

impl<T> ResultExt<T> for Result<T> {
    fn context(self, context: impl Into<String>) -> Result<T> {
        self.map_err(|e| e.with_context(context))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_display() {
        let err = Error::agent("test error");
        assert_eq!(err.to_string(), "Agent error: test error");
    }

    #[test]
    fn test_error_with_context() {
        let err = Error::tool("failed to execute").with_context("search_web");
        assert!(err.to_string().contains("search_web"));
    }

    #[test]
    fn typed_llm_failure_survives_added_context() {
        let mut failure = LlmFailure::new(LlmErrorKind::RateLimited, "slow down");
        failure.status = Some(429);
        let err = Error::from(failure).with_context("agent writer");

        assert!(err.is_retryable());
        assert_eq!(err.llm_failure().unwrap().status, Some(429));
        assert!(!Error::llm("anything").is_retryable());
        assert!(!LlmErrorKind::QuotaExceeded.is_retryable());
    }
}
