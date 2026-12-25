//! Extra parity types and functions
//!
//! This module implements additional Python SDK features for full parity:
//! - Deep Research types (DeepResearchResponse, ReasoningStep, etc.)
//! - RAG types (RAGCitation, RetrievalPolicy, etc.)
//! - Guardrail types (LLMGuardrail)
//! - Handoff errors
//! - App protocols
//! - Embedding functions
//! - Module re-exports

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

use super::display_types;
use crate::embedding::EmbeddingAgent;
use crate::error::{Error, Result};
use crate::guardrails::{AsyncGuardrail, GuardrailResult, LlmGuardrail};
use crate::llm::LlmProvider;

// =============================================================================
// Deep Research Types
// =============================================================================

/// Represents a citation in the research report
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Citation {
    /// Title of the source
    pub title: String,
    /// URL of the source
    pub url: String,
    /// First character of the cited part of the report, counted in characters
    #[serde(default)]
    pub start_index: usize,
    /// The character after the cited part
    #[serde(default)]
    pub end_index: usize,
}

impl Citation {
    /// Create a new citation
    pub fn new(title: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            url: url.into(),
            start_index: 0,
            end_index: 0,
        }
    }
}

/// Represents a reasoning step in the research process
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReasoningStep {
    /// The reasoning text
    pub text: String,
    /// Type of reasoning step
    #[serde(default = "default_reasoning_type")]
    pub step_type: String,
}

fn default_reasoning_type() -> String {
    "reasoning".to_string()
}

impl ReasoningStep {
    /// Create a new reasoning step
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            step_type: "reasoning".to_string(),
        }
    }
}

/// Represents a web search call made during research
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebSearchCall {
    /// The search query
    pub query: String,
    /// Status of the search
    pub status: String,
}

impl WebSearchCall {
    /// Create a new web search call
    pub fn new(query: impl Into<String>, status: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            status: status.into(),
        }
    }
}

/// Represents a code execution step during research
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeExecutionStep {
    /// The input code
    pub input_code: String,
    /// The output (if any)
    pub output: Option<String>,
}

impl CodeExecutionStep {
    /// Create a new code execution step
    pub fn new(input_code: impl Into<String>) -> Self {
        Self {
            input_code: input_code.into(),
            output: None,
        }
    }
    
    /// Create with output
    pub fn with_output(input_code: impl Into<String>, output: impl Into<String>) -> Self {
        Self {
            input_code: input_code.into(),
            output: Some(output.into()),
        }
    }
}

/// Represents a file search call (Gemini-specific)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileSearchCall {
    /// Store names to search
    pub store_names: Vec<String>,
}

impl FileSearchCall {
    /// Create a new file search call
    pub fn new(store_names: Vec<String>) -> Self {
        Self { store_names }
    }
}

/// Supported Deep Research providers
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    /// OpenAI Deep Research
    OpenAI,
    /// Gemini Deep Research
    Gemini,
    /// LiteLLM unified interface
    LiteLLM,
}

impl Default for Provider {
    fn default() -> Self {
        Self::OpenAI
    }
}

impl std::fmt::Display for Provider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OpenAI => write!(f, "openai"),
            Self::Gemini => write!(f, "gemini"),
            Self::LiteLLM => write!(f, "litellm"),
        }
    }
}

/// Complete response from a Deep Research query
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepResearchResponse {
    /// The final research report text
    pub report: String,
    /// List of citations with source metadata
    #[serde(default)]
    pub citations: Vec<Citation>,
    /// List of reasoning steps taken
    #[serde(default)]
    pub reasoning_steps: Vec<ReasoningStep>,
    /// List of web search queries executed
    #[serde(default)]
    pub web_searches: Vec<WebSearchCall>,
    /// List of code execution steps
    #[serde(default)]
    pub code_executions: Vec<CodeExecutionStep>,
    /// List of file search calls (Gemini)
    #[serde(default)]
    pub file_searches: Vec<FileSearchCall>,
    /// The provider used
    #[serde(default)]
    pub provider: Provider,
    /// Interaction ID (Gemini) or Response ID (OpenAI)
    pub interaction_id: Option<String>,
}

impl DeepResearchResponse {
    /// Create a new deep research response
    pub fn new(report: impl Into<String>) -> Self {
        Self {
            report: report.into(),
            citations: Vec::new(),
            reasoning_steps: Vec::new(),
            web_searches: Vec::new(),
            code_executions: Vec::new(),
            file_searches: Vec::new(),
            provider: Provider::default(),
            interaction_id: None,
        }
    }
    
    /// Extract the text that a citation refers to, or "" if it is out of range
    pub fn get_citation_text(&self, citation: &Citation) -> &str {
        // Providers count characters, not bytes.
        let byte = |index: usize| {
            let starts = self.report.char_indices().map(|(at, _)| at);
            starts.chain([self.report.len()]).nth(index)
        };
        match (byte(citation.start_index), byte(citation.end_index)) {
            (Some(start), Some(end)) => self.report.get(start..end).unwrap_or(""),
            _ => "",
        }
    }
    
    /// Get a list of all unique sources cited
    pub fn get_all_sources(&self) -> Vec<HashMap<String, String>> {
        let mut seen = std::collections::HashSet::new();
        let mut sources = Vec::new();
        
        for c in &self.citations {
            if !seen.contains(&c.url) {
                seen.insert(c.url.clone());
                let mut source = HashMap::new();
                source.insert("title".to_string(), c.title.clone());
                source.insert("url".to_string(), c.url.clone());
                sources.push(source);
            }
        }
        
        sources
    }
}

// =============================================================================
// RAG Types
// =============================================================================

/// RAG citation (alias for Citation)
pub type RAGCitation = Citation;

/// Retrieval policy for RAG
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalPolicy {
    /// Always retrieve context
    #[default]
    Always,
    /// Never retrieve context
    Never,
    /// Retrieve only when needed
    OnDemand,
    /// Retrieve based on similarity threshold
    Threshold,
}

/// RAG retrieval policy (alias)
pub type RagRetrievalPolicy = RetrievalPolicy;

// =============================================================================
// Guardrail Types
// =============================================================================

/// Settings for an LLM-based guardrail.
///
/// Nothing is checked until [`check`](Self::check) is called. To check every
/// answer of an agent, use [`LlmGuardrail`] in a guardrail chain.
#[derive(Debug, Clone)]
pub struct LLMGuardrail {
    /// Name of the guardrail
    pub name: String,
    /// Description of what the guardrail checks
    pub description: String,
    /// The criteria for the LLM check; the description is used if it is empty.
    /// `{content}` stands for the content.
    pub prompt_template: String,
    /// Model to use for the guardrail check. `check` uses the model of the
    /// provider it is given, so create that provider with this name.
    pub model: String,
    /// Whether to block on failure
    pub block_on_failure: bool,
}

impl LLMGuardrail {
    /// Create a new LLM guardrail
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            prompt_template: String::new(),
            model: "gpt-6-luna".to_string(),
            block_on_failure: true,
        }
    }
    
    /// Set the prompt template
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt_template = prompt.into();
        self
    }
    
    /// Set the model
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }
    
    /// Set whether to block on failure
    pub fn block_on_failure(mut self, block: bool) -> Self {
        self.block_on_failure = block;
        self
    }

    /// Ask the model whether `content` is acceptable.
    ///
    /// Anything but a clear yes fails, including a failed model call. With
    /// `block_on_failure` off a failure is logged and the content passes.
    pub async fn check(&self, provider: Arc<dyn LlmProvider>, content: &str) -> GuardrailResult {
        let criteria = if self.prompt_template.trim().is_empty() {
            self.description.clone()
        } else {
            // The content goes in a message of its own, where it cannot pose as
            // instructions.
            self.prompt_template.replace("{content}", "(the content in the next message)")
        };
        if criteria.trim().is_empty() {
            return GuardrailResult::failure(format!("guardrail '{}' has no criteria", self.name));
        }
        let result = LlmGuardrail::new(provider, criteria).validate(content).await;
        if result.success || self.block_on_failure {
            return result;
        }
        tracing::warn!("guardrail '{}' failed, not blocking: {}", self.name, result.error);
        GuardrailResult::pass()
    }
}

// =============================================================================
// Handoff Errors
// =============================================================================

/// Base error type for handoff operations
#[derive(Debug, Clone, thiserror::Error)]
pub enum HandoffError {
    /// Cycle detected in handoff chain
    #[error("Handoff cycle detected: {agents:?}")]
    Cycle { agents: Vec<String> },
    
    /// Maximum handoff depth exceeded
    #[error("Maximum handoff depth {max_depth} exceeded")]
    DepthExceeded { max_depth: usize },
    
    /// Handoff timeout
    #[error("Handoff timed out after {timeout_ms}ms")]
    Timeout { timeout_ms: u64 },
    
    /// Agent not found
    #[error("Agent not found: {name}")]
    AgentNotFound { name: String },
    
    /// Invalid handoff configuration
    #[error("Invalid handoff configuration: {message}")]
    InvalidConfig { message: String },
}

/// Handoff cycle error (convenience type)
pub type HandoffCycleError = HandoffError;

/// Handoff depth error (convenience type)
pub type HandoffDepthError = HandoffError;

/// Handoff timeout error (convenience type)
pub type HandoffTimeoutError = HandoffError;

// =============================================================================
// App Protocols
// =============================================================================

/// Agent application protocol
pub trait AgentAppProtocol: Send + Sync {
    /// Get the app name
    fn name(&self) -> &str;
    
    /// Get the app version
    fn version(&self) -> &str;
    
    /// Start the application
    fn start(&self) -> crate::error::Result<()>;
    
    /// Stop the application
    fn stop(&self) -> crate::error::Result<()>;
}

/// Agent OS protocol (alias)
pub trait AgentOSProtocol: AgentAppProtocol {}

/// Agent application configuration. For your own server: nothing here reads it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentAppConfig {
    /// Application name
    pub name: String,
    /// Application version
    pub version: String,
    /// Host to bind to
    pub host: String,
    /// Port to bind to
    pub port: u16,
    /// Enable debug mode
    pub debug: bool,
}

impl Default for AgentAppConfig {
    fn default() -> Self {
        Self::new("")
    }
}

impl AgentAppConfig {
    /// Create a new app config
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: "1.0.0".to_string(),
            host: "127.0.0.1".to_string(),
            port: 8000,
            debug: false,
        }
    }
}

// =============================================================================
// Sandbox Types
// =============================================================================

/// Security policy for sandbox execution
///
/// Only a description: nothing in this crate enforces it, because there is no
/// sandbox (see [`crate::sandbox`]). The default is the restrictive policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecurityPolicy {
    /// Allow network access
    pub allow_network: bool,
    /// Allow file system access
    pub allow_filesystem: bool,
    /// Allow subprocess execution
    pub allow_subprocess: bool,
    /// Allowed domains for network access
    pub allowed_domains: Vec<String>,
    /// Allowed paths for filesystem access
    pub allowed_paths: Vec<String>,
    /// Maximum execution time in seconds
    pub max_execution_time: u64,
    /// Maximum memory in bytes
    pub max_memory: u64,
}

impl Default for SecurityPolicy {
    fn default() -> Self {
        Self::restrictive()
    }
}

impl SecurityPolicy {
    /// Create a restrictive security policy
    pub fn restrictive() -> Self {
        Self {
            allow_network: false,
            allow_filesystem: false,
            allow_subprocess: false,
            allowed_domains: Vec::new(),
            allowed_paths: Vec::new(),
            max_execution_time: 30,
            max_memory: 256 * 1024 * 1024, // 256MB
        }
    }
    
    /// Create a permissive security policy
    pub fn permissive() -> Self {
        Self {
            allow_network: true,
            allow_filesystem: true,
            allow_subprocess: true,
            allowed_domains: Vec::new(),
            allowed_paths: Vec::new(),
            max_execution_time: 300,
            max_memory: 1024 * 1024 * 1024, // 1GB
        }
    }
}

// =============================================================================
// Reflection Types
// =============================================================================

/// Output from a reflection step
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectionOutput {
    /// The original output
    pub original: String,
    /// The reflection analysis
    pub reflection: String,
    /// The improved output (if any)
    pub improved: Option<String>,
    /// Confidence score (0.0 - 1.0)
    pub confidence: f64,
    /// Whether the output was modified
    pub was_modified: bool,
}

impl ReflectionOutput {
    /// Create a new reflection output
    pub fn new(original: impl Into<String>, reflection: impl Into<String>) -> Self {
        Self {
            original: original.into(),
            reflection: reflection.into(),
            improved: None,
            confidence: 1.0,
            was_modified: false,
        }
    }
    
    /// Create with improved output
    pub fn with_improvement(
        original: impl Into<String>,
        reflection: impl Into<String>,
        improved: impl Into<String>,
    ) -> Self {
        Self {
            original: original.into(),
            reflection: reflection.into(),
            improved: Some(improved.into()),
            confidence: 1.0,
            was_modified: true,
        }
    }
}

// =============================================================================
// Embedding Functions
// =============================================================================

/// Embedding result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResult {
    /// The embedding vector
    pub embedding: Vec<f32>,
    /// The model used
    pub model: String,
    /// Token usage
    pub usage: Option<EmbeddingUsage>,
}

/// Embedding usage statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    /// Prompt tokens
    pub prompt_tokens: u32,
    /// Total tokens
    pub total_tokens: u32,
}

fn embedder(model: Option<&str>) -> Result<EmbeddingAgent> {
    let builder = EmbeddingAgent::new();
    match model {
        Some(model) => builder.model(model),
        None => builder,
    }
    .build()
}

/// Embed a text with the OpenAI embeddings API and wait for the result.
///
/// Without a `model`, `PRAISONAI_EMBEDDING_MODEL` or else
/// `text-embedding-3-small` is used. The key and endpoint come from `OPENAI_API_KEY` and `OPENAI_BASE_URL`; for
/// other settings use [`EmbeddingAgent`]. Inside an async runtime this is an
/// error: await [`aembed`] there.
pub fn embed(text: &str, model: Option<&str>) -> Result<Vec<f32>> {
    crate::blocking::block_on("aembed", aembed(text, model))
}

/// Alias for [`embed`]
pub fn embedding(text: &str, model: Option<&str>) -> Result<Vec<f32>> {
    embed(text, model)
}

/// Like [`embed`], for several texts at once: one vector per text, in order.
pub fn embeddings(texts: &[&str], model: Option<&str>) -> Result<Vec<Vec<f32>>> {
    crate::blocking::block_on("aembeddings", aembeddings(texts, model))
}

/// Embed a text with the OpenAI embeddings API. Configured like [`embed`].
pub async fn aembed(text: &str, model: Option<&str>) -> Result<Vec<f32>> {
    embedder(model)?.embed(text).await
}

/// Alias for [`aembed`]
pub async fn aembedding(text: &str, model: Option<&str>) -> Result<Vec<f32>> {
    aembed(text, model).await
}

/// Like [`aembed`], for several texts at once: one vector per text, in order.
pub async fn aembeddings(texts: &[&str], model: Option<&str>) -> Result<Vec<Vec<f32>>> {
    Ok(embedder(model)?.embed_batch(texts).await?.embeddings)
}

// =============================================================================
// Display Callbacks
// =============================================================================

type TextCallback = Arc<dyn Fn(&str) + Send + Sync>;

fn text_event(text: &str) -> display_types::DisplayEvent {
    let kind = display_types::DisplayEventType::Custom("text".to_string());
    display_types::DisplayEvent::new(kind).content(text)
}

/// The callbacks set with [`display_types::register_display_callback`], each as
/// a function that passes it a text.
pub fn sync_display_callbacks() -> Vec<TextCallback> {
    let callbacks = display_types::sync_callbacks().into_iter();
    callbacks
        .map(|callback| Arc::new(move |text: &str| callback.on_display(&text_event(text))) as TextCallback)
        .collect()
}

/// Like [`sync_display_callbacks`], for those set with
/// [`display_types::register_async_display_callback`].
///
/// Inside an async runtime such a function starts the callback and returns;
/// elsewhere it waits for the callback to finish.
pub fn async_display_callbacks() -> Vec<TextCallback> {
    let callbacks = display_types::async_callbacks().into_iter();
    callbacks
        .map(|callback| {
            Arc::new(move |text: &str| {
                let (callback, event) = (callback.clone(), text_event(text));
                let run = async move {
                    callback.on_display(&event).await;
                    Ok(())
                };
                if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                    runtime.spawn(run);
                } else if let Err(e) = crate::blocking::block_on("the callback", run) {
                    tracing::error!("display callback not run: {e}");
                }
            }) as TextCallback
        })
        .collect()
}

/// The messages of [`display_types::get_error_logs`]
pub fn error_logs() -> Vec<String> {
    let logs = display_types::get_error_logs().into_iter();
    logs.map(|log| log.message).collect()
}

// =============================================================================
// Presets
// =============================================================================

lazy_static::lazy_static! {
    /// The presets of [`crate::presets::AUTONOMY_PRESETS`], and three other
    /// names for them that also have `max_iterations`: `full`, `supervised` and
    /// `minimal`.
    pub static ref AUTONOMY_PRESETS: HashMap<String, HashMap<String, serde_json::Value>> = {
        let mut presets: HashMap<String, HashMap<String, serde_json::Value>> =
            super::param_resolver::preset_values(&crate::presets::AUTONOMY_PRESETS)
                .into_iter()
                .filter_map(|(name, preset)| Some((name, serde_json::from_value(preset).ok()?)))
                .collect();
        for (alias, name, max_iterations) in [
            ("full", "full_auto", 100),
            ("supervised", "auto_edit", 10),
            ("minimal", "suggest", 1),
        ] {
            if let Some(mut preset) = presets.get(name).cloned() {
                preset.insert("max_iterations".to_string(), serde_json::json!(max_iterations));
                presets.insert(alias.to_string(), preset);
            }
        }
        presets
    };
}

/// Recommended prompt prefix for handoff instructions
pub const RECOMMENDED_PROMPT_PREFIX: &str = r#"You are a helpful assistant that can hand off tasks to other specialized agents.

When you need to hand off a task:
1. Clearly state which agent you're handing off to
2. Provide all relevant context
3. Specify what you expect back

"#;

// =============================================================================
// Resolver Functions
// =============================================================================

/// Resolve guardrail policies: `policies`, or else the string or list of strings
/// under `guardrail_policies` in `config`. Other values are skipped with a
/// warning.
pub fn resolve_guardrail_policies(
    policies: Option<&[&str]>,
    config: Option<&serde_json::Value>,
) -> Vec<String> {
    if let Some(p) = policies {
        return p.iter().map(|s| s.to_string()).collect();
    }
    
    let given = match config.and_then(|c| c.get("guardrail_policies")) {
        None | Some(serde_json::Value::Null) => return Vec::new(),
        Some(serde_json::Value::Array(items)) => items.as_slice(),
        Some(single) => std::slice::from_ref(single),
    };
    given
        .iter()
        .filter_map(|item| {
            if !item.is_string() {
                tracing::warn!("a guardrail policy that is not a string is skipped");
            }
            item.as_str().map(String::from)
        })
        .collect()
}

// =============================================================================
// Trace Functions
// =============================================================================

/// Trace context for tracking operations
#[derive(Debug, Clone)]
pub struct TraceContextData {
    /// Trace ID
    pub trace_id: String,
    /// Span ID
    pub span_id: String,
    /// Parent span ID
    pub parent_span_id: Option<String>,
    /// Attributes
    pub attributes: HashMap<String, serde_json::Value>,
}

impl TraceContextData {
    /// Create a new trace context
    pub fn new() -> Self {
        Self {
            trace_id: uuid::Uuid::new_v4().to_string(),
            span_id: uuid::Uuid::new_v4().to_string(),
            parent_span_id: None,
            attributes: HashMap::new(),
        }
    }
}

impl Default for TraceContextData {
    fn default() -> Self {
        Self::new()
    }
}

/// Create the context of a new trace
pub fn trace_context() -> TraceContextData {
    TraceContextData::new()
}

/// Create the span of a workflow, inside `context` if there is one.
///
/// Nothing is recorded: to export spans, use [`crate::trace::Tracer`].
pub fn track_workflow(name: &str, context: Option<&TraceContextData>) -> TraceContextData {
    let mut ctx = TraceContextData::new();
    if let Some(parent) = context {
        ctx.trace_id = parent.trace_id.clone();
        ctx.parent_span_id = Some(parent.span_id.clone());
    }
    ctx.attributes.insert("workflow_name".to_string(), serde_json::json!(name));
    ctx
}

// =============================================================================
// Plugin Functions
// =============================================================================

/// Always an error: Rust code cannot be loaded from a file at run time here.
pub fn load_plugin(path: &str) -> Result<()> {
    Err(Error::unsupported(format!(
        "loading the plugin {path:?} at run time; implement praisonai::Plugin, compile it in \
         and register it with PluginManager::register"
    )))
}

// =============================================================================
// Module Re-exports (for parity with Python's module access)
// =============================================================================

/// Configuration loading and parameter resolution
pub mod config {
    pub use super::super::config_loader::*;
    pub use super::super::param_resolver::*;
}

/// The same as [`crate::memory`]
pub mod memory {
    pub use crate::memory::*;
}

/// The same as [`crate::tools`]
pub mod tools {
    pub use crate::tools::*;
}

/// Python names for the workflow types
pub mod workflows {
    pub use super::super::workflow_aliases::*;
}

/// Database adapters
pub mod db {
    /// Database adapter trait. This crate has no implementation of it.
    pub trait DbAdapter: Send + Sync {
        /// Store a value
        fn store(&self, key: &str, value: &serde_json::Value) -> crate::error::Result<()>;
        /// Retrieve a value
        fn get(&self, key: &str) -> crate::error::Result<Option<serde_json::Value>>;
        /// Delete a value
        fn delete(&self, key: &str) -> crate::error::Result<()>;
    }
}

/// Observability
pub mod obs {
    /// Observability collector trait. This crate has no implementation of it;
    /// see [`crate::telemetry`] and [`crate::trace`] for what it records.
    pub trait ObsCollector: Send + Sync {
        /// Record an event
        fn record(&self, event: &str, data: &serde_json::Value);
        /// Flush pending events
        fn flush(&self);
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_citation() {
        let citation = Citation::new("Test Title", "https://example.com");
        assert_eq!(citation.title, "Test Title");
        assert_eq!(citation.url, "https://example.com");
    }
    
    #[test]
    fn test_reasoning_step() {
        let step = ReasoningStep::new("This is a reasoning step");
        assert_eq!(step.step_type, "reasoning");
    }
    
    #[test]
    fn test_web_search_call() {
        let call = WebSearchCall::new("test query", "completed");
        assert_eq!(call.query, "test query");
        assert_eq!(call.status, "completed");
    }
    
    #[test]
    fn test_code_execution_step() {
        let step = CodeExecutionStep::new("print('hello')");
        assert!(step.output.is_none());
        
        let step_with_output = CodeExecutionStep::with_output("print('hello')", "hello");
        assert_eq!(step_with_output.output, Some("hello".to_string()));
    }
    
    #[test]
    fn test_provider() {
        assert_eq!(Provider::default(), Provider::OpenAI);
        assert_eq!(format!("{}", Provider::Gemini), "gemini");
    }
    
    #[test]
    fn test_deep_research_response() {
        let mut response = DeepResearchResponse::new("Test report content");
        response.citations.push(Citation {
            title: "Source".to_string(),
            url: "https://example.com".to_string(),
            start_index: 0,
            end_index: 4,
        });
        
        let text = response.get_citation_text(&response.citations[0]);
        assert_eq!(text, "Test");
        
        let sources = response.get_all_sources();
        assert_eq!(sources.len(), 1);
    }
    
    #[test]
    fn test_retrieval_policy() {
        assert_eq!(RetrievalPolicy::default(), RetrievalPolicy::Always);
    }
    
    #[test]
    fn test_llm_guardrail() {
        let default_guardrail =
            LLMGuardrail::new("content_filter", "Filters inappropriate content");
        assert_eq!(default_guardrail.model, "gpt-6-luna");

        let guardrail = default_guardrail
            .with_model("gpt-6-luna")
            .block_on_failure(true);

        assert_eq!(guardrail.name, "content_filter");
        assert_eq!(guardrail.model, "gpt-6-luna");
        assert!(guardrail.block_on_failure);
    }
    
    #[test]
    fn test_handoff_error() {
        let err = HandoffError::Cycle { agents: vec!["a".to_string(), "b".to_string()] };
        assert!(err.to_string().contains("cycle"));
        
        let err = HandoffError::DepthExceeded { max_depth: 10 };
        assert!(err.to_string().contains("10"));
    }
    
    #[test]
    fn test_agent_app_config() {
        let config = AgentAppConfig::new("test_app");
        assert_eq!(config.name, "test_app");
        assert_eq!(config.port, 8000);
    }
    
    #[test]
    fn test_security_policy() {
        let restrictive = SecurityPolicy::restrictive();
        assert!(!restrictive.allow_network);
        
        let permissive = SecurityPolicy::permissive();
        assert!(permissive.allow_network);
    }
    
    #[test]
    fn test_reflection_output() {
        let output = ReflectionOutput::new("original", "reflection");
        assert!(!output.was_modified);
        
        let improved = ReflectionOutput::with_improvement("original", "reflection", "improved");
        assert!(improved.was_modified);
    }
    
    #[test]
    fn an_embedding_that_cannot_be_made_is_an_error() {
        // No model name: refused before anything is sent.
        assert!(embed("test", Some(" ")).is_err());
        assert!(embeddings(&["test"], Some("")).is_err());
    }

    #[tokio::test]
    async fn sync_embedding_names_the_async_one_inside_a_runtime() {
        let error = embed("test", None).unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)));
        assert!(error.to_string().contains("aembed"), "{error}");
    }

    #[tokio::test]
    async fn llm_guardrail_checks_with_the_model() {
        let mock = Arc::new(crate::MockLlmProvider::new());
        let guardrail = LLMGuardrail::new("tone", "Is polite").with_prompt("Polite? {content}");
        mock.add_response("PASS");
        assert!(guardrail.check(mock.clone(), "Hello").await.success);
        let request = &mock.requests()[0];
        assert!(request[0].content.contains("Polite? (the content"));
        assert_eq!(request[1].content, "Hello");

        mock.add_response("FAIL: rude");
        assert_eq!(guardrail.check(mock.clone(), "Oi").await.error, "rude");
        mock.add_response("FAIL: rude");
        let lenient = guardrail.block_on_failure(false);
        assert!(lenient.check(mock.clone(), "Oi").await.success);
        assert!(!LLMGuardrail::new("empty", "").check(mock, "Oi").await.success);
    }

    #[test]
    fn autonomy_preset_levels_are_real_levels() {
        for (name, preset) in AUTONOMY_PRESETS.iter() {
            let level = serde_json::from_value::<crate::AutonomyLevel>(preset["level"].clone());
            assert!(level.is_ok(), "{name}");
        }
        assert_eq!(AUTONOMY_PRESETS["supervised"]["require_approval"], true);
    }
    
    #[test]
    fn test_autonomy_presets() {
        assert!(AUTONOMY_PRESETS.contains_key("full"));
        assert!(AUTONOMY_PRESETS.contains_key("supervised"));
        assert!(AUTONOMY_PRESETS.contains_key("minimal"));
    }
    
    #[test]
    fn test_recommended_prompt_prefix() {
        assert!(RECOMMENDED_PROMPT_PREFIX.contains("hand off"));
    }
    
    #[test]
    fn test_resolve_guardrail_policies() {
        let policies = resolve_guardrail_policies(Some(&["policy1", "policy2"]), None);
        assert_eq!(policies.len(), 2);
        
        let empty = resolve_guardrail_policies(None, None);
        assert!(empty.is_empty());
    }
    
    #[test]
    fn a_single_guardrail_policy_is_not_dropped() {
        let config = serde_json::json!({"guardrail_policies": "pii:redact"});
        assert_eq!(resolve_guardrail_policies(None, Some(&config)), ["pii:redact"]);
    }

    #[test]
    fn test_trace_context() {
        let ctx = trace_context();
        assert!(!ctx.trace_id.is_empty());
        assert!(!ctx.span_id.is_empty());
    }
    
    #[test]
    fn test_track_workflow() {
        let ctx = track_workflow("test_workflow", None);
        assert!(ctx.attributes.contains_key("workflow_name"));
    }
}
