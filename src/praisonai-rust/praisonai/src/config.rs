//! Configuration types for PraisonAI
//!
//! This module provides configuration structs for various features.
//! Follows the Python SDK pattern of XConfig naming convention.
//!
//! # Feature Configurations
//!
//! - [`MemoryConfig`]: Memory and session management
//! - [`KnowledgeConfig`]: RAG and knowledge retrieval
//! - [`PlanningConfig`]: Planning mode settings
//! - [`ReflectionConfig`]: Self-reflection settings
//! - [`GuardrailConfig`]: Safety and validation
//! - [`WebConfig`]: Web search and fetch
//! - [`CachingConfig`]: Response caching
//! - [`AutonomyConfig`]: Agent autonomy levels
//!
//! All configs follow the agent-centric pattern:
//! - `false`: Feature disabled (zero overhead)
//! - `true`: Feature enabled with safe defaults
//! - `Config`: Custom configuration
//!
//! These types hold settings; they do nothing by themselves. Of the ones here
//! only [`MemoryConfig`] is read by the crate, through
//! [`Memory`](crate::Memory). For the other features give `AgentBuilder` the
//! working part, such as a [`GuardrailChain`](crate::GuardrailChain).

use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// Every config struct has `#[serde(default)]` on the struct, not on fields: a
// missing field then takes its value from `Default`, so a config is the same
// whether it comes from `new()`, `Default` or a file. The aliases are the names
// that `presets` uses, so that a resolved preset can be read as its config.

fn require(condition: bool, message: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::config(message))
    }
}

/// Memory configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryConfig {
    /// Enable short-term memory (conversation history)
    pub use_short_term: bool,

    /// Enable long-term memory (persistent storage)
    pub use_long_term: bool,

    /// Memory provider (e.g., "memory", "chroma", "sqlite")
    #[serde(alias = "backend")]
    pub provider: String,

    /// Maximum number of messages to keep in short-term memory
    pub max_messages: usize,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            use_short_term: true,
            use_long_term: false,
            provider: "memory".to_string(),
            max_messages: 100,
        }
    }
}

impl MemoryConfig {
    /// Create a new memory config with defaults
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable long-term memory
    pub fn with_long_term(mut self) -> Self {
        self.use_long_term = true;
        self
    }

    /// Set the memory provider
    pub fn provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = provider.into();
        self
    }

    /// Set max messages
    pub fn max_messages(mut self, max: usize) -> Self {
        self.max_messages = max;
        self
    }
}

/// Hooks configuration for before/after tool execution
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HooksConfig {
    /// Enable hooks
    pub enabled: bool,
}

impl HooksConfig {
    /// Create a new hooks config
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable hooks
    pub fn enabled(mut self) -> Self {
        self.enabled = true;
        self
    }
}

/// Output configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputConfig {
    /// Output mode: "silent", "verbose", "json"
    pub mode: String,

    /// Output file path (optional)
    pub file: Option<String>,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            mode: "verbose".to_string(),
            file: None,
        }
    }
}

impl OutputConfig {
    /// Create a new output config
    pub fn new() -> Self {
        Self::default()
    }

    /// Set silent mode
    pub fn silent(mut self) -> Self {
        self.mode = "silent".to_string();
        self
    }

    /// Set verbose mode
    pub fn verbose(mut self) -> Self {
        self.mode = "verbose".to_string();
        self
    }

    /// Set JSON output mode
    pub fn json(mut self) -> Self {
        self.mode = "json".to_string();
        self
    }

    /// Set output file
    pub fn file(mut self, path: impl Into<String>) -> Self {
        self.file = Some(path.into());
        self
    }
}

/// Execution configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ExecutionConfig {
    /// Maximum number of iterations
    #[serde(alias = "max_iter")]
    pub max_iterations: usize,

    /// Timeout in seconds
    pub timeout_secs: u64,

    /// Enable streaming output
    pub stream: bool,
}

impl Default for ExecutionConfig {
    fn default() -> Self {
        Self {
            max_iterations: 10,
            timeout_secs: 300,
            stream: true,
        }
    }
}

impl ExecutionConfig {
    /// Create a new execution config
    pub fn new() -> Self {
        Self::default()
    }

    /// Set max iterations
    pub fn max_iterations(mut self, max: usize) -> Self {
        self.max_iterations = max;
        self
    }

    /// Set timeout
    pub fn timeout(mut self, secs: u64) -> Self {
        self.timeout_secs = secs;
        self
    }

    /// Check that the values allow a run
    pub fn validate(&self) -> Result<()> {
        require(
            self.max_iterations > 0,
            "execution.max_iterations must be above 0",
        )?;
        require(
            self.timeout_secs > 0,
            "execution.timeout_secs must be above 0",
        )
    }

    /// Disable streaming
    pub fn no_stream(mut self) -> Self {
        self.stream = false;
        self
    }
}

// =============================================================================
// GUARDRAILS CONFIGURATION
// =============================================================================

/// Action to take when guardrail fails
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GuardrailAction {
    /// Retry the operation
    #[default]
    Retry,
    /// Skip the operation
    Skip,
    /// Raise an error
    Raise,
}

/// Guardrail validation result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardrailResult {
    /// Whether the validation passed
    pub passed: bool,
    /// Validation message or error
    pub message: Option<String>,
    /// Modified output (if any)
    pub modified_output: Option<String>,
}

impl GuardrailResult {
    /// Create a passing result
    pub fn pass() -> Self {
        Self {
            passed: true,
            message: None,
            modified_output: None,
        }
    }

    /// Create a failing result with a message
    pub fn fail(message: impl Into<String>) -> Self {
        Self {
            passed: false,
            message: Some(message.into()),
            modified_output: None,
        }
    }

    /// Create a result with modified output
    pub fn with_modification(mut self, output: impl Into<String>) -> Self {
        self.modified_output = Some(output.into());
        self
    }
}

/// Configuration for guardrails and safety validation. It holds settings only: agents do not
/// read it, see the [module](self).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GuardrailConfig {
    /// Enable guardrails
    pub enabled: bool,

    /// LLM-based validation prompt
    pub llm_validator: Option<String>,

    /// Maximum retries on failure
    pub max_retries: usize,

    /// Action on failure
    pub on_fail: GuardrailAction,

    /// Policy strings (e.g., ["policy:strict", "pii:redact"])
    pub policies: Vec<String>,
}

impl Default for GuardrailConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            llm_validator: None,
            max_retries: 3,
            on_fail: GuardrailAction::default(),
            policies: Vec::new(),
        }
    }
}

impl GuardrailConfig {
    /// Create a new guardrail config
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable guardrails
    pub fn enabled(mut self) -> Self {
        self.enabled = true;
        self
    }

    /// Set LLM validator prompt
    pub fn llm_validator(mut self, prompt: impl Into<String>) -> Self {
        self.llm_validator = Some(prompt.into());
        self.enabled = true;
        self
    }

    /// Set max retries
    pub fn max_retries(mut self, retries: usize) -> Self {
        self.max_retries = retries;
        self
    }

    /// Set action on failure
    pub fn on_fail(mut self, action: GuardrailAction) -> Self {
        self.on_fail = action;
        self
    }

    /// Add a policy
    pub fn policy(mut self, policy: impl Into<String>) -> Self {
        self.policies.push(policy.into());
        self.enabled = true;
        self
    }
}

// =============================================================================
// KNOWLEDGE CONFIGURATION
// =============================================================================

/// Knowledge chunking strategies
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChunkingStrategy {
    /// Fixed-size chunks
    Fixed,
    /// Semantic chunking
    #[default]
    Semantic,
    /// Sentence-based chunking
    Sentence,
    /// Paragraph-based chunking
    Paragraph,
}

/// Configuration for RAG and knowledge retrieval
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KnowledgeConfig {
    /// Knowledge sources (files, directories, URLs)
    pub sources: Vec<String>,

    /// Embedder model
    pub embedder: String,

    /// Chunking strategy
    pub chunking_strategy: ChunkingStrategy,

    /// Chunk size in characters
    pub chunk_size: usize,

    /// Chunk overlap in characters
    pub chunk_overlap: usize,

    /// Number of results to retrieve
    pub retrieval_k: usize,

    /// Retrieval threshold (0.0 - 1.0)
    pub retrieval_threshold: f32,

    /// Enable reranking
    pub rerank: bool,

    /// Rerank model
    pub rerank_model: Option<String>,

    /// Auto-retrieve context
    pub auto_retrieve: bool,
}

impl Default for KnowledgeConfig {
    fn default() -> Self {
        Self {
            sources: Vec::new(),
            embedder: "openai".to_string(),
            chunking_strategy: ChunkingStrategy::default(),
            chunk_size: 1000,
            chunk_overlap: 200,
            retrieval_k: 5,
            retrieval_threshold: 0.0,
            rerank: false,
            rerank_model: None,
            auto_retrieve: true,
        }
    }
}

impl KnowledgeConfig {
    /// Create a new knowledge config
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a source
    pub fn source(mut self, source: impl Into<String>) -> Self {
        self.sources.push(source.into());
        self
    }

    /// Set sources
    pub fn sources(mut self, sources: Vec<String>) -> Self {
        self.sources = sources;
        self
    }

    /// Set embedder
    pub fn embedder(mut self, embedder: impl Into<String>) -> Self {
        self.embedder = embedder.into();
        self
    }

    /// Set chunking strategy
    pub fn chunking(mut self, strategy: ChunkingStrategy) -> Self {
        self.chunking_strategy = strategy;
        self
    }

    /// Set chunk size. An overlap that no longer fits is reduced to a fifth of
    /// the chunk, the same share as the default.
    pub fn chunk_size(mut self, size: usize) -> Self {
        self.chunk_size = size;
        if self.chunk_overlap >= size {
            self.chunk_overlap = size / 5;
        }
        self
    }

    /// Set chunk overlap
    pub fn chunk_overlap(mut self, overlap: usize) -> Self {
        self.chunk_overlap = overlap;
        self
    }

    /// Check that the values make sense together
    pub fn validate(&self) -> Result<()> {
        require(self.chunk_size > 0, "knowledge.chunk_size must be above 0")?;
        require(
            self.chunk_overlap < self.chunk_size,
            "knowledge.chunk_overlap must be smaller than chunk_size",
        )?;
        require(
            self.retrieval_k > 0,
            "knowledge.retrieval_k must be above 0",
        )?;
        require(
            (0.0..=1.0).contains(&self.retrieval_threshold),
            "knowledge.retrieval_threshold must be between 0.0 and 1.0",
        )
    }

    /// Set retrieval k
    pub fn retrieval_k(mut self, k: usize) -> Self {
        self.retrieval_k = k;
        self
    }

    /// Enable reranking
    pub fn with_rerank(mut self) -> Self {
        self.rerank = true;
        self
    }

    /// Set rerank model
    pub fn rerank_model(mut self, model: impl Into<String>) -> Self {
        self.rerank_model = Some(model.into());
        self.rerank = true;
        self
    }
}

// =============================================================================
// PLANNING CONFIGURATION
// =============================================================================

/// Configuration for planning mode. It holds settings only: agents do not
/// read it, see the [module](self).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanningConfig {
    /// Enable planning
    pub enabled: bool,

    /// Planning LLM (if different from main)
    pub llm: Option<String>,

    /// Enable reasoning during planning
    pub reasoning: bool,

    /// Auto-approve plans without user confirmation
    pub auto_approve: bool,

    /// Read-only mode (only read operations allowed)
    pub read_only: bool,
}

impl PlanningConfig {
    /// Create a new planning config
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable planning
    pub fn enabled(mut self) -> Self {
        self.enabled = true;
        self
    }

    /// Set planning LLM
    pub fn llm(mut self, llm: impl Into<String>) -> Self {
        self.llm = Some(llm.into());
        self.enabled = true;
        self
    }

    /// Enable reasoning
    pub fn with_reasoning(mut self) -> Self {
        self.reasoning = true;
        self
    }

    /// Enable auto-approve
    pub fn auto_approve(mut self) -> Self {
        self.auto_approve = true;
        self
    }

    /// Enable read-only mode
    pub fn read_only(mut self) -> Self {
        self.read_only = true;
        self
    }
}

// =============================================================================
// REFLECTION CONFIGURATION
// =============================================================================

/// Configuration for self-reflection
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ReflectionConfig {
    /// Enable reflection
    pub enabled: bool,

    /// Minimum iterations
    pub min_iterations: usize,

    /// Maximum iterations
    pub max_iterations: usize,

    /// Reflection LLM (if different from main)
    pub llm: Option<String>,

    /// Custom reflection prompt
    pub prompt: Option<String>,
}

impl Default for ReflectionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_iterations: 1,
            max_iterations: 3,
            llm: None,
            prompt: None,
        }
    }
}

impl ReflectionConfig {
    /// Create a new reflection config
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable reflection
    pub fn enabled(mut self) -> Self {
        self.enabled = true;
        self
    }

    /// Set min iterations
    pub fn min_iterations(mut self, min: usize) -> Self {
        self.min_iterations = min;
        self.enabled = true;
        self
    }

    /// Set max iterations
    pub fn max_iterations(mut self, max: usize) -> Self {
        self.max_iterations = max;
        self.enabled = true;
        self
    }

    /// Check that the values make sense together
    pub fn validate(&self) -> Result<()> {
        require(
            self.min_iterations <= self.max_iterations,
            "reflection.min_iterations must not exceed max_iterations",
        )?;
        require(
            !self.enabled || self.max_iterations > 0,
            "reflection.max_iterations must be above 0 when reflection is enabled",
        )
    }

    /// Set reflection LLM
    pub fn llm(mut self, llm: impl Into<String>) -> Self {
        self.llm = Some(llm.into());
        self.enabled = true;
        self
    }

    /// Set custom prompt
    pub fn prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = Some(prompt.into());
        self.enabled = true;
        self
    }
}

// =============================================================================
// CACHING CONFIGURATION
// =============================================================================

/// Configuration for caching behavior
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CachingConfig {
    /// Enable response caching
    pub enabled: bool,

    /// Enable prompt caching (provider-specific)
    pub prompt_caching: bool,

    /// Cache TTL in seconds
    pub ttl_secs: Option<u64>,
}

impl Default for CachingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            prompt_caching: false,
            ttl_secs: None,
        }
    }
}

impl CachingConfig {
    /// Create a new caching config
    pub fn new() -> Self {
        Self::default()
    }

    /// Disable caching
    pub fn disabled(mut self) -> Self {
        self.enabled = false;
        self
    }

    /// Enable prompt caching
    pub fn with_prompt_caching(mut self) -> Self {
        self.prompt_caching = true;
        self
    }

    /// Set TTL
    pub fn ttl(mut self, secs: u64) -> Self {
        self.ttl_secs = Some(secs);
        self
    }
}

// =============================================================================
// WEB CONFIGURATION
// =============================================================================

/// Web search providers
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WebSearchProvider {
    /// DuckDuckGo search
    #[default]
    DuckDuckGo,
    /// Google search
    Google,
    /// Bing search
    Bing,
    /// Tavily search
    Tavily,
    /// Serper search
    Serper,
}

/// Configuration for web search and fetch capabilities
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WebConfig {
    /// Enable web search
    pub search: bool,

    /// Enable web fetch (retrieve full page content)
    pub fetch: bool,

    /// Search provider
    #[serde(alias = "provider")]
    pub search_provider: WebSearchProvider,

    /// Maximum search results
    pub max_results: usize,
}

impl Default for WebConfig {
    fn default() -> Self {
        Self {
            search: true,
            fetch: true,
            search_provider: WebSearchProvider::default(),
            max_results: 5,
        }
    }
}

impl WebConfig {
    /// Create a new web config
    pub fn new() -> Self {
        Self::default()
    }

    /// Disable search
    pub fn no_search(mut self) -> Self {
        self.search = false;
        self
    }

    /// Disable fetch
    pub fn no_fetch(mut self) -> Self {
        self.fetch = false;
        self
    }

    /// Set search provider
    pub fn provider(mut self, provider: WebSearchProvider) -> Self {
        self.search_provider = provider;
        self
    }

    /// Set max results
    pub fn max_results(mut self, max: usize) -> Self {
        self.max_results = max;
        self
    }
}

// =============================================================================
// AUTONOMY CONFIGURATION
// =============================================================================

/// Autonomy levels for agent behavior
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutonomyLevel {
    /// Suggest actions, wait for approval
    #[default]
    Suggest,
    /// Auto-edit with confirmation
    AutoEdit,
    /// Full autonomous operation
    FullAuto,
}

/// Configuration for agent autonomy. It holds settings only: agents do not
/// read it, see the [module](self).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AutonomyConfig {
    /// Autonomy level
    pub level: AutonomyLevel,

    /// Require approval for destructive actions
    pub require_approval: bool,

    /// Maximum autonomous actions before pause
    pub max_actions: Option<usize>,

    /// Allowed tools for autonomous execution
    pub allowed_tools: Vec<String>,

    /// Blocked tools (never run autonomously)
    pub blocked_tools: Vec<String>,
}

impl Default for AutonomyConfig {
    fn default() -> Self {
        Self {
            level: AutonomyLevel::default(),
            require_approval: true,
            max_actions: None,
            allowed_tools: Vec::new(),
            blocked_tools: Vec::new(),
        }
    }
}

impl AutonomyConfig {
    /// Create a new autonomy config
    pub fn new() -> Self {
        Self::default()
    }

    /// Set autonomy level
    pub fn level(mut self, level: AutonomyLevel) -> Self {
        self.level = level;
        self
    }

    /// Disable approval requirement
    pub fn no_approval(mut self) -> Self {
        self.require_approval = false;
        self
    }

    /// Set max actions
    pub fn max_actions(mut self, max: usize) -> Self {
        self.max_actions = Some(max);
        self
    }

    /// Add allowed tool
    pub fn allow_tool(mut self, tool: impl Into<String>) -> Self {
        self.allowed_tools.push(tool.into());
        self
    }

    /// Add blocked tool
    pub fn block_tool(mut self, tool: impl Into<String>) -> Self {
        self.blocked_tools.push(tool.into());
        self
    }

    /// Set to full auto mode
    pub fn full_auto(mut self) -> Self {
        self.level = AutonomyLevel::FullAuto;
        self.require_approval = false;
        self
    }
}

// =============================================================================
// SKILLS CONFIGURATION
// =============================================================================

/// Configuration for agent skills
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SkillsConfig {
    /// Direct skill paths
    pub paths: Vec<String>,

    /// Directories to scan for skills
    pub dirs: Vec<String>,

    /// Auto-discover from default locations
    pub auto_discover: bool,
}

impl SkillsConfig {
    /// Create a new skills config
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a skill path
    pub fn path(mut self, path: impl Into<String>) -> Self {
        self.paths.push(path.into());
        self
    }

    /// Add a skills directory
    pub fn dir(mut self, dir: impl Into<String>) -> Self {
        self.dirs.push(dir.into());
        self
    }

    /// Enable auto-discovery
    pub fn auto_discover(mut self) -> Self {
        self.auto_discover = true;
        self
    }
}

// =============================================================================
// TEMPLATE CONFIGURATION
// =============================================================================

/// Configuration for prompt templates
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TemplateConfig {
    /// System template
    pub system: Option<String>,

    /// Prompt template
    pub prompt: Option<String>,

    /// Response template
    pub response: Option<String>,

    /// Use system prompt
    pub use_system_prompt: bool,
}

impl Default for TemplateConfig {
    fn default() -> Self {
        Self {
            system: None,
            prompt: None,
            response: None,
            use_system_prompt: true,
        }
    }
}

impl TemplateConfig {
    /// Create a new template config
    pub fn new() -> Self {
        Self::default()
    }

    /// Set system template
    pub fn system(mut self, template: impl Into<String>) -> Self {
        self.system = Some(template.into());
        self
    }

    /// Set prompt template
    pub fn prompt(mut self, template: impl Into<String>) -> Self {
        self.prompt = Some(template.into());
        self
    }

    /// Set response template
    pub fn response(mut self, template: impl Into<String>) -> Self {
        self.response = Some(template.into());
        self
    }

    /// Disable system prompt
    pub fn no_system_prompt(mut self) -> Self {
        self.use_system_prompt = false;
        self
    }
}

// =============================================================================
// MULTI-AGENT CONFIGURATIONS
// =============================================================================

/// Configuration for multi-agent hooks
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MultiAgentHooksConfig {
    /// Enable task start callback
    pub on_task_start: bool,

    /// Enable task complete callback
    pub on_task_complete: bool,

    /// Enable completion checker
    pub completion_checker: bool,
}

/// Configuration for multi-agent output
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MultiAgentOutputConfig {
    /// Verbosity level (0=silent, 1=minimal, 2+=verbose)
    pub verbose: u8,

    /// Enable streaming output
    pub stream: bool,
}

impl Default for MultiAgentOutputConfig {
    fn default() -> Self {
        Self {
            verbose: 0,
            stream: true,
        }
    }
}

/// Configuration for multi-agent execution
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MultiAgentExecutionConfig {
    /// Maximum iterations per task
    pub max_iter: usize,

    /// Maximum retries on failure
    pub max_retries: usize,
}

impl Default for MultiAgentExecutionConfig {
    fn default() -> Self {
        Self {
            max_iter: 10,
            max_retries: 5,
        }
    }
}

/// Configuration for multi-agent planning
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MultiAgentPlanningConfig {
    /// Planning LLM model
    pub llm: Option<String>,

    /// Auto-approve generated plans
    pub auto_approve: bool,

    /// Enable reasoning in planning
    pub reasoning: bool,
}

/// Configuration for multi-agent memory
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MultiAgentMemoryConfig {
    /// User identification
    pub user_id: Option<String>,

    /// Memory provider config
    pub config: HashMap<String, serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_config_defaults() {
        let config = MemoryConfig::new();
        assert!(config.use_short_term);
        assert!(!config.use_long_term);
        assert_eq!(config.provider, "memory");
    }

    #[test]
    fn test_guardrail_config() {
        let config = GuardrailConfig::new()
            .llm_validator("Ensure response is safe")
            .max_retries(5)
            .on_fail(GuardrailAction::Raise)
            .policy("pii:redact");

        assert!(config.enabled);
        assert_eq!(
            config.llm_validator,
            Some("Ensure response is safe".to_string())
        );
        assert_eq!(config.max_retries, 5);
        assert_eq!(config.on_fail, GuardrailAction::Raise);
        assert!(config.policies.contains(&"pii:redact".to_string()));
    }

    #[test]
    fn test_guardrail_result() {
        let pass = GuardrailResult::pass();
        assert!(pass.passed);
        assert!(pass.message.is_none());

        let fail = GuardrailResult::fail("Invalid content");
        assert!(!fail.passed);
        assert_eq!(fail.message, Some("Invalid content".to_string()));

        let modified = GuardrailResult::pass().with_modification("Modified output");
        assert!(modified.passed);
        assert_eq!(
            modified.modified_output,
            Some("Modified output".to_string())
        );
    }

    #[test]
    fn test_knowledge_config() {
        let config = KnowledgeConfig::new()
            .source("docs/")
            .source("data.pdf")
            .embedder("openai")
            .chunking(ChunkingStrategy::Semantic)
            .retrieval_k(10)
            .with_rerank();

        assert_eq!(config.sources.len(), 2);
        assert_eq!(config.embedder, "openai");
        assert_eq!(config.chunking_strategy, ChunkingStrategy::Semantic);
        assert_eq!(config.retrieval_k, 10);
        assert!(config.rerank);
    }

    #[test]
    fn test_planning_config() {
        let config = PlanningConfig::new()
            .llm("gpt-4o")
            .with_reasoning()
            .auto_approve();

        assert!(config.enabled);
        assert_eq!(config.llm, Some("gpt-4o".to_string()));
        assert!(config.reasoning);
        assert!(config.auto_approve);
    }

    #[test]
    fn test_reflection_config() {
        let config = ReflectionConfig::new()
            .min_iterations(2)
            .max_iterations(5)
            .prompt("Evaluate accuracy");

        assert!(config.enabled);
        assert_eq!(config.min_iterations, 2);
        assert_eq!(config.max_iterations, 5);
        assert_eq!(config.prompt, Some("Evaluate accuracy".to_string()));
    }

    #[test]
    fn test_caching_config() {
        let config = CachingConfig::new().with_prompt_caching().ttl(3600);

        assert!(config.enabled);
        assert!(config.prompt_caching);
        assert_eq!(config.ttl_secs, Some(3600));
    }

    #[test]
    fn test_web_config() {
        let config = WebConfig::new()
            .provider(WebSearchProvider::Tavily)
            .max_results(10);

        assert!(config.search);
        assert!(config.fetch);
        assert_eq!(config.search_provider, WebSearchProvider::Tavily);
        assert_eq!(config.max_results, 10);
    }

    #[test]
    fn test_autonomy_config() {
        let config = AutonomyConfig::new()
            .level(AutonomyLevel::AutoEdit)
            .max_actions(10)
            .allow_tool("search")
            .block_tool("delete");

        assert_eq!(config.level, AutonomyLevel::AutoEdit);
        assert_eq!(config.max_actions, Some(10));
        assert!(config.allowed_tools.contains(&"search".to_string()));
        assert!(config.blocked_tools.contains(&"delete".to_string()));
    }

    #[test]
    fn test_autonomy_full_auto() {
        let config = AutonomyConfig::new().full_auto();

        assert_eq!(config.level, AutonomyLevel::FullAuto);
        assert!(!config.require_approval);
    }

    #[test]
    fn test_skills_config() {
        let config = SkillsConfig::new()
            .path("./my-skill")
            .dir("~/.praisonai/skills/")
            .auto_discover();

        assert!(config.paths.contains(&"./my-skill".to_string()));
        assert!(config.dirs.contains(&"~/.praisonai/skills/".to_string()));
        assert!(config.auto_discover);
    }

    #[test]
    fn test_template_config() {
        let config = TemplateConfig::new()
            .system("You are a helpful assistant")
            .prompt("User: {input}")
            .response("Response format");

        assert_eq!(
            config.system,
            Some("You are a helpful assistant".to_string())
        );
        assert_eq!(config.prompt, Some("User: {input}".to_string()));
        assert_eq!(config.response, Some("Response format".to_string()));
        assert!(config.use_system_prompt);
    }

    #[test]
    fn test_memory_config_builder() {
        let config = MemoryConfig::new()
            .with_long_term()
            .provider("chroma")
            .max_messages(50);

        assert!(config.use_long_term);
        assert_eq!(config.provider, "chroma");
        assert_eq!(config.max_messages, 50);
    }

    #[test]
    fn test_output_config() {
        let config = OutputConfig::new().silent().file("output.txt");
        assert_eq!(config.mode, "silent");
        assert_eq!(config.file, Some("output.txt".to_string()));
    }

    /// The same values must come from `new()`, `Default` and an empty document.
    fn assert_one_default<T>(new: T)
    where
        T: Default + Serialize + serde::de::DeserializeOwned,
    {
        let name = std::any::type_name::<T>();
        let default = serde_json::to_value(T::default()).unwrap();
        assert_eq!(serde_json::to_value(new).unwrap(), default, "{name}: new()");
        let parsed: T = serde_json::from_str("{}").unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            serde_json::to_value(parsed).unwrap(),
            default,
            "{name}: {{}}"
        );
    }

    #[test]
    fn every_config_has_one_set_of_defaults() {
        use crate::context::{ContextConfig, FastContextConfig};
        use crate::thinking::{ThinkingBudget, ThinkingConfig};

        assert_one_default(MemoryConfig::new());
        assert_one_default(HooksConfig::new());
        assert_one_default(OutputConfig::new());
        assert_one_default(ExecutionConfig::new());
        assert_one_default(GuardrailConfig::new());
        assert_one_default(KnowledgeConfig::new());
        assert_one_default(PlanningConfig::new());
        assert_one_default(ReflectionConfig::new());
        assert_one_default(CachingConfig::new());
        assert_one_default(WebConfig::new());
        assert_one_default(AutonomyConfig::new());
        assert_one_default(SkillsConfig::new());
        assert_one_default(TemplateConfig::new());
        assert_one_default(MultiAgentHooksConfig::default());
        assert_one_default(MultiAgentOutputConfig::default());
        assert_one_default(MultiAgentExecutionConfig::default());
        assert_one_default(MultiAgentPlanningConfig::default());
        assert_one_default(MultiAgentMemoryConfig::default());
        assert_one_default(ContextConfig::new());
        assert_one_default(FastContextConfig::new());
        assert_one_default(ThinkingBudget::new().build());
        assert_one_default(ThinkingConfig::default());
    }

    #[test]
    fn defaults_are_safe_and_usable() {
        let autonomy = AutonomyConfig::new();
        assert!(autonomy.require_approval);
        assert_eq!(autonomy.level, AutonomyLevel::Suggest);
        assert!(!PlanningConfig::new().auto_approve);
        assert_eq!(GuardrailConfig::new().max_retries, 3);
        KnowledgeConfig::new().validate().unwrap();
        ExecutionConfig::new().validate().unwrap();
        ReflectionConfig::new().validate().unwrap();
    }

    #[test]
    fn small_chunks_keep_a_valid_overlap() {
        let config = KnowledgeConfig::new().chunk_size(100);
        assert_eq!(config.chunk_overlap, 20);
        config.validate().unwrap();
    }

    #[test]
    fn impossible_values_are_rejected() {
        let nan = KnowledgeConfig {
            retrieval_threshold: f32::NAN,
            ..KnowledgeConfig::new()
        };
        assert!(nan.validate().is_err());
        assert!(KnowledgeConfig::new().chunk_size(0).validate().is_err());
        assert!(KnowledgeConfig::new()
            .chunk_overlap(1000)
            .validate()
            .is_err());
        assert!(ExecutionConfig::new().max_iterations(0).validate().is_err());
        assert!(ReflectionConfig::new()
            .min_iterations(9)
            .validate()
            .is_err());
    }

    #[test]
    fn unknown_enum_values_are_errors_that_list_the_valid_ones() {
        let err = serde_json::from_str::<AutonomyConfig>(r#"{"level":"yolo"}"#).unwrap_err();
        assert!(err.to_string().contains("suggest"), "{err}");
        assert!(serde_json::from_str::<GuardrailConfig>(r#"{"on_fail":"ignore"}"#).is_err());
        assert!(serde_json::from_str::<KnowledgeConfig>(r#"{"chunk_size":-1}"#).is_err());
    }
}
