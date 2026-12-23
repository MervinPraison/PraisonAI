//! Agent builder pattern implementation
//!
//! Provides a fluent API for constructing agents.

use std::sync::Arc;
use std::time::Duration;

use crate::config::MemoryConfig;
use crate::error::{Error, Result};
use crate::llm::{LlmConfig, LlmProvider, OpenAiProvider};
use crate::memory::Memory;
use crate::tools::{Tool, ToolRegistry};

use super::run::ToolLimits;
use super::Agent;

/// Configuration for an agent
#[derive(Debug, Clone)]
pub struct AgentConfig {
    /// Most model calls one run may make
    pub max_iterations: usize,
    /// Accepted for compatibility. A single agent has no output of its own, so
    /// this has no effect; use `Agent::execute_stream` to follow a run.
    pub verbose: bool,
    /// Whether `Agent::execute_stream` asks the provider to stream. When off,
    /// each model reply arrives as one text delta, which works with endpoints
    /// that cannot stream. `chat` and `execute` never stream, as nobody would
    /// see the pieces.
    pub stream: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            max_iterations: 10,
            verbose: false,
            stream: true,
        }
    }
}

/// Builder for creating agents
///
/// # Example
///
/// ```rust,ignore
/// let agent = Agent::new()
///     .name("assistant")
///     .instructions("You are helpful")
///     .model("gpt-4o-mini")
///     .build()?;
/// ```
pub struct AgentBuilder {
    name: Option<String>,
    instructions: Option<String>,
    llm_config: LlmConfig,
    provider: Option<Arc<dyn LlmProvider>>,
    memory: Option<Memory>,
    tools: Vec<Box<dyn Tool>>,
    memory_config: MemoryConfig,
    config: AgentConfig,
    limits: ToolLimits,
}

impl AgentBuilder {
    /// Create a new agent builder
    pub fn new() -> Self {
        Self {
            name: None,
            instructions: None,
            llm_config: LlmConfig::default(),
            provider: None,
            memory: None,
            tools: Vec::new(),
            memory_config: MemoryConfig::default(),
            config: AgentConfig::default(),
            limits: ToolLimits::default(),
        }
    }

    /// Set the agent name
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Set the system instructions
    pub fn instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }

    /// Set the LLM model
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.llm_config.model = model.into();
        self
    }

    /// Alias for model() - matches Python SDK
    pub fn llm(self, model: impl Into<String>) -> Self {
        self.model(model)
    }

    /// Use this LLM provider instead of the built-in OpenAI-compatible one.
    ///
    /// The provider brings its own model and connection settings, so
    /// `model`, `api_key`, `base_url` and the sampling options are not used.
    pub fn llm_provider(mut self, provider: Arc<dyn LlmProvider>) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Use this memory instead of the built-in in-process one.
    pub fn with_memory(mut self, memory: Memory) -> Self {
        self.memory = Some(memory);
        self
    }

    /// Set the API key
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.llm_config.api_key = Some(key.into());
        self
    }

    /// Set the base URL for the LLM API
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.llm_config.base_url = Some(url.into());
        self
    }

    /// Set the temperature
    pub fn temperature(mut self, temp: f32) -> Self {
        self.llm_config.temperature = temp;
        self.llm_config.temperature_explicit = true;
        self
    }

    /// Set max tokens
    pub fn max_tokens(mut self, max: u32) -> Self {
        self.llm_config.max_tokens = Some(max);
        self
    }

    /// Set reasoning effort (e.g., "none", "low", "medium", "high")
    pub fn reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.llm_config.reasoning_effort = Some(effort.into());
        self
    }

    /// Add a tool
    pub fn tool(mut self, tool: impl Tool + 'static) -> Self {
        self.tools.push(Box::new(tool));
        self
    }

    /// Add multiple tools
    pub fn tools(mut self, tools: impl IntoIterator<Item = impl Tool + 'static>) -> Self {
        for tool in tools {
            self.tools.push(Box::new(tool));
        }
        self
    }

    /// Enable memory
    pub fn memory(mut self, enabled: bool) -> Self {
        self.memory_config.use_short_term = enabled;
        self
    }

    /// Set memory configuration
    pub fn memory_config(mut self, config: MemoryConfig) -> Self {
        self.memory_config = config;
        self
    }

    /// Set the most model calls one run may make (default 10, at least 1).
    ///
    /// A run that needs more fails with `Error::MaxIterations`.
    pub fn max_iterations(mut self, max: usize) -> Self {
        self.config.max_iterations = max;
        self
    }

    /// Set how many tool calls of one model reply may run at the same time
    /// (default 5). Use 1 to run them one after another, in the order given.
    pub fn max_parallel_tools(mut self, max: usize) -> Self {
        self.limits.max_parallel = max;
        self
    }

    /// Limit how long one tool call may take (default: no limit).
    ///
    /// The model is told about the timeout and the run goes on. The tool is
    /// stopped at its next `.await`; one that blocks its thread cannot be
    /// stopped, and on a single-thread runtime also delays the timeout.
    pub fn tool_timeout(mut self, limit: Duration) -> Self {
        self.limits.timeout = Some(limit);
        self
    }

    /// Has no effect on a single agent. See [`AgentConfig::verbose`].
    pub fn verbose(mut self, enabled: bool) -> Self {
        self.config.verbose = enabled;
        self
    }

    /// Enable/disable provider streaming. See [`AgentConfig::stream`].
    pub fn stream(mut self, enabled: bool) -> Self {
        self.config.stream = enabled;
        self
    }

    /// Reject settings that can only fail later, at the first model call.
    fn validate(&self) -> Result<()> {
        if self.config.max_iterations == 0 {
            return Err(Error::config("max_iterations must be at least 1"));
        }
        if self.limits.max_parallel == 0 {
            return Err(Error::config("max_parallel_tools must be at least 1"));
        }
        if self.limits.timeout.is_some_and(|limit| limit.is_zero()) {
            return Err(Error::config("tool_timeout must be longer than zero"));
        }
        // An injected provider brings its own model settings.
        if self.provider.is_none() {
            let llm = &self.llm_config;
            if llm.model.trim().is_empty() {
                return Err(Error::config("the model name must not be blank"));
            }
            // Written so that NaN is rejected too.
            if !(0.0..=2.0).contains(&llm.temperature) {
                return Err(Error::config(format!(
                    "temperature must be between 0 and 2, got {}",
                    llm.temperature
                )));
            }
            if llm.max_tokens == Some(0) {
                return Err(Error::config("max_tokens must be at least 1"));
            }
        }
        Ok(())
    }

    /// Build the agent
    ///
    /// # Errors
    ///
    /// `Error::Config` for settings that cannot work, such as a blank model, a
    /// temperature outside 0 to 2, or a limit of zero.
    pub fn build(self) -> Result<Agent> {
        self.validate()?;
        let name = self.name.unwrap_or_else(|| "agent".to_string());
        let instructions = self
            .instructions
            .unwrap_or_else(|| "You are a helpful AI assistant.".to_string());

        // Create LLM provider
        let llm = self
            .provider
            .unwrap_or_else(|| Arc::new(OpenAiProvider::new(self.llm_config)));

        // Create tool registry
        let mut tool_registry = ToolRegistry::new();
        for tool in self.tools {
            // We need to register the boxed tool
            // This is a bit awkward but necessary for the builder pattern
            tool_registry.register(BoxedTool(tool));
        }

        // Create memory
        let memory = self
            .memory
            .unwrap_or_else(|| Memory::in_memory(self.memory_config));

        Ok(Agent::from_builder(
            name,
            instructions,
            llm,
            tool_registry,
            memory,
            self.config,
            self.limits,
        ))
    }
}

impl Default for AgentBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Wrapper to make Box<dyn Tool> implement Tool
struct BoxedTool(Box<dyn Tool>);

#[async_trait::async_trait]
impl crate::tools::Tool for BoxedTool {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn description(&self) -> &str {
        self.0.description()
    }

    fn parameters_schema(&self) -> serde_json::Value {
        self.0.parameters_schema()
    }

    async fn execute(&self, args: serde_json::Value) -> Result<serde_json::Value> {
        self.0.execute(args).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_builder_defaults() {
        let builder = AgentBuilder::new();
        let agent = builder.build().unwrap();

        assert_eq!(agent.name(), "agent");
        assert!(agent.instructions().contains("helpful"));
    }

    #[test]
    fn test_builder_chain() {
        let agent = AgentBuilder::new()
            .name("test-agent")
            .instructions("Be concise")
            .model("gpt-4")
            .temperature(0.5)
            .reasoning_effort("low")
            .max_iterations(5)
            .verbose(true)
            .build()
            .unwrap();

        assert_eq!(agent.name(), "test-agent");
        assert_eq!(agent.instructions(), "Be concise");
        assert_eq!(agent.model(), "gpt-4");
    }

    #[test]
    fn build_rejects_settings_that_cannot_work() {
        use std::time::Duration;
        let bad: Vec<(&str, AgentBuilder)> = vec![
            ("max_iterations", AgentBuilder::new().max_iterations(0)),
            (
                "max_parallel_tools",
                AgentBuilder::new().max_parallel_tools(0),
            ),
            (
                "tool_timeout",
                AgentBuilder::new().tool_timeout(Duration::ZERO),
            ),
            ("model", AgentBuilder::new().model("  ")),
            ("temperature", AgentBuilder::new().temperature(f32::NAN)),
            ("temperature", AgentBuilder::new().temperature(-0.1)),
            ("temperature", AgentBuilder::new().temperature(2.1)),
            ("max_tokens", AgentBuilder::new().max_tokens(0)),
        ];
        for (setting, builder) in bad {
            match builder.build() {
                Err(Error::Config(message)) => assert!(message.contains(setting), "{message}"),
                other => panic!("{setting} was accepted: {other:?}"),
            }
        }
    }

    #[test]
    fn model_settings_are_not_checked_for_an_injected_provider() {
        let provider = Arc::new(crate::llm::MockLlmProvider::new());
        let builder = AgentBuilder::new().llm_provider(provider).model("");
        assert!(builder.build().is_ok());
    }
}
