//! Agent builder pattern implementation
//!
//! Provides a fluent API for constructing agents.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::RwLock;

use crate::config::MemoryConfig;
use crate::context::ContextConfig;
use crate::display::{ApprovalGate, Approver, RiskLevel};
use crate::error::{Error, Result};
use crate::guardrails::GuardrailChain;
use crate::hooks::HookRegistry;
use crate::llm::{provider_for, LlmConfig, LlmProvider, OutputSchema};
use crate::memory::Memory;
use crate::policy::PolicyEngine;
use crate::session::SessionStore;
use crate::skills::{generate_skills_xml, SkillProperties};
use crate::tools::{Tool, ToolRegistry};

use super::controls::Controls;
use super::run::{Engine, SessionLink, ToolLimits};
use super::Agent;

/// Configuration for an agent, as [`AgentBuilder`] keeps it. Set it with the
/// methods of the builder.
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
/// ```rust,no_run
/// use praisonai::Agent;
///
/// # fn main() -> praisonai::Result<()> {
/// let agent = Agent::new()
///     .name("assistant")
///     .instructions("You are helpful")
///     .model("gpt-4o-mini")
///     .build()?;
/// # Ok(())
/// # }
/// ```
pub struct AgentBuilder {
    name: Option<String>,
    instructions: Option<String>,
    llm_config: LlmConfig,
    provider: Option<Arc<dyn LlmProvider>>,
    memory: Option<Memory>,
    tools: Vec<Arc<dyn Tool>>,
    memory_config: MemoryConfig,
    /// Whether the caller chose something in `memory_config`.
    memory_chosen: bool,
    config: AgentConfig,
    limits: ToolLimits,
    controls: Controls,
    policies: Vec<Arc<PolicyEngine>>,
    context: Option<ContextConfig>,
    session_id: Option<String>,
    session_store: Option<Arc<dyn SessionStore>>,
    skills: Option<String>,
    skill_allowed_tools: Option<Vec<String>>,
    output_schema: Option<OutputSchema>,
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
            memory_chosen: false,
            config: AgentConfig::default(),
            limits: ToolLimits::default(),
            controls: Controls::default(),
            policies: Vec::new(),
            context: None,
            session_id: None,
            session_store: None,
            skills: None,
            skill_allowed_tools: None,
            output_schema: None,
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

    /// Set all model and transport settings at once: timeouts, retries, sampling.
    ///
    /// Replaces what `model`, `api_key` and the like set before; calls after it
    /// change single settings.
    pub fn llm_config(mut self, config: LlmConfig) -> Self {
        self.llm_config = config;
        self
    }

    /// Use this LLM provider instead of the one that [`provider_for`] picks.
    ///
    /// The provider brings its own model and connection settings, so
    /// `model`, `api_key`, `base_url` and the sampling options are not used.
    pub fn llm_provider(mut self, provider: Arc<dyn LlmProvider>) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Use this memory instead of the built-in in-process one. It brings its own
    /// settings: `memory` and `memory_config` then have no effect. Agents use its
    /// short-term part, the history; long-term memory is for your own calls.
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

    /// Set the temperature. Claude refuses one other than 1. OpenAI's reasoning
    /// models take none while they reason, and a warning is logged. GPT-5.1 and
    /// later take one with the reasoning effort "none", which `gpt-6-luna` gets by
    /// itself for a temperature, unless an effort is set.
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
    ///
    /// To give one tool to many agents, make it an `Arc` and pass clones of that:
    /// a tool that holds its schema takes a few kilobytes.
    pub fn tool(mut self, tool: impl Tool + 'static) -> Self {
        self.tools.push(Arc::new(tool));
        self
    }

    /// Add multiple tools
    pub fn tools(mut self, tools: impl IntoIterator<Item = impl Tool + 'static>) -> Self {
        for tool in tools {
            self.tools.push(Arc::new(tool));
        }
        self
    }

    /// Enable memory
    pub fn memory(mut self, enabled: bool) -> Self {
        self.memory_config.use_short_term = enabled;
        self.memory_chosen |= !enabled;
        self
    }

    /// Set memory configuration. It replaces what [`memory`](Self::memory) set.
    pub fn memory_config(mut self, config: MemoryConfig) -> Self {
        self.memory_config = config;
        self.memory_chosen = true;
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

    /// Limit how many characters of one tool result the model is shown (default
    /// 16,000, as in the Python SDK). The middle of a longer result is left out.
    /// `RunOutput` and `AgentEvent` still carry the whole result.
    pub fn tool_output_limit(mut self, max_chars: usize) -> Self {
        self.limits.output = max_chars;
        self
    }

    /// Run these hooks around prompts, model calls and tool calls.
    ///
    /// | Event | When | A denial |
    /// |---|---|---|
    /// | `SessionStart` | once on first run when `session_store` is set | has no effect |
    /// | `BeforeAgent` | once, on the prompt | ends the run |
    /// | `BeforeLlm` | before each model call | ends the run |
    /// | `AfterLlm` | on the text of each reply | ends the run |
    /// | `BeforeTool` | before each tool call | is told to the model |
    /// | `AfterTool` | after each tool that ran | withholds the result |
    /// | `AfterAgent` | once, on the accepted answer | ends the run |
    /// | `OnError` | when the run failed | has no effect |
    ///
    /// Changes to the prompt, the answer, and a tool's arguments and result are
    /// what is used and stored. Changes to the messages of `BeforeLlm` apply to
    /// that one call and never to the history. The `additional_context` of the
    /// tool events is added to what the model reads as the result; elsewhere it
    /// is ignored, like `suppress_output`. The other events are not fired.
    ///
    /// Call this again to add more hooks. They run in the order added.
    pub fn hooks(mut self, hooks: Arc<HookRegistry>) -> Self {
        self.controls.add_hooks(hooks);
        self
    }

    /// Check prompts, tool names and arguments, tool results and model replies
    /// against this policy, after all hooks have run.
    ///
    /// Redactions are stored, too. The instructions and the history that was
    /// there before are not checked.
    pub fn policy(mut self, policy: Arc<PolicyEngine>) -> Self {
        self.policies.push(policy);
        self
    }

    /// Check each prompt before the run. Whatever is not accepted never reaches
    /// the model or the history: `Fallback` answers with its text, and `Stop`
    /// and `Retry` fail the run, as a prompt cannot be produced again.
    ///
    /// A second call replaces the chain of the first. For several guardrails, add
    /// them to one chain.
    pub fn input_guardrails(mut self, guardrails: GuardrailChain) -> Self {
        warn_if_replaced(&self.controls.input_guardrails, "input_guardrails");
        self.controls.input_guardrails = guardrails;
        self
    }

    /// Check each final answer. `Retry` tells the model what was wrong and asks
    /// again, within the guardrail's `max_retries` and `max_iterations`; a
    /// rejection fails the run and stores nothing. Rejected answers are not
    /// stored. See [`RunOutput::guardrail_failures`](super::RunOutput).
    ///
    /// Text that a model writes beside tool calls is not an answer: it is not
    /// checked, and not reported either.
    ///
    /// A second call replaces the chain of the first. For several guardrails, add
    /// them to one chain.
    pub fn output_guardrails(mut self, guardrails: GuardrailChain) -> Self {
        warn_if_replaced(&self.controls.output_guardrails, "output_guardrails");
        self.controls.output_guardrails = guardrails;
        self
    }

    /// Demand answers that are JSON of this schema, from every run. For one run,
    /// and to get a Rust value, see
    /// [`Agent::execute_structured`](super::Agent::execute_structured).
    ///
    /// The content of such a run is the JSON text. It is asked for through the
    /// model's API if that can enforce a schema, else in the instructions of the
    /// request, and checked here in both cases. A wrong answer is sent back with
    /// what is wrong, up to `max_retries` of the
    /// [output guardrails](Self::output_guardrails) (3 without any; both share
    /// them) and within `max_iterations`. Then, or if the answer is cut off, the
    /// run fails with [`Error::InvalidOutput`] and stores nothing.
    ///
    /// Output guardrails and `AfterAgent` hooks see only answers that match. If
    /// one of them changes the answer, it is checked again, and the run fails if
    /// it no longer matches: that includes a guardrail's fallback text.
    ///
    /// `build` refuses a schema with [unsupported keywords](OutputSchema).
    pub fn output_schema(mut self, schema: OutputSchema) -> Self {
        self.output_schema = Some(schema);
        self
    }

    /// Ask for approval before each call of this tool.
    ///
    /// Without an [`approver`](Self::approver) the callback set with
    /// [`register_approval_callback`](crate::display::register_approval_callback)
    /// decides, and without that the call is denied. The name must match
    /// exactly; it may belong to a tool that is added later. `build` refuses an
    /// empty name and patterns such as `delete_*`.
    pub fn require_approval(mut self, tool: impl Into<String>, risk: RiskLevel) -> Self {
        self.controls.approvals.insert(tool.into(), risk);
        self
    }

    /// Who decides about tools that need approval and about hooks and policies
    /// that ask. May be asked about several calls at once; use
    /// `max_parallel_tools(1)` to avoid that.
    ///
    /// Nobody asks it about other tools: name those that need it with
    /// [`require_approval`](Self::require_approval).
    pub fn approver(mut self, approver: impl Approver + 'static) -> Self {
        self.controls.gate = ApprovalGate::new(approver);
        self
    }

    /// Trim what is sent so that it fits the model's context window. Off by
    /// default. The history is not changed.
    ///
    /// The window is `max_tokens`, or that of the agent's model if it is 0.
    /// `build` fails if that model is not known. The config's own `model` is not
    /// used.
    pub fn context_config(mut self, config: ContextConfig) -> Self {
        self.context = Some(config);
        self
    }

    /// The session ID that hooks and approvers see. Default: the agent's ID.
    ///
    /// Without [`session_store`](Self::session_store) this does not persist
    /// turns; pair with [`session_store`](Self::session_store) for automatic
    /// restore and save across runs.
    pub fn session_id(mut self, id: impl Into<String>) -> Self {
        self.session_id = Some(id.into());
        self
    }

    /// Persist conversation turns automatically using `store`.
    ///
    /// On the first run, prior messages for [`session_id`](Self::session_id)
    /// are restored into short-term memory (unless [`with_memory`](Self::with_memory)
    /// was already pre-populated with messages); each completed turn is appended
    /// atomically to the store. Zero overhead when not configured.
    pub fn session_store(mut self, store: Arc<dyn SessionStore>) -> Self {
        self.session_store = Some(store);
        self
    }

    /// Append these skills to the instructions, each with its description and,
    /// if loaded, its own instructions, and enforce their `allowed_tools`
    /// restrictions. A second call replaces the skills and tool allowlist of
    /// the first.
    ///
    /// When no skill sets `allowed_tools` (all are `None`, or `skills` is
    /// empty), all registered tools remain available with zero overhead. When
    /// one or more skills set `allowed_tools`, only tools whose exact name
    /// appears in the union of those lists are advertised to the model or
    /// permitted to run (`Some("")` allows no tools; a skill with `None` does
    /// not widen another skill's restriction).
    ///
    /// `build` fails closed on argument-scoped patterns such as
    /// `Bash(git add:*)` (`Error::Unsupported`) and wildcards such as `read_*`
    /// (`Error::Config`).
    pub fn skills(mut self, skills: &[SkillProperties]) -> Self {
        self.skills = (!skills.is_empty()).then(|| generate_skills_xml(skills));
        let mut allowed: Option<Vec<String>> = None;
        for skill in skills {
            if skill.allowed_tools.is_some() {
                allowed
                    .get_or_insert_with(Vec::new)
                    .extend(skill.get_allowed_tools().into_iter().map(str::to_string));
            }
        }
        self.skill_allowed_tools = allowed;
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
        if self.limits.output == 0 {
            return Err(Error::config("tool_output_limit must be at least 1"));
        }
        if let Some(schema) = &self.output_schema {
            schema.check()?;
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
            let timeouts = [llm.timeout, llm.connect_timeout, llm.stream_idle_timeout];
            if timeouts.iter().any(Duration::is_zero) {
                return Err(Error::config("LLM timeouts must be longer than zero"));
            }
        }
        if self.session_store.is_some()
            && self
                .session_id
                .as_deref()
                .is_some_and(|id| id.trim().is_empty())
        {
            return Err(Error::config("session_id must not be empty"));
        }
        Ok(())
    }

    /// Build the agent
    ///
    /// # Errors
    ///
    /// `Error::Config` for settings that cannot work, such as a blank model, a
    /// temperature outside 0 to 2, a limit of zero, two tools of one name, an
    /// invalid policy rule, or an output schema that cannot be checked; `Error::Unsupported` for memory or context settings
    /// that have no implementation.
    pub fn build(mut self) -> Result<Agent> {
        self.validate()?;
        if self.session_store.is_none()
            && self.controls.has_hooks(crate::hooks::HookEvent::SessionStart)
        {
            tracing::warn!(
                event = %crate::hooks::HookEvent::SessionStart,
                "SessionStart hooks only run when session_store is configured"
            );
        }
        let name: std::borrow::Cow<'static, str> = match self.name {
            Some(name) => std::borrow::Cow::Owned(name),
            None => std::borrow::Cow::Borrowed("agent"),
        };
        let instructions: std::borrow::Cow<'static, str> = match (self.instructions, self.skills) {
            (Some(mut instructions), Some(skills)) => {
                instructions.push_str("\n\n");
                instructions.push_str(&skills);
                std::borrow::Cow::Owned(instructions)
            }
            (None, Some(skills)) => {
                std::borrow::Cow::Owned(format!("You are a helpful AI assistant.\n\n{skills}"))
            }
            (Some(instructions), None) => std::borrow::Cow::Owned(instructions),
            (None, None) => std::borrow::Cow::Borrowed("You are a helpful AI assistant."),
        };

        // Create LLM provider
        let llm = self
            .provider
            .unwrap_or_else(|| provider_for(self.llm_config));

        // Fails on duplicate names and on names that providers reject.
        let mut tools = ToolRegistry::new();
        for tool in self.tools {
            tools.try_register_arc(tool)?;
        }

        for tool in self.controls.approvals.keys().filter(|t| !tools.has(t)) {
            if tool.is_empty() || tool.contains('*') {
                return Err(Error::config(format!(
                    "require_approval needs the exact name of a tool, not {tool:?}"
                )));
            }
            tracing::warn!(%tool, "a tool that needs approval is not registered (yet)");
        }
        if let Some(entries) = self.skill_allowed_tools.take() {
            let mut allowed = HashSet::with_capacity(entries.len());
            for entry in entries {
                if entry.contains('(') || entry.contains(')') {
                    return Err(Error::unsupported(format!(
                        "skill allowed_tools pattern '{entry}' with argument scopes is not \
                         supported; list exact tool names or use PolicyEngine for argument rules"
                    )));
                }
                if entry.contains('*') {
                    return Err(Error::config(format!(
                        "skill allowed_tools wildcard '{entry}' is not supported; \
                         list exact tool names"
                    )));
                }
                allowed.insert(entry);
            }
            for tool in allowed.iter().filter(|t| !tools.has(t)) {
                tracing::warn!(%tool, "a tool in skill allowed_tools is not registered (yet)");
            }
            self.controls.set_allowed_tools(Some(allowed));
        }
        self.controls.add_policies(self.policies)?;
        if let Some(config) = self.context {
            self.controls.set_context(config, llm.model())?;
        }

        let memory = match self.memory {
            Some(memory) => {
                if self.memory_chosen {
                    tracing::warn!(
                        agent = %name,
                        "memory and memory_config have no effect beside with_memory"
                    );
                }
                memory
            }
            None => Memory::try_in_memory(self.memory_config)?,
        };
        if self.session_store.is_some() && !memory.config().use_short_term {
            return Err(Error::config(
                "cannot persist a session when short-term memory is disabled",
            ));
        }

        let id = uuid::Uuid::new_v4().to_string();
        Ok(Agent {
            engine: Arc::new(Engine {
                session_id: self.session_id,
                session: self.session_store.map(SessionLink::new),
                id,
                name,
                instructions,
                llm,
                tools: RwLock::new(tools),
                memory: Arc::new(RwLock::new(memory)),
                config: self.config,
                limits: self.limits,
                controls: self.controls,
                output_schema: self.output_schema.map(Arc::new),
            }),
        })
    }
}

fn warn_if_replaced(earlier: &GuardrailChain, method: &str) {
    if !earlier.is_empty() {
        tracing::warn!("{method} was called before; only the new chain counts");
    }
}

impl Default for AgentBuilder {
    fn default() -> Self {
        Self::new()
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
