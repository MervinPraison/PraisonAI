//! Specialized Agent Types
//!
//! Provides specialized agent types matching Python SDK:
//! - ContextAgent, create_context_agent
//! - PlanningAgent
//! - FastContext
//! - AutoAgents, AutoRagAgent, AutoRagConfig
//! - TraceSink, TraceSinkProtocol, ContextTraceSink

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use serde::{de::DeserializeOwned, Deserialize, Serialize};

use crate::agents::text::{self, unusable};
use crate::embedding::EmbeddingAgent;
use crate::error::{Error, Result};
use crate::knowledge::{ChunkingConfig, Knowledge, RetrieverProtocol};
use crate::llm::LlmProvider;
use crate::rag::{RAGConfig, RAGResult, RAG};
use crate::sync;

// =============================================================================
// Context Agent
// =============================================================================

/// Context agent configuration
#[derive(Debug, Clone)]
pub struct ContextAgentConfig {
    /// Maximum context tokens, by the estimate of [`crate::context`]
    pub max_tokens: Option<usize>,
    /// Context strategy
    pub strategy: ContextStrategy,
    /// Include entries with the role `system`
    pub include_system: bool,
    /// Include entries with the role `tool`
    pub include_tools: bool,
}

impl Default for ContextAgentConfig {
    fn default() -> Self {
        Self {
            max_tokens: None,
            strategy: ContextStrategy::default(),
            include_system: true,
            include_tools: true,
        }
    }
}

/// Context strategy
///
/// Only `Recent` is implemented. [`ContextAgent::new`] logs a warning on other
/// strategies and falls back to `Recent`; [`ContextAgent::try_new`] and
/// [`ContextAgent::try_get_context`] return [`Error::Unsupported`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ContextStrategy {
    /// Keep most recent messages
    #[default]
    Recent,
    /// Summarize older messages (unsupported; use `Recent`)
    Summarize,
    /// Use semantic similarity (unsupported; use `Recent`)
    Semantic,
    /// Custom strategy (unsupported; use `Recent`)
    Custom,
}

fn unsupported_context_strategy(strategy: ContextStrategy) -> Option<String> {
    match strategy {
        ContextStrategy::Recent => None,
        ContextStrategy::Summarize | ContextStrategy::Semantic | ContextStrategy::Custom => {
            Some(format!(
                "ContextStrategy::{strategy:?}; only ContextStrategy::Recent is implemented"
            ))
        }
    }
}

/// Keeps the last 100 entries of a conversation.
///
/// To fit an agent's messages into a model's window, use
/// [`crate::context::fit`], which also keeps tool calls with their results.
#[derive(Debug, Clone)]
pub struct ContextAgent {
    /// Configuration
    pub config: ContextAgentConfig,
    /// Context window
    context: VecDeque<ContextEntry>,
    /// Maximum entries
    max_entries: usize,
}

/// Context entry
#[derive(Debug, Clone)]
pub struct ContextEntry {
    /// Entry role
    pub role: String,
    /// Entry content
    pub content: String,
    /// Entry timestamp
    pub timestamp: std::time::SystemTime,
    /// Entry metadata
    pub metadata: HashMap<String, serde_json::Value>,
}

impl Default for ContextAgent {
    fn default() -> Self {
        Self::new(ContextAgentConfig::default())
    }
}

impl ContextAgent {
    /// Create a new context agent.
    ///
    /// Only [`ContextStrategy::Recent`] is implemented; other strategies log a
    /// warning and fall back to `Recent`. Use [`try_new`](Self::try_new) to
    /// fail fast instead.
    pub fn new(config: ContextAgentConfig) -> Self {
        if let Some(problem) = unsupported_context_strategy(config.strategy) {
            tracing::warn!("falling back to ContextStrategy::Recent: {problem}");
        }
        Self {
            config,
            context: VecDeque::new(),
            max_entries: 100,
        }
    }

    /// Create a new context agent with strict strategy validation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if `config.strategy` is not
    /// [`ContextStrategy::Recent`].
    pub fn try_new(config: ContextAgentConfig) -> Result<Self> {
        if let Some(problem) = unsupported_context_strategy(config.strategy) {
            return Err(Error::unsupported(problem));
        }
        Ok(Self::new(config))
    }

    /// Add an entry to context
    pub fn add(&mut self, role: impl Into<String>, content: impl Into<String>) {
        let entry = ContextEntry {
            role: role.into(),
            content: content.into(),
            timestamp: std::time::SystemTime::now(),
            metadata: HashMap::new(),
        };
        self.context.push_back(entry);

        // Trim if exceeds max
        if self.context.len() > self.max_entries {
            self.context.pop_front();
        }
    }

    /// The newest entries that fit in `max_tokens`, oldest first.
    ///
    /// Always applies [`ContextStrategy::Recent`]. Use
    /// [`try_get_context`](Self::try_get_context) to fail if `config.strategy`
    /// is unsupported.
    pub fn get_context(&self) -> Vec<&ContextEntry> {
        let mut left = self.config.max_tokens.unwrap_or(usize::MAX);
        let fits = |entry: &&ContextEntry| {
            let tokens = crate::context::estimate_tokens_heuristic(&entry.content);
            left.checked_sub(tokens).map(|rest| left = rest).is_some()
        };
        let mut kept: Vec<_> = self
            .context
            .iter()
            .rev()
            .filter(|entry| match entry.role.as_str() {
                "system" => self.config.include_system,
                "tool" => self.config.include_tools,
                _ => true,
            })
            .take_while(fits)
            .collect();
        kept.reverse();
        kept
    }

    /// Like [`get_context`](Self::get_context), validating that
    /// `config.strategy` is supported.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if `config.strategy` is not
    /// [`ContextStrategy::Recent`].
    pub fn try_get_context(&self) -> Result<Vec<&ContextEntry>> {
        if let Some(problem) = unsupported_context_strategy(self.config.strategy) {
            return Err(Error::unsupported(problem));
        }
        Ok(self.get_context())
    }

    /// Clear context
    pub fn clear(&mut self) {
        self.context.clear();
    }

    /// Get context length
    pub fn len(&self) -> usize {
        self.context.len()
    }

    /// Check if context is empty
    pub fn is_empty(&self) -> bool {
        self.context.is_empty()
    }
}

/// Create a context agent with default configuration
pub fn create_context_agent() -> ContextAgent {
    ContextAgent::default()
}

/// Create a context agent with custom configuration
pub fn create_context_agent_with_config(config: ContextAgentConfig) -> ContextAgent {
    ContextAgent::new(config)
}

/// Ask a model for a JSON value of type `T`.
async fn ask_json<T: DeserializeOwned>(
    llm: &dyn LlmProvider,
    instructions: String,
    task: &str,
) -> Result<T> {
    if task.trim().is_empty() {
        return Err(Error::config("the task is empty"));
    }
    let answer = text::ask(llm, instructions, task).await?;
    super::parse_utils::extract_json(&answer)
        .ok_or_else(|| unusable("the model answered without JSON"))
        .and_then(|found| {
            serde_json::from_str(found)
                .map_err(|e| unusable(format!("the model's JSON has the wrong form: {e}")))
        })
}

// =============================================================================
// Planning Agent
// =============================================================================

/// Planning agent configuration
#[derive(Debug, Clone, Default)]
pub struct PlanningAgentConfig {
    /// Maximum planning steps. 0 means no limit.
    pub max_steps: usize,
    /// Enable reasoning. Has no effect: set it on the provider.
    pub reasoning: bool,
    /// Planning LLM model. The provider given to `create_plan_with` decides
    /// which model is used, so create it with this name.
    pub llm: Option<String>,
}

/// Planning step
#[derive(Debug, Clone)]
pub struct PlanningStep {
    /// Step number
    pub step: usize,
    /// Step description
    pub description: String,
    /// Step status
    pub status: PlanningStepStatus,
    /// Step result
    pub result: Option<String>,
}

/// Planning step status
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlanningStepStatus {
    #[default]
    Pending,
    InProgress,
    Completed,
    Failed,
    Skipped,
}

/// Planning agent for multi-step task planning
#[derive(Debug, Clone)]
pub struct PlanningAgent {
    /// Configuration
    pub config: PlanningAgentConfig,
    /// Current plan
    plan: Vec<PlanningStep>,
    /// Current step index
    current_step: usize,
}

impl Default for PlanningAgent {
    fn default() -> Self {
        Self::new(PlanningAgentConfig {
            max_steps: 10,
            reasoning: true,
            llm: None,
        })
    }
}

impl PlanningAgent {
    /// Create a new planning agent
    pub fn new(config: PlanningAgentConfig) -> Self {
        Self {
            config,
            plan: Vec::new(),
            current_step: 0,
        }
    }

    /// Start a plan whose only step is the task itself.
    ///
    /// No model is asked, so nothing is planned. To split the task into steps
    /// use [`create_plan_with`](Self::create_plan_with), or
    /// [`add_step`](Self::add_step) for steps of your own.
    pub fn create_plan(&mut self, task: &str) -> Vec<PlanningStep> {
        self.set_plan([format!("Execute task: {task}")])
    }

    /// Let a model split a task into steps, replacing the current plan.
    ///
    /// # Errors
    ///
    /// Fails if the call fails, or the answer is not a list of 1 to `max_steps`
    /// steps. The current plan is then kept.
    pub async fn create_plan_with(
        &mut self,
        task: &str,
        llm: &dyn LlmProvider,
    ) -> Result<Vec<PlanningStep>> {
        let limit = match self.config.max_steps {
            0 => usize::MAX,
            max => max,
        };
        let at_most = match self.config.max_steps {
            0 => String::new(),
            max => format!(" Use at most {max} steps."),
        };
        let steps: Vec<String> = ask_json(
            llm,
            format!(
                "Split the user's task into the steps needed to complete it, in order.{at_most} \
                 Answer only with a JSON array of strings, one per step."
            ),
            task,
        )
        .await?;
        if steps.is_empty() || steps.len() > limit || steps.iter().any(|s| s.trim().is_empty()) {
            let count = steps.len();
            return Err(unusable(format!("the model gave an unusable plan of {count} steps")));
        }
        Ok(self.set_plan(steps))
    }

    fn set_plan(&mut self, steps: impl IntoIterator<Item = String>) -> Vec<PlanningStep> {
        self.plan.clear();
        self.current_step = 0;
        for step in steps {
            self.add_step(step);
        }
        self.plan.clone()
    }

    /// Add a step to the plan
    pub fn add_step(&mut self, description: impl Into<String>) {
        let step_num = self.plan.len() + 1;
        self.plan.push(PlanningStep {
            step: step_num,
            description: description.into(),
            status: PlanningStepStatus::Pending,
            result: None,
        });
    }

    /// Get current step
    pub fn current(&self) -> Option<&PlanningStep> {
        self.plan.get(self.current_step)
    }

    /// Mark current step as complete
    pub fn complete_step(&mut self, result: Option<String>) {
        if let Some(step) = self.plan.get_mut(self.current_step) {
            step.status = PlanningStepStatus::Completed;
            step.result = result;
            self.current_step += 1;
        }
    }

    /// Mark current step as failed
    pub fn fail_step(&mut self, error: impl Into<String>) {
        if let Some(step) = self.plan.get_mut(self.current_step) {
            step.status = PlanningStepStatus::Failed;
            step.result = Some(error.into());
        }
    }

    /// Get all steps
    pub fn steps(&self) -> &[PlanningStep] {
        &self.plan
    }

    /// Check if plan is complete
    pub fn is_complete(&self) -> bool {
        self.current_step >= self.plan.len()
    }

    /// Get progress percentage
    pub fn progress(&self) -> f32 {
        if self.plan.is_empty() {
            return 100.0;
        }
        (self.current_step as f32 / self.plan.len() as f32) * 100.0
    }
}

// =============================================================================
// Fast Context
// =============================================================================

/// Fast context for efficient context management
#[derive(Debug, Clone, Default)]
pub struct FastContext {
    /// Context entries
    entries: Vec<String>,
    /// Maximum size in characters
    max_size: usize,
    /// Current size
    current_size: usize,
}

impl FastContext {
    /// Create a new fast context
    pub fn new(max_size: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_size,
            current_size: 0,
        }
    }

    /// Add content to context, dropping the oldest entries to make room.
    ///
    /// The newest entry is always kept whole, even when it alone is larger than
    /// the maximum size.
    pub fn add(&mut self, content: impl Into<String>) {
        let content = content.into();
        let content_len = content.chars().count();

        // Drop the oldest prefix in one O(n) drain instead of O(n^2) remove(0) shifts.
        let mut evict = 0;
        while evict < self.entries.len() && self.current_size + content_len > self.max_size {
            self.current_size -= self.entries[evict].chars().count();
            evict += 1;
        }
        if evict > 0 {
            self.entries.drain(..evict);
        }

        self.entries.push(content);
        self.current_size += content_len;
    }

    /// Get all context
    pub fn get(&self) -> &[String] {
        &self.entries
    }

    /// Get context as single string
    pub fn as_string(&self) -> String {
        self.entries.join("\n")
    }

    /// Clear context
    pub fn clear(&mut self) {
        self.entries.clear();
        self.current_size = 0;
    }

    /// Get current size
    pub fn size(&self) -> usize {
        self.current_size
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// =============================================================================
// Auto Agents
// =============================================================================

/// Auto agents configuration
#[derive(Debug, Clone, Default)]
pub struct AutoAgentsConfig {
    /// Task description, for your own use: `generate_with` takes the task
    pub task: String,
    /// Number of agents to create. The model decides if it is not set.
    pub num_agents: Option<usize>,
    /// LLM model for generation. The provider given to `generate_with` decides
    /// which model is used, so create it with this name.
    pub llm: Option<String>,
    /// Verbose output
    pub verbose: bool,
}

/// Auto agents for automatic agent generation
#[derive(Debug, Clone)]
pub struct AutoAgents {
    /// Configuration
    pub config: AutoAgentsConfig,
    /// Generated agent configs
    agents: Vec<AutoAgentSpec>,
}

/// Auto-generated agent specification
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoAgentSpec {
    /// Agent name
    pub name: String,
    /// Agent role
    pub role: String,
    /// Agent goal
    pub goal: String,
    /// Agent backstory
    pub backstory: Option<String>,
    /// Agent tools: names that the model suggests, which may not exist
    #[serde(default)]
    pub tools: Vec<String>,
}

impl AutoAgents {
    /// Create new auto agents
    pub fn new(config: AutoAgentsConfig) -> Self {
        Self {
            config,
            agents: Vec::new(),
        }
    }

    /// Set up one general assistant for the task.
    ///
    /// No model is asked. For agents made for the task, use
    /// [`generate_with`](Self::generate_with).
    pub fn generate(&mut self, task: &str) -> &[AutoAgentSpec] {
        self.agents = vec![AutoAgentSpec {
            name: "Assistant".to_string(),
            role: "General Assistant".to_string(),
            goal: format!("Complete the task: {}", task),
            backstory: None,
            tools: Vec::new(),
        }];
        &self.agents
    }

    /// Let a model design the agents for a task.
    ///
    /// # Errors
    ///
    /// Fails if the call fails, or the answer is not a list of agents with
    /// different names, `num_agents` of them if that is set. The agents from
    /// before are then kept.
    pub async fn generate_with(
        &mut self,
        task: &str,
        llm: &dyn LlmProvider,
    ) -> Result<&[AutoAgentSpec]> {
        let number = match self.config.num_agents {
            Some(n) => format!("exactly {n}"),
            None => "as few as useful".to_string(),
        };
        let agents: Vec<AutoAgentSpec> = ask_json(
            llm,
            format!(
                "Design a team of AI agents for the user's task: {number}. Answer only with a \
                 JSON array of objects with the keys \"name\", \"role\", \"goal\", \
                 \"backstory\" (text) and \"tools\" (array of tool names)."
            ),
            task,
        )
        .await?;
        let names: HashSet<&str> = agents.iter().map(|agent| agent.name.trim()).collect();
        let wanted = self.config.num_agents.unwrap_or(agents.len());
        if agents.is_empty()
            || agents.len() != wanted
            || names.len() != agents.len()
            || names.contains("")
        {
            let names: Vec<_> = agents.iter().map(|agent| &agent.name).collect();
            return Err(unusable(format!("the model gave an unusable team: {names:?}")));
        }
        self.agents = agents;
        Ok(&self.agents)
    }

    /// Get generated agents
    pub fn agents(&self) -> &[AutoAgentSpec] {
        &self.agents
    }
}

// =============================================================================
// Auto RAG Agent
// =============================================================================

/// Auto RAG configuration
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct AutoRagConfig {
    /// Enable AutoRAG. For the caller to check; the agent itself ignores it.
    #[serde(default)]
    pub enabled: bool,
    /// Chunk size for documents
    pub chunk_size: Option<usize>,
    /// Chunk overlap
    pub chunk_overlap: Option<usize>,
    /// Embedding model, for search by meaning. Without one, search is by keyword.
    pub embedding_model: Option<String>,
    /// Vector store backend. Only `memory` is built in.
    pub vector_store: Option<String>,
    /// Number of results to retrieve (default 5)
    pub top_k: Option<usize>,
}

/// Retrieval over a set of text files, on [`Knowledge`] and [`RAG`].
#[derive(Debug, Clone)]
pub struct AutoRagAgent {
    /// Configuration
    pub config: AutoRagConfig,
    /// Document sources
    sources: Vec<String>,
    /// The indexed sources
    knowledge: Option<Arc<Knowledge>>,
}

impl AutoRagAgent {
    /// Create a new AutoRAG agent
    pub fn new(config: AutoRagConfig) -> Self {
        Self {
            config,
            sources: Vec::new(),
            knowledge: None,
        }
    }

    /// Add a document source: the path of a UTF-8 text file
    pub fn add_source(&mut self, source: impl Into<String>) {
        self.add_sources([source]);
    }

    /// Add multiple sources
    pub fn add_sources(&mut self, sources: impl IntoIterator<Item = impl Into<String>>) {
        self.sources.extend(sources.into_iter().map(Into::into));
        self.knowledge = None;
    }

    /// Like [`aindex`](Self::aindex), waiting for the result.
    ///
    /// With an `embedding_model` this is an error inside an async runtime.
    pub fn index(&mut self) -> std::result::Result<(), String> {
        let indexed = if self.config.embedding_model.is_some() {
            crate::blocking::block_on("AutoRagAgent::aindex", self.aindex())
        } else {
            self.empty_knowledge()
                .and_then(|knowledge| add_files(knowledge, &self.sources))
                .map(|knowledge| self.knowledge = Some(Arc::new(knowledge)))
        };
        indexed.map_err(|e| e.to_string())
    }

    /// Read all sources, and embed them if there is an `embedding_model`.
    /// Needs a tokio runtime, whose other tasks go on while files are read.
    ///
    /// # Errors
    ///
    /// Fails if a source cannot be read, naming it, and nothing is indexed then.
    pub async fn aindex(&mut self) -> Result<()> {
        let (knowledge, sources) = (self.empty_knowledge()?, self.sources.clone());
        let mut knowledge = tokio::task::spawn_blocking(move || add_files(knowledge, &sources))
            .await
            .map_err(|e| Error::io(format!("reading the sources stopped: {e}")))??;
        if self.config.embedding_model.is_some() {
            knowledge.index().await?;
        }
        self.knowledge = Some(Arc::new(knowledge));
        Ok(())
    }

    /// Forget the index, and set up a new one without documents.
    fn empty_knowledge(&mut self) -> Result<Knowledge> {
        self.knowledge = None;
        if self.sources.is_empty() {
            return Err(Error::config("there are no sources to index"));
        }
        match self.config.vector_store.as_deref() {
            None | Some("memory" | "in_memory") => {}
            Some(other) => {
                return Err(Error::unsupported(format!(
                    "the vector store {other:?}; implement VectorStoreProtocol and give it to \
                     KnowledgeBuilder::vector_store"
                )))
            }
        }
        let mut chunking = ChunkingConfig::default();
        if let Some(size) = self.config.chunk_size {
            chunking.chunk_size = size;
            // The default overlap can be more than a small chunk.
            chunking.chunk_overlap = chunking.chunk_overlap.min(size / 5);
        }
        if let Some(overlap) = self.config.chunk_overlap {
            chunking.chunk_overlap = overlap;
        }
        let mut builder = Knowledge::new().chunking(chunking);
        if let Some(model) = &self.config.embedding_model {
            let embedder = EmbeddingAgent::new().model(model).build()?;
            builder = builder.embedding_provider(Arc::new(embedder));
        }
        builder.build()
    }

    /// Like [`aquery`](Self::aquery), waiting for the result.
    ///
    /// With an `embedding_model` this is an error inside an async runtime.
    pub fn query(&self, query: &str) -> std::result::Result<Vec<String>, String> {
        let calls_api = self.config.embedding_model.is_some();
        wait(calls_api, "AutoRagAgent::aquery", self.aquery(query)).map_err(|e| e.to_string())
    }

    /// The passages of the sources that match best, at most `top_k`
    pub async fn aquery(&self, query: &str) -> Result<Vec<String>> {
        let found = self.indexed()?.retrieve(query, self.top_k()).await?;
        Ok(found.items.into_iter().map(|item| item.text).collect())
    }

    /// Let a model answer a question from the sources, with citations.
    /// See [`RAG::aquery`].
    pub async fn answer(&self, question: &str, llm: &dyn LlmProvider) -> Result<RAGResult> {
        let rag = RAG::new().config(RAGConfig::new().top_k(self.top_k())).build()?;
        rag.aquery(question, self.indexed()?, llm).await
    }

    fn top_k(&self) -> usize {
        self.config.top_k.unwrap_or(5)
    }

    fn indexed(&self) -> Result<&Knowledge> {
        self.knowledge
            .as_deref()
            .ok_or_else(|| Error::config("Documents not indexed. Call index() first."))
    }

    /// Check if indexed
    pub fn is_indexed(&self) -> bool {
        self.knowledge.is_some()
    }

    /// Get sources
    pub fn sources(&self) -> &[String] {
        &self.sources
    }
}

/// Read files into `knowledge`. This blocks the thread.
fn add_files(mut knowledge: Knowledge, sources: &[String]) -> Result<Knowledge> {
    for source in sources {
        knowledge.add_file(source)?;
    }
    Ok(knowledge)
}

/// Wait for a future. Only one that calls an API needs a runtime; the others
/// never wait for anything, so they are fine inside one too.
fn wait<T>(
    calls_api: bool,
    instead: &str,
    future: impl std::future::Future<Output = Result<T>>,
) -> Result<T> {
    if calls_api {
        crate::blocking::block_on(instead, future)
    } else {
        let ready = futures::FutureExt::now_or_never(future);
        ready.unwrap_or_else(|| Err(Error::unsupported(format!("waiting here; await {instead}"))))
    }
}

// =============================================================================
// Trace Sink
// =============================================================================

/// Trace sink protocol trait
pub trait TraceSinkProtocol: Send + Sync {
    /// Write a trace event
    fn write(&self, event: &TraceEvent);
    
    /// Flush pending events
    fn flush(&self);
    
    /// Close the sink
    fn close(&self);
}

/// Trace event
#[derive(Debug, Clone)]
pub struct TraceEvent {
    /// Event type
    pub event_type: String,
    /// Event timestamp
    pub timestamp: std::time::SystemTime,
    /// Event data
    pub data: HashMap<String, serde_json::Value>,
    /// Trace ID
    pub trace_id: Option<String>,
    /// Span ID
    pub span_id: Option<String>,
    /// Parent span ID
    pub parent_span_id: Option<String>,
}

impl TraceEvent {
    /// Create a new trace event
    pub fn new(event_type: impl Into<String>) -> Self {
        Self {
            event_type: event_type.into(),
            timestamp: std::time::SystemTime::now(),
            data: HashMap::new(),
            trace_id: None,
            span_id: None,
            parent_span_id: None,
        }
    }

    /// Set trace ID
    pub fn trace_id(mut self, id: impl Into<String>) -> Self {
        self.trace_id = Some(id.into());
        self
    }

    /// Set span ID
    pub fn span_id(mut self, id: impl Into<String>) -> Self {
        self.span_id = Some(id.into());
        self
    }

    /// Add data
    pub fn data(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.data.insert(key.into(), value);
        self
    }
}

/// Context trace sink for collecting traces
#[derive(Debug)]
pub struct ContextTraceSink {
    /// Collected events
    events: std::sync::RwLock<Vec<TraceEvent>>,
    /// Maximum events to keep
    max_events: usize,
}

impl Default for ContextTraceSink {
    fn default() -> Self {
        Self::new(1000)
    }
}

impl ContextTraceSink {
    /// Create a new context trace sink
    pub fn new(max_events: usize) -> Self {
        Self {
            events: std::sync::RwLock::new(Vec::new()),
            max_events,
        }
    }

    /// Get all events
    pub fn events(&self) -> Vec<TraceEvent> {
        sync::read(&self.events).clone()
    }

    /// Clear events
    pub fn clear(&self) {
        sync::write(&self.events).clear();
    }
}

impl TraceSinkProtocol for ContextTraceSink {
    fn write(&self, event: &TraceEvent) {
        let mut events = sync::write(&self.events);
        events.push(event.clone());
        let excess = events.len().saturating_sub(self.max_events);
        events.drain(..excess);
    }

    fn flush(&self) {
        // No-op for in-memory sink
    }

    fn close(&self) {
        // No-op for in-memory sink
    }
}

/// Type alias for TraceSink
pub type TraceSink = Arc<dyn TraceSinkProtocol>;

// =============================================================================
// Memory Backend
// =============================================================================

/// Memory backend types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryBackend {
    /// In-memory storage
    #[default]
    InMemory,
    /// SQLite storage
    Sqlite,
    /// PostgreSQL storage
    Postgres,
    /// Redis storage
    Redis,
    /// ChromaDB storage
    Chroma,
    /// Custom backend
    Custom,
}

impl std::fmt::Display for MemoryBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InMemory => write!(f, "in_memory"),
            Self::Sqlite => write!(f, "sqlite"),
            Self::Postgres => write!(f, "postgres"),
            Self::Redis => write!(f, "redis"),
            Self::Chroma => write!(f, "chroma"),
            Self::Custom => write!(f, "custom"),
        }
    }
}

impl std::str::FromStr for MemoryBackend {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "in_memory" | "inmemory" | "memory" => Ok(Self::InMemory),
            "sqlite" => Ok(Self::Sqlite),
            "postgres" | "postgresql" => Ok(Self::Postgres),
            "redis" => Ok(Self::Redis),
            "chroma" | "chromadb" => Ok(Self::Chroma),
            "custom" => Ok(Self::Custom),
            _ => Err(format!("Unknown memory backend: {}", s)),
        }
    }
}

// =============================================================================
// Tools Type Alias
// =============================================================================

/// Tools type alias (for compatibility with Python SDK naming)
pub type Tools = crate::tools::ToolRegistry;

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_context_agent() {
        let mut agent = create_context_agent();
        assert!(agent.is_empty());

        agent.add("user", "Hello");
        agent.add("assistant", "Hi there!");

        assert_eq!(agent.len(), 2);
        assert!(!agent.is_empty());

        let context = agent.get_context();
        assert_eq!(context.len(), 2);
    }

    #[test]
    fn test_planning_agent() {
        let mut agent = PlanningAgent::default();
        
        agent.create_plan("Test task");
        assert!(!agent.is_complete());
        assert_eq!(agent.progress(), 0.0);

        agent.complete_step(Some("Done".to_string()));
        assert!(agent.is_complete());
        assert_eq!(agent.progress(), 100.0);
    }

    #[test]
    fn test_fast_context() {
        let mut ctx = FastContext::new(100);
        assert!(ctx.is_empty());

        ctx.add("Hello");
        ctx.add("World");

        assert!(!ctx.is_empty());
        assert_eq!(ctx.get().len(), 2);
        assert_eq!(ctx.as_string(), "Hello\nWorld");
    }

    #[test]
    fn test_auto_rag_agent() {
        let config = AutoRagConfig {
            enabled: true,
            chunk_size: Some(500),
            ..Default::default()
        };

        let mut agent = AutoRagAgent::new(config);
        agent.add_source("doc1.pdf");
        agent.add_source("doc2.txt");

        assert_eq!(agent.sources().len(), 2);
        assert!(!agent.is_indexed());

        // Neither file exists.
        assert!(agent.index().unwrap_err().contains("doc1.pdf"));
        assert!(!agent.is_indexed());
        assert!(agent.query("x").unwrap_err().contains("not indexed"));
    }

    /// The executor of `futures` panics when one runs inside another.
    #[test]
    fn auto_rag_sync_calls_work_inside_any_executor() {
        let dir = crate::fsutil::TempDir::new();
        let mut agent = AutoRagAgent::new(AutoRagConfig::default());
        agent.add_source(dir.write("a.txt", "The ferry leaves at nine.").display().to_string());
        futures::executor::block_on(async {
            agent.index().unwrap();
            assert_eq!(agent.query("ferry").unwrap().len(), 1);
        });
    }

    /// The only thread for blocking work is busy until another task runs, so
    /// this ends only if `aindex` reads there and lets that task run.
    #[test]
    fn auto_rag_reads_files_without_stopping_other_tasks() {
        let dir = crate::fsutil::TempDir::new();
        let mut agent = AutoRagAgent::new(AutoRagConfig::default());
        agent.add_source(dir.write("a.txt", "The ferry leaves at nine.").display().to_string());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let (free, busy) = std::sync::mpsc::channel::<()>();
            tokio::task::spawn_blocking(move || busy.recv());
            let other = tokio::spawn(async move { free.send(()) });
            agent.aindex().await.unwrap();
            assert!(other.is_finished(), "aindex kept the thread to itself");
            assert_eq!(agent.aquery("ferry").await.unwrap().len(), 1);
        });
    }

    #[tokio::test]
    async fn auto_rag_answers_with_a_model() {
        let dir = crate::fsutil::TempDir::new();
        let mut agent = AutoRagAgent::new(AutoRagConfig {
            chunk_size: Some(60),
            ..Default::default()
        });
        agent.add_source(dir.write("a.txt", "The ferry leaves at nine.").display().to_string());
        // Keyword search needs no API, so the sync calls work in a runtime.
        agent.index().unwrap();
        assert_eq!(agent.query("ferry").unwrap().len(), 1);
        let mock = crate::MockLlmProvider::with_response("At nine [1].");
        let result = agent.answer("When does the ferry leave?", &mock).await.unwrap();
        assert_eq!(result.answer, "At nine [1].");
        assert_eq!(result.citation_count(), 1);

        agent.config.vector_store = Some("pinecone".to_string());
        assert!(matches!(agent.aindex().await, Err(Error::Unsupported(_))));
        agent.config.vector_store = None;
        agent.config.embedding_model = Some("m".to_string());
        assert!(agent.index().unwrap_err().contains("aindex"));
    }

    #[tokio::test]
    async fn a_model_makes_the_plan() {
        let mock = crate::MockLlmProvider::new();
        let mut agent = PlanningAgent::default();
        mock.add_response("```json\n[\"Find sources\", \"Write\"]\n```");
        let plan = agent.create_plan_with("Report", &mock).await.unwrap();
        assert_eq!(plan[1].description, "Write");
        assert_eq!(plan[1].step, 2);
        // Unusable answers are errors, and the plan stays.
        agent.config.max_steps = 1;
        for answer in ["Sure!", "[]", "[\"\"]", "{\"steps\": 1}", "[\"a\", \"b\"]"] {
            mock.add_response(answer);
            let error = agent.create_plan_with("Report", &mock).await.unwrap_err();
            let kind = error.llm_failure().map(|f| f.kind);
            assert_eq!(kind, Some(crate::LlmErrorKind::InvalidResponse), "{answer}");
        }
        assert_eq!(agent.steps().len(), 2);
    }

    #[tokio::test]
    async fn a_model_designs_the_agents() {
        let mock = crate::MockLlmProvider::new();
        let mut team = AutoAgents::new(AutoAgentsConfig {
            num_agents: Some(2),
            ..Default::default()
        });
        let ann = r#"{"name": "Ann", "role": "r", "goal": "g", "tools": ["search"]}"#;
        let bob = r#"{"name": "Bob", "role": "r", "goal": "g", "backstory": null}"#;
        mock.add_response(format!("[{ann}, {bob}]"));
        assert_eq!(team.generate_with("t", &mock).await.unwrap()[0].tools, ["search"]);
        for answer in [format!("[{ann}]"), format!("[{ann}, {ann}]"), "[]".to_string()] {
            mock.add_response(answer);
            assert!(team.generate_with("t", &mock).await.is_err());
        }
        assert_eq!(team.agents().len(), 2);
    }

    #[test]
    fn context_flags_and_character_sizes_count() {
        let mut agent = create_context_agent_with_config(ContextAgentConfig {
            include_system: false,
            ..Default::default()
        });
        agent.add("system", "s");
        agent.add("user", "u");
        assert_eq!(agent.get_context().len(), 1);

        let mut fast = FastContext::new(4);
        fast.add("éé");
        fast.add("éé");
        assert_eq!((fast.get().len(), fast.size()), (2, 4));
    }

    #[test]
    fn test_trace_event() {
        let event = TraceEvent::new("test_event")
            .trace_id("trace-123")
            .span_id("span-456")
            .data("key", serde_json::json!("value"));

        assert_eq!(event.event_type, "test_event");
        assert_eq!(event.trace_id, Some("trace-123".to_string()));
        assert_eq!(event.span_id, Some("span-456".to_string()));
    }

    #[test]
    fn test_context_trace_sink() {
        let sink = ContextTraceSink::new(10);
        
        let event = TraceEvent::new("test");
        sink.write(&event);

        let events = sink.events();
        assert_eq!(events.len(), 1);

        sink.clear();
        assert!(sink.events().is_empty());
    }

    #[test]
    fn test_memory_backend_parse() {
        assert_eq!("sqlite".parse::<MemoryBackend>().unwrap(), MemoryBackend::Sqlite);
        assert_eq!("postgres".parse::<MemoryBackend>().unwrap(), MemoryBackend::Postgres);
        assert_eq!("redis".parse::<MemoryBackend>().unwrap(), MemoryBackend::Redis);
    }

    #[test]
    fn context_agent_try_methods_reject_unsupported_strategies() {
        let mut recent = ContextAgent::try_new(ContextAgentConfig::default()).unwrap();
        recent.add("user", "hello");
        assert_eq!(recent.try_get_context().unwrap().len(), 1);

        for strategy in [
            ContextStrategy::Summarize,
            ContextStrategy::Semantic,
            ContextStrategy::Custom,
        ] {
            let config = ContextAgentConfig {
                strategy,
                ..Default::default()
            };
            assert!(
                matches!(ContextAgent::try_new(config.clone()), Err(Error::Unsupported(_))),
                "{strategy:?}"
            );

            // `new` remains backward-compatible while `try_get_context` fails fast.
            let mut legacy = ContextAgent::new(config);
            legacy.add("user", "hello");
            assert_eq!(legacy.get_context().len(), 1);
            assert!(
                matches!(legacy.try_get_context(), Err(Error::Unsupported(_))),
                "{strategy:?}"
            );
        }
    }
}
