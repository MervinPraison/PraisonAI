//! Agent module for PraisonAI
//!
//! This module provides the core Agent struct and builder pattern.
//! Agents are the primary execution unit in PraisonAI.
//!
//! # Example
//!
//! ```rust,no_run
//! use praisonai::Agent;
//!
//! # async fn demo() -> praisonai::Result<()> {
//! let agent = Agent::new()
//!     .name("assistant")
//!     .instructions("You are a helpful assistant")
//!     .build()?;
//!
//! let response = agent.chat("Hello!").await?;
//! # Ok(())
//! # }
//! ```

mod builder;
mod events;
mod run;
#[cfg(test)]
mod tests;

pub use builder::{AgentBuilder, AgentConfig};
pub use events::{AgentEvent, AgentEventStream, RunOutput, ToolCallRecord};

use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::error::Result;
use crate::llm::{LlmProvider, Message};
use crate::memory::Memory;
use crate::tools::{Tool, ToolRegistry};

use events::Emitter;
use run::{Engine, ToolLimits};

/// The core Agent struct
///
/// Agents are the primary execution unit in PraisonAI. They combine:
/// - LLM provider for generating responses
/// - Tools for performing actions
/// - Memory for conversation history
/// - Instructions for behavior
pub struct Agent {
    /// Unique agent ID
    id: String,
    /// Agent name
    name: String,
    /// Everything a run needs, shared with the runs in progress
    engine: Arc<Engine>,
}

impl Agent {
    /// Create a new agent builder
    #[allow(clippy::new_ret_no_self)]
    pub fn new() -> AgentBuilder {
        AgentBuilder::new()
    }

    /// Create an agent with minimal config
    pub fn simple(instructions: impl Into<String>) -> Result<Self> {
        AgentBuilder::new().instructions(instructions).build()
    }

    /// Get the agent ID
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Get the agent name
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Get the instructions
    pub fn instructions(&self) -> &str {
        &self.engine.instructions
    }

    /// Get the LLM model name
    pub fn model(&self) -> &str {
        self.engine.llm.model()
    }

    /// Chat with the agent (main entry point)
    ///
    /// Runs the full loop including tool calls and returns the answer text. Use
    /// [`execute`](Self::execute) to also learn whether the answer was cut off,
    /// what it cost and which tools ran.
    pub async fn chat(&self, prompt: &str) -> Result<String> {
        Ok(self.execute(prompt).await?.content)
    }

    /// Run a prompt and return everything the run produced.
    ///
    /// The conversation history is only changed by a run that succeeds, and
    /// then by the whole turn, tool calls and results included. Dropping the
    /// future cancels the run and the tools it started. Runs on one agent may
    /// overlap: each sees the history as it was when that run started.
    ///
    /// Problems with a tool call (unknown tool, unusable arguments, an error, a
    /// timeout, a panic) are reported to the model, which can then correct
    /// itself. A panic can only be caught where panics unwind: a binary built
    /// with `panic = "abort"`, like this workspace's release profile, ends.
    ///
    /// # Errors
    ///
    /// [`Error::MaxIterations`](crate::Error::MaxIterations), which holds what
    /// was done so far, if the model keeps calling tools; otherwise the error of
    /// the model call or of the memory.
    pub async fn execute(&self, prompt: &str) -> Result<RunOutput> {
        Arc::clone(&self.engine)
            .run(prompt.to_string(), Emitter::silent())
            .await
    }

    /// Run a prompt and report progress as it happens.
    ///
    /// This is the same run as [`execute`](Self::execute). It starts when the
    /// stream is first polled, advances only while the stream is read, and is
    /// cancelled when the stream is dropped. A successful stream ends with
    /// [`AgentEvent::Completed`], a failed one with an error.
    ///
    /// ```rust,no_run
    /// use futures::StreamExt;
    /// use praisonai::{Agent, AgentEvent};
    ///
    /// # async fn demo() -> praisonai::Result<()> {
    /// let agent = Agent::simple("Be brief")?;
    /// let mut events = agent.execute_stream("Hello");
    /// while let Some(event) = events.next().await {
    ///     match event? {
    ///         AgentEvent::TextDelta(text) => print!("{text}"),
    ///         AgentEvent::Completed(output) => println!("\n{:?}", output.usage),
    ///         _ => {}
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn execute_stream(&self, prompt: &str) -> AgentEventStream {
        let engine = Arc::clone(&self.engine);
        let prompt = prompt.to_string();
        events::stream_run(|emitter| engine.run(prompt, emitter))
    }

    /// Start a conversation (alias for chat)
    pub async fn start(&self, prompt: &str) -> Result<String> {
        self.chat(prompt).await
    }

    /// Run a task (alias for chat)
    pub async fn run(&self, task: &str) -> Result<String> {
        self.chat(task).await
    }

    /// Add a tool to the agent
    ///
    /// Tools may call this on their own agent; the model sees the new tool on
    /// its next call.
    pub async fn add_tool(&self, tool: impl Tool + 'static) {
        let mut tools = self.engine.tools.write().await;
        tools.register(tool);
    }

    /// Get the number of tools
    pub async fn tool_count(&self) -> usize {
        let tools = self.engine.tools.read().await;
        tools.len()
    }

    /// Clear conversation memory
    pub async fn clear_memory(&self) -> Result<()> {
        let mut memory = self.engine.memory.write().await;
        memory.clear().await
    }

    /// Get conversation history
    pub async fn history(&self) -> Result<Vec<Message>> {
        let memory = self.engine.memory.read().await;
        memory.history().await
    }
}

impl Default for Agent {
    fn default() -> Self {
        AgentBuilder::new()
            .build()
            .expect("Default agent should build")
    }
}

impl std::fmt::Debug for Agent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Agent")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("model", &self.engine.llm.model())
            .finish()
    }
}

// Internal constructor used by builder
impl Agent {
    fn from_builder(
        name: String,
        instructions: String,
        llm: Arc<dyn LlmProvider>,
        tools: ToolRegistry,
        memory: Memory,
        config: AgentConfig,
        limits: ToolLimits,
    ) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            name,
            engine: Arc::new(Engine {
                instructions,
                llm,
                tools: RwLock::new(tools),
                memory: Arc::new(RwLock::new(memory)),
                config,
                limits,
            }),
        }
    }
}
