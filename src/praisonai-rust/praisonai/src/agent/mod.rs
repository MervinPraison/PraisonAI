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

mod as_tool;
mod builder;
mod controls;
mod events;
mod run;
pub(crate) use events::Progress;
pub(crate) use run::is_cut;
#[cfg(test)]
mod tests;

pub(crate) use as_tool::answer_for_model;
pub use as_tool::{delegation_chain, AgentTool};
pub use builder::{AgentBuilder, AgentConfig};
pub use events::{AgentEvent, AgentEventStream, RunOutput, ToolCallRecord};

use std::sync::Arc;

use serde::de::DeserializeOwned;

use crate::error::{Error, Result};
use crate::llm::{ImageInput, Message, OutputSchema};
use crate::tools::Tool;

use events::Emitter;
use run::Engine;

/// The core Agent struct
///
/// Agents are the primary execution unit in PraisonAI. They combine:
/// - LLM provider for generating responses
/// - Tools for performing actions
/// - Memory for conversation history
/// - Instructions for behavior
pub struct Agent {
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
        &self.engine.id
    }

    /// Get the agent name
    pub fn name(&self) -> &str {
        &self.engine.name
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
    /// future cancels the run and the tools it started. If that happens while a
    /// slow memory backend is already storing the finished turn, the turn is
    /// still stored as a whole: read [`history`](Self::history) to find out
    /// before you repeat the prompt. Runs on one agent may
    /// overlap: each sees the history as it was when that run started.
    ///
    /// Problems with a tool call (unknown tool, unusable arguments, an error, a
    /// timeout, a panic) are reported to the model, which can then correct
    /// itself. A panic can only be caught where panics unwind: a binary built
    /// with `panic = "abort"` ends.
    ///
    /// # Errors
    ///
    /// [`Error::MaxIterations`](crate::Error::MaxIterations), which holds what
    /// was done so far, if the model keeps calling tools;
    /// [`Error::InvalidOutput`](crate::Error::InvalidOutput) if no answer matches
    /// the agent's [`output_schema`](AgentBuilder::output_schema); otherwise the error of
    /// the model call, of the memory, or of a control that refused the run.
    pub async fn execute(&self, prompt: &str) -> Result<RunOutput> {
        self.execute_tracked(prompt, &Progress::default()).await
    }

    /// [`execute`](Self::execute) for callers that may drop the run or catch its
    /// panic, and must then say what it did.
    pub(crate) async fn execute_tracked(
        &self,
        prompt: &str,
        progress: &Progress,
    ) -> Result<RunOutput> {
        let schema = self.engine.output_schema.clone();
        let prompt = prompt.to_string();
        Arc::clone(&self.engine)
            .run(prompt, Vec::new(), schema, Emitter::silent(), progress.clone())
            .await
    }

    /// [`execute`](Self::execute) with images for the model to look at.
    ///
    /// Every model call of this run gets them, but the history keeps only the
    /// text, as in the Python SDK: images are large, and would be paid for again
    /// in every later run. Give them again with a question that needs them. Hooks
    /// and guardrails on the prompt see the text, and an agent that takes over
    /// through a [`Handoff`](crate::Handoff) gets no images.
    ///
    /// ```rust,no_run
    /// use praisonai::{Agent, ImageInput};
    ///
    /// # async fn demo() -> praisonai::Result<()> {
    /// let agent = Agent::simple("Be brief")?;
    /// let photo = ImageInput::load("photo.jpg").await?;
    /// let answer = agent.execute_with_images("What is this?", [photo]).await?;
    /// println!("{}", answer.content);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn execute_with_images(
        &self,
        prompt: &str,
        images: impl IntoIterator<Item = ImageInput>,
    ) -> Result<RunOutput> {
        let schema = self.engine.output_schema.clone();
        let (prompt, images) = (prompt.to_string(), images.into_iter().collect());
        Arc::clone(&self.engine)
            .run(prompt, images, schema, Emitter::silent(), Progress::default())
            .await
    }

    /// Run a prompt and return its answer as a Rust value.
    ///
    /// The same run as [`execute`](Self::execute), with this schema in place of
    /// the agent's own. See [`output_schema`](AgentBuilder::output_schema) for how
    /// the answer is asked for and checked.
    ///
    /// ```rust,no_run
    /// use praisonai::{Agent, OutputSchema};
    /// use serde_json::json;
    ///
    /// #[derive(serde::Deserialize)]
    /// struct City {
    ///     name: String,
    ///     population: u64,
    /// }
    ///
    /// # async fn demo() -> praisonai::Result<()> {
    /// let schema = OutputSchema::new("city", json!({
    ///     "type": "object",
    ///     "properties": {
    ///         "name": {"type": "string"},
    ///         "population": {"type": "integer", "minimum": 0}
    ///     },
    ///     "required": ["name", "population"],
    ///     "additionalProperties": false
    /// }));
    /// let agent = Agent::simple("Be exact")?;
    /// let (city, _run) = agent
    ///     .execute_structured::<City>("The largest city of Japan", &schema)
    ///     .await?;
    /// println!("{}: {}", city.name, city.population);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`execute`](Self::execute), and
    /// [`Error::Config`](crate::Error::Config) for a schema that cannot be
    /// checked, before the model is asked. An answer that matches the schema but
    /// not `T` is an [`Error::InvalidOutput`](crate::Error::InvalidOutput) too.
    /// Asking again would not help, as schema and type contradict each other. The
    /// turn is in the history then, because the run itself succeeded.
    pub async fn execute_structured<T: DeserializeOwned>(
        &self,
        prompt: &str,
        schema: &OutputSchema,
    ) -> Result<(T, RunOutput)> {
        schema.check()?;
        let schema = Some(Arc::new(schema.clone()));
        let (prompt, progress) = (prompt.to_string(), Progress::default());
        let run = Arc::clone(&self.engine)
            .run(prompt, Vec::new(), schema, Emitter::silent(), progress)
            .await?;
        match serde_json::from_str(&run.content) {
            Ok(value) => Ok((value, run)),
            Err(error) => Err(Error::InvalidOutput {
                problem: format!(
                    "the answer matches the JSON schema but is not a {}: {error}",
                    std::any::type_name::<T>()
                ),
                run: Box::new(run),
            }),
        }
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
        self.execute_stream_with_images(prompt, [])
    }

    /// [`execute_stream`](Self::execute_stream) with images. See
    /// [`execute_with_images`](Self::execute_with_images).
    pub fn execute_stream_with_images(
        &self,
        prompt: &str,
        images: impl IntoIterator<Item = ImageInput>,
    ) -> AgentEventStream {
        let engine = Arc::clone(&self.engine);
        let (prompt, images) = (prompt.to_string(), images.into_iter().collect());
        let schema = engine.output_schema.clone();
        events::stream_run(|emitter| {
            engine.run(prompt, images, schema, emitter, Progress::default())
        })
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
        // "Approve all" was said about the tool that had this name until now.
        self.engine.controls.gate.forget_approvals(tool.name());
        tools.register(tool);
    }

    /// Add a tool, or fail if its name is taken or not one that providers
    /// accept. [`add_tool`](Self::add_tool) replaces a tool of the same name.
    pub async fn try_add_tool(&self, tool: impl Tool + 'static) -> Result<()> {
        self.engine.tools.write().await.try_register(tool)
    }

    /// Get the number of tools
    pub async fn tool_count(&self) -> usize {
        let tools = self.engine.tools.read().await;
        tools.len()
    }

    /// Clear conversation memory (and persisted session messages, if a session
    /// store is attached).
    pub async fn clear_memory(&self) -> Result<()> {
        let mut memory = Arc::clone(&self.engine.memory).write_owned().await;
        if let Some(session) = &self.engine.session {
            let store = Arc::clone(&session.store);
            let id = self.engine.session_id().to_string();
            if tokio::runtime::Handle::try_current().is_ok() {
                return tokio::spawn(async move {
                    tokio::task::spawn_blocking(move || {
                        if store.exists(&id) {
                            store.update(&id, &mut |data| data.clear())?;
                        }
                        Ok::<(), Error>(())
                    })
                    .await
                    .map_err(|e| Error::memory(format!("clearing session failed: {e}")))??;
                    memory.clear().await
                })
                .await
                .map_err(|e| Error::memory(format!("clearing memory failed: {e}")))?;
            }
            if store.exists(&id) {
                store.update(&id, &mut |data| data.clear())?;
            }
        }
        memory.clear().await
    }

    /// Get conversation history
    pub async fn history(&self) -> Result<Vec<Message>> {
        self.engine.ensure_session_loaded().await?;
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
            .field("id", &self.engine.id)
            .field("name", &self.engine.name)
            .field("model", &self.engine.llm.model())
            .finish()
    }
}
