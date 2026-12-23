//! An agent as a tool of another agent, for delegation and handoffs.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{json, Value};

use super::run::is_cut;
use super::{Agent, RunOutput};
use crate::error::{Error, Result};
use crate::tools::Tool;

/// Same as `HandoffConfig::max_depth`.
const DEFAULT_MAX_DEPTH: usize = 10;

tokio::task_local! {
    /// IDs of the agents whose runs led to the current one, outermost first.
    static CHAIN: Arc<[String]>;
}

/// The IDs of the agents that are running around the caller, outermost first.
///
/// Inside a tool or an async hook of an agent, the last entry is that agent.
/// Outside any run it is empty. A tool that starts its own Tokio task leaves
/// the chain, so an agent it runs there begins a new one.
pub fn delegation_chain() -> Vec<String> {
    current().to_vec()
}

fn current() -> Arc<[String]> {
    CHAIN.try_with(Arc::clone).unwrap_or_else(|_| Arc::from([]))
}

/// Run `future` as part of a run of agent `id`.
pub(super) async fn within<F: std::future::Future>(id: &str, future: F) -> F::Output {
    let chain = current();
    let chain = chain.iter().cloned().chain([id.to_string()]).collect();
    CHAIN.scope(chain, future).await
}

/// Carry the current chain into a future that will run as its own task.
pub(super) fn carry<F: std::future::Future>(
    future: F,
) -> impl std::future::Future<Output = F::Output> {
    CHAIN.scope(current(), future)
}

/// A tool that gives a task to an agent and returns its answer.
/// See [`Agent::as_tool`].
#[derive(Debug, Clone)]
pub struct AgentTool {
    agent: Arc<Agent>,
    name: String,
    description: String,
    max_depth: usize,
}

impl AgentTool {
    /// Set how many agents may already be running, one inside the other, when
    /// this tool is called (default 10). At the limit the call fails, which the
    /// calling model is told. It counts every agent in the chain, not only
    /// those called through an `AgentTool`.
    pub fn max_depth(mut self, max: usize) -> Self {
        self.max_depth = max;
        self
    }

    /// The agent this tool runs.
    pub fn agent(&self) -> &Arc<Agent> {
        &self.agent
    }
}

#[async_trait]
impl Tool for AgentTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The task, with everything needed to do it. \
                                    The agent does not see this conversation."
                }
            },
            "required": ["prompt"]
        })
    }

    async fn execute(&self, args: Value) -> Result<Value> {
        let prompt = args
            .get("prompt")
            .and_then(Value::as_str)
            .filter(|prompt| !prompt.trim().is_empty())
            .ok_or_else(|| Error::tool("`prompt` must be a string that is not empty"))?;
        if current().len() >= self.max_depth {
            return Err(Error::tool(format!(
                "not delegated: agents are already nested {} deep, which is the limit. \
                 Do the task without this tool",
                self.max_depth
            )));
        }
        let output = self
            .agent
            .execute(prompt)
            .await
            .map_err(|error| error.with_context(format!("agent '{}'", self.agent.name())))?;
        Ok(Value::String(answer_for_model(output)))
    }
}

/// An agent's answer as another agent's model reads it: a part must not look
/// like the whole.
pub(crate) fn answer_for_model(output: RunOutput) -> String {
    let mut answer = output.content;
    if is_cut(output.finish_reason.as_deref()) {
        answer.push_str("\n[this answer was cut off before it was complete]");
    }
    answer
}

impl Agent {
    /// Expose this agent as a tool, so that another agent can delegate to it.
    ///
    /// The model passes one `prompt`; the tool's result is this agent's answer.
    /// The run is an ordinary [`execute`](Agent::execute): this agent uses its
    /// own tools, controls and memory. Build it with `.memory(false)` if one
    /// delegated task should not see the previous ones.
    ///
    /// Agents may be tools of each other. How deep they can nest is limited, see
    /// [`AgentTool::max_depth`]. The tool keeps this agent alive, so agents that
    /// are tools of each other, or of themselves, are never freed: set them up
    /// once, not per request.
    ///
    /// ```rust,no_run
    /// use std::sync::Arc;
    /// use praisonai::Agent;
    ///
    /// # async fn demo() -> praisonai::Result<()> {
    /// let researcher = Arc::new(Agent::simple("Research the topic and list facts")?);
    /// let writer = Agent::new()
    ///     .instructions("Write articles")
    ///     .tool(researcher.as_tool("research", "Research a topic and return findings"))
    ///     .build()?;
    /// writer.chat("Write about async Rust").await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn as_tool(
        self: Arc<Self>,
        name: impl Into<String>,
        description: impl Into<String>,
    ) -> AgentTool {
        AgentTool {
            agent: self,
            name: name.into(),
            description: description.into(),
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }
}
