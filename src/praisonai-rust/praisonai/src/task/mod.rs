//! Task module for PraisonAI Rust SDK.
//!
//! A Task is a unit of work that can be executed by an Agent.
//! Tasks support dependencies, retries, variables and various output formats.
//!
//! # Usage
//!
//! ```rust,no_run
//! use praisonai::{Agent, Task};
//!
//! # async fn demo() -> praisonai::Result<()> {
//! let mut task = Task::new("Research AI trends")
//!     .expected_output("A summary of current AI trends")
//!     .build();
//!
//! let agent = Agent::new()
//!     .instructions("You are a researcher")
//!     .build()?;
//!
//! let result = task.execute(&agent).await?;
//! # Ok(())
//! # }
//! ```

use crate::agent::Agent;
use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Longest wait before a retry that a provider can ask for. Beyond it the task
/// fails with the provider's error instead of blocking its caller.
const MAX_PROVIDER_WAIT: Duration = Duration::from_secs(60);

/// Task output containing the result of task execution
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskOutput {
    /// Raw output string
    pub raw: String,
    /// Parsed JSON output (if applicable)
    pub json: Option<serde_json::Value>,
    /// Task ID
    pub task_id: String,
    /// Agent name that executed the task
    pub agent_name: Option<String>,
    /// Execution duration in milliseconds
    pub duration_ms: Option<u64>,
    /// Token usage
    pub tokens_used: Option<u32>,
    /// Additional metadata
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
}

impl TaskOutput {
    /// Create a new task output
    pub fn new(raw: impl Into<String>, task_id: impl Into<String>) -> Self {
        Self {
            raw: raw.into(),
            json: None,
            task_id: task_id.into(),
            agent_name: None,
            duration_ms: None,
            tokens_used: None,
            metadata: HashMap::new(),
        }
    }

    /// Set JSON output
    pub fn with_json(mut self, json: serde_json::Value) -> Self {
        self.json = Some(json);
        self
    }

    /// Set agent name
    pub fn with_agent(mut self, name: impl Into<String>) -> Self {
        self.agent_name = Some(name.into());
        self
    }

    /// Set duration
    pub fn with_duration(mut self, ms: u64) -> Self {
        self.duration_ms = Some(ms);
        self
    }

    /// Set token usage
    pub fn with_tokens(mut self, tokens: u32) -> Self {
        self.tokens_used = Some(tokens);
        self
    }

    /// Add metadata
    pub fn with_metadata(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }

    /// Get raw output as string
    pub fn as_str(&self) -> &str {
        &self.raw
    }

    /// Try to parse raw output as JSON
    pub fn parse_json(&self) -> Result<serde_json::Value> {
        serde_json::from_str(&self.raw)
            .map_err(|e| Error::config(format!("Failed to parse output as JSON: {}", e)))
    }
}

impl std::fmt::Display for TaskOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.raw)
    }
}

/// Task status
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum TaskStatus {
    /// Not started
    #[default]
    NotStarted,
    /// In progress
    InProgress,
    /// Completed successfully
    Completed,
    /// Failed
    Failed,
    /// Skipped
    Skipped,
}

/// Task type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum TaskType {
    /// Standard task
    #[default]
    Task,
    /// Decision task (routes to different tasks based on output)
    Decision,
    /// Loop task (repeats until condition is met)
    Loop,
}

/// Error handling behavior
///
/// [`Task::execute`] runs one task: it acts on `Retry` and returns the error in
/// every case. `Stop` and `Continue` are for the code that runs several tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum OnError {
    /// Stop workflow on error
    #[default]
    Stop,
    /// Continue to next task
    Continue,
    /// Retry the task
    Retry,
}

/// Task configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskConfig {
    /// Maximum retries after the first attempt, with [`OnError::Retry`]
    pub max_retries: u32,
    /// Retry delay in seconds
    pub retry_delay: f64,
    /// Error handling behavior
    pub on_error: OnError,
    /// Whether to skip on failure. Not used by [`Task::execute`].
    pub skip_on_failure: bool,
    /// Quality check enabled. Not used by [`Task::execute`].
    pub quality_check: bool,
    /// Async execution. Not used by [`Task::execute`].
    pub async_execution: bool,
}

impl Default for TaskConfig {
    fn default() -> Self {
        Self {
            max_retries: 3,
            retry_delay: 0.0,
            on_error: OnError::Stop,
            skip_on_failure: false,
            quality_check: true,
            async_execution: false,
        }
    }
}

/// A unit of work that can be executed by an Agent
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task {
    /// Unique task ID
    pub id: String,
    /// Task name (optional)
    pub name: Option<String>,
    /// Task description (what to do)
    pub description: String,
    /// Expected output description
    pub expected_output: String,
    /// Task status
    pub status: TaskStatus,
    /// Task type
    pub task_type: TaskType,
    /// Task result
    #[serde(skip)]
    pub result: Option<TaskOutput>,
    /// Dependencies (task IDs or names)
    #[serde(default)]
    pub depends_on: Vec<String>,
    /// Next tasks, for your own use: [`Task::execute`] runs this task only
    #[serde(default)]
    pub next_tasks: Vec<String>,
    /// Condition for routing (decision tasks), for your own use
    #[serde(default)]
    pub condition: HashMap<String, Vec<String>>,
    /// Task configuration
    #[serde(default)]
    pub config: TaskConfig,
    /// Output file path
    pub output_file: Option<String>,
    /// Output variable name, for your own use
    pub output_variable: Option<String>,
    /// Variables for substitution
    #[serde(default)]
    pub variables: HashMap<String, serde_json::Value>,
    /// Retry count
    pub retry_count: u32,
    /// Is this the start task? For your own use
    pub is_start: bool,
}

impl Task {
    /// Create a new task with description
    pub fn new(description: impl Into<String>) -> TaskBuilder {
        TaskBuilder::new(description)
    }

    /// Get task ID
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Get task name or description
    pub fn display_name(&self) -> &str {
        self.name.as_deref().unwrap_or(&self.description)
    }

    /// Check if task is completed
    pub fn is_completed(&self) -> bool {
        matches!(self.status, TaskStatus::Completed)
    }

    /// Check if task failed
    pub fn is_failed(&self) -> bool {
        matches!(self.status, TaskStatus::Failed)
    }

    /// Check if task can be retried
    pub fn can_retry(&self) -> bool {
        self.retry_count < self.config.max_retries
    }

    /// Increment retry count
    pub fn increment_retry(&mut self) {
        self.retry_count = self.retry_count.saturating_add(1);
    }

    /// Set task result
    pub fn set_result(&mut self, output: TaskOutput) {
        self.result = Some(output);
        self.status = TaskStatus::Completed;
    }

    /// Set task as failed
    pub fn set_failed(&mut self, error: &str) {
        self.status = TaskStatus::Failed;
        self.result = Some(TaskOutput::new(format!("Error: {}", error), &self.id));
    }

    /// Get result as string
    pub fn result_str(&self) -> Option<&str> {
        self.result.as_ref().map(|r| r.raw.as_str())
    }

    /// Substitute `{{name}}` in the description
    ///
    /// `context` wins over the task's own variables. Unknown names stay as they
    /// are. Values are inserted as they are: a `{{name}}` inside a value, for
    /// example in another task's output, is not substituted again.
    pub fn substitute_variables(&self, context: &HashMap<String, String>) -> String {
        let lookup = |key: &str| {
            context.get(key).cloned().or_else(|| {
                self.variables.get(key).map(|value| match value {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
            })
        };

        let mut result = String::with_capacity(self.description.len());
        let mut rest = self.description.as_str();
        // Look for the end first, then for the nearest start before it: each
        // part of the text is read once, whatever braces it has.
        while let Some((inside, tail)) = rest.split_once("}}") {
            let found = inside
                .rsplit_once("{{")
                .and_then(|(before, key)| Some((before, lookup(key)?)));
            match found {
                Some((before, value)) => {
                    result.push_str(before);
                    result.push_str(&value);
                }
                None => {
                    result.push_str(inside);
                    result.push_str("}}");
                }
            }
            rest = tail;
        }
        result.push_str(rest);
        result
    }

    /// Run the task with this agent
    ///
    /// Same as [`execute_with_context`](Self::execute_with_context) without
    /// context, so the task may not depend on others.
    pub async fn execute(&mut self, agent: &Agent) -> Result<TaskOutput> {
        self.execute_with_context(agent, &HashMap::new()).await
    }

    /// Run the task with this agent and the outputs of earlier tasks
    ///
    /// `context` maps names to text. It fills `{{name}}` in the description, and
    /// must have an entry for everything in `depends_on`; those outputs are
    /// added to the prompt. The expected output is part of the prompt too.
    ///
    /// With [`OnError::Retry`] a failed attempt is repeated up to
    /// `max_retries` times, `retry_delay` seconds apart, unless the error says
    /// that repeating cannot help (such as a rejected API key). An attempt that
    /// failed after a tool had started is not repeated either, as that could
    /// repeat what the tool did.
    ///
    /// On success the status is `Completed`, on error it is `Failed`; the
    /// outcome is also kept in `result`. The output is written to `output_file`
    /// if one is set. If only that fails, `result` still holds the output, and the
    /// error says which tools the agent had run. Dropping the future leaves the
    /// status at `InProgress`, also while the file is being written.
    ///
    /// Decision and loop tasks need a workflow around them and return
    /// [`Error::Unsupported`].
    pub async fn execute_with_context(
        &mut self,
        agent: &Agent,
        context: &HashMap<String, String>,
    ) -> Result<TaskOutput> {
        // A task that cannot start keeps its status: nothing ran.
        let prompt = self.prompt(context)?;
        let delay = Duration::try_from_secs_f64(self.config.retry_delay)
            .map_err(|e| Error::config(format!("task retry_delay: {e}")))?;

        self.status = TaskStatus::InProgress;
        self.result = None;
        self.retry_count = 0;
        let started = Instant::now();

        let run = loop {
            match agent.execute(&prompt).await {
                Ok(run) => break run,
                Err(error) => match self.retry_wait(&error, delay) {
                    Some(wait) => {
                        self.increment_retry();
                        tracing::warn!(
                            task = %self.id,
                            retry = self.retry_count,
                            "task attempt failed, retrying: {error}"
                        );
                        tokio::time::sleep(wait).await;
                    }
                    None => {
                        self.set_failed(&error.to_string());
                        return Err(error);
                    }
                },
            }
        };

        let mut output = TaskOutput::new(&run.content, &self.id)
            .with_agent(agent.name())
            .with_duration(started.elapsed().as_millis().try_into().unwrap_or(u64::MAX));
        output.tokens_used = run.usage.as_ref().map(|usage| usage.total_tokens);
        output.json = output
            .parse_json()
            .ok()
            .filter(|json| json.is_object() || json.is_array());
        self.result = Some(output.clone());

        if let Some(path) = &self.output_file {
            if let Err(error) = tokio::fs::write(path, &output.raw).await {
                self.status = TaskStatus::Failed;
                let error = Error::from(error);
                return Err(error
                    .with_context(format!("writing task output to {path}"))
                    .after_run(run));
            }
        }
        self.status = TaskStatus::Completed;
        Ok(output)
    }

    /// What the agent is asked, or why the task cannot run.
    fn prompt(&self, context: &HashMap<String, String>) -> Result<String> {
        if self.task_type != TaskType::Task {
            return Err(Error::unsupported(format!(
                "a {:?} task needs a workflow; use `AgentFlow` with a `Route` or `Loop` step",
                self.task_type
            )));
        }
        let mut prompt = self.substitute_variables(context);
        for dependency in &self.depends_on {
            let output = context.get(dependency).ok_or_else(|| {
                Error::workflow(format!(
                    "task {:?} depends on {dependency:?}; pass its output to \
                     `execute_with_context`",
                    self.display_name()
                ))
            })?;
            // Already in the text if the description names it.
            if !self.description.contains(&format!("{{{{{dependency}}}}}")) {
                prompt.push_str(&format!("\n\nOutput of {dependency}:\n{output}"));
            }
        }
        if !self.expected_output.is_empty() {
            prompt.push_str(&format!("\n\nExpected output: {}", self.expected_output));
        }
        Ok(prompt)
    }

    /// How long to wait before the next attempt, or `None` to give up.
    fn retry_wait(&self, error: &Error, delay: Duration) -> Option<Duration> {
        if self.config.on_error != OnError::Retry || !self.can_retry() {
            return None;
        }
        if error.has_effects() {
            // A second attempt would, say, pay or send again.
            return None;
        }
        let Some(failure) = error.llm_failure() else {
            // Wrong setup stays wrong; anything else may work the next time.
            let mut cause = error;
            while let Error::WithContext { source, .. } = cause {
                cause = source;
            }
            return (!matches!(cause, Error::Config(_) | Error::Unsupported(_))).then_some(delay);
        };
        let asked = failure.retry_after.unwrap_or_default();
        (failure.is_retryable() && asked <= MAX_PROVIDER_WAIT).then_some(delay.max(asked))
    }

    /// Convert to dictionary
    pub fn to_dict(&self) -> serde_json::Value {
        serde_json::json!({
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "expected_output": self.expected_output,
            "status": self.status,
            "task_type": self.task_type,
            "depends_on": self.depends_on,
            "next_tasks": self.next_tasks,
            "condition": self.condition,
            "is_start": self.is_start,
        })
    }
}

/// Builder for Task
pub struct TaskBuilder {
    description: String,
    name: Option<String>,
    expected_output: String,
    depends_on: Vec<String>,
    next_tasks: Vec<String>,
    condition: HashMap<String, Vec<String>>,
    config: TaskConfig,
    output_file: Option<String>,
    output_variable: Option<String>,
    variables: HashMap<String, serde_json::Value>,
    task_type: TaskType,
    is_start: bool,
}

impl TaskBuilder {
    /// Create a new task builder
    pub fn new(description: impl Into<String>) -> Self {
        Self {
            description: description.into(),
            name: None,
            expected_output: "Complete the task successfully".to_string(),
            depends_on: Vec::new(),
            next_tasks: Vec::new(),
            condition: HashMap::new(),
            config: TaskConfig::default(),
            output_file: None,
            output_variable: None,
            variables: HashMap::new(),
            task_type: TaskType::Task,
            is_start: false,
        }
    }

    /// Set task name
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Set expected output
    pub fn expected_output(mut self, output: impl Into<String>) -> Self {
        self.expected_output = output.into();
        self
    }

    /// Add dependency
    pub fn depends_on(mut self, task: impl Into<String>) -> Self {
        self.depends_on.push(task.into());
        self
    }

    /// Add next task. This crate does not run it, see [`Task::next_tasks`].
    pub fn next_task(mut self, task: impl Into<String>) -> Self {
        self.next_tasks.push(task.into());
        self
    }

    /// Set task type
    pub fn task_type(mut self, task_type: TaskType) -> Self {
        self.task_type = task_type;
        self
    }

    /// Set as decision task
    pub fn decision(mut self) -> Self {
        self.task_type = TaskType::Decision;
        self
    }

    /// Set as loop task
    pub fn loop_task(mut self) -> Self {
        self.task_type = TaskType::Loop;
        self
    }

    /// Set output file
    pub fn output_file(mut self, path: impl Into<String>) -> Self {
        self.output_file = Some(path.into());
        self
    }

    /// Set output variable, for your own use
    pub fn output_variable(mut self, name: impl Into<String>) -> Self {
        self.output_variable = Some(name.into());
        self
    }

    /// Add variable
    pub fn variable(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.variables.insert(key.into(), value);
        self
    }

    /// Set max retries. They count only with
    /// [`on_error(OnError::Retry)`](Self::on_error).
    pub fn max_retries(mut self, retries: u32) -> Self {
        self.config.max_retries = retries;
        self
    }

    /// Set error handling
    pub fn on_error(mut self, behavior: OnError) -> Self {
        self.config.on_error = behavior;
        self
    }

    /// Set as start task, for your own use
    pub fn is_start(mut self, is_start: bool) -> Self {
        self.is_start = is_start;
        self
    }

    /// Build the task
    pub fn build(self) -> Task {
        Task {
            id: uuid::Uuid::new_v4().to_string(),
            name: self.name,
            description: self.description,
            expected_output: self.expected_output,
            status: TaskStatus::NotStarted,
            task_type: self.task_type,
            result: None,
            depends_on: self.depends_on,
            next_tasks: self.next_tasks,
            condition: self.condition,
            config: self.config,
            output_file: self.output_file,
            output_variable: self.output_variable,
            variables: self.variables,
            retry_count: 0,
            is_start: self.is_start,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_task_creation() {
        let task = Task::new("Research AI trends")
            .name("research_task")
            .expected_output("A summary of AI trends")
            .build();

        assert_eq!(task.description, "Research AI trends");
        assert_eq!(task.name, Some("research_task".to_string()));
        assert_eq!(task.status, TaskStatus::NotStarted);
    }

    #[test]
    fn test_task_output() {
        let output = TaskOutput::new("Hello world", "task-1")
            .with_agent("my-agent")
            .with_duration(100);

        assert_eq!(output.raw, "Hello world");
        assert_eq!(output.agent_name, Some("my-agent".to_string()));
        assert_eq!(output.duration_ms, Some(100));
    }

    #[test]
    fn test_task_dependencies() {
        let task = Task::new("Analyze data")
            .depends_on("collect_data")
            .depends_on("clean_data")
            .build();

        assert_eq!(task.depends_on.len(), 2);
        assert!(task.depends_on.contains(&"collect_data".to_string()));
    }

    #[test]
    fn test_variable_substitution() {
        let mut variables = HashMap::new();
        variables.insert("topic".to_string(), serde_json::json!("AI"));

        let task = Task::new("Research {{topic}} trends")
            .variable("topic", serde_json::json!("AI"))
            .build();

        let context = HashMap::new();
        let result = task.substitute_variables(&context);
        assert_eq!(result, "Research AI trends");
    }

    #[test]
    fn test_task_status() {
        let mut task = Task::new("Test task").build();

        assert!(!task.is_completed());
        assert!(!task.is_failed());

        task.set_result(TaskOutput::new("Done", &task.id));
        assert!(task.is_completed());

        let mut task2 = Task::new("Test task 2").build();
        task2.set_failed("Something went wrong");
        assert!(task2.is_failed());
    }

    #[test]
    fn test_retry_logic() {
        let mut task = Task::new("Retryable task").max_retries(3).build();

        assert!(task.can_retry());
        task.increment_retry();
        assert!(task.can_retry());
        task.increment_retry();
        assert!(task.can_retry());
        task.increment_retry();
        assert!(!task.can_retry());
    }

    #[test]
    fn substitution_is_single_pass_and_context_wins() {
        let task = Task::new("{{a}} {{b}} {{unknown}} {{{a}}} {{ open")
            .variable("a", serde_json::json!("own"))
            .variable("b", serde_json::json!(2))
            .build();
        let context = HashMap::from([
            // Another task's output must not be able to pull in variables.
            ("a".to_string(), "<{{b}}>".to_string()),
        ]);
        assert_eq!(
            task.substitute_variables(&context),
            "<{{b}}> 2 {{unknown}} {<{{b}}>} {{ open"
        );
        let nested = Task::new("{{x {{b}} }} }}{{b}}")
            .variable("b", serde_json::json!(2))
            .build();
        assert_eq!(nested.substitute_variables(&HashMap::new()), "{{x 2 }} }}2");
    }

    #[test]
    fn substitution_takes_linear_time() {
        // The text can come from outside. Quadratic work would take minutes.
        for text in [
            "{".repeat(1_000_000),
            "{{".repeat(500_000) + "x}}",
            "}}".repeat(500_000),
        ] {
            let task = Task::new(text.clone()).build();
            let started = Instant::now();
            assert_eq!(task.substitute_variables(&HashMap::new()), text);
            assert!(started.elapsed() < Duration::from_secs(5));
        }
    }

    mod execute {
        use super::*;
        use crate::error::{LlmErrorKind, LlmFailure};
        use crate::llm::MockLlmProvider;
        use std::sync::Arc;

        fn agent() -> (Agent, Arc<MockLlmProvider>) {
            let provider = Arc::new(MockLlmProvider::new());
            let agent = Agent::new()
                .name("worker")
                .llm_provider(provider.clone())
                .build()
                .unwrap();
            (agent, provider)
        }

        fn last_prompt(provider: &MockLlmProvider) -> String {
            let requests = provider.requests();
            requests.last().unwrap().last().unwrap().content.clone()
        }

        #[tokio::test]
        async fn sends_the_whole_task_and_records_the_outcome() {
            let (agent, provider) = agent();
            provider.add_response(r#"{"ok": true}"#);
            let mut task = Task::new("Summarise {{topic}} using {{notes}}")
                .expected_output("One JSON object")
                .variable("topic", serde_json::json!("Rust"))
                .depends_on("notes")
                .depends_on("style")
                .build();
            let context = HashMap::from([
                ("notes".to_string(), "NOTES".to_string()),
                ("style".to_string(), "be brief".to_string()),
            ]);

            let output = task.execute_with_context(&agent, &context).await.unwrap();

            assert_eq!(
                last_prompt(&provider),
                "Summarise Rust using NOTES\n\nOutput of style:\nbe brief\n\n\
                 Expected output: One JSON object"
            );
            assert_eq!(output.json, Some(serde_json::json!({"ok": true})));
            assert_eq!(output.agent_name.as_deref(), Some("worker"));
            assert_eq!(output.task_id, task.id);
            assert!(output.duration_ms.is_some());
            assert!(output.tokens_used.is_some());
            assert!(task.is_completed());
            assert_eq!(task.result_str(), Some(r#"{"ok": true}"#));
        }

        #[tokio::test]
        async fn does_not_start_what_it_cannot_do() {
            let (agent, provider) = agent();
            let mut bad_delay = Task::new("x").build();
            bad_delay.config.retry_delay = -1.0;
            for mut task in [
                Task::new("x").depends_on("earlier").build(),
                Task::new("x").decision().build(),
                Task::new("x").loop_task().build(),
                bad_delay,
            ] {
                assert!(task.execute(&agent).await.is_err());
                assert_eq!(task.status, TaskStatus::NotStarted);
            }
            assert!(provider.requests().is_empty());
        }

        #[tokio::test]
        async fn retries_only_when_asked() {
            let (agent, provider) = agent();
            provider.add_error(Error::llm("cut"));
            provider.add_error(Error::llm("cut"));
            provider.add_response("done");
            let mut stop = Task::new("x").build();
            assert!(stop.execute(&agent).await.is_err());
            assert!(stop.is_failed());
            assert_eq!(provider.requests().len(), 1);

            let mut retry = Task::new("x").on_error(OnError::Retry).build();
            assert_eq!(retry.execute(&agent).await.unwrap().raw, "done");
            assert_eq!(retry.retry_count, 1);
            assert!(retry.is_completed());
        }

        #[tokio::test]
        async fn gives_up_after_max_retries_and_starts_afresh_next_time() {
            let (agent, provider) = agent();
            for _ in 0..3 {
                provider.add_error(Error::llm("down"));
            }
            let mut task = Task::new("x")
                .on_error(OnError::Retry)
                .max_retries(2)
                .build();
            assert!(task.execute(&agent).await.is_err());
            assert_eq!(provider.requests().len(), 3);
            assert!(task.is_failed());

            task.execute(&agent).await.unwrap();
            assert!(task.is_completed());
            assert_eq!(task.retry_count, 0);
        }

        /// A tool, and how often it ran.
        fn pay() -> (impl crate::tools::Tool, Arc<std::sync::atomic::AtomicUsize>) {
            let paid = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let count = Arc::clone(&paid);
            let pay = crate::tools::FunctionTool::new(
                "pay",
                "Pay",
                serde_json::json!({"type": "object", "properties": {}}),
                move |_| {
                    count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    async { Ok(serde_json::json!("paid")) }
                },
            );
            (pay, paid)
        }

        #[tokio::test]
        async fn does_not_repeat_an_attempt_whose_tools_ran() {
            let (pay, paid) = pay();
            let provider = Arc::new(FailsSecondCall::default());
            let agent = Agent::new()
                .llm_provider(provider)
                .tool(pay)
                .build()
                .unwrap();
            let mut task = Task::new("x").on_error(OnError::Retry).build();
            let error = task.execute(&agent).await.unwrap_err();
            assert!(error.has_effects() && !error.is_retryable(), "{error}");
            assert_eq!(paid.load(std::sync::atomic::Ordering::SeqCst), 1);
        }

        /// Asks for a payment, then fails in a way that is worth retrying.
        #[derive(Default)]
        struct FailsSecondCall(std::sync::atomic::AtomicUsize);

        #[async_trait::async_trait]
        impl crate::llm::LlmProvider for FailsSecondCall {
            async fn chat(
                &self,
                _: &[crate::llm::Message],
                _: Option<&[crate::tools::ToolDefinition]>,
            ) -> Result<crate::llm::LlmResponse> {
                let calls = self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if calls % 2 == 1 {
                    return Err(LlmFailure::new(LlmErrorKind::Server, "busy").into());
                }
                Ok(crate::llm::LlmResponse {
                    tool_calls: vec![crate::llm::ToolCall::new("1", "pay", "{}")],
                    ..Default::default()
                })
            }
            async fn chat_stream(
                &self,
                _: &[crate::llm::Message],
                _: Option<&[crate::tools::ToolDefinition]>,
            ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>>
            {
                Err(Error::unsupported("not used"))
            }
            fn model(&self) -> &str {
                "m"
            }
        }

        #[tokio::test]
        async fn does_not_retry_what_cannot_succeed() {
            let mut slow = LlmFailure::new(LlmErrorKind::RateLimited, "tomorrow");
            slow.retry_after = Some(Duration::from_secs(86_400));
            for error in [
                Error::from(LlmFailure::new(LlmErrorKind::Authentication, "bad key")),
                Error::from(slow),
                Error::config("wrong"),
                Error::config("wrong").with_context("model a"),
            ] {
                let (agent, provider) = agent();
                provider.add_error(error);
                let mut task = Task::new("x").on_error(OnError::Retry).build();
                assert!(task.execute(&agent).await.is_err());
                assert_eq!(provider.requests().len(), 1);
            }
        }

        #[tokio::test]
        async fn writes_the_output_file_and_keeps_the_output_if_it_cannot() {
            let dir = std::env::temp_dir().join(format!("praisonai-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&dir).unwrap();
            let path = dir.join("out.md");
            let (agent, provider) = agent();
            provider.add_response("first");
            provider.add_response("second");

            let mut task = Task::new("x").output_file(path.to_string_lossy()).build();
            task.execute(&agent).await.unwrap();
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "first");

            let missing = dir.join("no/such/dir/out.md");
            let mut task = Task::new("x")
                .output_file(missing.to_string_lossy())
                .on_error(OnError::Retry)
                .build();
            let error = task.execute(&agent).await.unwrap_err();
            assert!(error.to_string().contains("no/such/dir"), "{error}");
            assert!(task.is_failed());
            assert_eq!(task.result_str(), Some("second"));
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[tokio::test]
        async fn an_unwritten_output_file_still_tells_which_tools_ran() {
            let provider = Arc::new(MockLlmProvider::new());
            provider.add_tool_calls(vec![crate::llm::ToolCall::new("1", "pay", "{}")]);
            provider.add_response("");
            provider.add_response("receipt");
            let agent = Agent::new().llm_provider(provider).tool(pay().0);
            let missing = std::env::temp_dir().join(format!("{}/out.md", uuid::Uuid::new_v4()));
            let mut task = Task::new("x")
                .output_file(missing.to_string_lossy())
                .build();

            let error = task.execute(&agent.build().unwrap()).await.unwrap_err();

            assert!(error.has_effects() && !error.is_retryable(), "{error}");
            assert_eq!(error.partial_run().unwrap().tool_calls.len(), 1);
            assert!(error.to_string().contains("writing task output"), "{error}");
            assert_eq!(task.result_str(), Some("receipt"));
        }

        #[test]
        fn is_not_completed_before_the_output_file_is_written() {
            // Tokio writes files on its blocking threads. The only one is busy.
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .max_blocking_threads(1)
                .build()
                .unwrap();
            let (release, busy) = std::sync::mpsc::channel::<()>();
            runtime.spawn_blocking(move || busy.recv());
            let path = std::env::temp_dir().join(format!("praisonai-{}", uuid::Uuid::new_v4()));
            let (agent, provider) = agent();
            provider.add_response("done");
            let mut task = Task::new("x").output_file(path.to_string_lossy()).build();

            runtime.block_on(async {
                let limit = Duration::from_millis(100);
                let run = tokio::time::timeout(limit, task.execute(&agent)).await;
                assert!(run.is_err(), "the write did not have to wait");
            });

            assert_eq!(task.status, TaskStatus::InProgress);
            drop(release);
            drop(runtime);
            let _ = std::fs::remove_file(path);
        }
    }
}
