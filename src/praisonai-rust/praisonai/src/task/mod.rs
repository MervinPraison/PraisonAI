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

use crate::agent::{Agent, RunOutput, ToolCallRecord};
use crate::conditions::{
    ConditionProtocol, DictCondition, ExpressionCondition, RoutingConditionProtocol,
};
use crate::error::{Error, Result};
use crate::workflows::merge_prior_tool_calls;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Default iteration cap for [`TaskType::Loop`] tasks when `max_iterations` is unset.
const DEFAULT_LOOP_MAX_ITERATIONS: usize = 10;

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
    /// Next tasks to execute after this task (used by [`Task::resolve_next_tasks`] and [`crate::AgentTeam::execute_tasks`])
    #[serde(default)]
    pub next_tasks: Vec<String>,
    /// Condition map for routing (`Decision` / `Loop` tasks), mapping outcomes to target task names or IDs
    #[serde(default)]
    pub condition: HashMap<String, Vec<String>>,
    /// Expression condition evaluated against context for branching or loop continuation
    #[serde(default)]
    pub when: Option<String>,
    /// Target task name or ID when `when` evaluates to `true`
    #[serde(default)]
    pub then_task: Option<String>,
    /// Target task name or ID when `when` evaluates to `false`
    #[serde(default)]
    pub else_task: Option<String>,
    /// Variable name containing a list of items to iterate over in a `Loop` task
    #[serde(default)]
    pub loop_over: Option<String>,
    /// Scoped context variable name holding the current item in a `Loop` task (defaults to `"item"`)
    #[serde(default)]
    pub loop_var: Option<String>,
    /// Maximum iterations allowed for a `Loop` task (defaults to 10)
    #[serde(default)]
    pub max_iterations: Option<usize>,
    /// Task configuration
    #[serde(default)]
    pub config: TaskConfig,
    /// Output file path
    pub output_file: Option<String>,
    /// Output variable name stored in workflow context by [`crate::AgentTeam::execute_tasks`]
    pub output_variable: Option<String>,
    /// Variables for substitution
    #[serde(default)]
    pub variables: HashMap<String, serde_json::Value>,
    /// Retry count
    pub retry_count: u32,
    /// Whether this task is the entry point in [`crate::AgentTeam::execute_tasks`]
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

    /// Resolve the next target task names or IDs based on this task's routing rules.
    ///
    /// Resolution order:
    /// 1. If `when` is set, evaluates it via [`ExpressionCondition::try_evaluate`]: returns
    ///    `then_task` (or `next_tasks` if unset) when `true`, or `else_task` (or empty) when `false`.
    /// 2. Else if `condition` is non-empty, extracts the decision from `output.json["decision"]`
    ///    (falling back to `output.raw.trim()`), matches it case-insensitively via [`DictCondition`]
    ///    with optional `"default"` fallback, and returns the matched targets (or empty).
    /// 3. Else returns `next_tasks`.
    ///
    /// Any target list containing `"exit"` (case-insensitive) resolves to an empty list so the
    /// workflow terminates cleanly.
    pub fn resolve_next_tasks(
        &self,
        output: &TaskOutput,
        context: &HashMap<String, serde_json::Value>,
    ) -> Result<Vec<String>> {
        let targets = if let Some(expr) = &self.when {
            if ExpressionCondition::new(expr).try_evaluate(context)? {
                match &self.then_task {
                    Some(target) => vec![target.clone()],
                    None => self.next_tasks.clone(),
                }
            } else {
                match &self.else_task {
                    Some(target) => vec![target.clone()],
                    None => Vec::new(),
                }
            }
        } else if !self.condition.is_empty() {
            self.resolve_condition_targets(output)
        } else {
            self.next_tasks.clone()
        };

        if targets
            .iter()
            .any(|target| target.trim().eq_ignore_ascii_case("exit"))
        {
            return Ok(Vec::new());
        }
        Ok(targets)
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
    /// - [`TaskType::Decision`]: runs once, resolves next targets via
    ///   [`resolve_next_tasks`](Self::resolve_next_tasks), and records `"decision"`
    ///   and `"next_tasks"` in `output.metadata`.
    /// - [`TaskType::Loop`]: iterates over `loop_over` items (binding `loop_var`
    ///   and `loop_index` in a scoped context) or repeats up to `max_iterations`
    ///   (default 10) until the `condition` or `when` stop check is satisfied.
    ///
    /// Configuration and pre-flight validation errors (`retry_delay`, `max_iterations == Some(0)`,
    /// invalid `when` syntax, missing `depends_on`, or invalid/oversized `loop_over`) fail before
    /// changing `status` or calling the model.
    pub async fn execute_with_context(
        &mut self,
        agent: &Agent,
        context: &HashMap<String, String>,
    ) -> Result<TaskOutput> {
        let (output, _) = self.execute_with_context_tracking(agent, context).await?;
        Ok(output)
    }

    /// Execute the task and also return any started tool calls (with results stripped)
    /// so multi-task orchestrators can preserve effect tracking across tasks.
    pub(crate) async fn execute_with_context_tracking(
        &mut self,
        agent: &Agent,
        context: &HashMap<String, String>,
    ) -> Result<(TaskOutput, Vec<ToolCallRecord>)> {
        // Pre-flight validation: a task that cannot start keeps its status and makes 0 LLM calls.
        let delay = self.validate_static()?;
        self.validate_dependencies(context)?;
        let limit = self.max_iterations.unwrap_or(DEFAULT_LOOP_MAX_ITERATIONS);
        let loop_items = if self.task_type == TaskType::Loop {
            match &self.loop_over {
                Some(var) => {
                    let items = self.resolve_loop_items(var, context)?;
                    if items.len() > limit {
                        return Err(Error::config(format!(
                            "loop_over variable {var:?} has {} items, exceeding max_iterations ({limit})",
                            items.len()
                        )));
                    }
                    Some(items)
                }
                None => None,
            }
        } else {
            None
        };

        self.status = TaskStatus::InProgress;
        self.result = None;
        self.retry_count = 0;

        match self.task_type {
            TaskType::Task => {
                let (output, run) = self.run_once(agent, context, delay).await?;
                self.finish_output(output, run).await
            }
            TaskType::Decision => {
                let (mut output, run) = self.run_once(agent, context, delay).await?;
                let decision = extract_decision(&output);
                let eval_ctx = self.build_eval_context(context, Some(&output));
                let next_tasks = match self.resolve_next_tasks(&output, &eval_ctx) {
                    Ok(targets) => targets,
                    Err(error) => {
                        self.set_failed(&error.to_string());
                        return Err(error.after_run(run));
                    }
                };
                output
                    .metadata
                    .insert("decision".to_string(), serde_json::json!(decision));
                output
                    .metadata
                    .insert("next_tasks".to_string(), serde_json::json!(next_tasks));
                self.finish_output(output, run).await
            }
            TaskType::Loop => {
                let started = Instant::now();
                let mut accumulated_tools: Vec<ToolCallRecord> = Vec::new();
                let mut total_tokens: Option<u32> = None;

                if let Some(items) = loop_items {
                    let item_var = self.loop_var.as_deref().unwrap_or("item").to_string();
                    let item_count = items.len();
                    let mut raw_outputs = Vec::with_capacity(item_count);

                    for (idx, item) in items.into_iter().enumerate() {
                        let mut scoped = context.clone();
                        scoped.insert(item_var.clone(), item);
                        scoped.insert("loop_index".to_string(), idx.to_string());

                        match self.run_once(agent, &scoped, delay).await {
                            Ok((iter_out, run)) => {
                                record_started_tools(&mut accumulated_tools, &run);
                                accumulate_tokens(&mut total_tokens, iter_out.tokens_used);
                                raw_outputs.push(iter_out.raw);
                            }
                            Err(error) => {
                                let error = merge_prior_tool_calls(error, accumulated_tools);
                                self.set_failed(&error.to_string());
                                return Err(error);
                            }
                        }
                    }

                    let mut output = TaskOutput::new(raw_outputs.join("\n\n"), &self.id)
                        .with_agent(agent.name())
                        .with_duration(
                            started.elapsed().as_millis().try_into().unwrap_or(u64::MAX),
                        );
                    output.tokens_used = total_tokens;
                    output.json = output
                        .parse_json()
                        .ok()
                        .filter(|json| json.is_object() || json.is_array());
                    output
                        .metadata
                        .insert("iterations".to_string(), serde_json::json!(item_count));
                    output
                        .metadata
                        .insert("items".to_string(), serde_json::json!(item_count));
                    let summary_run = RunOutput {
                        tool_calls: accumulated_tools,
                        ..RunOutput::default()
                    };
                    self.finish_output(output, summary_run).await
                } else {
                    let mut scoped = context.clone();
                    let mut last_output: Option<TaskOutput> = None;
                    let mut iterations_run: usize = 0;
                    let has_explicit_stop = !self.condition.is_empty() || self.when.is_some();
                    let mut stopped_early = false;

                    for idx in 0..limit {
                        scoped.insert("loop_index".to_string(), idx.to_string());
                        let (iter_out, run) = match self.run_once(agent, &scoped, delay).await {
                            Ok(result) => result,
                            Err(error) => {
                                let error = merge_prior_tool_calls(error, accumulated_tools);
                                self.set_failed(&error.to_string());
                                return Err(error);
                            }
                        };
                        iterations_run = idx + 1;
                        record_started_tools(&mut accumulated_tools, &run);
                        accumulate_tokens(&mut total_tokens, iter_out.tokens_used);
                        scoped.insert("previous_output".to_string(), iter_out.raw.clone());

                        let mut should_stop = false;
                        if !self.condition.is_empty() {
                            let decision = extract_decision(&iter_out);
                            if decision.eq_ignore_ascii_case("exit")
                                || decision.eq_ignore_ascii_case("done")
                            {
                                should_stop = true;
                            } else {
                                let targets = self.resolve_condition_targets(&iter_out);
                                if targets
                                    .iter()
                                    .any(|target| target.trim().eq_ignore_ascii_case("exit"))
                                    || !targets
                                        .iter()
                                        .any(|target| self.matches_identifier(target))
                                {
                                    should_stop = true;
                                }
                            }
                        }
                        if !should_stop {
                            if let Some(expr) = &self.when {
                                let eval_ctx =
                                    self.build_eval_context(&scoped, Some(&iter_out));
                                match ExpressionCondition::new(expr).try_evaluate(&eval_ctx) {
                                    Ok(keep_going) => {
                                        if !keep_going {
                                            should_stop = true;
                                        }
                                    }
                                    Err(error) => {
                                        let error =
                                            merge_prior_tool_calls(error, accumulated_tools);
                                        self.set_failed(&error.to_string());
                                        return Err(error);
                                    }
                                }
                            }
                        }

                        last_output = Some(iter_out);
                        if should_stop {
                            stopped_early = true;
                            break;
                        }
                    }

                    if has_explicit_stop && !stopped_early {
                        let error = merge_prior_tool_calls(
                            Error::workflow(format!(
                                "loop task {:?} exceeded max_iterations ({limit}) without meeting stop condition",
                                self.display_name()
                            )),
                            accumulated_tools,
                        );
                        self.set_failed(&error.to_string());
                        return Err(error);
                    }

                    let mut output = match last_output {
                        Some(output) => output,
                        None => {
                            let error = Error::workflow(format!(
                                "loop task {:?} produced no output",
                                self.display_name()
                            ));
                            self.set_failed(&error.to_string());
                            return Err(error);
                        }
                    };
                    output.duration_ms =
                        Some(started.elapsed().as_millis().try_into().unwrap_or(u64::MAX));
                    output.tokens_used = total_tokens;
                    output
                        .metadata
                        .insert("iterations".to_string(), serde_json::json!(iterations_run));
                    let summary_run = RunOutput {
                        tool_calls: accumulated_tools,
                        ..RunOutput::default()
                    };
                    self.finish_output(output, summary_run).await
                }
            }
        }
    }

    /// Validate task-local configuration that does not depend on runtime outputs.
    pub(crate) fn validate_static(&self) -> Result<Duration> {
        let delay = Duration::try_from_secs_f64(self.config.retry_delay)
            .map_err(|e| Error::config(format!("task retry_delay: {e}")))?;
        if self.max_iterations == Some(0) {
            return Err(Error::config("task max_iterations must be at least 1"));
        }
        if (self.then_task.is_some() || self.else_task.is_some()) && self.when.is_none() {
            return Err(Error::config(
                "task sets then_task or else_task without a `when` condition",
            ));
        }
        if let Some(expr) = &self.when {
            ExpressionCondition::new(expr).validate()?;
        }
        Ok(delay)
    }

    /// Verify all `depends_on` keys are available in `context`.
    fn validate_dependencies(&self, context: &HashMap<String, String>) -> Result<()> {
        for dependency in &self.depends_on {
            if !context.contains_key(dependency) {
                return Err(Error::workflow(format!(
                    "task {:?} depends on {dependency:?}; pass its output to \
                     `execute_with_context`",
                    self.display_name()
                )));
            }
        }
        Ok(())
    }

    /// Execute the agent once (with configured retries) and build its [`TaskOutput`].
    async fn run_once(
        &mut self,
        agent: &Agent,
        context: &HashMap<String, String>,
        delay: Duration,
    ) -> Result<(TaskOutput, RunOutput)> {
        let prompt = self.prompt(context)?;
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
        Ok((output, run))
    }

    /// Persist `self.result`, optionally write `output_file`, and mark the task completed.
    async fn finish_output(
        &mut self,
        output: TaskOutput,
        run: RunOutput,
    ) -> Result<(TaskOutput, Vec<ToolCallRecord>)> {
        self.result = Some(output.clone());
        let mut started_calls = Vec::new();
        record_started_tools(&mut started_calls, &run);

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
        Ok((output, started_calls))
    }

    /// Build a JSON evaluation context for [`ExpressionCondition`] and [`Self::resolve_next_tasks`].
    pub(crate) fn build_eval_context(
        &self,
        context: &HashMap<String, String>,
        output: Option<&TaskOutput>,
    ) -> HashMap<String, serde_json::Value> {
        let mut eval_ctx = self.variables.clone();
        for (key, value) in context {
            let json_val = match value.as_str() {
                "true" => serde_json::Value::Bool(true),
                "false" => serde_json::Value::Bool(false),
                _ => serde_json::Value::String(value.clone()),
            };
            eval_ctx.insert(key.clone(), json_val);
        }
        if let Some(output) = output {
            eval_ctx.insert(
                "output".to_string(),
                serde_json::Value::String(output.raw.clone()),
            );
            eval_ctx.insert(
                "previous_output".to_string(),
                serde_json::Value::String(output.raw.clone()),
            );
            eval_ctx.insert(
                "decision".to_string(),
                serde_json::Value::String(extract_decision(output)),
            );
            if let Some(json) = &output.json {
                eval_ctx.insert("json".to_string(), json.clone());
                if let Some(map) = json.as_object() {
                    for (key, value) in map {
                        eval_ctx.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        eval_ctx
    }

    /// Match `output`'s decision against `self.condition` via [`DictCondition`].
    pub(crate) fn resolve_condition_targets(&self, output: &TaskOutput) -> Vec<String> {
        let decision = extract_decision(output);
        let mut dict = DictCondition::new("decision");
        for (key, route_targets) in &self.condition {
            if key.trim().eq_ignore_ascii_case("default") {
                dict = dict.default_targets(route_targets.clone());
            } else {
                let lower = key.trim().to_lowercase();
                dict.routes
                    .entry(lower)
                    .or_insert_with(|| route_targets.clone());
                dict.routes.insert(key.clone(), route_targets.clone());
            }
        }
        let lookup_ctx = HashMap::from([(
            "decision".to_string(),
            serde_json::Value::String(decision),
        )]);
        dict.get_target(&lookup_ctx)
    }

    /// Whether `target` refers to this task by ID or name.
    pub(crate) fn matches_identifier(&self, target: &str) -> bool {
        target == self.id || self.name.as_deref() == Some(target)
    }

    /// Resolve a `loop_over` variable from `context` (preferred) or `self.variables` into items.
    fn resolve_loop_items(
        &self,
        var: &str,
        context: &HashMap<String, String>,
    ) -> Result<Vec<String>> {
        let items = if let Some(text) = context.get(var) {
            parse_loop_items_str(var, text)?
        } else if let Some(value) = self.variables.get(var) {
            match value {
                serde_json::Value::Null => {
                    return Err(Error::config(format!(
                        "loop_over variable {var:?} cannot be null"
                    )));
                }
                serde_json::Value::Array(arr) => json_array_to_items(var, arr)?,
                serde_json::Value::String(text) => parse_loop_items_str(var, text)?,
                _ => {
                    return Err(Error::config(format!(
                        "loop_over variable {var:?} must be a list or string"
                    )));
                }
            }
        } else {
            return Err(Error::config(format!(
                "loop_over variable {var:?} is not set in context or task variables"
            )));
        };

        if items.is_empty() {
            return Err(Error::config(format!(
                "loop_over variable {var:?} must not be empty"
            )));
        }
        Ok(items)
    }

    /// What the agent is asked, or why the task cannot run.
    fn prompt(&self, context: &HashMap<String, String>) -> Result<String> {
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
            "when": self.when,
            "then_task": self.then_task,
            "else_task": self.else_task,
            "loop_over": self.loop_over,
            "loop_var": self.loop_var,
            "max_iterations": self.max_iterations,
            "is_start": self.is_start,
        })
    }
}

/// Extract a routing decision string from `output.json["decision"]` or `output.raw.trim()`.
fn extract_decision(output: &TaskOutput) -> String {
    if let Some(val) = output.json.as_ref().and_then(|v| v.get("decision")) {
        match val {
            serde_json::Value::String(s) => return s.trim().to_string(),
            serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
                return val.to_string();
            }
            _ => {}
        }
    }
    output.raw.trim().to_string()
}

/// Convert a JSON array into loop item strings.
fn json_array_to_items(var: &str, arr: &[serde_json::Value]) -> Result<Vec<String>> {
    let mut items = Vec::with_capacity(arr.len());
    for entry in arr {
        match entry {
            serde_json::Value::Null => {
                return Err(Error::config(format!(
                    "loop_over variable {var:?} contains a null element"
                )));
            }
            serde_json::Value::String(s) => items.push(s.clone()),
            other => items.push(other.to_string()),
        }
    }
    Ok(items)
}

/// Split a plain string into newline-separated or comma-separated loop items.
fn split_plain_loop_items(var: &str, text: &str) -> Result<Vec<String>> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(Error::config(format!(
            "loop_over variable {var:?} must not be empty"
        )));
    }
    let items: Vec<String> = if trimmed.contains('\n') {
        trimmed
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(str::to_string)
            .collect()
    } else if trimmed.contains(',') {
        trimmed
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(str::to_string)
            .collect()
    } else {
        vec![trimmed.to_string()]
    };
    if items.is_empty() {
        return Err(Error::config(format!(
            "loop_over variable {var:?} must not be empty"
        )));
    }
    Ok(items)
}

/// Parse a string value as a JSON array, newline-separated list, or comma-separated list.
fn parse_loop_items_str(var: &str, text: &str) -> Result<Vec<String>> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(Error::config(format!(
            "loop_over variable {var:?} must not be empty"
        )));
    }
    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return match parsed {
            serde_json::Value::Array(arr) => {
                let items = json_array_to_items(var, &arr)?;
                if items.is_empty() {
                    return Err(Error::config(format!(
                        "loop_over variable {var:?} must not be empty"
                    )));
                }
                Ok(items)
            }
            serde_json::Value::String(s) => split_plain_loop_items(var, &s),
            serde_json::Value::Null => Err(Error::config(format!(
                "loop_over variable {var:?} cannot be null"
            ))),
            serde_json::Value::Object(_)
            | serde_json::Value::Bool(_)
            | serde_json::Value::Number(_) => Err(Error::config(format!(
                "loop_over variable {var:?} must be a list or string"
            ))),
        };
    }
    split_plain_loop_items(var, trimmed)
}

/// Record started tool calls from `run`, stripping tool return payloads so long loops stay bounded.
pub(crate) fn record_started_tools(dest: &mut Vec<ToolCallRecord>, run: &RunOutput) {
    for call in &run.tool_calls {
        if call.started {
            let mut stripped = call.clone();
            stripped.result.value = serde_json::Value::Null;
            dest.push(stripped);
        }
    }
}

fn accumulate_tokens(total: &mut Option<u32>, delta: Option<u32>) {
    if let Some(tokens) = delta {
        *total = Some(total.unwrap_or(0).saturating_add(tokens));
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
    when: Option<String>,
    then_task: Option<String>,
    else_task: Option<String>,
    loop_over: Option<String>,
    loop_var: Option<String>,
    max_iterations: Option<usize>,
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
            when: None,
            then_task: None,
            else_task: None,
            loop_over: None,
            loop_var: None,
            max_iterations: None,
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

    /// Add next task to route to after this task completes.
    pub fn next_task(mut self, task: impl Into<String>) -> Self {
        self.next_tasks.push(task.into());
        self
    }

    /// Add a condition branch mapping a decision key to target task names or IDs.
    pub fn condition(mut self, key: impl Into<String>, targets: Vec<String>) -> Self {
        self.condition.insert(key.into(), targets);
        self
    }

    /// Add multiple condition branches mapping decision keys to target task names or IDs.
    pub fn conditions(mut self, conditions: HashMap<String, Vec<String>>) -> Self {
        self.condition.extend(conditions);
        self
    }

    /// Set an expression condition evaluated against workflow context.
    pub fn when(mut self, expr: impl Into<String>) -> Self {
        self.when = Some(expr.into());
        self
    }

    /// Set the target task when `when` evaluates to `true`.
    pub fn then_task(mut self, task: impl Into<String>) -> Self {
        self.then_task = Some(task.into());
        self
    }

    /// Set the target task when `when` evaluates to `false`.
    pub fn else_task(mut self, task: impl Into<String>) -> Self {
        self.else_task = Some(task.into());
        self
    }

    /// Set the context or task variable to iterate over in a `Loop` task.
    pub fn loop_over(mut self, var: impl Into<String>) -> Self {
        self.loop_over = Some(var.into());
        self
    }

    /// Set the scoped variable name for the current item in a `Loop` task (defaults to `"item"`).
    pub fn loop_var(mut self, var: impl Into<String>) -> Self {
        self.loop_var = Some(var.into());
        self
    }

    /// Set the maximum iterations for a `Loop` task (defaults to 10).
    pub fn max_iterations(mut self, max: usize) -> Self {
        self.max_iterations = Some(max);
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

    /// Set output variable name stored in workflow context.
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

    /// Mark this task as the entry point in [`crate::AgentTeam::execute_tasks`].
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
            when: self.when,
            then_task: self.then_task,
            else_task: self.else_task,
            loop_over: self.loop_over,
            loop_var: self.loop_var,
            max_iterations: self.max_iterations,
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
                Task::new("x").loop_task().max_iterations(0).build(),
                Task::new("x").decision().when("a and b").build(),
                Task::new("x").loop_task().loop_over("missing_list").build(),
                Task::new("x")
                    .loop_task()
                    .loop_over("items")
                    .variable("items", serde_json::json!(["a", "b", "c"]))
                    .max_iterations(2)
                    .build(),
                Task::new("x")
                    .loop_task()
                    .loop_over("items")
                    .variable("items", serde_json::Value::Null)
                    .build(),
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

        #[tokio::test]
        async fn decision_routes_via_json_plain_text_exit_and_when() {
            let (agent, provider) = agent();
            provider.add_response(r#"{"decision": "Approve", "reason": "looks good"}"#);
            let mut json_decision = Task::new("Review proposal")
                .name("review")
                .decision()
                .condition("approve", vec!["publish".into()])
                .condition("reject", vec!["revise".into()])
                .build();

            let out = json_decision.execute(&agent).await.unwrap();
            assert!(json_decision.is_completed());
            assert_eq!(out.metadata.get("decision"), Some(&serde_json::json!("Approve")));
            assert_eq!(
                out.metadata.get("next_tasks"),
                Some(&serde_json::json!(["publish"]))
            );

            // Plain text decision with default fallback and "exit" termination
            provider.add_response("  REJECT  ");
            let mut text_decision = Task::new("Classify")
                .decision()
                .conditions(HashMap::from([
                    ("approve".into(), vec!["publish".into()]),
                    ("reject".into(), vec!["revise".into()]),
                ]))
                .build();
            let out = text_decision.execute(&agent).await.unwrap();
            assert_eq!(out.metadata.get("decision"), Some(&serde_json::json!("REJECT")));
            assert_eq!(
                out.metadata.get("next_tasks"),
                Some(&serde_json::json!(["revise"]))
            );

            // "exit" terminates cleanly (resolves to empty next_tasks)
            provider.add_response("stop");
            let mut exit_decision = Task::new("Decide")
                .decision()
                .condition("stop", vec!["EXIT".into()])
                .build();
            let out = exit_decision.execute(&agent).await.unwrap();
            assert_eq!(out.metadata.get("next_tasks"), Some(&serde_json::json!([])));

            // `when` / `then_task` / `else_task`
            provider.add_response(r#"{"score": 92}"#);
            let mut when_true = Task::new("Score")
                .decision()
                .when("score >= 80")
                .then_task("pass_task")
                .else_task("fail_task")
                .build();
            let out = when_true.execute(&agent).await.unwrap();
            assert_eq!(
                out.metadata.get("next_tasks"),
                Some(&serde_json::json!(["pass_task"]))
            );

            provider.add_response(r#"{"score": 40}"#);
            let mut when_false = Task::new("Score")
                .decision()
                .when("score >= 80")
                .then_task("pass_task")
                .else_task("fail_task")
                .build();
            let out = when_false.execute(&agent).await.unwrap();
            assert_eq!(
                out.metadata.get("next_tasks"),
                Some(&serde_json::json!(["fail_task"]))
            );
        }

        #[test]
        fn resolve_next_tasks_handles_default_bool_and_number_decisions() {
            let task = Task::new("Route")
                .decision()
                .condition("true", vec!["yes_task".into()])
                .condition("default", vec!["fallback".into()])
                .build();
            let empty_ctx = HashMap::new();

            let bool_out =
                TaskOutput::new(r#"{"decision": true}"#, &task.id).with_json(serde_json::json!({
                    "decision": true
                }));
            assert_eq!(
                task.resolve_next_tasks(&bool_out, &empty_ctx).unwrap(),
                vec!["yes_task"]
            );

            let unknown_out = TaskOutput::new("something_else", &task.id);
            assert_eq!(
                task.resolve_next_tasks(&unknown_out, &empty_ctx).unwrap(),
                vec!["fallback"]
            );
        }

        #[tokio::test]
        async fn loop_over_items_scopes_variables_and_enforces_max_iterations() {
            let (agent, provider) = agent();
            provider.add_response("out-alpha");
            provider.add_response("out-beta");

            let mut task = Task::new("Process {{entry}} at {{loop_index}}")
                .name("batch")
                .loop_task()
                .loop_over("items")
                .loop_var("entry")
                .max_iterations(5)
                .build();

            let context = HashMap::from([("items".to_string(), r#"["alpha", "beta"]"#.to_string())]);
            let output = task.execute_with_context(&agent, &context).await.unwrap();

            assert!(task.is_completed());
            assert_eq!(output.raw, "out-alpha\n\nout-beta");
            assert_eq!(output.metadata.get("iterations"), Some(&serde_json::json!(2)));
            assert_eq!(output.metadata.get("items"), Some(&serde_json::json!(2)));

            // Verify scoped variables were substituted per iteration and did not leak into caller context.
            assert!(!context.contains_key("entry"));
            assert!(!context.contains_key("loop_index"));
            let requests = provider.requests();
            assert_eq!(requests.len(), 2);
            assert!(requests[0].last().unwrap().content.contains("Process alpha at 0"));
            assert!(requests[1].last().unwrap().content.contains("Process beta at 1"));

            // Comma-separated string in context with items.len() > max_iterations fails fast before LLM call.
            let mut too_many = Task::new("Process {{item}}")
                .loop_task()
                .loop_over("csv")
                .max_iterations(2)
                .build();
            let csv_ctx = HashMap::from([("csv".to_string(), "a, b, c".to_string())]);
            let err = too_many
                .execute_with_context(&agent, &csv_ctx)
                .await
                .unwrap_err();
            assert!(matches!(err, Error::Config(_)), "{err:?}");
            assert_eq!(too_many.status, TaskStatus::NotStarted);
            assert_eq!(provider.requests().len(), 2);
        }

        #[tokio::test]
        async fn loop_repeats_until_done_or_when_false_and_errors_on_overflow() {
            let (agent, provider) = agent();
            provider.add_response("retry");
            provider.add_response("done");

            let mut cond_loop = Task::new("Refine {{previous_output}} (step {{loop_index}})")
                .name("refine")
                .loop_task()
                .condition("retry", vec!["refine".into()])
                .condition("done", vec!["exit".into()])
                .max_iterations(5)
                .build();

            let out = cond_loop.execute(&agent).await.unwrap();
            assert!(cond_loop.is_completed());
            assert_eq!(out.raw, "done");
            assert_eq!(out.metadata.get("iterations"), Some(&serde_json::json!(2)));
            assert!(provider.requests()[1]
                .last()
                .unwrap()
                .content
                .contains("Refine retry (step 1)"));

            // `when` loop stops once expression becomes false
            provider.add_response(r#"{"score": 50}"#);
            provider.add_response(r#"{"score": 85}"#);
            let mut when_loop = Task::new("Improve")
                .loop_task()
                .when("score < 80")
                .max_iterations(5)
                .build();
            let out = when_loop.execute(&agent).await.unwrap();
            assert!(when_loop.is_completed());
            assert_eq!(out.raw, r#"{"score": 85}"#);
            assert_eq!(out.metadata.get("iterations"), Some(&serde_json::json!(2)));

            // Exceeding max_iterations with unsatisfied stop condition returns Error::Workflow
            provider.add_response("retry");
            provider.add_response("retry");
            let mut overflow_loop = Task::new("Never finishes")
                .name("stuck")
                .loop_task()
                .condition("retry", vec!["stuck".into()])
                .max_iterations(2)
                .build();
            let err = overflow_loop.execute(&agent).await.unwrap_err();
            assert!(matches!(err, Error::Workflow(_)), "{err:?}");
            assert!(overflow_loop.is_failed());
        }

        #[tokio::test]
        async fn loop_mid_failure_preserves_effects_from_earlier_iterations() {
            #[derive(Default)]
            struct PayOnceThenFail(std::sync::atomic::AtomicUsize);

            #[async_trait::async_trait]
            impl crate::llm::LlmProvider for PayOnceThenFail {
                async fn chat(
                    &self,
                    _: &[crate::llm::Message],
                    _: Option<&[crate::tools::ToolDefinition]>,
                ) -> Result<crate::llm::LlmResponse> {
                    match self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst) {
                        0 => Ok(crate::llm::LlmResponse {
                            tool_calls: vec![crate::llm::ToolCall::new("1", "pay", "{}")],
                            ..Default::default()
                        }),
                        1 => Ok(crate::llm::LlmResponse {
                            content: "paid-1".to_string(),
                            ..Default::default()
                        }),
                        _ => Err(LlmFailure::new(LlmErrorKind::Server, "boom").into()),
                    }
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

            let (pay_tool, paid) = pay();
            let provider = Arc::new(PayOnceThenFail::default());
            let agent = Agent::new()
                .llm_provider(provider)
                .tool(pay_tool)
                .build()
                .unwrap();

            let mut task = Task::new("Pay {{item}}")
                .loop_task()
                .loop_over("items")
                .variable("items", serde_json::json!(["inv-1", "inv-2"]))
                .build();

            let err = task.execute(&agent).await.unwrap_err();
            assert_eq!(paid.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert!(err.has_effects() && !err.is_retryable(), "{err}");
            assert_eq!(err.partial_run().unwrap().tool_calls.len(), 1);
            assert!(task.is_failed());
        }

        #[tokio::test]
        async fn loop_multi_iteration_run_interrupted_merges_effects_without_double_wrapping() {
            #[derive(Default)]
            struct PayThenPayAndFail(std::sync::atomic::AtomicUsize);

            #[async_trait::async_trait]
            impl crate::llm::LlmProvider for PayThenPayAndFail {
                async fn chat(
                    &self,
                    _: &[crate::llm::Message],
                    _: Option<&[crate::tools::ToolDefinition]>,
                ) -> Result<crate::llm::LlmResponse> {
                    match self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst) {
                        0 => Ok(crate::llm::LlmResponse {
                            tool_calls: vec![crate::llm::ToolCall::new("pay_1", "pay", "{}")],
                            ..Default::default()
                        }),
                        1 => Ok(crate::llm::LlmResponse {
                            content: "paid-1".to_string(),
                            ..Default::default()
                        }),
                        2 => Ok(crate::llm::LlmResponse {
                            tool_calls: vec![crate::llm::ToolCall::new("pay_2", "pay", "{}")],
                            ..Default::default()
                        }),
                        _ => Err(LlmFailure::new(LlmErrorKind::Server, "boom-2").into()),
                    }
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

            let (pay_tool, paid) = pay();
            let provider = Arc::new(PayThenPayAndFail::default());
            let agent = Agent::new()
                .llm_provider(provider)
                .tool(pay_tool)
                .build()
                .unwrap();

            let mut task = Task::new("Pay {{item}}")
                .loop_task()
                .loop_over("items")
                .variable("items", serde_json::json!(["inv-1", "inv-2"]))
                .build();

            let err = task.execute(&agent).await.unwrap_err();
            assert_eq!(paid.load(std::sync::atomic::Ordering::SeqCst), 2);
            assert!(err.has_effects() && !err.is_retryable(), "{err}");
            assert_eq!(err.llm_failure().unwrap().kind, LlmErrorKind::Server);
            match &err {
                Error::RunInterrupted { source, run } => {
                    assert!(
                        !matches!(source.as_ref(), Error::RunInterrupted { .. }),
                        "RunInterrupted must not be double-wrapped: {err:?}"
                    );
                    let ids: Vec<&str> = run.tool_calls.iter().map(|c| c.id.as_str()).collect();
                    assert_eq!(ids, ["pay_1", "pay_2"]);
                }
                other => panic!("expected single RunInterrupted, got {other:?}"),
            }
        }

        #[tokio::test]
        async fn loop_condition_and_when_stop_independently() {
            // Both `condition` and `when` set: `condition` stops even while `when` is still true.
            let (agent, provider) = agent();
            provider.add_response(r#"{"decision": "retry", "score": 50}"#);
            provider.add_response(r#"{"decision": "done", "score": 50}"#);

            let mut cond_stops = Task::new("Refine")
                .name("refine")
                .loop_task()
                .condition("retry", vec!["refine".into()])
                .when("score < 80")
                .max_iterations(5)
                .build();
            let out = cond_stops.execute(&agent).await.unwrap();
            assert!(cond_stops.is_completed());
            assert_eq!(out.metadata.get("iterations"), Some(&serde_json::json!(2)));

            // Both `condition` and `when` set: `when` becoming false stops even while `condition` loops back.
            provider.add_response(r#"{"decision": "retry", "score": 50}"#);
            provider.add_response(r#"{"decision": "retry", "score": 90}"#);
            let mut when_stops = Task::new("Refine")
                .name("refine")
                .loop_task()
                .condition("retry", vec!["refine".into()])
                .when("score < 80")
                .max_iterations(5)
                .build();
            let out = when_stops.execute(&agent).await.unwrap();
            assert!(when_stops.is_completed());
            assert_eq!(out.metadata.get("iterations"), Some(&serde_json::json!(2)));
        }

        #[tokio::test]
        async fn loop_over_rejects_json_object_and_non_list_scalars_in_context() {
            let (agent, provider) = agent();
            for bad in [
                r#"{"a": 1, "b": 2}"#,
                "null",
                "true",
                "42",
                "[]",
                r#""""#,
            ] {
                let mut task = Task::new("Process {{item}}")
                    .loop_task()
                    .loop_over("items")
                    .build();
                let ctx = HashMap::from([("items".to_string(), bad.to_string())]);
                let err = task.execute_with_context(&agent, &ctx).await.unwrap_err();
                assert!(matches!(err, Error::Config(_)), "for {bad}: {err:?}");
                assert_eq!(task.status, TaskStatus::NotStarted);
            }
            assert!(provider.requests().is_empty());

            // JSON-encoded string still parses as comma/newline items.
            provider.add_response("r1");
            provider.add_response("r2");
            let mut ok_task = Task::new("Process {{item}}")
                .loop_task()
                .loop_over("items")
                .build();
            let ctx = HashMap::from([("items".to_string(), r#""alpha, beta""#.to_string())]);
            let out = ok_task.execute_with_context(&agent, &ctx).await.unwrap();
            assert_eq!(out.raw, "r1\n\nr2");
        }

        #[tokio::test]
        async fn then_or_else_task_without_when_fails_fast_with_config_error() {
            let (agent, provider) = agent();
            for mut task in [
                Task::new("Step").then_task("next").build(),
                Task::new("Step").else_task("fallback").build(),
                Task::new("Step")
                    .then_task("next")
                    .else_task("fallback")
                    .build(),
            ] {
                let err = task.execute(&agent).await.unwrap_err();
                assert!(matches!(err, Error::Config(_)), "{err:?}");
                assert!(err.to_string().contains("when"), "{err}");
                assert_eq!(task.status, TaskStatus::NotStarted);
            }
            assert!(provider.requests().is_empty());
        }
    }
}
