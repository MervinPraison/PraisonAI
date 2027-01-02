//! Workflow system for PraisonAI
//!
//! This module provides multi-agent workflow patterns:
//! - AgentTeam: Coordinates multiple agents
//! - AgentFlow: Defines workflow execution patterns
//! - Route, Parallel, Loop, Repeat: Workflow patterns
//!
//! # Failures
//!
//! A workflow succeeds only if every agent it ran succeeded. Otherwise `start`
//! and `run` return [`Error::AgentFailures`] with the name and the typed error
//! of each agent that failed. Agents that run side by side all finish first; in
//! a sequence, the first failure stops it. What the other agents produced is
//! not lost: `execute` returns it next to the outcome, in a [`WorkflowRun`].
//!
//! The exception is a hierarchical team, whose manager is told when a worker
//! fails and decides how to go on.
//!
//! # Agents remember
//!
//! A workflow does not touch the memory of its agents. An agent that runs again,
//! in a [`Loop`], a [`Repeat`] or a second run of the workflow, sees its earlier
//! turns. Build it with `.memory(false)` if each step should start fresh.

use futures::StreamExt;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use tokio::sync::OnceCell;

use crate::agent::{Agent, RunOutput, ToolCallRecord};
use crate::conditions::{ConditionProtocol, ExpressionCondition};
use crate::display;
use crate::error::{AgentFailure, Error, Result};
use crate::handoff::{self, ContextPolicy, Handoff, HandoffConfig};
use crate::sync::catch_panic;
use crate::task::{record_started_tools, OnError, Task, TaskOutput, TaskType};

/// Most agents running at once, unless set. The same as an agent's own limit
/// for tools.
const DEFAULT_MAX_PARALLEL: usize = 5;

/// Default maximum task executions allowed in [`AgentTeam::execute_tasks`].
const DEFAULT_MAX_TASK_STEPS: usize = 50;

/// Process type for workflow execution
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Process {
    /// Execute agents sequentially
    #[default]
    Sequential,
    /// Execute agents in parallel
    Parallel,
    /// A manager agent delegates to the others and combines their work. Needs
    /// [`AgentTeamBuilder::manager`].
    Hierarchical,
}

/// Step result from workflow execution
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepResult {
    /// Agent name that produced this result
    pub agent: String,
    /// The output content
    pub output: String,
    /// Whether the step succeeded
    pub success: bool,
    /// Error message if failed
    pub error: Option<String>,
}

impl StepResult {
    /// Create a successful step result
    pub fn success(agent: impl Into<String>, output: impl Into<String>) -> Self {
        Self {
            agent: agent.into(),
            output: output.into(),
            success: true,
            error: None,
        }
    }

    /// Create a failed step result
    pub fn failure(agent: impl Into<String>, error: impl Into<String>) -> Self {
        Self {
            agent: agent.into(),
            output: String::new(),
            success: false,
            error: Some(error.into()),
        }
    }
}

/// Workflow context passed between agents
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkflowContext {
    /// Variables. `{{name}}` in the task is replaced by their value when the
    /// context is passed to `execute_with`. A successful agent sets
    /// `<agent name>_output`.
    pub variables: std::collections::HashMap<String, String>,
    /// Results from previous steps
    pub results: Vec<StepResult>,
}

impl WorkflowContext {
    /// Create a new empty context
    pub fn new() -> Self {
        Self::default()
    }

    /// Set a variable
    pub fn set(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.variables.insert(key.into(), value.into());
    }

    /// Get a variable
    pub fn get(&self, key: &str) -> Option<&String> {
        self.variables.get(key)
    }

    /// Add a step result
    pub fn add_result(&mut self, result: StepResult) {
        // A failed step has no output, and must not hide an earlier one.
        if result.success {
            let var_name = format!("{}_output", result.agent);
            self.variables.insert(var_name, result.output.clone());
        }
        self.results.push(result);
    }

    /// Get the last result
    pub fn last_result(&self) -> Option<&StepResult> {
        self.results.last()
    }
}

/// Everything one run of a workflow produced.
#[derive(Debug)]
#[non_exhaustive]
pub struct WorkflowRun {
    /// The final output, or why there is none.
    pub outcome: Result<String>,
    /// One result for each time an agent ran, also the failed ones, and the
    /// variables. Agents that ran side by side are in the order in which they
    /// were added.
    pub context: WorkflowContext,
}

/// A run in progress: runs agents and records what they did.
struct Runner {
    context: WorkflowContext,
    verbose: bool,
    max_parallel: usize,
    /// Tool calls that the agents that succeeded had started, without the values
    /// they returned: a long loop would pile those up. An agent that failed has
    /// its own calls in its error.
    tool_calls: Vec<ToolCallRecord>,
}

impl Runner {
    fn new(mut context: WorkflowContext, task: &str) -> (Self, String) {
        // Same rules for `{{name}}` as in a task's description.
        let task = Task::new(task)
            .build()
            .substitute_variables(&context.variables);
        context.set("task", &task);
        let runner = Self {
            context,
            verbose: false,
            max_parallel: DEFAULT_MAX_PARALLEL,
            tool_calls: Vec::new(),
        };
        (runner, task)
    }

    fn finish(self, outcome: Result<String>) -> WorkflowRun {
        WorkflowRun {
            outcome: outcome.map_err(|error| merge_prior_tool_calls(error, self.tool_calls)),
            context: self.context,
        }
    }

    /// Run one agent without recording it.
    async fn ask(&self, agent: &Agent, prompt: &str) -> Result<RunOutput> {
        self.report(|| display::display_generating(agent.name(), "started"));
        let outcome = handoff::run_contained(agent, prompt).await;
        self.report(|| match &outcome {
            Ok(output) => display::display_interaction(agent.name(), &output.content, None),
            Err(error) => display::display_error(Some(agent.name()), &error.to_string()),
        });
        outcome
    }

    /// Display something if verbose. A bug in a display callback must not cost
    /// the run and what its agents did so far.
    fn report(&self, show: impl FnOnce()) {
        if self.verbose {
            if let Err(error) = catch_panic(show) {
                tracing::error!(%error, "display callback failed");
            }
        }
    }

    fn record(
        &mut self,
        agent: &Agent,
        outcome: Result<RunOutput>,
    ) -> std::result::Result<String, AgentFailure> {
        let outcome = outcome.map(|output| {
            let started = output.tool_calls.into_iter().filter(|call| call.started);
            self.tool_calls.extend(started.map(|mut call| {
                call.result.value = serde_json::Value::Null;
                call
            }));
            output.content
        });
        self.context.add_result(match &outcome {
            Ok(output) => StepResult::success(agent.name(), output),
            Err(error) => StepResult::failure(agent.name(), error.to_string()),
        });
        outcome.map_err(|error| AgentFailure::new(agent.name(), error))
    }

    /// Run one agent.
    async fn step(&mut self, agent: &Agent, prompt: &str) -> Result<String> {
        let outcome = self.ask(agent, prompt).await;
        self.record(agent, outcome)
            .map_err(|failure| Error::AgentFailures(vec![failure]))
    }

    /// Run agents side by side on the same prompt. Returns their outputs in the
    /// order of the agents.
    async fn parallel(&mut self, agents: &[Arc<Agent>], prompt: &str) -> Result<Vec<String>> {
        let asks: Vec<_> = agents.iter().map(|agent| self.ask(agent, prompt)).collect();
        let outcomes: Vec<_> = futures::stream::iter(asks)
            .buffered(self.max_parallel)
            .collect()
            .await;

        let mut outputs = Vec::new();
        let mut failures = Vec::new();
        for (agent, outcome) in agents.iter().zip(outcomes) {
            match self.record(agent, outcome) {
                Ok(output) => outputs.push(output),
                Err(failure) => failures.push(failure),
            }
        }
        if failures.is_empty() {
            Ok(outputs)
        } else {
            Err(Error::AgentFailures(failures))
        }
    }
}

/// Prepend tool calls that started in earlier iterations or tasks onto `error`
/// without double-wrapping [`Error::RunInterrupted`] or dropping prior effects.
pub(crate) fn merge_prior_tool_calls(
    error: Error,
    mut earlier: Vec<ToolCallRecord>,
) -> Error {
    if earlier.is_empty() {
        return error;
    }
    match error {
        Error::RunInterrupted { mut run, source } => {
            earlier.extend(run.tool_calls);
            run.tool_calls = earlier;
            Error::RunInterrupted { run, source }
        }
        Error::MaxIterations(mut run) => {
            earlier.extend(run.tool_calls);
            run.tool_calls = earlier;
            Error::MaxIterations(run)
        }
        Error::InvalidOutput { problem, mut run } => {
            earlier.extend(run.tool_calls);
            run.tool_calls = earlier;
            Error::InvalidOutput { problem, run }
        }
        Error::WithContext { context, source } => Error::WithContext {
            context,
            source: Box::new(merge_prior_tool_calls(*source, earlier)),
        },
        Error::AgentFailures(mut failures) => {
            for failure in &mut failures {
                failure.others_had_effects = true;
            }
            Error::AgentFailures(failures)
        }
        other => Error::RunInterrupted {
            source: Box::new(other),
            run: Box::new(RunOutput {
                tool_calls: earlier,
                ..RunOutput::default()
            }),
        },
    }
}

fn check_max_parallel(max_parallel: usize) -> Result<()> {
    if max_parallel == 0 {
        return Err(Error::config("max_parallel must be at least 1"));
    }
    Ok(())
}

fn hierarchical_prompt(task: &str) -> String {
    format!(
        "You manage a team. Your tools delegate work to its members. Give each member a \
         complete, self-contained task: they see neither this conversation nor each other's \
         work. If one fails, try again differently or say what is missing. If the failure \
         says that tools had already run or that it timed out, do not give out that work \
         again, because it may be done in part: say what happened. Then combine their work \
         into one final answer.\n\nThe task:\n{task}"
    )
}

/// Agent team for multi-agent workflows
///
/// Coordinates multiple agents to work together on tasks. See [`Process`] for
/// the ways to do that, and the [module](self) for what happens on a failure.
///
/// # Example
///
/// ```no_run
/// use praisonai::{Agent, AgentTeam, Process};
///
/// # async fn demo() -> praisonai::Result<()> {
/// let team = AgentTeam::new()
///     .agent(Agent::new().name("researcher").build()?)
///     .agent(Agent::new().name("writer").build()?)
///     .process(Process::Sequential)
///     .build();
///
/// let result = team.start("Research and write about AI").await?;
/// # Ok(())
/// # }
/// ```
pub struct AgentTeam {
    agents: Vec<Arc<Agent>>,
    process: Process,
    verbose: bool,
    max_parallel: usize,
    manager: Option<Arc<Agent>>,
    /// Set once the manager has its delegation tools.
    manager_ready: OnceCell<()>,
}

impl AgentTeam {
    /// Check if verbose mode is enabled
    pub fn is_verbose(&self) -> bool {
        self.verbose
    }
}

impl AgentTeam {
    /// Create a new agent team builder
    #[allow(clippy::new_ret_no_self)]
    pub fn new() -> AgentTeamBuilder {
        AgentTeamBuilder::new()
    }

    /// Run the team with a task
    ///
    /// - Sequential: each agent gets the task and the output of the agent before
    ///   it. Returns the last output.
    /// - Parallel: every agent gets the task. Returns all outputs, each under a
    ///   heading with the agent's name.
    /// - Hierarchical: the manager gets the task, and the other agents as tools.
    ///   Returns the manager's answer.
    ///
    /// # Errors
    ///
    /// [`Error::AgentFailures`] if an agent failed. A team that cannot work, such
    /// as one without agents or a hierarchical one without manager, fails before
    /// any model is called.
    pub async fn start(&self, task: &str) -> Result<String> {
        self.execute(task).await.outcome
    }

    /// Alias for start
    pub async fn run(&self, task: &str) -> Result<String> {
        self.start(task).await
    }

    /// Like [`start`](Self::start), but also returns what each agent did, even
    /// if the run failed.
    pub async fn execute(&self, task: &str) -> WorkflowRun {
        self.execute_with(task, WorkflowContext::new()).await
    }

    /// Like [`execute`](Self::execute), starting from this context: its
    /// variables fill `{{name}}` in the task, and new results are added to it.
    pub async fn execute_with(&self, task: &str, context: WorkflowContext) -> WorkflowRun {
        let (mut runner, task) = Runner::new(context, task);
        runner.verbose = self.verbose;
        runner.max_parallel = self.max_parallel;
        let outcome = self.run_process(&mut runner, &task).await;
        runner.finish(outcome)
    }

    async fn run_process(&self, runner: &mut Runner, task: &str) -> Result<String> {
        check_max_parallel(self.max_parallel)?;
        if self.agents.is_empty() {
            return Err(Error::config("the team has no agents"));
        }
        match (self.process, &self.manager) {
            (Process::Sequential, None) => self.run_sequential(runner, task).await,
            (Process::Parallel, None) => self.run_parallel(runner, task).await,
            (Process::Hierarchical, Some(manager)) => {
                self.run_hierarchical(runner, manager, task).await
            }
            (Process::Hierarchical, None) => Err(Error::config(
                "a hierarchical team needs a manager: set one with `AgentTeamBuilder::manager`, \
                 or use the sequential process",
            )),
            (process, Some(_)) => Err(Error::config(format!(
                "a {process:?} team has no use for a manager; use `Process::Hierarchical`"
            ))),
        }
    }

    async fn run_sequential(&self, runner: &mut Runner, task: &str) -> Result<String> {
        let mut previous: Option<(&str, String)> = None;
        for agent in &self.agents {
            let prompt = match &previous {
                None => task.to_string(),
                Some((name, output)) => {
                    format!("{task}\n\nOutput of the previous agent ({name}):\n{output}")
                }
            };
            previous = Some((agent.name(), runner.step(agent, &prompt).await?));
        }
        previous
            .map(|(_, output)| output)
            .ok_or_else(|| Error::workflow("No results from workflow"))
    }

    async fn run_parallel(&self, runner: &mut Runner, task: &str) -> Result<String> {
        let outputs = runner.parallel(&self.agents, task).await?;
        let sections: Vec<String> = self
            .agents
            .iter()
            .zip(outputs)
            .map(|(agent, output)| format!("## {}\n{}", agent.name(), output))
            .collect();
        Ok(sections.join("\n\n"))
    }

    /// Prepare a hierarchical team's manager by binding every worker as a
    /// delegation tool and formatting the hierarchical coordination prompt.
    ///
    /// Callers that need streaming events (such as the CLI) can drive the
    /// returned manager directly while sharing the exact delegation tools and
    /// prompt contract of [`AgentTeam::start`].
    pub async fn prepare_hierarchical(&self, task: &str) -> Result<(Arc<Agent>, String)> {
        if self.process != Process::Hierarchical {
            return Err(Error::config(format!(
                "a {:?} team has no use for a manager; use `Process::Hierarchical`",
                self.process
            )));
        }
        if self.agents.is_empty() {
            return Err(Error::workflow("No agents in team"));
        }
        let manager = self
            .manager
            .as_ref()
            .ok_or_else(|| Error::config("hierarchical process requires a manager"))?;
        self.manager_ready
            .get_or_try_init(|| self.give_workers_to(manager))
            .await?;
        Ok((Arc::clone(manager), hierarchical_prompt(task)))
    }

    async fn run_hierarchical(
        &self,
        runner: &mut Runner,
        manager: &Arc<Agent>,
        task: &str,
    ) -> Result<String> {
        self.manager_ready
            .get_or_try_init(|| self.give_workers_to(manager))
            .await?;
        let prompt = hierarchical_prompt(task);
        let (outcome, delegated) = handoff::record_handoffs(runner.ask(manager, &prompt)).await;
        for work in delegated {
            runner.context.add_result(StepResult {
                agent: work.target_agent.unwrap_or_default(),
                output: work.response.unwrap_or_default(),
                success: work.success,
                error: work.error,
            });
        }
        runner
            .record(manager, outcome)
            .map_err(|failure| Error::AgentFailures(vec![failure]))
    }

    /// Add every worker as a tool of the manager.
    async fn give_workers_to(&self, manager: &Arc<Agent>) -> Result<()> {
        /// How much of a worker's instructions the manager sees.
        const MAX_ROLE_CHARS: usize = 500;
        let config = HandoffConfig::new()
            .context_policy(ContextPolicy::None)
            .timeout_seconds(0.0)
            .max_concurrent(0);
        let mut names = HashMap::new();
        let mut tools = Vec::new();
        for worker in &self.agents {
            if worker.name() == manager.name() {
                return Err(Error::config(format!(
                    "the manager and an agent of its team are both named {:?}; give them \
                     different names",
                    worker.name()
                )));
            }
            let tool_name = handoff::agent_tool_name("delegate_to_", worker.name());
            if let Some(other) = names.insert(tool_name.clone(), worker.name()) {
                return Err(Error::config(format!(
                    "two agents are named {other:?} and {:?}; the manager could not tell them \
                     apart",
                    worker.name()
                )));
            }
            let role = display::clean_display_content(worker.instructions(), MAX_ROLE_CHARS);
            let delegation = Handoff::new(worker.name())
                .tool_name(tool_name)
                .tool_description(format!(
                    "Delegate a task to {}, whose instructions are: {role}",
                    worker.name()
                ))
                .config(config.clone());
            tools.push(delegation.bind(Arc::clone(worker))?.to_tool(manager)?);
        }
        for tool in tools {
            manager.add_tool(tool).await;
        }
        Ok(())
    }

    /// Execute a list or graph of [`Task`]s with conditional branching and loops.
    ///
    /// Uses a default limit of 50 task executions; call
    /// [`execute_tasks_with_limit`](Self::execute_tasks_with_limit) to override it.
    ///
    /// When no task declares explicit routing (`next_tasks`, `condition`, `then_task`,
    /// `else_task`, `is_start`, or [`TaskType::Decision`]), tasks run sequentially in
    /// slice order. Otherwise execution starts at the first `is_start` task (or index `0`)
    /// and follows [`Task::resolve_next_tasks`] edges until the frontier empties or
    /// `"exit"` is reached.
    ///
    /// # Errors
    ///
    /// Fails before any model call on empty `tasks` or team, `max_steps == 0`, duplicate
    /// task names or IDs, invalid `when` syntax or `max_iterations == Some(0)`, unknown
    /// target references, or a pure unconditional cycle among `TaskType::Task` nodes.
    /// Returns [`Error::Workflow`] if `max_steps` is exceeded.
    pub async fn execute_tasks(
        &self,
        tasks: &mut [Task],
        initial_context: HashMap<String, String>,
    ) -> Result<Vec<TaskOutput>> {
        self.execute_tasks_with_limit(tasks, initial_context, DEFAULT_MAX_TASK_STEPS)
            .await
    }

    /// Like [`execute_tasks`](Self::execute_tasks), with an explicit upper bound on
    /// total task executions.
    pub async fn execute_tasks_with_limit(
        &self,
        tasks: &mut [Task],
        initial_context: HashMap<String, String>,
        max_steps: usize,
    ) -> Result<Vec<TaskOutput>> {
        if tasks.is_empty() {
            return Err(Error::config("the task list is empty"));
        }
        if self.agents.is_empty() {
            return Err(Error::config("the team has no agents"));
        }
        if max_steps == 0 {
            return Err(Error::config("max_steps must be at least 1"));
        }

        // Pre-flight validation before any LLM call: build name/id indices, check configs,
        // verify all referenced targets exist, and reject static unconditional cycles.
        let mut by_name: HashMap<String, usize> = HashMap::new();
        let mut by_id: HashMap<String, usize> = HashMap::new();
        for (idx, task) in tasks.iter().enumerate() {
            if by_id.insert(task.id.clone(), idx).is_some() {
                return Err(Error::config(format!(
                    "duplicate task id {:?}",
                    task.id
                )));
            }
            if let Some(name) = &task.name {
                if by_name.insert(name.clone(), idx).is_some() {
                    return Err(Error::config(format!("duplicate task name {name:?}")));
                }
            }
            task.validate_static()?;
        }

        let resolve_target = |target: &str| -> Option<usize> {
            by_name.get(target).or_else(|| by_id.get(target)).copied()
        };

        let mut unconditional_edges: Vec<Vec<usize>> = vec![Vec::new(); tasks.len()];
        let mut has_explicit_routing = false;

        for (idx, task) in tasks.iter().enumerate() {
            let check_target = |target: &str| -> Result<Option<usize>> {
                if target.trim().eq_ignore_ascii_case("exit") {
                    return Ok(None);
                }
                resolve_target(target).map(Some).ok_or_else(|| {
                    Error::config(format!(
                        "task {:?} references unknown target task {target:?}",
                        task.display_name()
                    ))
                })
            };

            let mut next_indices = Vec::new();
            for target in &task.next_tasks {
                if let Some(target_idx) = check_target(target)? {
                    next_indices.push(target_idx);
                }
            }
            for targets in task.condition.values() {
                for target in targets {
                    let _ = check_target(target)?;
                }
            }
            if let Some(target) = &task.then_task {
                let _ = check_target(target)?;
            }
            if let Some(target) = &task.else_task {
                let _ = check_target(target)?;
            }

            let loop_routes_externally = task.task_type == TaskType::Loop
                && task.condition.values().flatten().any(|target| {
                    !target.trim().eq_ignore_ascii_case("exit")
                        && !task.matches_identifier(target)
                });
            if !task.next_tasks.is_empty()
                || task.then_task.is_some()
                || task.else_task.is_some()
                || task.is_start
                || task.task_type == TaskType::Decision
                || (task.task_type != TaskType::Loop && !task.condition.is_empty())
                || loop_routes_externally
            {
                has_explicit_routing = true;
            }

            let has_exit = task
                .next_tasks
                .iter()
                .any(|target| target.trim().eq_ignore_ascii_case("exit"));
            if task.task_type == TaskType::Task
                && task.when.is_none()
                && task.condition.is_empty()
                && !has_exit
            {
                unconditional_edges[idx] = next_indices;
            }
        }

        // Static unconditional cycle detection (iterative 3-color DFS; no recursion).
        let mut color = vec![0u8; tasks.len()];
        for start in 0..tasks.len() {
            if color[start] != 0 {
                continue;
            }
            let mut stack = vec![(start, 0usize)];
            color[start] = 1;
            while let Some((node, edge_idx)) = stack.last_mut() {
                let current = *node;
                let edges = &unconditional_edges[current];
                if *edge_idx < edges.len() {
                    let next = edges[*edge_idx];
                    *edge_idx += 1;
                    match color[next] {
                        1 => {
                            return Err(Error::config(
                                "unconditional cycle detected in task graph",
                            ));
                        }
                        0 => {
                            color[next] = 1;
                            stack.push((next, 0));
                        }
                        _ => {}
                    }
                } else {
                    color[current] = 2;
                    stack.pop();
                }
            }
        }

        let start_idx = tasks.iter().position(|task| task.is_start).unwrap_or(0);
        let mut queue: VecDeque<usize> = VecDeque::from([start_idx]);
        let mut context = initial_context;
        let mut outputs: Vec<TaskOutput> = Vec::new();
        let mut tool_calls: Vec<ToolCallRecord> = Vec::new();
        let mut steps: usize = 0;

        while let Some(idx) = queue.pop_front() {
            if steps >= max_steps {
                return Err(merge_prior_tool_calls(
                    Error::workflow(format!(
                        "task workflow exceeded max_steps ({max_steps})"
                    )),
                    tool_calls,
                ));
            }
            steps += 1;

            let agent = Arc::clone(
                self.agents
                    .get(idx % self.agents.len())
                    .ok_or_else(|| Error::config("the team has no agents"))?,
            );
            let task = tasks
                .get_mut(idx)
                .ok_or_else(|| Error::workflow("task index out of bounds"))?;

            match task.execute_with_context_tracking(&agent, &context).await {
                Ok((output, started)) => {
                    tool_calls.extend(started);
                    context.insert("previous_output".to_string(), output.raw.clone());
                    context.insert(task.id.clone(), output.raw.clone());
                    if let Some(name) = &task.name {
                        context.insert(name.clone(), output.raw.clone());
                    }
                    if let Some(var) = &task.output_variable {
                        context.insert(var.clone(), output.raw.clone());
                    }

                    let next_indices: Vec<usize> = if !has_explicit_routing {
                        let should_advance = if task.task_type == TaskType::Task {
                            if let Some(expr) = &task.when {
                                let eval_ctx = task.build_eval_context(&context, Some(&output));
                                match ExpressionCondition::new(expr).try_evaluate(&eval_ctx) {
                                    Ok(passed) => passed,
                                    Err(error) => {
                                        return Err(merge_prior_tool_calls(error, tool_calls));
                                    }
                                }
                            } else {
                                true
                            }
                        } else {
                            true
                        };
                        if should_advance && idx + 1 < tasks.len() {
                            vec![idx + 1]
                        } else {
                            Vec::new()
                        }
                    } else {
                        let eval_ctx = task.build_eval_context(&context, Some(&output));
                        let next_targets = if task.task_type == TaskType::Loop
                            && task.loop_over.is_none()
                        {
                            let resolved = if !task.condition.is_empty()
                                && task.else_task.is_none()
                            {
                                let raw = task.resolve_condition_targets(&output);
                                if raw
                                    .iter()
                                    .any(|target| target.trim().eq_ignore_ascii_case("exit"))
                                {
                                    Vec::new()
                                } else {
                                    raw.into_iter()
                                        .filter(|target| !task.matches_identifier(target))
                                        .collect()
                                }
                            } else if task.when.is_some() && task.else_task.is_none() {
                                Vec::new()
                            } else {
                                match task.resolve_next_tasks(&output, &eval_ctx) {
                                    Ok(targets) => targets
                                        .into_iter()
                                        .filter(|target| !task.matches_identifier(target))
                                        .collect(),
                                    Err(error) => {
                                        return Err(merge_prior_tool_calls(error, tool_calls));
                                    }
                                }
                            };
                            if !resolved.is_empty() {
                                resolved
                            } else if task
                                .next_tasks
                                .iter()
                                .any(|target| target.trim().eq_ignore_ascii_case("exit"))
                            {
                                Vec::new()
                            } else {
                                task.next_tasks
                                    .iter()
                                    .filter(|target| !task.matches_identifier(target))
                                    .cloned()
                                    .collect()
                            }
                        } else {
                            match task.resolve_next_tasks(&output, &eval_ctx) {
                                Ok(targets) => targets,
                                Err(error) => {
                                    return Err(merge_prior_tool_calls(error, tool_calls));
                                }
                            }
                        };
                        let mut resolved = Vec::with_capacity(next_targets.len());
                        for target in next_targets {
                            if let Some(target_idx) = resolve_target(&target) {
                                resolved.push(target_idx);
                            }
                        }
                        resolved
                    };

                    outputs.push(output);
                    for next_idx in next_indices {
                        if !queue.contains(&next_idx) {
                            queue.push_back(next_idx);
                        }
                    }
                }
                Err(error) => {
                    if task.config.on_error == OnError::Continue {
                        if let Some(partial) = error.partial_run() {
                            record_started_tools(&mut tool_calls, partial);
                        }
                        if !has_explicit_routing {
                            if idx + 1 < tasks.len() && !queue.contains(&(idx + 1)) {
                                queue.push_back(idx + 1);
                            }
                        } else if !task
                            .next_tasks
                            .iter()
                            .any(|target| target.trim().eq_ignore_ascii_case("exit"))
                        {
                            for target in &task.next_tasks {
                                if let Some(target_idx) = resolve_target(target) {
                                    if !queue.contains(&target_idx) {
                                        queue.push_back(target_idx);
                                    }
                                }
                            }
                        }
                    } else {
                        return Err(merge_prior_tool_calls(error, tool_calls));
                    }
                }
            }
        }

        Ok(outputs)
    }

    /// Get the number of agents
    pub fn len(&self) -> usize {
        self.agents.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.agents.is_empty()
    }
}

impl Default for AgentTeam {
    fn default() -> Self {
        AgentTeamBuilder::new().build()
    }
}

/// Builder for AgentTeam
pub struct AgentTeamBuilder {
    agents: Vec<Arc<Agent>>,
    process: Process,
    verbose: bool,
    max_parallel: usize,
    manager: Option<Agent>,
}

impl AgentTeamBuilder {
    /// Create a new builder
    pub fn new() -> Self {
        Self {
            agents: Vec::new(),
            process: Process::Sequential,
            verbose: false,
            max_parallel: DEFAULT_MAX_PARALLEL,
            manager: None,
        }
    }

    /// Add an agent
    pub fn agent(mut self, agent: Agent) -> Self {
        self.agents.push(Arc::new(agent));
        self
    }

    /// Add an agent (Arc version)
    pub fn agent_arc(mut self, agent: Arc<Agent>) -> Self {
        self.agents.push(agent);
        self
    }

    /// Set the process type
    pub fn process(mut self, process: Process) -> Self {
        self.process = process;
        self
    }

    /// Set the manager of a [`Process::Hierarchical`] team.
    ///
    /// It is not one of the team's agents. The team gives it a tool named
    /// `delegate_to_<agent>` for each of them.
    pub fn manager(mut self, manager: Agent) -> Self {
        self.manager = Some(manager);
        self
    }

    /// Set how many agents of a [`Process::Parallel`] team may run at the same
    /// time (default 5).
    pub fn max_parallel(mut self, max: usize) -> Self {
        self.max_parallel = max;
        self
    }

    /// Report the start and the output or error of each agent through
    /// [`display`](crate::display): to its callbacks, or else to the terminal.
    /// Of a [`Process::Hierarchical`] team only the manager is reported.
    pub fn verbose(mut self, enabled: bool) -> Self {
        self.verbose = enabled;
        self
    }

    /// Build the team
    pub fn build(self) -> AgentTeam {
        AgentTeam {
            agents: self.agents,
            process: self.process,
            verbose: self.verbose,
            max_parallel: self.max_parallel,
            manager: self.manager.map(Arc::new),
            manager_ready: OnceCell::new(),
        }
    }
}

impl Default for AgentTeamBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// AgentFlow - Workflow definition with patterns
///
/// Defines complex workflow patterns like Route, Parallel, Loop.
///
/// A flow is a pipeline: the output of a step is the whole input of the next
/// one, which does not see the original input. Use a sequential [`AgentTeam`]
/// if every agent needs the original task.
pub struct AgentFlow {
    steps: Vec<FlowStep>,
    max_parallel: usize,
}

/// A step in a workflow
pub enum FlowStep {
    /// Execute a single agent
    Agent(Arc<Agent>),
    /// Route to different agents based on condition
    Route(Route),
    /// Execute agents in parallel; their outputs are joined by a blank line
    Parallel(Parallel),
    /// Loop over items
    Loop(Loop),
    /// Repeat a step
    Repeat(Repeat),
}

/// Route pattern - conditional branching
///
/// Without `if_false`, input that does not meet the condition goes on to the
/// next step unchanged.
pub struct Route {
    /// Condition function
    pub condition: Box<dyn Fn(&str) -> bool + Send + Sync>,
    /// Agent to use if condition is true
    pub if_true: Arc<Agent>,
    /// Agent to use if condition is false
    pub if_false: Option<Arc<Agent>>,
}

/// Parallel pattern - concurrent execution
pub struct Parallel {
    /// Agents to run in parallel
    pub agents: Vec<Arc<Agent>>,
}

/// Loop pattern - iterate over items
///
/// The agent gets the step's input with one item at a time, in order. The
/// outputs are joined by a blank line. No items is an error.
pub struct Loop {
    /// Agent to execute for each item
    pub agent: Arc<Agent>,
    /// Items to iterate over
    pub items: Vec<String>,
}

/// Repeat pattern - repeat execution
///
/// The agent gets its own output as the next input. Zero times is an error.
pub struct Repeat {
    /// Agent to repeat
    pub agent: Arc<Agent>,
    /// Number of times to repeat
    pub times: usize,
}

impl AgentFlow {
    /// Create a new workflow
    pub fn new() -> Self {
        Self {
            steps: Vec::new(),
            max_parallel: DEFAULT_MAX_PARALLEL,
        }
    }

    /// Add a step
    pub fn step(mut self, step: FlowStep) -> Self {
        self.steps.push(step);
        self
    }

    /// Add an agent step
    pub fn agent(self, agent: Agent) -> Self {
        self.step(FlowStep::Agent(Arc::new(agent)))
    }

    /// Set how many agents of a [`Parallel`] step may run at the same time
    /// (default 5).
    pub fn max_parallel(mut self, max: usize) -> Self {
        self.max_parallel = max;
        self
    }

    /// Execute the workflow
    ///
    /// # Errors
    ///
    /// [`Error::AgentFailures`] if an agent failed; the flow stops at that step.
    /// A flow without steps, or with a step that would run nothing, fails before
    /// any model is called.
    pub async fn run(&self, input: &str) -> Result<String> {
        self.execute(input).await.outcome
    }

    /// Like [`run`](Self::run), but also returns what each agent did, even if
    /// the run failed.
    pub async fn execute(&self, input: &str) -> WorkflowRun {
        self.execute_with(input, WorkflowContext::new()).await
    }

    /// Like [`execute`](Self::execute), starting from this context: its
    /// variables fill `{{name}}` in the input, and new results are added to it.
    pub async fn execute_with(&self, input: &str, context: WorkflowContext) -> WorkflowRun {
        let (mut runner, input) = Runner::new(context, input);
        runner.max_parallel = self.max_parallel;
        let outcome = self.run_steps(&mut runner, input).await;
        runner.finish(outcome)
    }

    fn validate(&self) -> Result<()> {
        check_max_parallel(self.max_parallel)?;
        if self.steps.is_empty() {
            return Err(Error::config("the flow has no steps"));
        }
        for (index, step) in self.steps.iter().enumerate() {
            let problem = match step {
                FlowStep::Parallel(parallel) if parallel.agents.is_empty() => {
                    "a parallel step without agents"
                }
                FlowStep::Loop(each) if each.items.is_empty() => "a loop without items",
                FlowStep::Repeat(repeat) if repeat.times == 0 => "a repeat of 0 times",
                _ => continue,
            };
            return Err(Error::config(format!(
                "step {} of the flow is {problem}, so it would run nothing",
                index + 1
            )));
        }
        Ok(())
    }

    async fn run_steps(&self, runner: &mut Runner, input: String) -> Result<String> {
        self.validate()?;
        let mut current = input;
        for step in &self.steps {
            current = match step {
                FlowStep::Agent(agent) => runner.step(agent, &current).await?,
                FlowStep::Route(route) => {
                    let condition = AssertUnwindSafe(|| (route.condition)(&current));
                    let matched = catch_unwind(condition)
                        .map_err(|_| Error::workflow("the condition of a route panicked"))?;
                    match (matched, &route.if_false) {
                        (true, _) => runner.step(&route.if_true, &current).await?,
                        (false, Some(agent)) => runner.step(agent, &current).await?,
                        (false, None) => current,
                    }
                }
                FlowStep::Parallel(parallel) => {
                    let outputs = runner.parallel(&parallel.agents, &current).await?;
                    outputs.join("\n\n")
                }
                FlowStep::Loop(each) => {
                    let mut outputs = Vec::new();
                    for item in &each.items {
                        let prompt = format!("{current}\n\nItem: {item}");
                        outputs.push(runner.step(&each.agent, &prompt).await?);
                    }
                    outputs.join("\n\n")
                }
                FlowStep::Repeat(repeat) => {
                    for _ in 0..repeat.times {
                        current = runner.step(&repeat.agent, &current).await?;
                    }
                    current
                }
            };
        }
        Ok(current)
    }
}

impl Default for AgentFlow {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_workflow_context() {
        let mut ctx = WorkflowContext::new();
        ctx.set("key", "value");
        assert_eq!(ctx.get("key"), Some(&"value".to_string()));
    }

    #[test]
    fn test_step_result() {
        let success = StepResult::success("agent1", "output");
        assert!(success.success);

        let failure = StepResult::failure("agent1", "error");
        assert!(!failure.success);
    }

    #[test]
    fn test_agent_team_builder() {
        let team = AgentTeam::new()
            .process(Process::Parallel)
            .verbose(true)
            .build();

        assert!(team.is_empty());
    }

    use crate::error::{LlmErrorKind, LlmFailure};
    use crate::handoff::tests::SlowProvider;
    use crate::llm::{LlmProvider, LlmResponse, Message, MockLlmProvider, ToolCall};
    use crate::tools::{FunctionTool, ToolDefinition};
    use std::sync::atomic::Ordering;

    fn mock(replies: &[&str]) -> Arc<MockLlmProvider> {
        let llm = MockLlmProvider::new();
        for reply in replies {
            llm.add_response(*reply);
        }
        Arc::new(llm)
    }

    fn agent(name: &str, llm: &Arc<MockLlmProvider>) -> Agent {
        Agent::new()
            .name(name)
            .llm_provider(llm.clone())
            .build()
            .unwrap()
    }

    fn rate_limited() -> Error {
        LlmFailure::new(LlmErrorKind::RateLimited, "slow down").into()
    }

    fn last_prompt(llm: &MockLlmProvider) -> String {
        llm.requests()
            .last()
            .unwrap()
            .last()
            .unwrap()
            .content
            .clone()
    }

    fn agents_of(run: &WorkflowRun) -> Vec<(&str, bool)> {
        let results = run.context.results.iter();
        results.map(|r| (r.agent.as_str(), r.success)).collect()
    }

    #[tokio::test]
    async fn sequential_agents_see_the_task_and_the_previous_output_once() {
        let llms = [mock(&["FACTS"]), mock(&["DRAFT"]), mock(&["FINAL"])];
        let team = AgentTeam::new()
            .agent(agent("researcher", &llms[0]))
            .agent(agent("writer", &llms[1]))
            .agent(agent("editor", &llms[2]))
            .build();

        assert_eq!(team.start("Write about Rust").await.unwrap(), "FINAL");

        assert_eq!(last_prompt(&llms[0]), "Write about Rust");
        assert_eq!(
            last_prompt(&llms[1]),
            "Write about Rust\n\nOutput of the previous agent (researcher):\nFACTS"
        );
        assert_eq!(
            last_prompt(&llms[2]),
            "Write about Rust\n\nOutput of the previous agent (writer):\nDRAFT"
        );
    }

    #[tokio::test]
    async fn sequential_failure_stops_and_keeps_earlier_results() {
        let (good, bad, unused) = (mock(&["FACTS"]), mock(&[]), mock(&[]));
        bad.add_error(rate_limited());
        let team = AgentTeam::new()
            .agent(agent("researcher", &good))
            .agent(agent("writer", &bad))
            .agent(agent("editor", &unused))
            .build();

        let run = team.execute("go").await;

        assert_eq!(agents_of(&run), [("researcher", true), ("writer", false)]);
        assert_eq!(run.context.get("researcher_output").unwrap(), "FACTS");
        assert_eq!(run.context.get("writer_output"), None);
        assert!(unused.requests().is_empty());
        let error = run.outcome.unwrap_err();
        assert!(error.to_string().contains("writer"), "{error}");
        assert_eq!(error.llm_failure().unwrap().kind, LlmErrorKind::RateLimited);
    }

    #[tokio::test]
    async fn parallel_failures_are_all_reported_with_partial_results() {
        let (a, b, c) = (mock(&[]), mock(&["fine"]), mock(&[]));
        a.add_error(rate_limited());
        c.add_error(Error::memory("disk full"));
        let team = AgentTeam::new()
            .agent(agent("a", &a))
            .agent(agent("b", &b))
            .agent(agent("c", &c))
            .process(Process::Parallel)
            .build();

        let run = team.execute("go").await;

        assert_eq!(agents_of(&run), [("a", false), ("b", true), ("c", false)]);
        assert_eq!(run.context.results[1].output, "fine");
        match run.outcome {
            Err(Error::AgentFailures(failures)) => {
                assert_eq!(failures.len(), 2);
                assert_eq!(failures[0].agent, "a");
                assert!(failures[0].error.is_retryable());
                assert!(matches!(failures[1].error, Error::Memory(_)));
            }
            other => panic!("unexpected outcome: {other:?}"),
        }
    }

    #[tokio::test]
    async fn parallel_start_fails_if_one_agent_fails() {
        let (a, b) = (mock(&["fine"]), mock(&[]));
        b.add_error(rate_limited());
        let team = AgentTeam::new()
            .agent(agent("a", &a))
            .agent(agent("b", &b))
            .process(Process::Parallel)
            .build();

        assert!(team.start("go").await.unwrap_err().is_retryable());
        // The error was used up, so now both answer, in the order of the agents.
        assert_eq!(
            team.start("go").await.unwrap(),
            "## a\nMock response\n\n## b\nMock response"
        );
    }

    /// Running it again would repeat what the tools of the first agent did.
    #[tokio::test]
    async fn a_failure_after_another_agents_tools_is_not_retryable() {
        let payer = || {
            let llm = mock(&["", "paid"]);
            llm.add_tool_calls(vec![ToolCall::new("1", "pay", "{}")]);
            let pay = FunctionTool::new("pay", "", serde_json::json!({"type": "object"}), |_| {
                std::future::ready(Ok("ok".into()))
            });
            let payer = Agent::new().name("payer").llm_provider(llm).tool(pay);
            payer.build().unwrap()
        };
        let failing = || {
            let llm = mock(&[]);
            llm.add_error(rate_limited());
            agent("writer", &llm)
        };
        for process in [Process::Sequential, Process::Parallel] {
            let team = AgentTeam::new().agent(payer()).agent(failing());
            let error = team.process(process).build().start("go").await.unwrap_err();
            assert!(error.llm_failure().unwrap().kind.is_retryable());
            assert!(error.has_effects() && !error.is_retryable(), "{error}");
        }

        let flow = AgentFlow::new()
            .step(FlowStep::Agent(Arc::new(payer())))
            .step(FlowStep::Route(Route {
                condition: Box::new(|_| panic!("bug")),
                if_true: Arc::new(failing()),
                if_false: None,
            }));
        let error = flow.run("go").await.unwrap_err();
        assert!(error.has_effects(), "{error}");
        let calls = &error.partial_run().unwrap().tool_calls;
        assert_eq!(calls.len(), 1);
        assert!(calls[0].result.success && calls[0].result.value.is_null());
    }

    #[tokio::test]
    async fn a_panicking_agent_fails_alone() {
        let panicking = Agent::new()
            .name("broken")
            .llm_provider(Arc::new(SlowProvider {
                panics: true,
                ..Default::default()
            }))
            .build()
            .unwrap();
        let team = AgentTeam::new()
            .agent(panicking)
            .agent(agent("ok", &mock(&["fine"])))
            .process(Process::Parallel)
            .build();

        let run = team.execute("go").await;

        assert_eq!(agents_of(&run), [("broken", false), ("ok", true)]);
        let error = run.outcome.unwrap_err().to_string();
        assert!(error.contains("panicked"), "{error}");
    }

    #[tokio::test]
    async fn parallel_concurrency_is_bounded() {
        let llm = Arc::new(SlowProvider::default());
        let agents: Vec<_> = (0..6)
            .map(|i| {
                let agent = Agent::new().name(format!("a{i}")).llm_provider(llm.clone());
                Arc::new(agent.build().unwrap())
            })
            .collect();
        let mut team = AgentTeam::new().process(Process::Parallel).max_parallel(2);
        for agent in &agents {
            team = team.agent_arc(agent.clone());
        }
        let run = team.build().execute("go").await;
        assert_eq!(run.context.results.len(), 6);
        assert_eq!(run.context.results[5].agent, "a5");
        assert_eq!(llm.most.load(Ordering::SeqCst), 2);

        llm.most.store(0, Ordering::SeqCst);
        let flow = AgentFlow::new().step(FlowStep::Parallel(Parallel { agents }));
        flow.max_parallel(3).run("go").await.unwrap();
        assert_eq!(llm.most.load(Ordering::SeqCst), 3);
    }

    fn delegate(id: &str, worker: &str, task: &str) -> ToolCall {
        let arguments = serde_json::json!({ "task": task }).to_string();
        ToolCall::new(id, format!("delegate_to_{worker}"), arguments)
    }

    #[tokio::test]
    async fn a_manager_delegates_and_combines() {
        let manager = mock(&[]);
        // Two runs, to see that the workers are not added twice.
        for _ in 0..2 {
            manager.add_tool_calls(vec![
                delegate("1", "researcher", "find facts"),
                delegate("2", "writer", "write"),
            ]);
            manager.add_tool_calls(vec![]);
            manager.add_response("");
            manager.add_response("COMBINED");
        }
        let researcher = mock(&["FACTS", "FACTS"]);
        let writer = mock(&[]);
        writer.add_error(rate_limited());
        let team = AgentTeam::new()
            .agent(agent("researcher", &researcher))
            .agent(agent("writer", &writer))
            .process(Process::Hierarchical)
            .manager(agent("boss", &manager))
            .build();

        let run = team.execute("Explain Rust").await;

        assert_eq!(run.outcome.unwrap(), "COMBINED");
        assert_eq!(last_prompt(&researcher), "find facts");
        assert_eq!(run.context.get("researcher_output").unwrap(), "FACTS");
        let last = run.context.results.last().unwrap();
        assert_eq!((last.agent.as_str(), last.success), ("boss", true));
        let failed: Vec<_> = run.context.results.iter().filter(|r| !r.success).collect();
        assert_eq!(failed.len(), 1);
        assert_eq!(failed[0].agent, "writer");
        // The manager sees the task, the answers and the failure.
        let request = manager.requests().pop().unwrap();
        let text: Vec<_> = request.iter().map(|m| m.content.as_str()).collect();
        assert!(text[1].contains("Explain Rust"));
        assert!(text[3].contains("FACTS"));
        assert!(text[4].contains("slow down"));

        assert_eq!(team.start("Again").await.unwrap(), "COMBINED");
        assert_eq!(team.manager.as_ref().unwrap().tool_count().await, 2);
    }

    #[tokio::test]
    async fn worker_results_survive_a_failing_manager() {
        /// Delegates once and then fails.
        struct Manager(MockLlmProvider);
        #[async_trait::async_trait]
        impl LlmProvider for Manager {
            async fn chat(
                &self,
                messages: &[Message],
                tools: Option<&[ToolDefinition]>,
            ) -> Result<LlmResponse> {
                if !self.0.requests().is_empty() {
                    return Err(rate_limited());
                }
                self.0.chat(messages, tools).await
            }
            async fn chat_stream(
                &self,
                messages: &[Message],
                tools: Option<&[ToolDefinition]>,
            ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>>
            {
                self.0.chat_stream(messages, tools).await
            }
            fn model(&self) -> &str {
                "manager"
            }
        }
        let llm = MockLlmProvider::new();
        llm.add_tool_calls(vec![delegate("1", "worker", "work")]);
        let boss = Agent::new()
            .name("boss")
            .llm_provider(Arc::new(Manager(llm)));
        let team = AgentTeam::new()
            .agent(agent("worker", &mock(&["WORK"])))
            .process(Process::Hierarchical)
            .manager(boss.build().unwrap())
            .build();

        let run = team.execute("go").await;

        assert_eq!(agents_of(&run), [("worker", true), ("boss", false)]);
        let error = run.outcome.unwrap_err();
        assert!(error.llm_failure().unwrap().kind.is_retryable());
        // Starting the team again would repeat the worker's work.
        assert!(error.has_effects() && !error.is_retryable());
    }

    #[tokio::test]
    async fn teams_that_cannot_work_fail_before_any_model_call() {
        let llm = mock(&[]);
        let team = || AgentTeam::new().agent(agent("a", &llm));
        let bad = [
            ("no agents", AgentTeam::new()),
            ("max_parallel", team().max_parallel(0)),
            ("needs a manager", team().process(Process::Hierarchical)),
            ("no use for a manager", team().manager(agent("m", &llm))),
            (
                "two agents are named",
                team()
                    .agent(agent("a", &llm))
                    .process(Process::Hierarchical)
                    .manager(agent("m", &llm)),
            ),
            (
                "are both named",
                team()
                    .process(Process::Hierarchical)
                    .manager(agent("a", &llm)),
            ),
        ];
        for (reason, team) in bad {
            match team.build().start("go").await {
                Err(Error::Config(message)) => assert!(message.contains(reason), "{message}"),
                other => panic!("{reason}: {other:?}"),
            }
        }
        assert!(llm.requests().is_empty());
    }

    #[tokio::test]
    async fn flows_that_would_run_nothing_fail_before_any_model_call() {
        let llm = mock(&[]);
        let shared = Arc::new(agent("a", &llm));
        let first = || AgentFlow::new().agent(agent("first", &llm));
        let bad = [
            ("no steps", AgentFlow::new()),
            ("max_parallel", first().max_parallel(0)),
            (
                "step 2 of the flow is a parallel",
                first().step(FlowStep::Parallel(Parallel { agents: vec![] })),
            ),
            (
                "step 2 of the flow is a loop",
                first().step(FlowStep::Loop(Loop {
                    agent: shared.clone(),
                    items: vec![],
                })),
            ),
            (
                "step 2 of the flow is a repeat",
                first().step(FlowStep::Repeat(Repeat {
                    agent: shared,
                    times: 0,
                })),
            ),
        ];
        for (reason, flow) in bad {
            match flow.run("go").await {
                Err(Error::Config(message)) => assert!(message.contains(reason), "{message}"),
                other => panic!("{reason}: {other:?}"),
            }
        }
        assert!(llm.requests().is_empty());
    }

    #[tokio::test]
    async fn a_parallel_step_fails_with_its_causes() {
        let (a, b, after) = (mock(&[]), mock(&[]), mock(&[]));
        a.add_error(rate_limited());
        b.add_error(rate_limited());
        let agents = vec![Arc::new(agent("a", &a)), Arc::new(agent("b", &b))];
        let flow = AgentFlow::new()
            .step(FlowStep::Parallel(Parallel { agents }))
            .agent(agent("after", &after));

        match flow.run("go").await {
            Err(Error::AgentFailures(failures)) => assert_eq!(failures.len(), 2),
            other => panic!("unexpected: {other:?}"),
        }
        assert!(after.requests().is_empty());
    }

    #[tokio::test]
    async fn a_flow_pipes_outputs_through_its_steps() {
        let llm = mock(&["one", "two", "x", "y"]);
        let shared = Arc::new(
            Agent::new()
                .name("shared")
                .llm_provider(llm.clone())
                .memory(false)
                .build()
                .unwrap(),
        );
        let flow = AgentFlow::new()
            .step(FlowStep::Route(Route {
                condition: Box::new(|input| input.contains("urgent")),
                if_true: shared.clone(),
                if_false: None,
            }))
            .step(FlowStep::Repeat(Repeat {
                agent: shared.clone(),
                times: 2,
            }))
            .step(FlowStep::Loop(Loop {
                agent: shared,
                items: vec!["A".into(), "B".into()],
            }));

        let run = flow.execute("start").await;

        assert_eq!(run.outcome.unwrap(), "x\n\ny");
        assert_eq!(run.context.results.len(), 4);
        let requests = llm.requests();
        let prompts: Vec<_> = requests.iter().map(|r| r[1].content.as_str()).collect();
        assert_eq!(
            prompts,
            ["start", "one", "two\n\nItem: A", "two\n\nItem: B"]
        );
        // Without memory a reused agent starts fresh: instructions and prompt.
        assert!(requests.iter().all(|request| request.len() == 2));
    }

    #[tokio::test]
    async fn a_panicking_route_condition_is_an_error() {
        let flow = AgentFlow::new().step(FlowStep::Route(Route {
            condition: Box::new(|input| input.as_bytes()[99] == 0),
            if_true: Arc::new(agent("a", &mock(&[]))),
            if_false: None,
        }));
        assert!(matches!(flow.run("short").await, Err(Error::Workflow(_))));
    }

    #[tokio::test]
    async fn context_variables_fill_the_task() {
        let llm = mock(&["ok"]);
        let mut context = WorkflowContext::new();
        context.set("topic", "Rust");
        let team = AgentTeam::new().agent(agent("a", &llm)).build();

        let run = team.execute_with("Explain {{topic}}", context).await;

        assert_eq!(last_prompt(&llm), "Explain Rust");
        assert_eq!(run.context.get("task").unwrap(), "Explain Rust");
        assert_eq!(run.context.get("a_output").unwrap(), "ok");
    }

    #[tokio::test]
    async fn workers_whose_tool_names_clash_are_refused() {
        // Distinct names, but both tools would be `delegate_to_data_team`, and
        // the second would silently replace the first.
        let llm = mock(&[]);
        let team = AgentTeam::new()
            .agent(agent("Data Team", &llm))
            .agent(agent("data-team", &llm))
            .process(Process::Hierarchical)
            .manager(agent("boss", &llm))
            .build();
        let error = team.start("go").await.unwrap_err().to_string();
        assert!(
            error.contains("Data Team") && error.contains("data-team"),
            "{error}"
        );
        assert!(llm.requests().is_empty());
        assert_eq!(team.manager.as_ref().unwrap().tool_count().await, 0);
    }

    #[tokio::test]
    async fn execute_tasks_decision_branching_and_start_entry() {
        let llm = mock(&["intake-data", r#"{"decision": "approve"}"#, "approved-final"]);
        let team = AgentTeam::new()
            .agent(agent("worker", &llm))
            .build();

        let mut tasks = vec![
            Task::new("Reject {{intake}}").name("reject").build(),
            Task::new("Gather intake for {{topic}}")
                .name("start")
                .is_start(true)
                .output_variable("intake")
                .next_task("classify")
                .build(),
            Task::new("Classify {{intake}}")
                .name("classify")
                .decision()
                .condition("approve", vec!["approve".into()])
                .condition("reject", vec!["reject".into()])
                .build(),
            Task::new("Approve {{intake}}").name("approve").build(),
        ];

        let outputs = team
            .execute_tasks(
                &mut tasks,
                HashMap::from([("topic".to_string(), "Rust".to_string())]),
            )
            .await
            .unwrap();

        let raws: Vec<&str> = outputs.iter().map(|o| o.raw.as_str()).collect();
        assert_eq!(
            raws,
            ["intake-data", r#"{"decision": "approve"}"#, "approved-final"]
        );
        // `reject` branch was never executed
        assert_eq!(tasks[0].status, crate::task::TaskStatus::NotStarted);
        assert!(tasks[1].is_completed());
        assert!(tasks[2].is_completed());
        assert!(tasks[3].is_completed());
    }

    #[tokio::test]
    async fn execute_tasks_bounded_conditional_loop_terminates_cleanly() {
        let llm = mock(&[
            "draft-v1",
            "revise",
            "draft-v2",
            "approve",
            "published-draft-v2",
        ]);
        let team = AgentTeam::new()
            .agent(agent("writer", &llm))
            .build();

        let mut tasks = vec![
            Task::new("Write draft (feedback: {{previous_output}})")
                .name("draft")
                .is_start(true)
                .next_task("review")
                .build(),
            Task::new("Review {{draft}}")
                .name("review")
                .decision()
                .condition("revise", vec!["draft".into()])
                .condition("approve", vec!["publish".into()])
                .build(),
            Task::new("Publish {{draft}}").name("publish").build(),
        ];

        let outputs = team.execute_tasks(&mut tasks, HashMap::new()).await.unwrap();
        let raws: Vec<&str> = outputs.iter().map(|o| o.raw.as_str()).collect();
        assert_eq!(
            raws,
            [
                "draft-v1",
                "revise",
                "draft-v2",
                "approve",
                "published-draft-v2"
            ]
        );
    }

    #[tokio::test]
    async fn execute_tasks_fails_fast_on_unknown_target_and_unconditional_cycle() {
        let llm = mock(&[]);
        let team = AgentTeam::new().agent(agent("worker", &llm)).build();

        // Unknown target in condition
        let mut bad_target = vec![Task::new("Classify")
            .name("classify")
            .decision()
            .condition("ok", vec!["ghost_task".into()])
            .build()];
        let err = team
            .execute_tasks(&mut bad_target, HashMap::new())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)), "{err:?}");
        assert!(err.to_string().contains("ghost_task"), "{err}");

        // Pure unconditional cycle A -> B -> A
        let mut cycle = vec![
            Task::new("A").name("a").next_task("b").build(),
            Task::new("B").name("b").next_task("a").build(),
        ];
        let err = team
            .execute_tasks(&mut cycle, HashMap::new())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)), "{err:?}");
        assert!(err.to_string().contains("unconditional cycle"), "{err}");

        // Duplicate task names
        let mut dup = vec![
            Task::new("First").name("same").build(),
            Task::new("Second").name("same").build(),
        ];
        let err = team
            .execute_tasks(&mut dup, HashMap::new())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)), "{err:?}");

        // Zero max_steps
        let mut single = vec![Task::new("One").build()];
        let err = team
            .execute_tasks_with_limit(&mut single, HashMap::new(), 0)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)), "{err:?}");

        // 0 LLM calls made across all pre-flight rejections
        assert!(llm.requests().is_empty());
    }

    #[tokio::test]
    async fn execute_tasks_enforces_max_steps_overflow() {
        let llm = mock(&["draft-1", "revise", "draft-2", "revise", "draft-3"]);
        let team = AgentTeam::new().agent(agent("worker", &llm)).build();

        let mut tasks = vec![
            Task::new("Draft").name("draft").next_task("review").build(),
            Task::new("Review")
                .name("review")
                .decision()
                .condition("revise", vec!["draft".into()])
                .build(),
        ];

        let err = team
            .execute_tasks_with_limit(&mut tasks, HashMap::new(), 3)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Workflow(_)), "{err:?}");
        assert!(err.to_string().contains("max_steps"), "{err}");
        assert_eq!(llm.requests().len(), 3);
    }

    #[tokio::test]
    async fn execute_tasks_handles_linear_chain_on_error_continue_and_effects() {
        // Linear chain without explicit routing runs sequentially
        let llm = mock(&["step-1", "step-2"]);
        let team = AgentTeam::new().agent(agent("worker", &llm)).build();
        let mut linear = vec![
            Task::new("First").name("first").build(),
            Task::new("Second using {{first}}").name("second").build(),
        ];
        let outputs = team.execute_tasks(&mut linear, HashMap::new()).await.unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[1].raw, "step-2");
        assert!(last_prompt(&llm).contains("Second using step-1"));

        // OnError::Continue skips failed task and continues to next_tasks
        let llm2 = mock(&[]);
        llm2.add_error(Error::llm("transient"));
        llm2.add_response("recovered");
        let team2 = AgentTeam::new().agent(agent("worker", &llm2)).build();
        let mut tasks = vec![
            Task::new("Fails")
                .name("fails")
                .on_error(OnError::Continue)
                .next_task("after")
                .build(),
            Task::new("After").name("after").build(),
        ];
        let outputs = team2.execute_tasks(&mut tasks, HashMap::new()).await.unwrap();
        assert!(tasks[0].is_failed());
        assert!(tasks[1].is_completed());
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].raw, "recovered");

        // OnError::Stop preserves effects from earlier tasks that ran tools
        let payer_llm = mock(&["", "paid"]);
        payer_llm.add_tool_calls(vec![ToolCall::new("1", "pay", "{}")]);
        let pay_tool = FunctionTool::new("pay", "", serde_json::json!({"type": "object"}), |_| {
            std::future::ready(Ok("ok".into()))
        });
        let payer = Agent::new()
            .name("payer")
            .llm_provider(payer_llm)
            .tool(pay_tool)
            .build()
            .unwrap();
        let failing_llm = mock(&[]);
        failing_llm.add_error(rate_limited());
        let team3 = AgentTeam::new()
            .agent(payer)
            .agent(agent("writer", &failing_llm))
            .build();
        let mut effect_tasks = vec![
            Task::new("Pay").name("pay").next_task("write").build(),
            Task::new("Write").name("write").build(),
        ];
        let err = team3
            .execute_tasks(&mut effect_tasks, HashMap::new())
            .await
            .unwrap_err();
        assert!(err.has_effects() && !err.is_retryable(), "{err}");
        assert_eq!(err.partial_run().unwrap().tool_calls.len(), 1);
    }

    #[tokio::test]
    async fn execute_tasks_merges_effects_across_tasks_without_double_wrapping() {
        #[derive(Default)]
        struct PayAndFail(std::sync::atomic::AtomicUsize);

        #[async_trait::async_trait]
        impl LlmProvider for PayAndFail {
            async fn chat(
                &self,
                _: &[Message],
                _: Option<&[ToolDefinition]>,
            ) -> Result<LlmResponse> {
                match self.0.fetch_add(1, Ordering::SeqCst) {
                    0 => Ok(LlmResponse {
                        tool_calls: vec![ToolCall::new("pay_2", "pay", "{}")],
                        ..Default::default()
                    }),
                    _ => Err(rate_limited()),
                }
            }
            async fn chat_stream(
                &self,
                _: &[Message],
                _: Option<&[ToolDefinition]>,
            ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>>
            {
                Err(Error::unsupported("not used"))
            }
            fn model(&self) -> &str {
                "m"
            }
        }

        let make_pay_tool = || {
            FunctionTool::new("pay", "", serde_json::json!({"type": "object"}), |_| {
                std::future::ready(Ok("ok".into()))
            })
        };

        let first_llm = mock(&["", "paid-1"]);
        first_llm.add_tool_calls(vec![ToolCall::new("pay_1", "pay", "{}")]);
        let first_agent = Agent::new()
            .name("payer1")
            .llm_provider(first_llm)
            .tool(make_pay_tool())
            .build()
            .unwrap();
        let second_agent = Agent::new()
            .name("payer2")
            .llm_provider(Arc::new(PayAndFail::default()))
            .tool(make_pay_tool())
            .build()
            .unwrap();

        let team = AgentTeam::new()
            .agent(first_agent)
            .agent(second_agent)
            .build();
        let mut tasks = vec![
            Task::new("First pay").name("first").next_task("second").build(),
            Task::new("Second pay").name("second").build(),
        ];

        let err = team.execute_tasks(&mut tasks, HashMap::new()).await.unwrap_err();
        assert!(err.has_effects() && !err.is_retryable(), "{err}");
        assert_eq!(err.llm_failure().unwrap().kind, LlmErrorKind::RateLimited);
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

        // Also verify OnError::Continue accumulates partial_run tool calls into a subsequent failure.
        let cont_agent1 = Agent::new()
            .name("c1")
            .llm_provider(Arc::new(PayAndFail::default()))
            .tool(make_pay_tool())
            .build()
            .unwrap();
        let cont_agent2 = Agent::new()
            .name("c2")
            .llm_provider(Arc::new(PayAndFail::default()))
            .tool(make_pay_tool())
            .build()
            .unwrap();
        let cont_team = AgentTeam::new()
            .agent(cont_agent1)
            .agent(cont_agent2)
            .build();
        let mut cont_tasks = vec![
            Task::new("First fails with effect")
                .name("first")
                .on_error(OnError::Continue)
                .next_task("second")
                .build(),
            Task::new("Second fails with effect").name("second").build(),
        ];
        let err = cont_team
            .execute_tasks(&mut cont_tasks, HashMap::new())
            .await
            .unwrap_err();
        assert_eq!(err.partial_run().unwrap().tool_calls.len(), 2);
    }

    #[tokio::test]
    async fn execute_tasks_loop_condition_exit_falls_back_to_next_task() {
        let llm = mock(&["retry", "done", "published"]);
        let team = AgentTeam::new().agent(agent("worker", &llm)).build();

        let mut tasks = vec![
            Task::new("Refine")
                .name("refine")
                .loop_task()
                .condition("retry", vec!["refine".into()])
                .next_task("publish")
                .max_iterations(5)
                .build(),
            Task::new("Publish {{refine}}").name("publish").build(),
        ];

        let outputs = team.execute_tasks(&mut tasks, HashMap::new()).await.unwrap();
        let raws: Vec<&str> = outputs.iter().map(|o| o.raw.as_str()).collect();
        assert_eq!(raws, ["done", "published"]);
        assert!(tasks[0].is_completed());
        assert!(tasks[1].is_completed());
    }

    #[tokio::test]
    async fn execute_tasks_diamond_dag_executes_join_once() {
        let llm = mock(&["started", "left-done", "right-done", "joined"]);
        let team = AgentTeam::new().agent(agent("worker", &llm)).build();

        let mut tasks = vec![
            Task::new("Start")
                .name("start")
                .is_start(true)
                .next_task("left")
                .next_task("right")
                .build(),
            Task::new("Left").name("left").next_task("join").build(),
            Task::new("Right").name("right").next_task("join").build(),
            Task::new("Join {{left}} and {{right}}").name("join").build(),
        ];

        let outputs = team.execute_tasks(&mut tasks, HashMap::new()).await.unwrap();
        let raws: Vec<&str> = outputs.iter().map(|o| o.raw.as_str()).collect();
        assert_eq!(raws, ["started", "left-done", "right-done", "joined"]);
        assert_eq!(llm.requests().len(), 4);
        assert!(last_prompt(&llm).contains("Join left-done and right-done"));
    }

    #[tokio::test]
    async fn execute_tasks_linear_when_gates_next_task() {
        // When `when` evaluates to false, linear chain stops before `next`.
        let llm_stop = mock(&[r#"{"score": 40}"#, "should-not-run"]);
        let team_stop = AgentTeam::new().agent(agent("worker", &llm_stop)).build();
        let mut stop_tasks = vec![
            Task::new("Check")
                .name("check")
                .when("score >= 80")
                .build(),
            Task::new("Next").name("next").build(),
        ];
        let outputs = team_stop
            .execute_tasks(&mut stop_tasks, HashMap::new())
            .await
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert!(stop_tasks[0].is_completed());
        assert_eq!(stop_tasks[1].status, crate::task::TaskStatus::NotStarted);
        assert_eq!(llm_stop.requests().len(), 1);

        // When `when` evaluates to true, linear chain advances to `next`.
        let llm_go = mock(&[r#"{"score": 90}"#, "ran-next"]);
        let team_go = AgentTeam::new().agent(agent("worker", &llm_go)).build();
        let mut go_tasks = vec![
            Task::new("Check")
                .name("check")
                .when("score >= 80")
                .build(),
            Task::new("Next").name("next").build(),
        ];
        let outputs = team_go
            .execute_tasks(&mut go_tasks, HashMap::new())
            .await
            .unwrap();
        let raws: Vec<&str> = outputs.iter().map(|o| o.raw.as_str()).collect();
        assert_eq!(raws, [r#"{"score": 90}"#, "ran-next"]);
        assert!(go_tasks[1].is_completed());
    }

    #[tokio::test]
    async fn execute_tasks_next_tasks_with_exit_is_not_flagged_as_cycle() {
        let llm = mock(&["a-out", "b-out"]);
        let team = AgentTeam::new().agent(agent("worker", &llm)).build();
        let mut tasks = vec![
            Task::new("A").name("a").next_task("b").build(),
            Task::new("B")
                .name("b")
                .next_task("a")
                .next_task("exit")
                .build(),
        ];

        let outputs = team.execute_tasks(&mut tasks, HashMap::new()).await.unwrap();
        let raws: Vec<&str> = outputs.iter().map(|o| o.raw.as_str()).collect();
        assert_eq!(raws, ["a-out", "b-out"]);
    }

    #[tokio::test]
    async fn execute_tasks_rejects_then_or_else_task_without_when() {
        let llm = mock(&["should-not-run"]);
        let team = AgentTeam::new().agent(agent("worker", &llm)).build();
        let mut tasks = vec![
            Task::new("A").name("a").then_task("b").build(),
            Task::new("B").name("b").build(),
        ];
        let err = team
            .execute_tasks(&mut tasks, HashMap::new())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)), "{err:?}");
        assert!(llm.requests().is_empty());
    }

    #[tokio::test]
    async fn prepare_hierarchical_rejects_non_hierarchical_process() {
        let llm = mock(&[]);
        for process in [Process::Sequential, Process::Parallel] {
            let team = AgentTeam::new()
                .agent(agent("worker", &llm))
                .manager(agent("boss", &llm))
                .process(process)
                .build();
            let err = team.prepare_hierarchical("do work").await.unwrap_err();
            assert!(matches!(err, Error::Config(_)), "{process:?}: {err:?}");
            assert!(
                err.to_string().contains("Process::Hierarchical"),
                "{process:?}: {err}"
            );
        }
    }
}
