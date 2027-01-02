//! Run workflow from YAML file

use std::collections::HashMap;

use anyhow::{Context, Result};
use futures::StreamExt;
use praisonai::{Agent, AgentTeam, LlmConfig, Process};
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};

use super::{ask, Show};
use crate::output;

/// What agents are asked when the file has no steps.
const DEFAULT_ACTION: &str = "Execute the workflow";

/// Most workflow steps run concurrently under `process: parallel`, matching
/// `AgentTeam`'s default `max_parallel`.
const DEFAULT_MAX_PARALLEL: usize = 5;

/// Workflow definition from YAML. Unknown keys are errors: a misspelled key
/// would otherwise change what runs without anybody noticing.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowYaml {
    name: Option<String>,
    #[serde(default)]
    process: Process,
    /// Name of the manager agent for `process: hierarchical`.
    manager: Option<String>,
    #[serde(deserialize_with = "deserialize_agents")]
    agents: Vec<AgentYaml>,
    /// What to do, in order. Without it every agent runs once, in the order listed.
    #[serde(default, alias = "workflow")]
    steps: Vec<StepYaml>,
}

/// Agent entry inside a YAML mapping (`agents: { writer: { role: ... } }`).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentMapEntry {
    name: Option<String>,
    role: Option<String>,
    instructions: Option<String>,
    model: Option<String>,
    #[serde(default)]
    tools: Vec<String>,
}

/// Accepts either a sequence (`agents: [{name: a, ...}]`) or a Python-style
/// mapping (`agents: { a: {role: ..., ...} }`), preserving declaration order.
fn deserialize_agents<'de, D>(deserializer: D) -> std::result::Result<Vec<AgentYaml>, D::Error>
where
    D: Deserializer<'de>,
{
    struct AgentsVisitor;

    impl<'de> Visitor<'de> for AgentsVisitor {
        type Value = Vec<AgentYaml>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a sequence or mapping of agents")
        }

        fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut agents = Vec::new();
            while let Some(agent) = seq.next_element()? {
                agents.push(agent);
            }
            Ok(agents)
        }

        fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
        where
            M: MapAccess<'de>,
        {
            let mut agents = Vec::new();
            while let Some((key, entry)) = map.next_entry::<String, Option<AgentMapEntry>>()? {
                let entry = entry.unwrap_or(AgentMapEntry {
                    name: None,
                    role: None,
                    instructions: None,
                    model: None,
                    tools: Vec::new(),
                });
                if let Some(inner) = &entry.name {
                    if inner != &key {
                        return Err(de::Error::custom(format!(
                            "agent {key:?} has conflicting `name: {inner:?}`"
                        )));
                    }
                }
                agents.push(AgentYaml {
                    name: key,
                    role: entry.role,
                    instructions: entry.instructions,
                    model: entry.model,
                    tools: entry.tools,
                });
            }
            Ok(agents)
        }
    }

    deserializer.deserialize_any(AgentsVisitor)
}

/// Agent definition from YAML
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentYaml {
    name: String,
    role: Option<String>,
    instructions: Option<String>,
    model: Option<String>,
    #[serde(default)]
    tools: Vec<String>,
}

/// Step definition from YAML
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StepYaml {
    /// Label for messages
    #[serde(alias = "step")]
    name: Option<String>,
    /// Name of the agent that does it
    agent: String,
    #[serde(alias = "task")]
    action: String,
}

/// A step that is ready to run.
struct Step<'a> {
    label: String,
    agent: &'a Agent,
    action: &'a str,
}

impl WorkflowYaml {
    fn parse(content: &str) -> Result<Self> {
        let is_blank = |line: &str| {
            let line = line.trim();
            line.is_empty() || line.starts_with('#') || line == "---"
        };
        anyhow::ensure!(!content.lines().all(is_blank), "the file is empty");
        let mut options = serde_saphyr::Options::default();
        options.with_snippet = false;
        options.strict_booleans = true;
        options.leading_zero_numbers_as_strings = true;
        options.duplicate_keys = serde_saphyr::DuplicateKeyPolicy::PassThrough;
        let workflow: Self = serde_saphyr::from_str_with_options(content, options)
            .map_err(|e| anyhow::anyhow!("{}", e.render_with_formatter(&serde_saphyr::UserMessageFormatter)))?;
        anyhow::ensure!(!workflow.agents.is_empty(), "`agents` is empty");
        Ok(workflow)
    }

    /// Build the agents, by name. `config` names the model of those that name none.
    fn agents(&self, config: &LlmConfig) -> Result<HashMap<&str, Agent>> {
        let mut agents = HashMap::new();
        for (index, spec) in self.agents.iter().enumerate() {
            let name = spec.name.as_str();
            anyhow::ensure!(!name.trim().is_empty(), "agents[{index}]: `name` is blank");
            anyhow::ensure!(
                spec.tools.is_empty(),
                "agent {name:?}: tools {:?} are not available: praisonai-rust has no built-in \
                 tools. Remove `tools`, or build the agent in Rust with `.tool(..)`",
                spec.tools
            );
            let agent = Agent::new()
                .name(name)
                .instructions(spec.system_prompt())
                .llm_config(config.clone())
                .model(spec.model.as_ref().unwrap_or(&config.model))
                .build()
                .with_context(|| format!("agent {name:?}"))?;
            anyhow::ensure!(
                agents.insert(name, agent).is_none(),
                "agent {name:?} is defined twice"
            );
        }
        Ok(agents)
    }

    /// Match every step with its agent.
    fn plan<'a>(&'a self, agents: &'a HashMap<&str, Agent>) -> Result<Vec<Step<'a>>> {
        let find = |name: &str| {
            agents.get(name).with_context(|| {
                let known: Vec<_> = self.agents.iter().map(|agent| &agent.name).collect();
                format!("there is no agent {name:?}; `agents` has {known:?}")
            })
        };
        if self.steps.is_empty() {
            return self
                .agents
                .iter()
                .map(|spec| {
                    Ok(Step {
                        label: spec.name.clone(),
                        agent: find(&spec.name)?,
                        action: DEFAULT_ACTION,
                    })
                })
                .collect();
        }
        self.steps
            .iter()
            .enumerate()
            .map(|(index, step)| {
                let number = index + 1;
                let label = match &step.name {
                    Some(name) => format!("step {number} ({name})"),
                    None => format!("step {number} ({})", step.agent),
                };
                anyhow::ensure!(!step.action.trim().is_empty(), "{label}: `action` is blank");
                let agent = find(&step.agent).with_context(|| label.clone())?;
                Ok(Step {
                    label,
                    agent,
                    action: &step.action,
                })
            })
            .collect()
    }
}

impl AgentYaml {
    fn system_prompt(&self) -> String {
        match (&self.role, &self.instructions) {
            (Some(role), Some(instructions)) => format!("Your role: {role}\n\n{instructions}"),
            (Some(role), None) => format!("Your role: {role}"),
            (None, Some(instructions)) => instructions.clone(),
            (None, None) => format!("You are {}.", self.name),
        }
    }
}

/// Run a workflow from a YAML file. The model of `config` is for agents that
/// name none, its other settings are for all.
pub async fn run(file: String, config: LlmConfig, verbose: bool) -> Result<()> {
    let content = tokio::fs::read_to_string(&file)
        .await
        .with_context(|| format!("cannot read {file}"))?;
    let workflow =
        WorkflowYaml::parse(&content).with_context(|| format!("invalid workflow file {file}"))?;
    if workflow.manager.is_some() && workflow.process != Process::Hierarchical {
        anyhow::bail!(
            "invalid workflow file {file}: `manager` can only be set with `process: hierarchical`"
        );
    }

    let mut agents = workflow
        .agents(&config)
        .with_context(|| format!("invalid workflow file {file}"))?;

    if workflow.process == Process::Hierarchical {
        let Some(manager_name) = workflow.manager.as_deref() else {
            anyhow::bail!(
                "invalid workflow file {file}: `process: hierarchical` is not supported by \
                 `run` without a `manager` agent. Name one with `manager: <agent>`, or use \
                 `sequential` or `parallel`"
            );
        };
        if !agents.contains_key(manager_name) {
            let known: Vec<_> = workflow.agents.iter().map(|a| &a.name).collect();
            anyhow::bail!(
                "invalid workflow file {file}: there is no manager agent {manager_name:?}; \
                 `agents` has {known:?}"
            );
        }
        anyhow::ensure!(
            workflow.agents.iter().any(|spec| spec.name != manager_name),
            "invalid workflow file {file}: `process: hierarchical` needs at least one worker \
             agent besides manager {manager_name:?}"
        );
        let task = hierarchical_task(&workflow, &agents, manager_name)
            .with_context(|| format!("invalid workflow file {file}"))?;
        let manager = agents
            .remove(manager_name)
            .expect("manager presence checked above");
        let workers: Vec<Agent> = workflow
            .agents
            .iter()
            .filter(|spec| spec.name != manager_name)
            .filter_map(|spec| agents.remove(spec.name.as_str()))
            .collect();
        if verbose {
            output::note_line(&format!(
                "Workflow {:?}: manager {:?}, {} worker(s), Hierarchical",
                workflow.name.as_deref().unwrap_or("unnamed"),
                manager_name,
                workers.len(),
            ))
            .await;
        }
        let mut team = AgentTeam::new()
            .manager(manager)
            .process(Process::Hierarchical);
        for worker in workers {
            team = team.agent(worker);
        }
        let team = team.build();
        let (manager, prompt) = team
            .prepare_hierarchical(&task)
            .await
            .with_context(|| format!("invalid workflow file {file}"))?;
        ask(&manager, &prompt, Show::Stream, verbose)
            .await
            .with_context(|| format!("manager {manager_name:?} failed"))?;
        return Ok(());
    }

    let steps = workflow
        .plan(&agents)
        .with_context(|| format!("invalid workflow file {file}"))?;

    if verbose {
        output::note_line(&format!(
            "Workflow {:?}: {} agents, {} steps, {:?}",
            workflow.name.as_deref().unwrap_or("unnamed"),
            agents.len(),
            steps.len(),
            workflow.process
        ))
        .await;
    }

    match workflow.process {
        Process::Sequential => run_in_order(&steps, verbose).await,
        Process::Parallel => run_together(&steps, verbose).await,
        Process::Hierarchical => unreachable!("handled above"),
    }
}

fn hierarchical_task(
    workflow: &WorkflowYaml,
    agents: &HashMap<&str, Agent>,
    manager_name: &str,
) -> Result<String> {
    if workflow.steps.is_empty() {
        return Ok(DEFAULT_ACTION.to_string());
    }
    let steps = workflow.plan(agents)?;
    if steps.len() == 1 {
        let step = &steps[0];
        if step.agent.name() == manager_name {
            return Ok(step.action.to_string());
        }
        return Ok(format!("Delegate to {}: {}", step.agent.name(), step.action));
    }
    Ok(workflow
        .steps
        .iter()
        .zip(steps.iter())
        .map(|(spec, step)| match &spec.name {
            Some(_) => format!("- {} ({}): {}", step.label, step.agent.name(), step.action),
            None => format!("- {}: {}", step.label, step.action),
        })
        .collect::<Vec<_>>()
        .join("\n"))
}

/// Each step gets the output of the one before. The last answer is the result.
async fn run_in_order(steps: &[Step<'_>], verbose: bool) -> Result<()> {
    let mut previous: Option<String> = None;
    for (index, step) in steps.iter().enumerate() {
        if verbose {
            output::note_line(&format!("Running {}", step.label)).await;
        }
        let prompt = match &previous {
            None => step.action.to_string(),
            Some(output) => format!("{}\n\nPrevious output:\n{output}", step.action),
        };
        let show = if index + 1 == steps.len() {
            Show::Stream
        } else {
            Show::Nothing
        };
        let run = ask(step.agent, &prompt, show, verbose)
            .await
            .with_context(|| format!("{} failed", step.label))?;
        previous = Some(run.content);
    }
    Ok(())
}

/// Steps do not see each other. Prints what succeeded, and fails if any did not.
async fn run_together(steps: &[Step<'_>], verbose: bool) -> Result<()> {
    let outcomes: Vec<_> = futures::stream::iter(steps.iter())
        .map(|step| ask(step.agent, step.action, Show::Nothing, verbose))
        .buffered(DEFAULT_MAX_PARALLEL)
        .collect()
        .await;
    let mut failed = Vec::new();
    let mut printed = Ok(());
    for (step, outcome) in steps.iter().zip(outcomes) {
        match outcome {
            Ok(run) if printed.is_ok() => {
                printed =
                    output::answer_line(&format!("## {}\n{}\n", step.agent.name(), run.content))
                        .await;
            }
            Ok(_) => {}
            Err(error) => failed.push(format!("{} failed: {error:#}", step.label)),
        }
    }
    anyhow::ensure!(failed.is_empty(), "{}", failed.join("\n"));
    // Reported last: a closed stdout must not hide a failed step.
    printed
}
