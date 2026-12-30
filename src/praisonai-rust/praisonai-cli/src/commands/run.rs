//! Run workflow from YAML file

use std::collections::HashMap;

use anyhow::{Context, Result};
use futures::future::join_all;
use praisonai::{Agent, LlmConfig, Process};
use serde::Deserialize;

use super::{ask, Show};
use crate::output;

/// What agents are asked when the file has no steps.
const DEFAULT_ACTION: &str = "Execute the workflow";

/// Workflow definition from YAML. Unknown keys are errors: a misspelled key
/// would otherwise change what runs without anybody noticing.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowYaml {
    name: Option<String>,
    #[serde(default)]
    process: Process,
    agents: Vec<AgentYaml>,
    /// What to do, in order. Without it every agent runs once, in the order listed.
    #[serde(default, alias = "workflow")]
    steps: Vec<StepYaml>,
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
        let workflow: Self = serde_yaml::from_str(content)?;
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
    let agents = workflow
        .agents(&config)
        .with_context(|| format!("invalid workflow file {file}"))?;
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
        Process::Hierarchical => anyhow::bail!(
            "invalid workflow file {file}: `process: hierarchical` is not supported by \
             `run`, because no manager agent can be named. Use `sequential` or `parallel`"
        ),
    }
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
    let runs = steps
        .iter()
        .map(|step| ask(step.agent, step.action, Show::Nothing, verbose));
    let mut failed = Vec::new();
    let mut printed = Ok(());
    for (step, outcome) in steps.iter().zip(join_all(runs).await) {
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
