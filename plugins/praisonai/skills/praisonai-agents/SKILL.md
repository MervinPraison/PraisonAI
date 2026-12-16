---
name: praisonai-agents
description: Build PraisonAI agents in Python. Use when writing or debugging code that creates a PraisonAI Agent, gives it tools with @tool, adds memory, knowledge, guardrails or approval, caps iterations or spend, loads Agent Skills, or runs an agent fully offline with Ollama.
---

# PraisonAI agents in Python

## Install

```bash
pip install praisonai          # full package with the CLI; `from praisonai import Agent`
pip install praisonaiagents    # lightweight core; `from praisonaiagents import Agent`
```

Set a provider key such as `OPENAI_API_KEY`, or use a local model (see "Offline" below). The wrapper `praisonai` re-exports the core API, so `Agent`, `Agents`, `AgentFlow`, `tool`, `MCP` and `ExecutionConfig` can be imported from either package.

## A single agent

```python
from praisonai import Agent

agent = Agent(
    name="Analyst",
    role="Senior Data Analyst",
    goal="Turn raw numbers into decisions",
    instructions="Summarise findings in plain language.",
    model="gpt-4o-mini",          # model= is canonical; llm= is an alias
)
print(agent.start("Summarise Q3 revenue trends"))
```

`Agent.start(prompt)` runs the agent and returns its answer as a string. Identity parameters are `name`, `role`, `goal`, `backstory` and `instructions`. Useful feature parameters (all keyword-only, passed after `tools`):

| Parameter | Purpose |
|-----------|---------|
| `memory=` | Persist across runs, e.g. `memory={"user_id": "u-42"}` |
| `knowledge=` | Retrieval over files or folders, e.g. `knowledge=["docs/"]` |
| `context=` | Context management, e.g. `context="summarize"` to compact before the limit |
| `planning=`, `reflection=` | Plan before acting, reflect on answers |
| `guardrails=` | Validate output |
| `approval=` | Human approval before risky tools run |
| `handoffs=` | Hand work to other agents (list of `Agent` or `Handoff`) |
| `skills=` | Load Agent Skills (see below) |
| `execution=` | `ExecutionConfig` for iteration, time and budget limits |
| `output=` | Output formatting, e.g. `output="verbose"` |

## Tools

Decorate a typed Python function with `@tool`. The docstring tells the model what the tool does.

```python
from praisonai import Agent, tool

@tool
def deploy(env: str) -> str:
    """Deploy the current build to an environment."""
    return f"Deployed to {env}"

agent = Agent(name="ReleaseEngineer", tools=[deploy], approval=True)
agent.start("Deploy to staging")
```

Do not add new agent-callable tools or vendor `*_tools.py` modules to this repository; new tools belong in [PraisonAI-Tools](https://github.com/MervinPraison/PraisonAI-Tools).

## Limits and autonomous runs

```python
from praisonai import Agent, ExecutionConfig

agent = Agent(
    instructions="Fix the failing tests.",
    execution=ExecutionConfig(max_iter=30, max_budget=0.50, on_budget_exceeded="stop"),
    autonomy=True,                 # required for run_autonomous()
)
result = agent.run_autonomous("Refactor the auth module", max_iterations=5)
print(result.completion_reason)
# goal | no_tool_calls | max_iterations | timeout | doom_loop | needs_help | error
```

`ExecutionConfig` also accepts `max_execution_time` (seconds) and `max_rpm`. With `on_budget_exceeded="stop"` (`"stop"`, `"warn"` or a callable), hitting `max_budget` raises `BudgetExceededError`, which shows up as `completion_reason="error"`. Doom-loop detection of repeated identical tool calls is on by default.

## Agent Skills

PraisonAI agents can load `SKILL.md` skill folders:

```python
agent = Agent(name="PDF Assistant", instructions="Process PDF documents.", skills=["./pdf-processing"])
```

By default PraisonAI also discovers skills in `./.praisonai/skills/`, `./.claude/skills/` and `~/.praisonai/skills/`.

## Offline

```bash
ollama pull llama3.2
```

```python
agent = Agent(instructions="You are a helpful assistant.", model="ollama/llama3.2")
# Remote Ollama: base_url="http://192.168.1.10:11434" or OLLAMA_API_BASE
```

vLLM uses the `hosted_vllm/` prefix and LM Studio uses `lm_studio/`, each with the server's `base_url`. With only the core library, local-model support needs `pip install "praisonaiagents[llm]"`.

Docs: https://praison.ai/docs
