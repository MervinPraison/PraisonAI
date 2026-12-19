---
name: praisonai-workflows
description: Coordinate several PraisonAI agents. Use when building multi-agent teams with Agents/AgentTeam and Task, deterministic pipelines with AgentFlow (route, parallel, loop, repeat), or describing agents and workflows in YAML files run with the praisonai CLI.
---

# PraisonAI teams, flows and YAML

## Multi-agent teams

`Agents` is a backward-compatible alias of `AgentTeam`.

```python
from praisonai import Agent, Agents

researcher = Agent(instructions="Research the topic and list key facts.")
writer = Agent(instructions="Summarise the research for a general reader.")
team = Agents(agents=[researcher, writer])   # process="sequential" by default
team.start()
```

- `process` is `"sequential"`, `"workflow"` or `"hierarchical"`. For parallel fan-out, set `async_execution=True` on individual `Task` objects inside a `"workflow"` or `"sequential"` process; `process="parallel"` is not supported.
- `model=` sets the default model for members that did not pick one. `manager_llm=`/`manager_model=` configure the hierarchical manager only.
- `tasks=` takes `Task` objects: `Task(description=..., expected_output=..., agent=..., context=[...], async_execution=False)`.
- At team level, `execution=` expects `MultiAgentExecutionConfig`, not the single-agent `ExecutionConfig`.

## AgentFlow pipelines

`AgentFlow` (aliases `Workflow`, `Pipeline`) runs a deterministic sequence of steps, which can be agents, `Task` objects or functions.

```python
from praisonai import Agent, AgentFlow, route, parallel, repeat

classifier = Agent(instructions="Classify the ticket as 'bug' or 'feature'. Reply with one word.")
bug_agent = Agent(instructions="Triage bug reports.")
feature_agent = Agent(instructions="Scope feature requests.")
triage = Agent(instructions="Ask for more detail.")
reviewer = Agent(instructions="Review the proposed plan.")
tester = Agent(instructions="List tests for the proposed plan.")
editor = Agent(instructions="Revise the plan until it is approved; say 'approved' when done.")

flow = AgentFlow(steps=[
    classifier,
    route({"bug": [bug_agent], "feature": [feature_agent], "default": [triage]}),
    parallel([reviewer, tester]),
    repeat(editor, until=lambda ctx: "approved" in ctx.previous_result.lower(), max_iterations=3),
])
result = flow.run("Ticket #123: login fails on Safari")
```

`parallel(steps, max_workers=None, on_failure="partial_ok", timeout=None, context="full")` also accepts `on_failure="fail_fast"` or `"fail_all"`. `loop(step=..., over=..., from_csv=..., from_file=...)` runs steps once per item.

## YAML (no Python)

Create `agents.yaml`:

```yaml
framework: praisonai
topic: "Write a blog post about AI"

agents:
  researcher:
    role: Research Analyst
    goal: Research AI trends and gather information
    instructions: "Find accurate information about AI trends"
  writer:
    role: Content Writer
    goal: Write engaging blog posts
    instructions: "Write clear, engaging content based on research"
```

Run it with `praisonai agents.yaml`. `agents:` is the canonical key; the older `roles:` key is still accepted.

For custom tools in YAML, put functions in `tools.py` next to the YAML file and list them by function name under an agent's `tools:`. For tasks, nest a `tasks:` map under an agent, or use a top-level `tasks:` map whose entries name their `agent:` and give `description` and `expected_output`.

### Workflow patterns in YAML

Set `process: workflow` and add a `steps:` list:

```yaml
framework: praisonai
process: workflow
input: "Research AI trends and create a comprehensive report"

variables:
  topic: AI trends

agents:
  classifier:
    role: Request Classifier
    instructions: "Respond with ONLY one word: 'technical', 'creative', or 'research'."
  researcher:
    role: Research Analyst
    goal: Research topics thoroughly
  tech_expert:
    role: Technical Expert
    goal: Handle technical questions
  aggregator:
    role: Synthesizer
    goal: Synthesize findings into a report

steps:
  - agent: classifier
    action: "Classify this request: {{topic}}"
  - name: routing
    route:
      technical: [tech_expert]
      default: [researcher]
  - agent: aggregator
    action: "Synthesize all findings into a comprehensive report"
    repeat:
      until: "comprehensive"
      max_iterations: 2
```

Steps can also use `parallel:` lists and `loop: {over: <variable>}`.

Workflow CLI commands:

```bash
praisonai workflow run <file.yaml>
praisonai workflow validate <file.yaml>
praisonai workflow list
```

Docs: https://praison.ai/docs/concepts/agentflow
