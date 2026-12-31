"""``praisonai.run()``/``arun()`` callbacks run on the native framework.

Forwarding the callbacks is not enough: the adapter used to set
``agent.step_callback`` on a finished Agent, which core never reads, so
``agent_callback`` was accepted and never called.
"""
import asyncio

import pytest

YAML = """
framework: praisonai
topic: greeting
roles:
  greeter:
    role: Greeter
    goal: greet
    backstory: You greet people.
    tasks:
      greet:
        description: Say hello.
        expected_output: A greeting.
"""


@pytest.mark.parametrize("use_async", [False, True])
def test_agent_and_task_callbacks_run(use_async, monkeypatch, tmp_path):
    from praisonai import _entrypoint
    from praisonai.framework_adapters import praisonai_adapter
    from praisonaiagents.model_harness import ScriptedModel

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_entrypoint, "_build_config_list",
                        lambda: [{"model": "gpt-4o-mini"}])
    # A bare OpenAI name goes to Agent as it is; keep this run on the scripted model.
    monkeypatch.setattr(praisonai_adapter, "_served_by_builtin_client", lambda *_a: False)
    monkeypatch.setattr(praisonai_adapter, "_build_agent_llm_spec",
                        lambda *_a, **_k: ScriptedModel(script=["hello"]))

    steps, tasks = [], []
    call = dict(framework="praisonai", agent_yaml=YAML,
                agent_callback=steps.append, task_callback=tasks.append)
    if use_async:
        result = asyncio.run(_entrypoint.arun("agents.yaml", **call))
    else:
        result = _entrypoint.run("agents.yaml", **call)

    assert "hello" in result
    assert [step.content for step in steps] == ["hello"]
    assert len(tasks) == 1


@pytest.mark.parametrize("use_async", [False, True])
def test_callbacks_run_on_the_builtin_client(use_async, monkeypatch, tmp_path):
    """A bare OpenAI name calls the built-in client, not the LLM spec above."""
    from types import SimpleNamespace

    from praisonai import _entrypoint
    from praisonaiagents.llm.openai_client import OpenAIClient

    message = SimpleNamespace(content="hello", role="assistant", tool_calls=None, parsed=None, refusal=None)
    answer = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)

    async def answer_async(*_a, **_k):
        return answer

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-offline")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(_entrypoint, "_build_config_list", lambda: [{"model": "gpt-4o-mini"}])
    monkeypatch.setattr(OpenAIClient, "create_completion", lambda *_a, **_k: answer)
    monkeypatch.setattr(OpenAIClient, "acreate_completion", answer_async)

    steps, tasks = [], []
    call = dict(framework="praisonai", agent_yaml=YAML,
                agent_callback=steps.append, task_callback=tasks.append)
    if use_async:
        result = asyncio.run(_entrypoint.arun("agents.yaml", **call))
    else:
        result = _entrypoint.run("agents.yaml", **call)

    assert "hello" in result
    assert [step.content for step in steps] == ["hello"]
    assert len(tasks) == 1


WORKFLOW_YAML = """
framework: praisonai
process: workflow
topic: greeting
agents:
  greeter:
    role: Greeter
    goal: greet
    instructions: You greet people.
  closer:
    role: Closer
    goal: say goodbye
    instructions: You say goodbye.
steps:
  - name: greet
    agent: greeter
    action: Say hello.
  - name: part
    agent: closer
    action: Say goodbye.
"""


def _run_workflow(use_async, monkeypatch, tmp_path, **callbacks):
    from praisonai import _entrypoint
    from praisonaiagents.model_harness import ScriptedModel
    from praisonaiagents.workflows import YAMLWorkflowParser

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(_entrypoint, "_build_config_list",
                        lambda: [{"model": "gpt-4o-mini"}])
    create_agent = YAMLWorkflowParser._create_agent
    monkeypatch.setattr(
        YAMLWorkflowParser, "_create_agent",
        lambda self, agent_id, config: create_agent(
            self, agent_id, {**config, "llm": ScriptedModel([f"{agent_id} done"])}),
    )
    call = dict(framework="praisonai", agent_yaml=WORKFLOW_YAML, **callbacks)
    if use_async:
        return asyncio.run(_entrypoint.arun("agents.yaml", **call))
    return _entrypoint.run("agents.yaml", **call)


@pytest.mark.parametrize("use_async", [False, True])
def test_callbacks_run_for_workflow_files(use_async, monkeypatch, tmp_path):
    steps, tasks = [], []
    result = _run_workflow(use_async, monkeypatch, tmp_path,
                           agent_callback=steps.append, task_callback=tasks.append)

    assert "closer done" in result
    assert [step.content for step in steps] == ["greeter done", "closer done"]
    assert [(task.description, task.agent, task.raw) for task in tasks] == [
        ("greet", "greet", "greeter done"), ("part", "part", "closer done"),
    ]


@pytest.mark.parametrize("use_async", [False, True])
def test_async_task_callback_is_awaited_for_workflow_files(use_async, monkeypatch, tmp_path):
    tasks = []

    async def on_task(output):
        tasks.append(output.raw)

    _run_workflow(use_async, monkeypatch, tmp_path, task_callback=on_task)

    assert tasks == ["greeter done", "closer done"]


@pytest.mark.parametrize("use_async", [False, True])
def test_raising_callbacks_do_not_fail_a_workflow(use_async, monkeypatch, tmp_path):
    calls = []

    def broken(value):
        calls.append(value)
        raise RuntimeError("observer broke")

    result = _run_workflow(use_async, monkeypatch, tmp_path,
                           agent_callback=broken, task_callback=broken)

    assert "closer done" in result
    assert len(calls) == 4


def test_workflow_callbacks_keep_what_was_set_before(monkeypatch, tmp_path):
    from praisonai.agents_generator import AgentsGenerator
    from praisonaiagents import Agent
    from praisonaiagents.model_harness import ScriptedModel
    from praisonaiagents.workflows import StepResult, Workflow
    from praisonaiagents.workflows.workflow_configs import WorkflowHooksConfig

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    seen = []

    def shout(context):
        return "HI"

    workflow = Workflow(
        name="wf", steps=[shout],
        hooks=WorkflowHooksConfig(on_step_complete=lambda name, result: seen.append(("first", result.raw))),
    )
    workflow._prepare_step_agent = lambda agent: seen.append(("prepared", agent.name))

    generator = AgentsGenerator.__new__(AgentsGenerator)
    generator.task_callback = lambda output: seen.append(("task", output.raw))
    generator.agent_callback = lambda response: seen.append(("model", response.content))
    generator._attach_workflow_callbacks(workflow)

    workflow.start("hello")
    assert seen == [("first", "HI"), ("task", "HI")]

    # A step that YAML names with a number.
    seen.clear()
    workflow.on_step_complete(1, StepResult(output="one"))
    assert seen == [("first", "one"), ("task", "one")]

    # The seam that core uses for the agent of an action-only step.
    seen.clear()
    agent = Agent(name="temp", instructions="x", llm=ScriptedModel(["done"]))
    workflow._attach_file_permissions(agent)
    agent.chat("go")
    assert seen == [("prepared", "temp"), ("model", "done")]
