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
