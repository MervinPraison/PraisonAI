"""An agent tool reports a turn that its time limit cut, not the notice as the answer."""
import time

import praisonaiagents
from praisonaiagents import Agent, ExecutionConfig
from praisonaiagents.model_harness import ScriptedModel, ScriptedToolCall


def _run(monkeypatch, delay):
    from praisonai_mcp.mcp_server.adapters import agents
    from praisonai_mcp.mcp_server.registry import get_tool_registry

    def wait() -> str:
        """Wait a moment."""
        time.sleep(delay)
        return "done"

    def scripted(**kwargs):
        return Agent(instructions="x", tools=[wait], output="silent",
                     execution=ExecutionConfig(max_execution_time=1),
                     llm=ScriptedModel([ScriptedModel.tool_call("wait", {}), "Task interrupted: timeout"]))

    monkeypatch.setattr(praisonaiagents, "Agent", scripted)
    agents.register_agent_tools()
    return get_tool_registry().get("praisonai.agent.run").handler(task="go")


def test_a_cut_turn_is_an_error(monkeypatch):
    assert _run(monkeypatch, 2).startswith("Error:")


def test_a_model_that_writes_the_same_words_has_answered(monkeypatch):
    assert _run(monkeypatch, 0) == "Task interrupted: timeout"
