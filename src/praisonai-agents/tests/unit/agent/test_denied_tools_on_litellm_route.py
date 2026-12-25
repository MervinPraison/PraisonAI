"""The LiteLLM route offers the model the same tools as the OpenAI route.

A tool the agent's permissions deny is refused when it is called, so offering it
only costs tokens and a wasted step.
"""
import asyncio
from types import SimpleNamespace

import pytest

litellm = pytest.importorskip("litellm")

from praisonaiagents import Agent  # noqa: E402
from praisonaiagents.permissions import PermissionManager  # noqa: E402


def read_note(name: str) -> str:
    """Read a note."""
    return name


def write_note(name: str) -> str:
    """Write a note."""
    return name


class FakeMCP:
    """Stands for several tools, as an MCP server does."""

    def to_openai_tool(self):
        return [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {}}}}
                for n in ("mcp_read", "mcp_write")]


def _chat(agent, tools):
    agent.chat("hi", tools=tools)


def _achat(agent, tools):
    asyncio.run(agent.achat("hi", tools=tools))


def _stream(agent, tools):
    list(agent.iter_stream("hi", tools=tools))


@pytest.fixture
def offered(monkeypatch, tmp_path):
    """Names of the tools in each model request."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    requests = []

    def record(kwargs):
        requests.append([t["function"]["name"] for t in kwargs.get("tools") or []])
        message = {"role": "assistant", "content": "done"}
        if kwargs.get("stream"):
            chunk = SimpleNamespace(usage=None, choices=[SimpleNamespace(
                index=0, finish_reason="stop",
                delta=SimpleNamespace(role="assistant", content="done", tool_calls=None))])
            return [chunk]
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop", "message": message}])

    async def arecord(**kwargs):
        response = record(kwargs)
        if not isinstance(response, list):
            return response

        async def chunks():
            for chunk in response:
                yield chunk
        return chunks()

    monkeypatch.setattr(litellm, "completion", lambda **kwargs: record(kwargs))
    monkeypatch.setattr(litellm, "acompletion", arecord)
    return requests


def _agent():
    agent = Agent(name="t", instructions="x", llm="anthropic/claude-haiku-4-5")
    assert agent._using_custom_llm
    agent._perm_deny, agent._perm_allow, agent._permission_manager = frozenset(), None, None
    return agent


@pytest.mark.parametrize("run", [_chat, _achat, _stream])
@pytest.mark.parametrize("rule", ["deny", "allow", "manager"])
def test_denied_tool_is_not_offered(offered, tmp_path, run, rule):
    agent = _agent()
    if rule == "deny":
        agent._perm_deny = frozenset({"write_note", "mcp_write"})
    elif rule == "allow":
        agent._perm_allow = frozenset({"read_note", "mcp_read"})
    else:
        agent._permission_manager = PermissionManager(storage_dir=str(tmp_path / "rules"))
        agent._permission_manager.load_rules_from_config({"write_note": "deny", "mcp_write": "deny"})
    run(agent, [read_note, write_note, FakeMCP()])
    assert offered and all(sorted(names) == ["mcp_read", "read_note"] for names in offered)


@pytest.mark.parametrize("run", [_chat, _achat, _stream])
def test_all_tools_denied_sends_none(offered, run):
    agent = _agent()
    agent._perm_allow = frozenset()
    run(agent, [read_note, write_note])
    assert offered and not any(offered)


def test_without_rules_the_tools_are_passed_on_as_given():
    agent = _agent()
    tools = [read_note, write_note]
    assert agent._permitted_llm_tools(tools) is tools


@pytest.mark.parametrize("run", [_chat, _achat, _stream])
def test_ollama_still_checks_arguments_against_the_function(monkeypatch, tmp_path, run):
    """The LLM class needs the function itself to drop and convert what Ollama models send."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    got = []

    def add(a: int, b: int) -> int:
        """Add two numbers."""
        got.append((a, b))
        return a + b

    call = {"id": "c1", "index": 0, "type": "function",
            "function": {"name": "add", "arguments": '{"a": "2", "b": 3, "other": "x"}'}}
    requests = []

    def reply(**kwargs):
        requests.append(kwargs)
        message = {"role": "assistant", "content": "done"}
        if len(requests) == 1:
            message = {"role": "assistant", "content": "Adding.", "tool_calls": [call]}
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop", "message": message}])

    async def areply(**kwargs):
        return reply(**kwargs)

    monkeypatch.setattr(litellm, "completion", reply)
    monkeypatch.setattr(litellm, "acompletion", areply)
    agent = Agent(name="t", instructions="x", llm="ollama/llama3")
    agent._perm_deny = frozenset({"write_note"})
    run(agent, [add, write_note])
    assert got == [(2, 3)]
    assert [t["function"]["name"] for t in requests[0]["tools"]] == ["add"]
