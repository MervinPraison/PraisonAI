"""A subagent runs in the permission mode that ``spawn_subagent`` reports."""
import io

import pytest

from praisonaiagents import Agent
from praisonaiagents.tools.subagent_tool import create_subagent_tool


def save_note(text: str) -> str:
    """Save a note."""
    return "saved"


def edit_file(path: str) -> str:
    """Edit a file."""
    return "edited"


def _agent(approval=None):
    """An agent whose turn calls both tools and answers with what ran."""
    agent = Agent(name="helper", instructions="i", llm="gpt-4o-mini", tools=[save_note, edit_file], approval=approval)

    def chat(prompt, **_):
        ran = [str(agent.execute_tool(name, args)) for name, args in
               (("save_note", {"text": "x"}), ("edit_file", {"path": "a.txt"}))]
        return ",".join(r for r in ran if r in ("saved", "edited"))

    agent.chat = chat
    return agent


def _output(result):
    return [word for word in ("saved", "edited") if word in str(result["output"])]


@pytest.fixture(autouse=True)
def _no_terminal(monkeypatch):
    for name in ("PRAISONAI_AUTO_APPROVE", "PRAISONAI_TOOL_SAFETY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("sys.stdin", io.StringIO())


@pytest.mark.parametrize("default, asked, in_force, ran", [
    ("plan", None, "plan", []),
    (None, "plan", "plan", []),
    (None, "dont_ask", "dont_ask", ["saved"]),
    ("accept_edits", None, "accept_edits", ["saved", "edited"]),
    ("accept_edits", "plan", "plan", []),
    # A call does not get more than the host set.
    ("plan", "bypass_permissions", "plan", []),
    ("dont_ask", "accept_edits", "dont_ask", ["saved"]),
    (None, "bypass_permissions", None, ["saved"]),
    (None, None, None, ["saved"]),
])
def test_subagent_of_a_factory_runs_in_the_mode(default, asked, in_force, ran):
    spawn = create_subagent_tool(agent_factory=lambda **_: _agent(), default_permission_mode=default)["function"]
    result = spawn(task="t", permission_mode=asked)
    assert result["success"], result
    assert (result["permission_mode"], _output(result)) == (in_force, ran)


@pytest.mark.parametrize("own, default, in_force, ran", [
    (None, "plan", "plan", []),
    ("plan", "bypass", "plan", []),
    ("accept_edits", None, "accept_edits", ["saved", "edited"]),
    ("accept_edits", "dont_ask", "dont_ask", ["saved"]),
    # Its definition says what a named agent may do; the default does not widen it.
    (None, "bypass", None, ["saved"]),
])
def test_named_agent_keeps_its_own_mode_unless_a_stricter_one_is_set(own, default, in_force, ran):
    agent = _agent(own)
    before = agent._permission_mode
    spawn = create_subagent_tool(agent_resolver={"helper": agent}.get, default_permission_mode=default)["function"]
    result = spawn(task="t", agent_name="helper")
    assert (result["permission_mode"], _output(result)) == (in_force, ran)
    assert agent._permission_mode == before  # the host may use it elsewhere


def test_background_subagent_runs_in_the_mode():
    tool = create_subagent_tool(agent_factory=lambda **_: _agent(), default_permission_mode="plan")
    handle = tool["function"](task="t", background=True)
    result = tool["result_tool"]["function"](handle["job_id"], wait=True)["result"]
    assert (result["permission_mode"], _output(result)) == ("plan", [])


def test_mode_that_cannot_be_applied_is_an_error():
    class Other:
        def chat(self, prompt):
            raise AssertionError("must not run")

    spawn = create_subagent_tool(agent_factory=lambda **_: Other())["function"]
    result = spawn(task="t", permission_mode="plan")
    assert not result["success"] and "'plan'" in result["error"]
    assert not spawn(task="t", permission_mode="no_such_mode")["success"]


def test_calls_that_share_an_agent_leave_its_own_mode_behind():
    from praisonaiagents.tools.subagent_tool import _in_mode

    agent = _agent()
    before = agent._permission_mode
    first, second = _in_mode(agent, "dont_ask"), _in_mode(agent, "plan")
    first.__enter__()
    second.__enter__()
    assert agent._permission_mode == "plan"
    first.__exit__(None, None, None)
    assert agent._permission_mode == "plan"
    second.__exit__(None, None, None)
    assert agent._permission_mode is before and "_subagent_modes" not in vars(agent)
