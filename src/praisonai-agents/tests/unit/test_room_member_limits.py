"""Room limits: RoomConfig.max_steps / permission_mode and Agent.clone_for_channel (#8471)."""
import asyncio
import warnings

import pytest

from praisonaiagents import Agent, ExecutionConfig
from praisonaiagents.approval import get_approval_registry
from praisonaiagents.permissions import PermissionMode
from praisonaiagents.rooms import RoomConfig


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    for var in ("PRAISONAI_TOOL_SAFETY", "PRAISONAI_AUTO_APPROVE", "OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "perms"))
    registry = get_approval_registry()
    monkeypatch.setattr(registry, "_global_backend", None)
    monkeypatch.setattr(registry, "_agent_backends", {})


def _agent(**kwargs):
    calls = []

    def write_file(path: str) -> str:
        """Write a file."""
        calls.append(path)
        return "written"

    def list_files(path: str) -> str:
        """List files."""
        return "a.txt"

    def save_note(text: str) -> str:
        """Save a note."""
        calls.append(text)
        return "saved"

    tools = [write_file, list_files, save_note]
    return Agent(name="member", instructions="x", llm="gpt-4o-mini", tools=tools, **kwargs), calls


def _run(agent, is_async, *call):
    return asyncio.run(agent.execute_tool_async(*call)) if is_async else agent.execute_tool(*call)


# --- RoomConfig ---------------------------------------------------------------


@pytest.mark.parametrize("value", [0, -1, True, 2.5, "3"])
def test_max_steps_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="max_steps"):
        RoomConfig.from_dict("desk", {"agents": ["a"], "max_steps": value})


@pytest.mark.parametrize("value", ["bypass", "accept_edits", "default", "typo", "", False, 1])
def test_permission_mode_accepts_only_the_two_strict_modes(value):
    with pytest.raises(ValueError, match="'dont_ask' or 'plan'"):
        RoomConfig.from_dict("desk", {"agents": ["a"], "permission_mode": value})


@pytest.mark.parametrize("given, stored", [
    ("dont_ask", "dont_ask"), ("Dont-Ask", "dont_ask"), (PermissionMode.PLAN, "plan"),
])
def test_limits_round_trip(given, stored):
    config = RoomConfig.from_dict("desk", {"agents": ["a"], "max_steps": 3, "permission_mode": given})
    data = config.to_dict()
    assert (data["max_steps"], data["permission_mode"]) == (3, stored)
    assert type(data["permission_mode"]) is str
    assert RoomConfig.from_dict("desk", data) == config


def test_a_room_has_no_limits_by_default():
    config = RoomConfig.from_dict("desk", {"agents": ["a"]})
    assert config.max_steps is None and config.permission_mode is None
    assert RoomConfig.from_dict("desk", config.to_dict()) == config


# --- Agent.clone_for_channel ----------------------------------------------------


@pytest.mark.parametrize("execution", [ExecutionConfig(max_steps=5), ExecutionConfig(max_iter=5)])
def test_max_steps_only_lowers_the_clone(execution):
    agent, _calls = _agent(execution=execution)

    lower = agent.clone_for_channel(max_steps=2)
    assert lower._resolve_max_steps() == lower.max_iter == 2
    assert agent.clone_for_channel(max_steps=9)._resolve_max_steps() == 5
    assert lower.clone_for_channel(max_steps=2)._resolve_max_steps() == 2  # a room copy of a room copy

    assert agent._resolve_max_steps() == agent.max_iter == 5
    assert agent.clone_for_channel()._resolve_max_steps() == 5


@pytest.mark.parametrize("is_async", [False, True])
def test_dont_ask_refuses_what_an_auto_approving_agent_would_run(is_async):
    agent, calls = _agent(approval=True)
    clone = agent.clone_for_channel(permission_mode="dont_ask")

    refused = _run(clone, is_async, "write_file", {"path": "a.txt"})
    assert refused["approval_denied"] and "DONT_ASK" in refused["error"] and calls == []
    assert _run(clone, is_async, "list_files", {"path": "."}) == "a.txt"

    # The agent keeps its own setting for its other routes.
    assert agent._permission_mode is None
    assert _run(agent, is_async, "write_file", {"path": "a.txt"}) == "written"


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("approval", [True, "bypass", "accept_edits", "dont_ask"])
def test_plan_tightens_every_looser_agent(approval, is_async):
    agent, calls = _agent(approval=approval)
    clone = agent.clone_for_channel(permission_mode="plan")
    refused = _run(clone, is_async, "save_note", {"text": "x"})
    assert refused["approval_denied"] and "PLAN" in refused["error"] and calls == []
    assert _run(clone, is_async, "list_files", {"path": "."}) == "a.txt"


@pytest.mark.parametrize("mode", ["dont_ask", "plan"])
def test_a_mode_never_replaces_an_approver_that_is_asked_about_all_tools(mode):
    from praisonaiagents.approval.backends import CallbackBackend
    from praisonaiagents.approval.protocols import ApprovalConfig

    agent, _calls = _agent(approval=ApprovalConfig(backend=CallbackBackend(lambda *a: False), all_tools=True))
    with pytest.raises(ValueError, match="all_tools"):
        agent.clone_for_channel(permission_mode=mode)
    assert agent.clone_for_channel(max_steps=2)._approve_all_tools is True


@pytest.mark.parametrize("is_async", [False, True])
def test_dont_ask_does_not_loosen_plan(is_async):
    agent, calls = _agent(approval="plan")
    clone = agent.clone_for_channel(permission_mode="dont_ask")
    assert clone._permission_mode is PermissionMode.PLAN
    # dont_ask alone would run this tool.
    assert _run(clone, is_async, "save_note", {"text": "x"})["approval_denied"] and calls == []


def test_a_limit_the_clone_cannot_keep_is_an_error():
    class Backend:
        async def execute(self, prompt, **kwargs):  # pragma: no cover - never called
            raise AssertionError("not used")

        async def stream(self, prompt, **kwargs):  # pragma: no cover - never called
            yield None

    agent, _calls = _agent()
    with pytest.raises(ValueError):
        agent.clone_for_channel(max_steps=0)
    with pytest.raises(ValueError):
        agent.clone_for_channel(permission_mode="typo")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        delegated, _calls = _agent(cli_backend=Backend())
        assert delegated.clone_for_channel()._cli_backend is delegated._cli_backend
    for limit in ({"max_steps": 2}, {"permission_mode": "plan"}):
        with pytest.raises(ValueError, match="cli_backend"):
            delegated.clone_for_channel(**limit)
