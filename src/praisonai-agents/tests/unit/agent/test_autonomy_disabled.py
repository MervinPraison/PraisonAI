"""``enabled=False`` must leave autonomy off (issue #7150)."""
import asyncio

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.agent.autonomy import AutonomyConfig
from praisonaiagents.approval.backends import AutoApproveBackend
from praisonaiagents.config.loader import clear_config_cache


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path, monkeypatch):
    """Keep the developer's user and project config out of these tests."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    clear_config_cache()
    yield
    clear_config_cache()


def _disabled_agent_with_hook(hook):
    return Agent(
        name="a",
        instructions="x",
        autonomy=AutonomyConfig(enabled=False, verification_hooks=[hook]),
    )


@pytest.mark.parametrize("as_dict", [False, True], ids=["config", "dict"])
def test_disabled_autonomy_stays_off(as_dict):
    settings = {"enabled": False, "level": "full_auto"}
    autonomy = settings if as_dict else AutonomyConfig(**settings)

    agent = Agent(name="a", instructions="x", autonomy=autonomy)

    assert agent.autonomy_enabled is False
    assert agent.autonomy_config == {}
    assert not isinstance(agent._approval_backend, AutoApproveBackend)


def test_disabled_autonomy_keeps_verification_hooks():
    hook = object()

    assert _disabled_agent_with_hook(hook)._verification_hooks == [hook]


def test_channel_clone_keeps_hooks_and_stays_off():
    hook = object()

    clone = _disabled_agent_with_hook(hook).clone_for_channel()

    assert clone._verification_hooks == [hook]
    assert clone.autonomy_enabled is False


@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
def test_declarative_verification_stays_live_and_respects_removal_on_clone(enabled):
    agent = Agent(
        name="a",
        instructions="x",
        autonomy={
            "enabled": enabled,
            "verification": [{"name": "required-file", "file": "required.txt"}],
        },
    )

    for candidate in (agent, agent.clone_for_channel()):
        feedback = candidate._verification_gate("done", 1)
        assert feedback is not None and "[FAIL] required-file" in feedback

    assert agent.remove_verification("required-file")
    assert agent.clone_for_channel()._verification_gate("done", 1) is None


def test_dict_autonomy_combines_explicit_and_declarative_hooks():
    hook = object()
    agent = Agent(
        name="a",
        instructions="x",
        autonomy={
            "enabled": False,
            "verification_hooks": [hook],
            "verification": [{"name": "required-file", "file": "required.txt"}],
        },
    )

    explicit, declarative = agent._verification_hooks
    assert explicit is hook
    assert declarative.name == "required-file"


@pytest.mark.parametrize("use_async", [False, True], ids=["run_goal", "run_goal_async"])
def test_goal_run_keeps_verification_hooks(monkeypatch, use_async):
    hook = object()
    agent = _disabled_agent_with_hook(hook)
    seen = []

    def loop(task, **kwargs):
        seen.append(list(agent._verification_hooks))

    async def loop_async(task, **kwargs):
        loop(task)

    monkeypatch.setattr(agent, "run_autonomous", loop)
    monkeypatch.setattr(agent, "run_autonomous_async", loop_async)

    if use_async:
        asyncio.run(agent.run_goal_async("t", "g"))
    else:
        agent.run_goal("t", "g")

    assert seen == [[hook]]
    assert agent.clone_for_channel()._verification_hooks == [hook]


def test_team_autonomy_keeps_agent_verification_hooks():
    hook = object()
    agent = _disabled_agent_with_hook(hook)

    AgentTeam(agents=[agent], tasks=[Task(description="t", agent=agent)], autonomy=True)

    assert agent._verification_hooks == [hook]
    clone = agent.clone_for_channel()
    assert clone._verification_hooks == [hook]
    assert clone._verification_hooks is not agent._verification_hooks
    assert clone.autonomy_enabled is True


@pytest.mark.parametrize("as_dict", [False, True], ids=["config", "dict"])
def test_team_autonomy_combines_agent_and_team_verification_hooks(as_dict):
    seen = []

    class Hook:
        def __init__(self, name, success):
            self.name = name
            self.success = success

        def run(self):
            seen.append(self)
            return {"success": self.success}

    agent_hook = Hook("agent-check", True)
    shared_hook = Hook("shared-check", True)
    team_hook = Hook("team-check", False)
    agent = _disabled_agent_with_hook(agent_hook)
    agent.add_verification(shared_hook)
    settings = {"verification_hooks": [shared_hook, team_hook]}
    autonomy = settings if as_dict else AutonomyConfig(**settings)

    AgentTeam(agents=[agent], tasks=[Task(description="t", agent=agent)], autonomy=autonomy)

    for candidate in (agent, agent.clone_for_channel()):
        seen.clear()
        feedback = candidate._verification_gate("done", 1)
        assert feedback is not None and "[FAIL] team-check" in feedback
        assert seen == [agent_hook, shared_hook, team_hook]


def test_enabled_full_auto_is_unchanged():
    agent = Agent(name="a", instructions="x", autonomy=AutonomyConfig(level="full_auto"))

    assert agent.autonomy_enabled is True
    assert isinstance(agent._approval_backend, AutoApproveBackend)
