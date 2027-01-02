"""Post-construction _init_autonomy applies autonomy default_tools / AUTONOMY_PROFILE."""
import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.agent.autonomy import AutonomyConfig


def _custom_tool(query: str) -> str:
    """Custom autonomy default tool."""
    return query


def _existing_tool(text: str) -> str:
    """Pre-existing agent tool."""
    return text


def test_team_member_receives_autonomy_default_tools():
    agent = Agent(name="member", instructions="x", output="silent")
    assert agent.tools == []

    AgentTeam(
        agents=[agent],
        tasks=[Task(description="d", expected_output="o", agent=agent)],
        autonomy=AutonomyConfig(default_tools=[_custom_tool]),
        output="silent",
    )

    assert _custom_tool in agent.tools


def test_team_member_without_tools_receives_autonomy_profile():
    agent = Agent(name="member", instructions="x", output="silent")
    assert agent.tools == []

    AgentTeam(
        agents=[agent],
        tasks=[Task(description="d", expected_output="o", agent=agent)],
        autonomy=True,
        output="silent",
    )

    assert len(agent.tools) > 0


def test_team_member_with_explicit_empty_tools_skips_profile_but_accepts_default_tools():
    agent_profile = Agent(name="empty1", instructions="x", tools=[], output="silent")
    AgentTeam(
        agents=[agent_profile],
        tasks=[Task(description="d", expected_output="o", agent=agent_profile)],
        autonomy=True,
        output="silent",
    )
    assert agent_profile.tools == []

    agent_custom = Agent(name="empty2", instructions="x", tools=[], output="silent")
    AgentTeam(
        agents=[agent_custom],
        tasks=[Task(description="d", expected_output="o", agent=agent_custom)],
        autonomy=AutonomyConfig(default_tools=[_custom_tool]),
        output="silent",
    )
    assert agent_custom.tools == [_custom_tool]


def test_team_member_with_existing_tools_skips_profile_and_avoids_duplicates():
    agent = Agent(name="has_tool", instructions="x", tools=[_existing_tool], output="silent")
    AgentTeam(
        agents=[agent],
        tasks=[Task(description="d", expected_output="o", agent=agent)],
        autonomy=True,
        output="silent",
    )
    assert agent.tools == [_existing_tool]

    # Calling _init_autonomy again with custom default_tools must be idempotent.
    agent._init_autonomy(AutonomyConfig(default_tools=[_custom_tool]))
    agent._init_autonomy(AutonomyConfig(default_tools=[_custom_tool]))
    assert agent.tools.count(_custom_tool) == 1
    assert agent.tools.count(_existing_tool) == 1


def test_config_made_team_agent_receives_autonomy_default_tools():
    team = AgentTeam(
        agents=[],
        autonomy=AutonomyConfig(default_tools=[_custom_tool]),
        output="silent",
    )
    created = team._create_agent_from_config({"name": "cfg_agent", "role": "helper"})
    assert created.autonomy_enabled is True
    assert _custom_tool in created.tools


def test_config_made_team_agent_receives_autonomy_profile():
    team = AgentTeam(
        agents=[],
        autonomy=True,
        output="silent",
    )
    created = team._create_agent_from_config({"name": "cfg_agent", "role": "helper"})
    assert created.autonomy_enabled is True
    assert len(created.tools) > 0


def test_apply_autonomy_default_tools_is_idempotent_and_preserves_observability_hooks():
    agent = Agent(
        name="obs",
        instructions="x",
        autonomy=AutonomyConfig(observe=True, default_tools=[_custom_tool]),
        output="silent",
    )
    original_hooks = agent._observability_hooks
    assert original_hooks is not None

    agent._apply_autonomy_default_tools()
    agent._apply_autonomy_default_tools()

    assert agent._observability_hooks is original_hooks
    assert agent.tools.count(_custom_tool) == 1


def test_init_autonomy_wires_observability_and_level_bridge_even_when_tools_not_a_list(monkeypatch):
    agent = Agent(name="nonlist", instructions="x", output="silent")
    agent.tools = None
    bridged = []
    monkeypatch.setattr(agent, "_bridge_autonomy_level", lambda level: bridged.append(level))

    agent._init_autonomy(AutonomyConfig(observe=True, level="full_auto", default_tools=[_custom_tool]))

    assert agent._observability_hooks is not None
    assert bridged == ["full_auto"]
    assert agent.tools is None


def test_team_autonomy_full_auto_wires_auto_approve_backend():
    from praisonaiagents.approval.backends import AutoApproveBackend

    agent = Agent(name="member", instructions="x", output="silent")
    assert not isinstance(agent._approval_backend, AutoApproveBackend)

    AgentTeam(
        agents=[agent],
        tasks=[Task(description="d", expected_output="o", agent=agent)],
        autonomy="full_auto",
        output="silent",
    )

    assert isinstance(agent._approval_backend, AutoApproveBackend)


def test_config_made_team_agent_full_auto_wires_auto_approve_backend():
    from praisonaiagents.approval.backends import AutoApproveBackend

    team = AgentTeam(
        agents=[],
        autonomy="full_auto",
        output="silent",
    )
    created = team._create_agent_from_config({"name": "cfg_agent", "role": "helper"})

    assert created.autonomy_enabled is True
    assert isinstance(created._approval_backend, AutoApproveBackend)


def test_team_autonomy_full_auto_preserves_explicit_approval_backend():
    from praisonaiagents.approval.backends import AutoApproveBackend, ConsoleBackend

    custom_backend = ConsoleBackend()
    agent = Agent(name="explicit", instructions="x", approval=custom_backend, output="silent")
    assert agent._approval_backend is custom_backend

    AgentTeam(
        agents=[agent],
        tasks=[Task(description="d", expected_output="o", agent=agent)],
        autonomy="full_auto",
        output="silent",
    )

    assert agent._approval_backend is custom_backend
    assert not isinstance(agent._approval_backend, AutoApproveBackend)


def test_team_autonomy_non_full_auto_does_not_install_auto_approve_backend():
    from praisonaiagents.approval.backends import AutoApproveBackend

    agent = Agent(name="suggest_member", instructions="x", output="silent")
    AgentTeam(
        agents=[agent],
        tasks=[Task(description="d", expected_output="o", agent=agent)],
        autonomy="suggest",
        output="silent",
    )

    assert not isinstance(agent._approval_backend, AutoApproveBackend)


def test_team_autonomy_full_auto_preserves_post_init_or_default_backend():
    from praisonaiagents.approval.backends import AutoApproveBackend, ConsoleBackend

    agent = Agent(name="interactive_or_host", instructions="x", output="silent")
    host_backend = ConsoleBackend()
    agent._approval_backend = host_backend
    assert agent._approval_config is False or agent._approval_config is None

    AgentTeam(
        agents=[agent],
        tasks=[Task(description="d", expected_output="o", agent=agent)],
        autonomy="full_auto",
        output="silent",
    )

    assert agent._approval_backend is host_backend
    assert not isinstance(agent._approval_backend, AutoApproveBackend)


def test_ensure_goal_autonomy_does_not_overwrite_approval_backend():
    from praisonaiagents.approval.backends import AutoApproveBackend, ConsoleBackend

    plain = Agent(name="plain_goal", instructions="x", output="silent")
    assert plain._approval_backend is None
    plain._ensure_goal_autonomy()
    assert plain.autonomy_enabled is True
    assert plain._approval_backend is None

    guarded = Agent(name="guarded_goal", instructions="x", output="silent")
    backend = ConsoleBackend()
    guarded._approval_backend = backend
    guarded._ensure_goal_autonomy()
    assert guarded._approval_backend is backend
    assert not isinstance(guarded._approval_backend, AutoApproveBackend)

