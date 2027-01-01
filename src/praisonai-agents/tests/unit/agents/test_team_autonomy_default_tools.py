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
