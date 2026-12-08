"""``enabled=False`` must leave autonomy off (issue #7150)."""
import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.autonomy import AutonomyConfig
from praisonaiagents.approval.backends import AutoApproveBackend


@pytest.mark.parametrize(
    "autonomy",
    [
        AutonomyConfig(enabled=False, level="full_auto"),
        {"enabled": False, "level": "full_auto"},
    ],
    ids=["config", "dict"],
)
def test_disabled_autonomy_stays_off(autonomy):
    agent = Agent(name="a", instructions="x", autonomy=autonomy)

    assert agent.autonomy_enabled is False
    assert agent.autonomy_config == {}
    assert not isinstance(agent._approval_backend, AutoApproveBackend)


def test_disabled_autonomy_keeps_verification_hooks():
    hook = object()
    agent = Agent(
        name="a",
        instructions="x",
        autonomy=AutonomyConfig(enabled=False, verification_hooks=[hook]),
    )

    assert agent._verification_hooks == [hook]


def test_enabled_full_auto_is_unchanged():
    agent = Agent(name="a", instructions="x", autonomy=AutonomyConfig(level="full_auto"))

    assert agent.autonomy_enabled is True
    assert isinstance(agent._approval_backend, AutoApproveBackend)
