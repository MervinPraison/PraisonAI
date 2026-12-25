"""What the operator allows in their own rules does not answer for agents that others write to."""

import asyncio
from types import SimpleNamespace

import pytest
from praisonaiagents import Agent

from praisonai_bot.bots._defaults import mark_served_to_others


def _agent(name="a", **kwargs):
    agent = Agent(name=name, instructions="i", **kwargs)

    async def _achat(*args, **kwargs):
        return "DONE"

    agent.achat = _achat
    agent.chat = lambda *args, **kwargs: "DONE"
    return agent


def _marked(agent):
    return getattr(agent, "_user_rules_approve", True) is False


def test_members_and_handoff_targets_are_included():
    target, member, other = _agent("t"), _agent("m"), _agent("o")
    member.handoffs = [SimpleNamespace(agent=target)]
    target.handoffs = [member]  # a circle
    mark_served_to_others(SimpleNamespace(agents={"m": member}))
    mark_served_to_others(SimpleNamespace(agents=[other]))
    assert _marked(target) and _marked(member) and _marked(other)
    mark_served_to_others(None)


def test_targets_of_a_channel_copy_and_agents_used_as_tools_are_included():
    target, helper = _agent("t"), _agent("h")
    mark_served_to_others(Agent(name="a", instructions="i", handoffs=[target]).clone_for_channel())
    mark_served_to_others(Agent(name="b", instructions="i", tools=[helper.as_tool("help")]))
    assert _marked(target) and _marked(helper)


def test_a_bot_session_marks_the_agent_it_runs():
    from praisonai_bot.bots._session import BotSessionManager

    agent = _agent()
    assert asyncio.run(BotSessionManager(platform="telegram").chat(agent, "u", "hi")) == "DONE"
    assert _marked(agent)


@pytest.mark.parametrize("sync_only", [False, True])
def test_a_gateway_turn_marks_the_agent_it_runs(sync_only):
    from praisonai_bot.gateway.server import WebSocketGateway

    agent = _agent()
    served = SimpleNamespace(chat=agent.chat, agents=[agent]) if sync_only else agent
    assert asyncio.run(WebSocketGateway._dispatch_agent_turn(served, "hi")) == "DONE"
    assert _marked(agent)
