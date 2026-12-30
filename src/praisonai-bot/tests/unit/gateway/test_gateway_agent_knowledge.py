"""``knowledge:`` of an agent in gateway.yaml reaches the agent."""

import pytest

from praisonai_bot.gateway.server import WebSocketGateway


def _agent(settings):
    config = WebSocketGateway.load_gateway_config({
        "agents": {"cfo": {"instructions": "Answer from the reports.", **settings}},
        "channels": {"telegram": {"token": "1:a", "routes": {"default": "cfo"}}},
    })
    gateway = WebSocketGateway()
    gateway._create_agents_from_config(config["agents"])
    return gateway._agents["cfo"]


def test_sources_reach_the_agent_and_its_channel_copy():
    sources = ["knowledge/shared", "knowledge/finance"]
    agent = _agent({"knowledge": sources})
    assert agent._knowledge_sources == sources
    # Each channel runs a copy of the agent
    assert agent.clone_for_channel()._knowledge_sources == sources


@pytest.mark.parametrize("settings", [{}, {"knowledge": False}, {"knowledge": []}])
def test_no_knowledge_stays_off(settings):
    assert not _agent(settings)._knowledge_sources
