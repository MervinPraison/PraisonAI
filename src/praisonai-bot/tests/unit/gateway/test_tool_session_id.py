"""A tool's ``state.session_id`` names the session of a gateway client or an API request."""

import asyncio
import types

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.interrupt import InterruptController
from praisonaiagents.tools import Injected
from praisonaiagents.tools.injected import AgentState
from praisonai_bot.gateway.api_endpoints import GatewayApiEndpoints
from praisonai_bot.gateway.server import WebSocketGateway


def where(state: Injected[AgentState] = None) -> str:
    """Return the session id the tool was given."""
    return state.session_id


def _agent():
    return Agent(name="a", instructions="x", tools=[where], llm="gpt-6-luna")


class AsyncAgent:
    async def achat(self, content, **kwargs):
        await asyncio.sleep(0.01)
        return await _agent().execute_tool_async("where", {})


class SyncAgent:
    def chat(self, content, **kwargs):
        return _agent().execute_tool("where", {})


async def _client(gateway, agent, session):
    return await gateway._drive_turn(session, agent, "hi", InterruptController(), 0.0)


async def _request(gateway, agent, session):
    reply, _usage = await GatewayApiEndpoints(gateway)._dispatch(session, agent, "hi")
    return reply


@pytest.mark.parametrize("run", [_client, _request])
@pytest.mark.parametrize("agent", [AsyncAgent, SyncAgent])
def test_two_sessions_at_once_have_their_own_id(run, agent):
    async def main():
        gateway, shared = WebSocketGateway(), agent()
        sessions = [types.SimpleNamespace(session_id=sid) for sid in ("s1", "s2")]
        found = await asyncio.gather(*(run(gateway, shared, session) for session in sessions))
        return found, _agent().execute_tool("where", {})

    assert asyncio.run(main()) == (["s1", "s2"], "default")
