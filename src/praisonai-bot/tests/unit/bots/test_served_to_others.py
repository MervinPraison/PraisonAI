"""What the operator allows in their own rules does not answer for agents that others write to."""

import asyncio
from types import SimpleNamespace

import pytest
from praisonaiagents import Agent, Handoff
from praisonaiagents.permissions.manager import set_user_permissions
from praisonaiagents.permissions.user_rules import user_rules_approve

WRITE = ("write_file", {"filepath": "out.txt", "content": "x"})


@pytest.fixture(autouse=True)
def _allowed(tmp_path, monkeypatch):
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "saved"))
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", True)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.chdir(tmp_path)
    previous = set_user_permissions({"write:*": "allow"})
    yield
    set_user_permissions(previous)


def _agent(**kwargs):
    agent = Agent(name="a", instructions="i", **kwargs)

    async def _achat(*args, **kwargs):
        return "DONE"

    agent.achat = _achat
    agent.chat = lambda *args, **kwargs: "DONE"
    return agent


def _session_turn(agent):
    from praisonai_bot.bots._session import BotSessionManager

    return asyncio.run(BotSessionManager(platform="telegram").chat(agent, "u", "hi"))


def _gateway_turn(agent):
    from praisonai_bot.gateway.server import WebSocketGateway

    return asyncio.run(WebSocketGateway._dispatch_agent_turn(agent, "hi"))


def _sync_gateway_turn(agent):
    return _gateway_turn(SimpleNamespace(chat=agent.chat))


@pytest.mark.parametrize("turn", [_session_turn, _gateway_turn, _sync_gateway_turn])
@pytest.mark.parametrize("wire", [
    lambda child: {"handoffs": [child]},
    lambda child: {"tools": [Handoff(child)]},
    lambda child: {"tools": [child.as_tool("help")]},
    lambda child: {"tools": [lambda q: child.chat(q)]},
], ids=["handoffs", "tools", "as_tool", "function"])
def test_a_turn_keeps_the_default_approval_of_every_agent(turn, wire, monkeypatch):
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: False))
    child = Agent(name="child", instructions="i")
    assert child._resolve_approval_decision(*WRITE).approved
    parent = _agent(**wire(child))
    assert turn(parent) == "DONE"
    assert not user_rules_approve()
    assert not child._resolve_approval_decision(*WRITE).approved
    assert not parent._resolve_approval_decision(*WRITE).approved


def test_a_job_that_is_due_before_the_first_bot_is_up_keeps_the_default_approval(monkeypatch):
    from praisonai_bot.bots import Bot, BotOS

    seen = []

    async def _loop(self, *args):
        seen.append(user_rules_approve())

    monkeypatch.setattr(BotOS, "_run_schedule_loop", _loop)
    monkeypatch.setattr(BotOS, "_run_bot", _loop)
    asyncio.run(BotOS(bots=[Bot("telegram", agent=_agent(), token="1:x")]).start())
    assert seen == [False, False]
