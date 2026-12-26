#!/usr/bin/env python3
"""Issue #5884: ``_dispatch_agent_turn`` must not replay a turn whose entry
point raised an internal ``TypeError``; legacy entry points without
``cancel_token`` are detected from the signature before invoking."""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-agents"))

from praisonai_bot.gateway.server import WebSocketGateway

_dispatch = WebSocketGateway._dispatch_agent_turn
_TOKEN = object()


class _FailingSync:
    interrupt_controller = None

    def __init__(self):
        self.calls = []

    def chat(self, content, cancel_token=None):
        self.calls.append(cancel_token)
        raise TypeError("application failure")


class _FailingAsync(_FailingSync):
    async def achat(self, content, cancel_token=None):
        self.calls.append(cancel_token)
        raise TypeError("application failure")


class _LegacySync:
    interrupt_controller = None

    def __init__(self):
        self.calls = 0

    def chat(self, content):
        self.calls += 1
        return f"sync:{content}"


class _LegacyAsync(_LegacySync):
    async def achat(self, content):
        self.calls += 1
        return f"async:{content}"


class _KwargsAsync:
    async def achat(self, content, **kwargs):
        return kwargs.get("cancel_token")


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [_FailingSync, _FailingAsync])
async def test_internal_type_error_is_not_replayed(cls):
    agent = cls()
    with pytest.raises(TypeError, match="application failure"):
        await _dispatch(agent, "hi", interrupt=_TOKEN)
    assert agent.calls == [_TOKEN]
    assert agent.interrupt_controller is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cls,prefix", [(_LegacySync, "sync"), (_LegacyAsync, "async")])
async def test_legacy_signature_uses_shared_controller(cls, prefix):
    agent = cls()
    assert await _dispatch(agent, "hi", interrupt=_TOKEN) == f"{prefix}:hi"
    assert agent.calls == 1
    assert agent.interrupt_controller is _TOKEN


@pytest.mark.asyncio
async def test_var_keyword_receives_cancel_token():
    assert await _dispatch(_KwargsAsync(), "hi", interrupt=_TOKEN) is _TOKEN


def _litellm_cut(agent, reason="timeout"):
    """End a turn of the fake ``agent`` as the LiteLLM route does: reply with a notice and record it."""
    from types import SimpleNamespace

    from praisonaiagents.agent import chat_mixin
    from praisonaiagents.agent.tool_execution import _active_turn_cancel

    turn = chat_mixin._enter_turn(agent, SimpleNamespace(timed_out=reason == "timeout"))
    notice = _active_turn_cancel.get()[2]["notice"] = f"Task interrupted: {reason}"
    chat_mixin._exit_turn(agent, turn)
    return notice


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [_LegacySync, _LegacyAsync])
async def test_a_turn_that_was_cut_is_a_failed_turn(cls):
    """The LiteLLM route answers with a notice, where the native route raises."""
    agent, done = cls(), []

    def chat(content):
        return _litellm_cut(agent) if content == "slow" else content

    agent.chat = chat
    if cls is _LegacyAsync:
        async def achat(content):
            return chat(content)
        agent.achat = achat
    with pytest.raises(InterruptedError, match="timeout$"):
        await _dispatch(agent, "slow", on_complete=done.append)
    assert done == [agent]  # the usage of the turn is still counted
    # The model's own answer may read like the notice.
    assert await _dispatch(agent, "Task interrupted: timeout") == "Task interrupted: timeout"


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["native", "litellm"])
async def test_a_hook_turn_that_was_cut_is_not_repeated_by_a_retry_of_the_sender(route):
    """``state: uncertain`` keeps the idempotency key of the delivery: the tools of the turn may have run."""
    from praisonaiagents.gateway import GatewayConfig
    from praisonaiagents.gateway.hooks import HookConfig
    from praisonaiagents.gateway.protocols import InProcessTurnExecutor

    class _Agent:
        async def arun(self, message, *, session_id=None):
            if route == "native":
                raise InterruptedError("Task interrupted: timeout")
            return _litellm_cut(self)

    gateway = WebSocketGateway.__new__(WebSocketGateway)
    gateway._agents, gateway._sessions, gateway._hook_turn_sessions = {"a": _Agent()}, {}, {}
    gateway._admission_gate, gateway.config, gateway._executor = None, GatewayConfig(), InProcessTurnExecutor()
    hook = HookConfig(path="h", action="agent", agent="a", message="{text}")
    result = await gateway._run_hook(hook, {"text": "go"})
    assert (result["ok"], result.get("state")) == (False, "uncertain")
