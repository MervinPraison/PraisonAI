"""Regression tests for clean /stop InterruptedError handling in WebSocketGateway."""

import asyncio
import pytest

from praisonaiagents.gateway import GatewayConfig
from praisonai_bot.gateway.server import WebSocketGateway


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    for name in ("HOME", "USERPROFILE", "PRAISONAI_HOME", "GATEWAY_AUTH_TOKEN"):
        monkeypatch.setenv(name, str(tmp_path))


def _run_turn(agent, *, on_started=None):
    async def run():
        gw = WebSocketGateway(config=GatewayConfig())
        gw._agents = {"a": agent}
        session = gw.create_session("a")
        frames = []

        async def deliver(_session, _client, frame, _scope=None):
            frames.append(frame)

        gw._deliver_session_frame = deliver
        await session.queue_message("long question")
        worker = asyncio.create_task(gw._run_session_queue(session, agent, "c-1"))
        if on_started is not None:
            await on_started(gw, session)
        await worker
        finals = [f for f in frames if f.get("status") == "final"]
        return finals, session

    return asyncio.run(run())


def test_stop_command_interrupted_error_does_not_leak_raw_openai_error():
    started = asyncio.Event()

    class _CooperativeAgent:
        async def achat(self, _prompt, cancel_token=None, **_):
            started.set()
            while cancel_token is None or not cancel_token.is_set():
                await asyncio.sleep(0.01)
            raise InterruptedError(f"OpenAI request cancelled: {cancel_token.reason}")

    async def send_stop(gw, session):
        await asyncio.wait_for(started.wait(), timeout=2.0)
        result = gw._abort_session(session.session_id, reason="user")
        assert result.turn_aborted is True

    (frame,), session = _run_turn(_CooperativeAgent(), on_started=send_stop)

    assert frame["content"] == "Turn cancelled: user."
    assert "OpenAI request cancelled" not in frame["content"]
    assert not frame["content"].startswith("Error:")
    assert frame["outcome"]["status"] == "error"
    assert frame["outcome"]["error"]["code"] == "cancelled"
    assert frame["outcome"]["error"]["retryable"] is False
    assert session.get_messages()[-1].content == "Turn cancelled: user."


@pytest.mark.parametrize(
    "exc_text, expected_content, expected_code",
    [
        (
            "OpenAI request cancelled: user_stop_command",
            "Turn cancelled: user.",
            "cancelled",
        ),
        (
            "OpenAI request cancelled: timeout",
            "Turn cancelled: exceeded per-turn timeout.",
            "timeout",
        ),
    ],
)
def test_interrupted_error_variants_use_gateway_cancellation_message(
    exc_text, expected_content, expected_code
):
    class _InterruptedAgent:
        async def achat(self, _prompt, **_):
            raise InterruptedError(exc_text)

    (frame,), session = _run_turn(_InterruptedAgent())

    assert frame["content"] == expected_content
    assert "OpenAI request cancelled" not in frame["content"]
    assert not frame["content"].startswith("Error:")
    assert frame["outcome"]["status"] == "error"
    assert frame["outcome"]["error"]["code"] == expected_code
    assert frame["outcome"]["error"]["retryable"] is False
    assert session.get_messages()[-1].content == expected_content


def test_non_interrupted_exception_still_uses_sanitized_error_message():
    class _FailingAgent:
        async def achat(self, _prompt, **_):
            raise RuntimeError("secret sk-12345 leaked")

    (frame,), _ = _run_turn(_FailingAgent())

    assert frame["content"] == "Error: The agent failed to complete this turn."
    assert "sk-12345" not in frame["content"]
    assert frame["outcome"]["status"] == "error"
    assert frame["outcome"]["error"]["code"] == "internal"
