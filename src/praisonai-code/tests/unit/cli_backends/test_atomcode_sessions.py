"""Session binding through the AtomCode adapter without launching the CLI."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from praisonaiagents import Agent
from praisonaiagents.cli_backend.protocols import CliSessionBinding
from praisonai_code.cli_backends.registry import resolve_cli_backend


def _backend(monkeypatch, output):
    backend = resolve_cli_backend(
        "atomcode", overrides={"command": "mock-atomcode", "args": ["--output-format", "jsonl"]},
    )
    run = AsyncMock(return_value=output)
    monkeypatch.setattr(backend, "_execute_subprocess", run)
    return backend, run


def _answer(session_id=None):
    events = [
        {"type": "message.delta", "text": "ok"},
        {"type": "turn.completed", "stop_reason": "Stopped"},
    ]
    if session_id is not None:
        events.insert(0, {"type": "run.started", "session_id": session_id})
    return "\n".join(map(json.dumps, events))


def test_agent_keeps_using_the_same_native_session(monkeypatch):
    backend, run = _backend(monkeypatch, _answer("atom-session"))
    agent = Agent(name="dev", instructions="Reply briefly.", cli_backend=backend)

    assert agent.chat("one") == "ok"
    assert agent.chat("two") == "ok"

    assert not backend.capabilities().session_persistence
    first, second = (call.args[0] for call in run.await_args_list)
    assert not any(arg.startswith("--resume") for arg in first)
    assert "--resume=atom-session" in second
    assert "--no-tools" in first
    assert "--no-tools" in second


def test_native_id_returned_without_a_binding_can_be_resumed(monkeypatch):
    async def check():
        backend, run = _backend(monkeypatch, _answer("atom-session"))
        first = await backend.execute("one")
        assert first.session_id == "atom-session"

        binding = CliSessionBinding(session_id=first.session_id, is_resume=True)
        resumed = await backend.execute("two", session=binding)
        assert resumed.error is None
        assert "--resume=atom-session" in run.await_args.args[0]

    asyncio.run(check())


@pytest.mark.parametrize("is_resume", [False, True])
def test_missing_native_id_only_retains_a_binding_on_resume(monkeypatch, is_resume):
    async def check():
        backend, run = _backend(monkeypatch, _answer("atom-session"))
        binding = CliSessionBinding(session_id="logical-session")
        assert (await backend.execute("one", session=binding)).error is None

        run.return_value = _answer()
        binding.is_resume = is_resume
        assert (await backend.execute("two", session=binding)).error is None

        binding.is_resume = True
        result = await backend.execute("three", session=binding)
        if is_resume:
            assert result.error is None
            assert "--resume=atom-session" in run.await_args.args[0]
            assert run.await_count == 3
        else:
            assert result.error and "this backend instance" in result.error
            assert run.await_count == 2

    asyncio.run(check())


@pytest.mark.parametrize("session_id", ["logical-session", None])
def test_unknown_resume_does_not_start_another_turn(monkeypatch, session_id):
    async def check():
        backend, _ = _backend(monkeypatch, _answer("atom-session"))
        first = await backend.execute("one", session=CliSessionBinding(session_id="logical-session"))
        assert first.session_id == "logical-session"

        recreated, run = _backend(monkeypatch, _answer("new-session"))
        binding = CliSessionBinding(session_id=session_id, is_resume=True)
        result = await recreated.execute("two", session=binding)
        assert result.content == ""
        assert result.error and "this backend instance" in result.error
        assert [(delta.type, delta.content) async for delta in recreated.stream("two", session=binding)] == [
            ("error", result.error),
        ]
        run.assert_not_awaited()

    asyncio.run(check())


def test_agent_cannot_resume_without_a_native_id_from_a_previous_turn(monkeypatch):
    backend, run = _backend(monkeypatch, _answer())
    agent = Agent(name="dev", instructions="Reply briefly.", cli_backend=backend)

    assert agent.chat("one") == "ok"
    with pytest.raises(RuntimeError, match="this backend instance"):
        agent.chat("two")
    assert run.await_count == 1
