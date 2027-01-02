"""Session binding through the AtomCode adapter without launching the CLI."""

import asyncio
import json
import subprocess
from unittest.mock import AsyncMock

import pytest

from praisonaiagents import Agent
from praisonaiagents.cli_backend.protocols import CliSessionBinding
from praisonai_code.cli_backends.registry import resolve_cli_backend


@pytest.fixture(autouse=True)
def _isolate_praisonai_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai_home"))
    monkeypatch.delenv("PRAISONAI_DATA_DIR", raising=False)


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
def test_a_turn_without_a_native_id_keeps_the_binding(monkeypatch, is_resume):
    async def check():
        backend, run = _backend(monkeypatch, _answer("atom-session"))
        binding = CliSessionBinding(session_id="logical-session")
        assert (await backend.execute("one", session=binding)).error is None

        run.return_value = _answer()
        binding.is_resume = is_resume
        assert (await backend.execute("two", session=binding)).error is None

        binding.is_resume = True
        result = await backend.execute("three", session=binding)
        assert result.error is None
        assert "--resume=atom-session" in run.await_args.args[0]
        assert run.await_count == 3

    asyncio.run(check())


@pytest.mark.parametrize("session_id", ["never-bound", None])
def test_unknown_resume_does_not_start_another_turn(monkeypatch, session_id):
    async def check():
        backend, _ = _backend(monkeypatch, _answer("atom-session"))
        first = await backend.execute("one", session=CliSessionBinding(session_id="logical-session"))
        assert first.session_id == "logical-session"

        recreated, run = _backend(monkeypatch, _answer("new-session"))
        binding = CliSessionBinding(session_id=session_id, is_resume=True)
        result = await recreated.execute("two", session=binding)
        assert result.content == ""
        assert result.error and "no session to resume" in result.error
        assert [(delta.type, delta.content) async for delta in recreated.stream("two", session=binding)] == [
            ("error", result.error),
        ]
        run.assert_not_awaited()

    asyncio.run(check())


def test_agent_cannot_resume_without_a_native_id_from_a_previous_turn(monkeypatch):
    backend, run = _backend(monkeypatch, _answer())
    agent = Agent(name="dev", instructions="Reply briefly.", cli_backend=backend)

    assert agent.chat("one") == "ok"
    with pytest.raises(RuntimeError, match="no session to resume"):
        agent.chat("two")
    assert run.await_count == 1


@pytest.mark.parametrize("is_resume", [False, True])
def test_a_restart_resumes_the_stored_native_session(monkeypatch, is_resume):
    async def check():
        backend, _ = _backend(monkeypatch, _answer("atom-session"))
        await backend.execute("one", session=CliSessionBinding(session_id="logical-session"))

        restarted, run = _backend(monkeypatch, _answer("atom-session"))
        binding = CliSessionBinding(session_id="logical-session", is_resume=is_resume)
        assert (await restarted.execute("two", session=binding)).error is None
        assert "--resume=atom-session" in run.await_args.args[0]

    asyncio.run(check())


def test_a_session_of_another_folder_is_not_resumed(monkeypatch, tmp_path):
    """AtomCode would go back to the folder of that session, and run its tools there."""
    async def check():
        backend, run = _backend(monkeypatch, _answer("atom-session"))
        binding = CliSessionBinding(session_id="logical-session")
        await backend.execute("one", session=binding, cwd=str(tmp_path))
        await backend.execute("two", session=binding)
        assert not any(arg.startswith("--resume") for arg in run.await_args.args[0])

    asyncio.run(check())


@pytest.mark.parametrize("message", [
    "no session matches id or name \"atom-session\" in any project",
    "任何项目里都没有 ID 或名称为 \"atom-session\" 的会话",
])
def test_a_session_that_atomcode_no_longer_has_is_forgotten(monkeypatch, message):
    async def check():
        backend, run = _backend(monkeypatch, _answer("atom-session"))
        binding = CliSessionBinding(session_id="logical-session")
        await backend.execute("one", session=binding)

        run.side_effect = subprocess.CalledProcessError(1, ["atomcode"], "", message.encode())
        binding.is_resume = True
        assert message in (await backend.execute("two", session=binding)).error

        run.side_effect, run.return_value = None, _answer("new-session")
        assert (await backend.execute("three", session=binding)).error is None
        assert not any(arg.startswith("--resume") for arg in run.await_args.args[0])
        await backend.execute("four", session=binding)
        assert "--resume=new-session" in run.await_args.args[0]

    asyncio.run(check())
