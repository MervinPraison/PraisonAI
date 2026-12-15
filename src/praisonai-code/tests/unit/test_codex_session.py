"""Session guardrails for the optional Codex App Server adapter."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from praisonai_code.cli_backends.codex_session import CodexSession


def thread(status, session="desk", turns=()):
    return {"thread": {"id": session, "status": {"type": status}, "turns": turns}}


@pytest.mark.parametrize("status", ["active", "notLoaded", "systemError", "unexpected"])
def test_never_resumes_an_unattached_or_busy_session(status):
    client = CodexSession(Path("unused"), "desk")
    client._call = AsyncMock(return_value=thread(status))
    assert not asyncio.run(client.ready())
    client._call.assert_awaited_once_with("thread/read", {"threadId": "desk"})


def test_recheck_identity_and_busy_on_resume():
    client = CodexSession(Path("unused"), "desk")
    client._call = AsyncMock(side_effect=[thread("idle"), thread("active")])
    assert not asyncio.run(client.ready())
    client._call = AsyncMock(return_value=thread("idle", "wrong"))
    with pytest.raises(RuntimeError):
        asyncio.run(client.ready())


def test_reconcile_is_read_only_and_exact():
    client = CodexSession(Path("unused"), "desk")
    client._call = AsyncMock(
        side_effect=[
            {"data": [{"id": "other", "status": "completed"}], "nextCursor": "more"},
            {"data": [{"id": "mine", "status": "interrupted"}]},
            {"data": []},
        ]
    )
    assert asyncio.run(client.outcome("mine")) == "failed"
    assert asyncio.run(client.outcome("missing")) == "unknown"
    assert client._call.await_args_list[1].args[1]["cursor"] == "more"
    for call in client._call.await_args_list:
        assert call.args[0] == "thread/turns/list"
        assert call.args[1]["threadId"] == "desk"
        assert call.args[1]["itemsView"] == "notLoaded"


def test_codex_distinguishes_rejection_from_transport_loss():
    import json
    from types import SimpleNamespace

    aiohttp = pytest.importorskip("aiohttp")
    client = CodexSession(Path("unused"), "desk", exclusive=True)
    client.connection = AsyncMock()
    client.connection.receive.return_value = SimpleNamespace(
        type=aiohttp.WSMsgType.TEXT,
        data=json.dumps({"id": 1, "error": {"code": -32602, "message": "invalid"}}),
    )
    assert asyncio.run(client.submit("sample")) is False
    client.connection.receive.side_effect = ConnectionError()
    with pytest.raises(ConnectionError):
        asyncio.run(client.submit("sample"))


@pytest.mark.parametrize(
    "response",
    [
        {"error": {"code": -32603, "message": "outcome unknown"}},
        {"result": False},
        {"result": {"turn": {"id": ""}}},
        {"result": None},
    ],
)
def test_uncertain_rpc_outcomes_are_never_retried(response):
    import json
    from types import SimpleNamespace

    aiohttp = pytest.importorskip("aiohttp")
    client = CodexSession(Path("unused"), "desk", exclusive=True)
    client.connection = AsyncMock()
    client.connection.receive.return_value = SimpleNamespace(
        type=aiohttp.WSMsgType.TEXT, data=json.dumps({"id": 1, **response})
    )
    with pytest.raises(RuntimeError):
        asyncio.run(client.submit("sample"))


def test_shared_session_refuses_automatic_submit():
    client = CodexSession(Path("unused"), "desk")
    client._call = AsyncMock()
    with pytest.raises(ValueError):
        asyncio.run(client.submit("sample"))
    client._call.assert_not_awaited()


def test_old_turn_still_reconciles():
    client = CodexSession(Path("unused"), "desk")
    client._call = AsyncMock(
        side_effect=[{"data": [], "nextCursor": str(i)} for i in range(15)]
        + [{"data": [{"id": "old", "status": "completed"}]}]
    )
    assert asyncio.run(client.outcome("old")) == "completed"
