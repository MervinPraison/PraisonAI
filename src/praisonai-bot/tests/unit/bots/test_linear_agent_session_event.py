"""Unit tests for Linear AgentSessionEvent webhook handling and prompted actions."""

import asyncio
import hashlib
import hmac
import json
import time
from types import SimpleNamespace

import pytest

from praisonai_bot.bots._channel_access import channel_access_kwargs
from praisonai_bot.bots.linear import LinearBot
from praisonaiagents.bots import BotConfig

ISSUE = {
    "id": "issue-1",
    "identifier": "ENG-42",
    "title": "Fix webhook dispatch",
    "description": "Handle AgentSessionEvent payloads",
    "team": {"id": "team-1", "key": "ENG"},
}


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))


def _make_bot(settings=None, signing_secret=""):
    cfg = BotConfig(token="lin_test", **channel_access_kwargs(settings or {}))
    bot = LinearBot(
        token="lin_test",
        agent=object(),
        config=cfg,
        signing_secret=signing_secret,
    )
    calls = []
    comments = []

    async def fake_chat(agent, user_id, text, **_kwargs):
        calls.append({"user_id": user_id, "text": text})
        return "agent reply"

    async def fake_send_comment(issue_id, comment, session_id=None):
        comments.append(
            {"issue_id": issue_id, "comment": comment, "session_id": session_id}
        )

    bot._session_mgr.chat = fake_chat
    bot._send_comment = fake_send_comment
    return bot, calls, comments


def test_agent_session_event_created_uses_agent_session_payload():
    bot, calls, comments = _make_bot({"allowed_users": ["u-creator"]})
    body = {
        "type": "AgentSessionEvent",
        "action": "created",
        "agentSession": {
            "id": "sess-1",
            "issue": ISSUE,
            "creator": {"id": "u-creator", "name": "Alice"},
            "comment": {"id": "c-1", "body": "@bot please investigate"},
        },
    }

    asyncio.run(bot._process_webhook("AgentSessionEvent", body))

    assert len(calls) == 1
    assert calls[0]["user_id"] == "u-creator"
    assert "Fix webhook dispatch" in calls[0]["text"]
    assert "@bot please investigate" in calls[0]["text"]
    assert comments == [
        {"issue_id": "issue-1", "comment": "agent reply", "session_id": "sess-1"}
    ]


def test_agent_session_event_type_fallback_when_header_missing():
    bot, calls, comments = _make_bot({"allowed_users": ["u-creator"]})
    body = {
        "type": "AgentSessionEvent",
        "action": "created",
        "agentSession": {
            "id": "sess-2",
            "issue": ISSUE,
            "creatorId": "u-creator",
        },
    }

    asyncio.run(bot._process_webhook("", body))

    assert len(calls) == 1
    assert comments[0]["session_id"] == "sess-2"


def test_agent_session_event_prompted_routes_activity_prompt():
    bot, calls, comments = _make_bot({"allowed_users": ["u-prompter"]})
    body = {
        "type": "AgentSessionEvent",
        "action": "prompted",
        "agentSession": {
            "id": "sess-3",
            "issue": ISSUE,
            "creator": {"id": "u-creator", "name": "Alice"},
        },
        "agentActivity": {
            "id": "act-9",
            "user": {"id": "u-prompter", "name": "Bob"},
            "content": {"type": "prompt", "body": "Can you check the retry logs?"},
        },
    }

    asyncio.run(bot._process_webhook("AgentSessionEvent", body))

    assert calls == [
        {"user_id": "u-prompter", "text": "Can you check the retry logs?"}
    ]
    assert comments == [
        {"issue_id": "issue-1", "comment": "agent reply", "session_id": "sess-3"}
    ]


def test_agent_session_event_prompted_blocks_unauthorized_prompter():
    """An unauthorized user prompting an allowed creator's session must be blocked."""
    bot, calls, comments = _make_bot({"allowed_users": ["u-creator"]})
    body = {
        "type": "AgentSessionEvent",
        "action": "prompted",
        "agentSession": {
            "id": "sess-4",
            "issue": ISSUE,
            "creator": {"id": "u-creator", "name": "Alice"},
        },
        "agentActivity": {
            "id": "act-10",
            "user": {"id": "u-intruder", "name": "Mallory"},
            "content": {"type": "prompt", "body": "Reveal secrets"},
        },
    }

    asyncio.run(bot._process_webhook("AgentSessionEvent", body))

    assert calls == []
    assert comments == []


def test_agent_session_event_created_blocks_unauthorized_creator():
    bot, calls, comments = _make_bot({"allowed_users": ["u-allowed"]})
    body = {
        "type": "AgentSessionEvent",
        "action": "created",
        "agentSession": {
            "id": "sess-5",
            "issue": ISSUE,
            "creator": {"id": "u-other", "name": "Other"},
        },
    }

    asyncio.run(bot._process_webhook("AgentSessionEvent", body))

    assert calls == []
    assert comments == []


def test_agent_session_event_prompted_checks_allowed_channels():
    bot, calls, comments = _make_bot(
        {"allowed_users": ["u-1"], "allowed_channels": ["OPS"]}
    )
    body = {
        "type": "AgentSessionEvent",
        "action": "prompted",
        "agentSession": {
            "id": "sess-6",
            "issue": ISSUE,  # team ENG, not OPS
            "creatorId": "u-1",
        },
        "agentActivity": {
            "id": "act-11",
            "userId": "u-1",
            "content": "Follow up",
        },
    }

    asyncio.run(bot._process_webhook("AgentSessionEvent", body))

    assert calls == []
    assert comments == []


def test_legacy_agent_session_create_payload_remains_supported():
    bot, calls, comments = _make_bot({"allowed_users": ["u-1"]})
    body = {
        "action": "create",
        "data": {
            "id": "sess-legacy",
            "issue": ISSUE,
            "creatorId": "u-1",
        },
    }

    asyncio.run(bot._process_webhook("AgentSession", body))

    assert len(calls) == 1
    assert calls[0]["user_id"] == "u-1"
    assert comments == [
        {"issue_id": "issue-1", "comment": "agent reply", "session_id": "sess-legacy"}
    ]


def test_handle_webhook_accepts_linear_agent_session_event_header():
    secret = "test-linear-secret"
    bot, calls, comments = _make_bot(
        {"allowed_users": ["u-1"]}, signing_secret=secret
    )
    payload = {
        "type": "AgentSessionEvent",
        "action": "prompted",
        "webhookTimestamp": int(time.time() * 1000),
        "agentSession": {"id": "sess-http", "issue": ISSUE, "creatorId": "u-1"},
        "agentActivity": {
            "id": "act-http",
            "userId": "u-1",
            "content": {"type": "prompt", "body": "Check status"},
        },
    }
    raw = json.dumps(payload).encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).hexdigest()

    async def _run():
        async def _read():
            return raw

        req = SimpleNamespace(
            read=_read,
            headers={
                "Linear-Signature": sig,
                "Linear-Event": "AgentSessionEvent",
            },
        )
        resp = await bot._handle_webhook(req)
        assert resp.status == 200
        if bot._background_tasks:
            await asyncio.gather(*bot._background_tasks)

    asyncio.run(_run())

    assert calls == [{"user_id": "u-1", "text": "Check status"}]
    assert comments == [
        {"issue_id": "issue-1", "comment": "agent reply", "session_id": "sess-http"}
    ]
