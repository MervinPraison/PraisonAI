"""``SlackBot.probe()`` reports the OAuth scopes Slack says the token lacks."""

import asyncio

import aiohttp
import pytest
from multidict import CIMultiDict

from praisonai_bot.bots.slack import SlackBot

AUTH_OK = {"ok": True, "user": "bot", "team": "Acme", "team_id": "T1", "user_id": "U1"}
IDENTITY = {"team": "Acme", "team_id": "T1", "user_id": "U1"}


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    """``SlackBot()`` opens its stores under the home folder; keep them in tmp_path."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr("praisonai_bot.gateway.pairing._DEFAULT_STORE_DIR", str(tmp_path))


class _Response:
    def __init__(self, body, headers):
        self._body = body
        self.headers = CIMultiDict(headers)

    async def json(self):
        return self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _probe(monkeypatch, body, headers):
    """Probe against one canned ``auth.test`` response; no other call is allowed."""
    urls = []

    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def post(self, url, **kwargs):
            urls.append(url)
            return _Response(body, headers)

    monkeypatch.setattr(aiohttp, "ClientSession", _Session)
    result = asyncio.run(SlackBot(token="xoxb-secret").probe())
    assert urls == ["https://slack.com/api/auth.test"]
    assert "xoxb-secret" not in str(result.to_dict())
    return result


def test_all_scopes_present(monkeypatch):
    result = _probe(monkeypatch, AUTH_OK, {
        "x-oauth-scopes": "reactions:write, chat:write,files:write , files:read,im:history",
    })
    assert result.ok is True
    assert result.bot_username == "bot"
    assert result.details == {
        **IDENTITY,
        "scopes": ["chat:write", "files:read", "files:write", "im:history", "reactions:write"],
    }


def test_missing_scope_warns_and_stays_ok(monkeypatch):
    result = _probe(monkeypatch, AUTH_OK, {
        "X-OAuth-Scopes": "chat:write,files:read,files:write",
    })
    assert result.ok is True
    assert result.details == {
        **IDENTITY,
        "scopes": ["chat:write", "files:read", "files:write"],
        "warnings": [
            "Slack scope reactions:write is missing: acknowledgement reactions will not work.",
        ],
    }


def test_each_missing_scope_is_named_and_matched_exactly(monkeypatch):
    """``chat:write.public`` does not grant ``chat:write``."""
    result = _probe(monkeypatch, AUTH_OK, {"X-OAuth-Scopes": "chat:write.public"})
    assert result.ok is True
    assert result.details["warnings"] == [
        "Slack scope chat:write is missing: sending replies will not work.",
        "Slack scope reactions:write is missing: acknowledgement reactions will not work.",
        "Slack scope files:read is missing: reading files that users send will not work.",
        "Slack scope files:write is missing: sending files and voice replies will not work.",
    ]


@pytest.mark.parametrize("headers", [{}, {"X-OAuth-Scopes": ""}, {"X-OAuth-Scopes": " , "}])
def test_unknown_scopes_are_not_reported_as_missing(monkeypatch, headers):
    result = _probe(monkeypatch, AUTH_OK, headers)
    assert result.ok is True
    assert result.details == IDENTITY


def test_failed_auth_still_returns_its_error(monkeypatch):
    result = _probe(
        monkeypatch, {"ok": False, "error": "invalid_auth"}, {"X-OAuth-Scopes": "chat:write"}
    )
    assert result.ok is False
    assert result.error == "invalid_auth"
    assert result.details == {}
