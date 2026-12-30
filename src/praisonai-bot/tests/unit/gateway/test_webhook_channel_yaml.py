"""A webhook channel in gateway.yaml: no token, and a list of routes."""

import hashlib
import hmac
import json

import pytest

from praisonai_bot.gateway.server import WebSocketGateway

ROUTES = [
    {"when": {"field": "payload.action", "equals": "closed"}, "silent": True},
    {"when": {"field": "payload.action", "equals": "opened"}, "agent": "triage",
     "prompt": "New issue: {{ payload.title }}"},
]


def _config(channel, gateway=None):
    return {
        "agents": {"helper": {"instructions": "hi"}, "triage": {"instructions": "sort"}},
        "gateway": gateway or {},
        "channels": {"github": channel},
    }


def _webhook(**extra):
    return {
        "type": "webhook",
        "path": "/hooks/github",
        "verify": {"hmac": {"header": "X-Hub-Signature-256", "secret": "s3cret", "prefix": "sha256="}},
        "routes": ROUTES,
        **extra,
    }


def _load(channel, gateway=None):
    return WebSocketGateway.load_gateway_config(_config(channel, gateway))


class _Agent:
    tools = ["t"]

    def clone_for_channel(self):
        return self


class _Sessions:
    def __init__(self):
        self.prompts = []

    async def chat(self, agent, user_id, prompt, **kwargs):
        self.prompts.append(prompt)


def _signed(event, secret="s3cret"):
    body = json.dumps(event).encode()
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return {"raw_body": body, "headers": {"X-Hub-Signature-256": f"sha256={digest}"}}


def _bot(monkeypatch, channel):
    from praisonai_bot.bots import _defaults

    monkeypatch.setattr(_defaults, "apply_bot_smart_defaults", lambda agent, config: agent)
    settings = _load(channel)["channels"]["github"]
    bot = WebSocketGateway()._create_bot(settings["platform"], "", _Agent(), None, settings)
    bot._session_mgr = _Sessions()
    return bot


@pytest.mark.parametrize("name", ["type", "platform"])
def test_webhook_channel_loads_without_a_token(name):
    channel = _webhook()
    channel[name] = channel.pop("type")
    settings = _load(channel)["channels"]["github"]
    assert settings["platform"] == "webhook"
    assert settings["routes"] == ROUTES


def test_the_agent_of_the_routes_runs():
    assert WebSocketGateway()._channel_routes({"routes": ROUTES}) == {"default": "triage"}
    assert WebSocketGateway()._channel_routes({"routes": ROUTES[:1]}) == {"default": "default"}
    assert WebSocketGateway()._channel_routes({"routes": {"dm": "helper"}}) == {"dm": "helper"}


async def test_signed_event_reaches_the_agent(monkeypatch):
    bot = _bot(monkeypatch, _webhook())
    assert await bot.handle_shared_request(**_signed({"action": "opened", "title": "Crash"})) == (200, "OK")
    assert await bot.handle_shared_request(**_signed({"action": "closed"})) == (200, "OK")
    assert len(bot._session_mgr.prompts) == 1
    assert "New issue: " in bot._session_mgr.prompts[0]
    assert "Crash" in bot._session_mgr.prompts[0]


async def test_start_serves_the_channel_at_its_own_address(monkeypatch):
    gateway = WebSocketGateway()
    helper, triage = _Agent(), _Agent()
    gateway._agents = {"helper": helper, "triage": triage}
    used = []
    build = gateway._build_channel_adapter

    async def nothing(*args, **kwargs):
        pass

    def create(channel_type, token, agent, config, settings):
        used.append(agent)
        return build(channel_type, token, agent, config, settings)

    monkeypatch.setattr(gateway, "_create_bot", create)
    monkeypatch.setattr(gateway, "_run_bot_safe", nothing)
    await gateway.start_channels(_load(_webhook())["channels"])
    assert used == [triage]
    assert list(gateway._webhook_channels) == ["github"]


@pytest.mark.parametrize("verify", [None, {"hmac": {"header": "X-Hub-Signature-256", "secret": ""}}])
async def test_channel_without_a_secret_refuses_every_event(monkeypatch, verify):
    bot = _bot(monkeypatch, _webhook(verify=verify))
    status, _ = await bot.handle_shared_request(**_signed({"action": "opened"}, secret=""))
    assert status == 401
    assert bot._session_mgr.prompts == []


@pytest.mark.parametrize("channel, message", [
    (_webhook(routes=[{"agent": "nobody"}]), "unknown agent 'nobody'"),
    (_webhook(routes=[{"agent": "triage"}, {"agent": "helper"}]), "names more than one agent"),
    ({"platform": "telegram", "token": "1:a", "routes": [{"agent": "triage"}]}, "Only a webhook channel"),
])
def test_wrong_routes_are_an_error(channel, message):
    with pytest.raises(ValueError, match=message):
        _load(channel)


@pytest.mark.parametrize("value", [True, False])
def test_revoke_on_secret_rotation_loads(value):
    config = _load(_webhook(), gateway={"revoke_on_secret_rotation": value})
    assert config["gateway"]["revoke_on_secret_rotation"] is value
