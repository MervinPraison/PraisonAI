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


def test_type_webhook_with_a_variable_loads_without_a_token(monkeypatch):
    monkeypatch.setenv("CHANNEL_TYPE", "webhook")
    settings = _load(_webhook(type="${CHANNEL_TYPE}"))["channels"]["github"]
    assert settings["platform"] == "webhook"


def test_type_webhook_is_read_without_the_gateway_loader():
    from praisonai_bot.bots._config_schema import validate_gateway_config

    validated = validate_gateway_config(_config(_webhook()), apply_env_substitution=False)
    assert validated.channels["github"].platform == "webhook"


def test_routes_and_routing_name_the_same_agent():
    with pytest.raises(ValueError, match="names more than one agent"):
        _load(_webhook(routing={"default": "helper"}))
    assert _load(_webhook(routing={"default": "triage"}))


def test_filters_without_an_agent_run_the_first_agent():
    gateway = WebSocketGateway()
    gateway._agents = {"helper": _Agent(), "triage": _Agent()}
    settings = _load(_webhook(routes=ROUTES[:1]))["channels"]["github"]
    assert gateway._channel_routes(settings) == {"default": "helper"}


def test_routing_without_a_default_runs_its_agent():
    loaded = _load({**_webhook(), "routing": {"dm": "triage"}})["channels"]["github"]
    assert WebSocketGateway(port=0)._channel_routes(loaded)["default"] == "triage"


def test_the_platform_is_read_without_its_spaces():
    channel = _webhook(platform=" WeBhOoK ")
    del channel["type"]
    assert _load(channel)["channels"]["github"]["platform"] == "webhook"


def test_a_number_is_a_group_too():
    config = _config(_webhook())
    config["access_groups"] = {"team": 777, "ops": [1, "two"]}
    config["channels"]["github"]["allowed_users"] = ["group:team", "group:ops"]
    loaded = WebSocketGateway.load_gateway_config(config)["channels"]["github"]
    assert loaded["allowed_users"] == ["777", "1", "two"]


@pytest.mark.parametrize("name", ["type", "platform"])
def test_a_typed_config_reads_the_variable_of_the_platform(monkeypatch, name):
    from praisonaiagents.gateway.config import MultiChannelGatewayConfig

    monkeypatch.setenv("CHANNEL_TYPE", "webhook")
    channel = _webhook()
    del channel["type"]
    channel[name] = "${CHANNEL_TYPE}"
    typed = MultiChannelGatewayConfig.from_dict(_config(channel))
    assert WebSocketGateway.load_gateway_config(typed)["channels"]["github"]["platform"] == "webhook"


def test_a_typed_config_keeps_the_list():
    from praisonaiagents.gateway.config import MultiChannelGatewayConfig

    typed = MultiChannelGatewayConfig.from_dict(_config(_webhook()))
    assert typed.channels["github"].get_agent_id() == "triage"
    assert typed.channels["github"].to_dict()["routes"] == ROUTES
    settings = WebSocketGateway.load_gateway_config(typed)["channels"]["github"]
    assert (settings["platform"], settings["routes"]) == ("webhook", ROUTES)


def _verify(secret):
    return {"hmac": {"header": "X-Hub-Signature-256", "secret": secret}}


@pytest.mark.parametrize("verify, insecure, ok", [
    (_verify("s3cret"), "", True),
    (_verify("${GITHUB_WEBHOOK_SECRET}"), "", True),
    (_verify("${NOT_SET_ANYWHERE}"), "", False),
    (None, "", False),
    (None, "true", True),
])
async def test_the_preflight_knows_a_webhook_channel(monkeypatch, verify, insecure, ok):
    from praisonai_bot.gateway.preflight import probe_channels

    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "s3cret")
    monkeypatch.setenv("PRAISONAI_INSECURE_WEBHOOKS", insecure)
    result = (await probe_channels({"github": _webhook(verify=verify)}))["github"]
    assert (result.ok, result.platform) == (ok, "webhook")
    assert ok or "secret" in result.error


async def test_an_unset_variable_is_no_secret(monkeypatch):
    from praisonai_bot.bots.webhook import WebhookBot

    monkeypatch.delenv("PRAISONAI_INSECURE_WEBHOOKS", raising=False)
    assert not (await WebhookBot(verify=_verify("${NOT_SET_ANYWHERE}")).probe()).ok


def test_deep_status_names_the_queue_of_the_webhook(monkeypatch, tmp_path):
    import yaml
    from typer.testing import CliRunner

    from praisonai_bot.cli.commands import gateway
    from praisonai_bot.daemon import launchd

    monkeypatch.setenv("CHANNEL_TYPE", "webhook")
    monkeypatch.setattr(launchd, "get_logs", lambda lines: "")
    path = tmp_path / "gateway.yaml"
    path.write_text(yaml.safe_dump(_config(_webhook(type="${CHANNEL_TYPE}"))))
    result = CliRunner().invoke(gateway.app, ["status", "--deep", "--config", str(path)])
    assert "/webhook/inbound_dlq.sqlite" in result.output.replace("\n", ""), result.output


def test_an_edit_keeps_the_webhook_type(tmp_path):
    import yaml

    from praisonai_bot.gateway.admin import edit_gateway_channel

    path = tmp_path / "gateway.yaml"
    path.write_text(yaml.safe_dump(_config(_webhook())))
    assert edit_gateway_channel(path, "github", {"path": "/hooks/new"})["platform"] == "webhook"
    assert edit_gateway_channel(path, "ci", {"type": "webhook"})["platform"] == "webhook"


async def test_reloaded_agents_reach_a_running_webhook_channel(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock

    import yaml

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "fixture")
    path = tmp_path / "gateway.yaml"
    config = _config(_webhook())
    path.write_text(yaml.safe_dump(config))
    gateway = WebSocketGateway(host="127.0.0.1", port=8899)
    monkeypatch.setattr(gateway, "_run_bot_safe", AsyncMock())
    instructions = []

    async def serve():
        config["agents"]["triage"]["instructions"] = "sort by age"
        path.write_text(yaml.safe_dump(config))
        await gateway.reload_config(str(path))
        instructions.append(gateway._webhook_channels["github"]._agent.instructions)

    monkeypatch.setattr(gateway, "start", serve)
    await gateway.start_with_config(str(path))
    assert instructions[0].startswith("sort by age")
