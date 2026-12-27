"""A channel without ``routes`` is answered by ``routing.default``, ``default`` or the first agent."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path, model_catalogue_cache):
    from praisonai_bot.gateway import pairing

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "fixture")


def _answering(agents, channel="", top="", then=None, registered=None, *, inspect_channel="telegram"):
    """Name of the agent that a direct message reaches, or None if the channel did not start.

    ``then`` is a reload with other agents, ``registered`` an agent added in Python.
    """
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway(host="127.0.0.1", port=8899)
    if registered:
        from praisonaiagents import Agent

        gateway.register_agent(Agent(instructions=f"I am {registered}"), registered)

    def write(names):
        listed = "".join(f"  {name}: {{instructions: I am {name}}}\n" for name in names)
        with open("gateway.yaml", "w", encoding="utf-8") as file:
            file.write(f"agents:\n{listed}{top}channels:\n  telegram:\n    token: t\n{channel}")

    found = []

    async def serve():
        if then:
            write(then)
            await gateway.reload_config("gateway.yaml")
        if bot := gateway._channel_bots.get(inspect_channel):
            agent = gateway._resolve_agent_for_message(inspect_channel, "dm")
            # The channel's private agent copy may add a platform hint.
            assert bot._agent.instructions.startswith(agent.instructions)
            found.append(agent.instructions.removeprefix("I am "))

    write(agents)
    with patch.object(gateway, "_run_bot_safe", new=AsyncMock()), patch.object(
        gateway, "start", new=serve
    ):
        asyncio.run(gateway.start_with_config("gateway.yaml"))
    return found[0] if found else None


@pytest.mark.parametrize("agents, channel, top, expected", [
    (["helper"], "", "", "helper"),
    (["helper", "other"], "", "", "helper"),
    (["helper", "other"], "    routes: {}\n", "", "helper"),
    (["helper", "default"], "", "", "default"),
    (["helper", "default", "other"], "", "routing: {default: other}\n", "other"),
    (["helper", "default"], "", "routing: {default: nobody}\n", "default"),
    (["helper", "other"], "", "routing: {default: nobody}\n", "helper"),
    (["helper", "other"], "    routes: {default: other}\n", "routing: {default: helper}\n", "other"),
    (["helper", "other"], "    routing: {default: other}\n", "", "other"),
])
def test_the_channel_starts_and_its_agent_answers(agents, channel, top, expected):
    assert _answering(agents, channel, top) == expected


def test_an_agent_registered_as_default_in_python_answers():
    assert _answering(["helper"], registered="default") == "default"


def test_a_renamed_first_agent_answers_after_a_reload():
    assert _answering(["helper"], then=["support"]) == "support"


def test_a_channel_with_bindings_needs_a_written_default(caplog):
    bindings = "    bindings: [{chat_type: dm, agent: helper}]\n"
    assert _answering(["helper"], bindings, "routing: {default: helper}\n") is None
    assert "Default agent 'default' not found for channel 'telegram'" in caplog.text
    assert _answering(["helper"], bindings + "    routes: {default: helper}\n") == "helper"


@pytest.mark.parametrize("target", ["nobody", "room:nobody"])
def test_an_unknown_file_default_does_not_stop_a_channel_from_the_environment(monkeypatch, target):
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "t")
    assert _answering(
        ["helper"], top=f"routing: {{default: {target}}}\n", inspect_channel="discord",
    ) == "helper"


@pytest.mark.parametrize("target, expected", [
    (None, "default"),
    ("nobody", "default"),
    ("helper", "helper"),
])
def test_an_auto_enabled_channel_prefers_named_default_before_first(monkeypatch, target, expected):
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "t")
    top = f"routing: {{default: {target}}}\n" if target else ""
    assert _answering(["helper", "default"], top=top, inspect_channel="discord") == expected


def test_an_auto_enabled_channel_keeps_a_declared_room_default(monkeypatch):
    from praisonai_bot.gateway.server import WebSocketGateway

    monkeypatch.setenv("DISCORD_BOT_TOKEN", "t")
    config = WebSocketGateway.load_gateway_config({
        "agents": {"helper": {"instructions": "Help"}, "other": {"instructions": "Assist"}},
        "rooms": {"standup": {"agents": ["helper", "other"]}},
        "channels": {"local": {}},
        "routing": {"default": "room:standup"},
    })
    assert config["channels"]["discord"]["routes"]["default"] == "room:standup"


@pytest.mark.parametrize("from_environment", [False, True])
def test_a_declared_default_room_starts_and_keeps_its_route(monkeypatch, from_environment):
    from praisonaiagents import Agent
    from praisonai_bot.bots._room import GatewayRoom
    from praisonai_bot.gateway.server import WebSocketGateway

    async def answer(self, _prompt, **_kwargs):
        return f"{self.name} replied"

    monkeypatch.setattr(Agent, "achat", answer)
    gateway = WebSocketGateway(host="127.0.0.1", port=8899)
    config = {
        "agents": {
            "default": {"instructions": "Alternate agent"},
            "helper": {"instructions": "Room member"},
        },
        "rooms": {"standup": {"agents": ["helper"], "max_messages": 2}},
        "routing": {"default": "room:standup"},
        "channels": {"telegram": {"token": "fixture"}},
    }
    channel_name = "discord" if from_environment else "telegram"
    if from_environment:
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "fixture")

    async def serve():
        registered = gateway._agents["room:standup"]
        roster = gateway._channel_bots[channel_name]._agent
        assert isinstance(roster, GatewayRoom)
        assert roster is not registered
        assert roster.agents["helper"] is not registered.agents["helper"]
        routed = gateway._resolve_agent_for_message(channel_name, "dm")
        assert routed is registered
        assert await routed.achat("hello") == "**helper**: helper replied"
        assert roster.chat_history == []

    with patch.object(gateway, "_run_bot_safe", new=AsyncMock()), patch.object(
        gateway, "start", new=serve
    ):
        asyncio.run(gateway.start_with_config(config))
