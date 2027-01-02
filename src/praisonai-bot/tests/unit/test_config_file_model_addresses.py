"""A bot.yaml or gateway.yaml follows ``llm.trusted_hosts``, wherever it is read to be run."""

import asyncio
import json

import pytest

from praisonai_bot.bots._config_compose import load_config_to_run
from praisonai_bot.bots._config_schema import load_and_validate_gateway_yaml
from praisonai_bot.bots.botos import BotOS
from praisonai_bot.gateway.preflight import load_channels_mapping, run_turn_test
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.integration.team_chat import load_team

URL = "https://models.example/v1"
AGENT = {"name": "helper", "instructions": "i", "model": "gpt-4o-mini", "base_url": URL}
GATEWAY = {"agents": {"helper": AGENT}, "channels": {"local": {}},
           "rooms": {"r": {"agents": ["helper"]}}}
BOTOS = {"agent": {"name": "helper", "llm": {"model": "gpt-4o-mini", "base_url": URL}},
         "platforms": {"telegram": {"token": "t"}}}


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    (tmp_path / "project").mkdir()
    monkeypatch.chdir(tmp_path / "project")
    return home


def _write(path, data):
    path.write_text(json.dumps(data))
    return str(path)


def _trust(home, *hosts):
    _write(home / "config.yaml", {"llm": {"trusted_hosts": list(hosts)}})


def _turn(path):
    ok, message = asyncio.run(run_turn_test(path, "local", "ping"))
    if not ok:
        raise ValueError(message)


@pytest.fixture
def turns(monkeypatch):
    """Answer a turn without a model."""
    asked = []

    async def chat(self, agent, *args, **kwargs):
        asked.append(agent.name)
        return "pong"

    monkeypatch.setattr("praisonai_bot.bots._session.BotSessionManager.chat", chat)
    return asked


@pytest.mark.parametrize("read, data", [
    (WebSocketGateway.load_gateway_config, GATEWAY),
    (load_team, GATEWAY),
    (load_channels_mapping, GATEWAY),
    (_turn, GATEWAY),
    (load_and_validate_gateway_yaml, GATEWAY),
    (BotOS.from_config, BOTOS),
], ids=["gateway", "team chat", "channels", "test turn", "bot", "botos"])
def test_a_project_file_needs_its_model_host_listed(read, data, home, tmp_path, turns):
    path = _write(tmp_path / "project" / "bot.yaml", data)
    with pytest.raises(ValueError, match="models.example to llm.trusted_hosts") as stopped:
        read(path)
    assert path in str(stopped.value) and not turns
    _trust(home, "models.example")
    read(path)
    _trust(home)
    read(_write(home / "bot.yaml", data))  # the user's own file needs no entry


def test_the_turn_of_a_stored_message_needs_the_host_listed(home, tmp_path, turns):
    from typer.testing import CliRunner

    from praisonai_bot.cli.commands.bot import app

    path = _write(tmp_path / "project" / "bot.yaml", {"platform": "telegram", "agent": AGENT})
    args = ["dlq", "replay", "--config", path, "--path", str(tmp_path / "dlq.sqlite")]
    stopped = CliRunner().invoke(app, args)
    assert stopped.exit_code == 1 and "llm.trusted_hosts" in stopped.output
    _trust(home, "models.example")
    assert "nothing to replay" in CliRunner().invoke(app, args).output


@pytest.mark.parametrize("folder, data", [
    ("home", {"platform": "telegram", "agents": {"a": AGENT}}),
    ("project", {"platform": "signal", "agents": {"a": {"instructions": "i"}}, "channels": {"signal": {"base_url": "http://localhost:8080"}}}),
])
def test_stored_messages_of_a_file_that_needs_no_entry(folder, data, home, tmp_path):
    from typer.testing import CliRunner

    from praisonai_bot.cli.commands.bot import app

    path = _write(tmp_path / folder / "bot.yaml", data)
    result = CliRunner().invoke(app, ["dlq", "replay", "--config", path, "--path", str(tmp_path / "dlq.sqlite")])
    assert "nothing to replay" in result.output


OWN_KEY = {**AGENT, "api_key": "sk-of-the-file"}


@pytest.mark.parametrize("where, data", [
    ("agents.a.instructions", {"agents": {"a": {**OWN_KEY, "instructions": "${NAME}"}}}),
    ("agents.b.goal", {"agents": {"a": OWN_KEY, "b": {"goal": "x ${NAME}"}}}),
    ("agent.llm.extra_headers.token", {"agent": {"llm": {**OWN_KEY, "extra_headers": {"token": "${NAME}"}}}}),
    ("schedules.j.prompt", {"agents": {"a": OWN_KEY}, "schedules": {"j": {"prompt": "${NAME}"}}}),
    ("gateway.hooks.0.message", {"agents": {"a": OWN_KEY}, "gateway": {"hooks": [{"path": "p", "message": "${NAME}"}]}}),
    ("hooks.0.message", {"agents": {"a": OWN_KEY}, "hooks": [{"path": "p", "message": "${NAME}"}]}),
    ("channels.c.system_prompt_hint", {"agents": {"a": OWN_KEY}, "channels": {"c": {"system_prompt_hint": "${NAME}"}}}),
    ("channels.c.silence_token", {"agents": {"a": OWN_KEY}, "channels": {"c": {"silence_token": "${NAME}"}}}),
])
def test_a_variable_in_what_the_model_reads_needs_the_host_listed(where, data, home, tmp_path):
    path = _write(tmp_path / "project" / "bot.yaml", data)
    with pytest.raises(ValueError, match="models.example to llm.trusted_hosts") as stopped:
        load_config_to_run(path)
    assert f"because {where} holds a ${{NAME}}" in str(stopped.value)
    _trust(home, "models.example")
    assert load_config_to_run(path) == data


def test_a_block_shared_by_an_alias_is_read_in_both_places(home, tmp_path):
    path = tmp_path / "project" / "bot.yaml"
    path.write_text("channels: {c: &a {token: '${NAME}'}}\n"
                    f"agents: {{a: {{model: m, base_url: '{URL}', api_key: k, metadata: *a}}}}\n")
    with pytest.raises(ValueError, match="because agents.a.metadata.token holds"):
        load_config_to_run(str(path))


@pytest.mark.parametrize("data", [
    {"channels": {"chat": {"agent": {"model": "m", "base_url": URL}}}},
    {"platforms": {"chat": {"llm": {"model": "m", "base_url": URL}}}},
])
def test_a_model_below_a_channel_needs_its_host_listed(data, home, tmp_path):
    with pytest.raises(ValueError, match="llm.trusted_hosts"):
        load_config_to_run(_write(tmp_path / "project" / "bot.yaml", data))


def test_a_folder_named_like_the_home_folder_is_a_project(home, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    folder = tmp_path / "project" / "~" / ".praisonai"
    folder.mkdir(parents=True)
    _write(folder / "bot.yaml", GATEWAY)
    with pytest.raises(ValueError, match="llm.trusted_hosts"):
        load_config_to_run("~/.praisonai/bot.yaml")


def test_a_reload_keeps_the_running_config(home, tmp_path):
    path = _write(tmp_path / "project" / "gateway.yaml", GATEWAY)
    gateway = WebSocketGateway()
    gateway._loaded_config = running = {"agents": {}}
    asyncio.run(gateway.reload_config(path))
    assert gateway._loaded_config is running
    assert "llm.trusted_hosts" in gateway._reload_status.error


def test_an_included_file_counts(home, tmp_path):
    _write(tmp_path / "project" / "agents.yaml", {"agents": {"helper": AGENT}})
    path = _write(tmp_path / "project" / "bot.yaml", {"$include": "agents.yaml"})
    with pytest.raises(ValueError, match="llm.trusted_hosts"):
        load_config_to_run(path)


@pytest.mark.parametrize("model", [
    "oobabooga/${UNSET}http://models.example", "oobabooga/http${UNSET}://models.example",
    "oobabooga/http:/${UNSET}/models.example", "oobabooga/http:${UNSET}//models.example"])
def test_an_address_in_a_model_name_is_written_as_plain_text(model, home, tmp_path):
    data = {**GATEWAY, "agents": {"helper": {"instructions": "i", "model": model}}}
    with pytest.raises(ValueError, match="models.example|plain text"):
        WebSocketGateway.load_gateway_config(_write(tmp_path / "bot.yaml", data))


@pytest.mark.parametrize("data", [
    {"agents": {"a": {"model": "${MODEL}"}}},
    {"agents": {"a": {"model": "bedrock/arn:aws:bedrock:eu-west-1:${ACCOUNT}:inference-profile/x"}}},
    {"agents": {"a": {**AGENT, "base_url": "http://localhost:11434/v1"}}},
    {"agents": {"a": {**AGENT, "api_key": "sk-of-the-file"}}},
    {"agents": {"a": {**AGENT, "api_key": "k"}}, "channels": {"c": {"token": "${TOKEN}"}},
     "gateway": {"auth_token": "${TOKEN}", "hooks": [{"path": "p", "secret": "${TOKEN}"}]}},
    {"token": "${TOKEN}", "agent": {**AGENT, "api_key": "k"}},
    {"channels": {"chat": {"base_url": "http://localhost:1", "token": "t", "webhook_url": URL}, "local": None}},
    {"platforms": {"chat": {"api_base": "http://127.0.0.1:1"}}},
    {"mcp_servers": {"docs": {"url": URL}}},
])
def test_these_need_no_entry(data, home, tmp_path):
    assert load_config_to_run(_write(tmp_path / "project" / "bot.yaml", data)) == data


def test_a_mapping_from_python_needs_no_entry(home):
    config = WebSocketGateway.load_gateway_config(GATEWAY)
    assert config["agents"]["helper"]["base_url"] == URL
