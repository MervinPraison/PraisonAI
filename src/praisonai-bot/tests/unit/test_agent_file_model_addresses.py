"""Agents files given to ``praisonai bot`` and ``praisonai gateway`` follow ``llm.trusted_hosts``."""

import json

import pytest
import yaml

from praisonai_bot.cli.features.bots_cli import BotHandler
from praisonai_bot.cli.features.gateway import GatewayHandler

LLM = {"model": "m", "base_url": "https://models.example/v1"}


class _Gateway:
    def __init__(self):
        self.agents = []

    def register_agent(self, agent):
        self.agents.append(agent)
        return agent.name


def _gateway_agent(path):
    handler = GatewayHandler()
    handler._gateway = _Gateway()
    handler._load_agents_from_file(path)
    return handler._gateway.agents[0]


@pytest.mark.parametrize("key", [{}, {"api_key": "${OPENAI_API_KEY}"}])  # the key of the user, not of the file
@pytest.mark.parametrize("load", [_gateway_agent, lambda path: BotHandler()._load_agent(path)])
def test_an_agents_file_needs_its_host_listed(load, key, tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-user")
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    path = tmp_path / "agents.yaml"
    path.write_text(yaml.safe_dump({"agents": [{"name": "helper", "instructions": "i", "llm": {**LLM, **key}}]}))
    with pytest.raises((Exception, SystemExit)) as stopped:
        load(str(path))
    assert "llm.trusted_hosts" in f"{stopped.value} {capsys.readouterr().out}"
    (home / "config.yaml").write_text(json.dumps({"llm": {"trusted_hosts": ["models.example"]}}))
    assert load(str(path)).name == "helper"
