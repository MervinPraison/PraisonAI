"""Unit tests ensuring unknown tool_config dict keys are rejected loudly."""

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import ToolConfig, resolve_tools


@pytest.mark.parametrize("bad_dict, bad_key", [
    ({"unknown_key": True}, "unknown_key"),
    ({"timeout": 30, "max_retries": 3}, "max_retries"),
    ({"output_limit": 8000, "bogus": 1}, "bogus"),
])
def test_tool_config_from_dict_refuses_unknown_keys(bad_dict, bad_key):
    with pytest.raises(TypeError, match=rf"Unknown keys for tool_config.*{bad_key}.*Valid keys"):
        ToolConfig.from_dict(bad_dict)


def test_resolve_tools_refuses_unknown_keys():
    with pytest.raises(TypeError, match=r"Unknown keys for tool_config.*unknown_key"):
        resolve_tools({"unknown_key": True})


def test_agent_tool_config_dict_refuses_unknown_keys(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(TypeError, match=r"Unknown keys for tool_config.*unknown_key"):
        Agent(instructions="x", tool_config={"unknown_key": True}, rules=False)


def test_tool_config_valid_dicts_and_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    assert ToolConfig.from_dict({}) == ToolConfig()

    cfg = ToolConfig(timeout=45, parallel=True, output_limit=8192, allow_global_tools=True)
    assert ToolConfig.from_dict(cfg.to_dict()) == cfg

    agent = Agent(
        instructions="x",
        tool_config={"timeout": 30, "output_limit": 4096},
        rules=False,
    )
    try:
        assert agent._tool_timeout == 30
        assert agent.tool_output_limit == 4096
    finally:
        agent.close()
