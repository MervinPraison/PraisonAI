"""`--no-env` reaches the agent config; the coding CLI grounds by default."""

from praisonai_code.cli.commands.run import _wire_run_agent_config


def _wire(**overrides):
    config = {"llm": "gpt-4o-mini"}
    kwargs = {
        "model": None,
        "max_tokens": None,
        "tools": None,
        "toolset": None,
        "mcp": None,
        "mcp_env": None,
        "mcp_servers": None,
        "approval": None,
        "approve_all_tools": False,
        "approval_timeout": None,
        "permissions_config": None,
        "session_id": None,
        "auto_save_name": None,
        "no_rules": True,
        "no_env": False,
        "instructions": None,
        "verbose": False,
    }
    kwargs.update(overrides)
    _wire_run_agent_config(config, **kwargs)
    return config


def test_grounding_is_on_for_the_cli_by_default(monkeypatch):
    monkeypatch.delenv("PRAISON_NO_ENV", raising=False)
    assert _wire()["environment"] is True


def test_no_env_turns_grounding_off(monkeypatch):
    monkeypatch.delenv("PRAISON_NO_ENV", raising=False)
    assert _wire(no_env=True)["environment"] is False


def test_the_env_switch_turns_grounding_off(monkeypatch):
    monkeypatch.setenv("PRAISON_NO_ENV", "true")
    assert _wire()["environment"] is False
