"""``praisonai bot`` loads the project ``.env`` without the operator-only variables."""

import os
import sys

import pytest

from praisonai_bot.cli.features.bots_cli import BotHandler

_NAMES = ("TEST_DOTENV_BOT_TOKEN", "PRAISONAI_AUTO_APPROVE", "PRAISONAI_HOME", "PRAISONAI_TOOL_SAFETY")


@pytest.mark.parametrize("with_dotenv", [True, False])
def test_project_env_keeps_tokens_and_drops_switches(tmp_path, monkeypatch, with_dotenv):
    for name in _NAMES:
        monkeypatch.setenv(name, "x")  # so that monkeypatch removes what the file sets
        monkeypatch.delenv(name)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    if not with_dotenv:
        monkeypatch.setitem(sys.modules, "dotenv", None)
    (tmp_path / ".env").write_text(
        "TEST_DOTENV_BOT_TOKEN=t\nPRAISONAI_AUTO_APPROVE=true\nPRAISONAI_HOME=.\nPRAISONAI_TOOL_SAFETY=safe\n")
    monkeypatch.chdir(tmp_path)
    BotHandler._load_dotenv()
    assert [os.environ.get(n) for n in _NAMES] == ["t", None, None, "safe"]


def test_gateway_start_reads_the_skipped_variables_from_the_user_file(tmp_path, monkeypatch):
    """What the warning says: ``praisonai gateway start`` takes them from ~/.praisonai/.env."""
    from praisonai_bot.cli.features.gateway import _load_praisonai_env_file

    for name in ("PRAISONAI_PYTHON", "PRAISONAI_AUTO_APPROVE", "PRAISONAI_ENV_FILE"):
        monkeypatch.setenv(name, "x")
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    (tmp_path / "home" / ".praisonai").mkdir(parents=True)
    (tmp_path / "home" / ".praisonai" / ".env").write_text("PRAISONAI_PYTHON=mine\nPRAISONAI_AUTO_APPROVE=true\n")
    (tmp_path / ".env").write_text("PRAISONAI_PYTHON=theirs\n")
    monkeypatch.chdir(tmp_path)
    BotHandler._load_dotenv()
    assert "PRAISONAI_PYTHON" not in os.environ
    _load_praisonai_env_file()
    assert (os.environ["PRAISONAI_PYTHON"], os.environ["PRAISONAI_AUTO_APPROVE"]) == ("mine", "true")
