"""Two bots of one platform share one inbound journal file."""
import asyncio

import pytest
from praisonaiagents.bots import BotConfig

from praisonai_bot.bots._session import build_session_manager


class EchoAgent:
    def __init__(self, name):
        self.name, self.chat_history = name, []

    def chat(self, prompt):
        return f"{self.name}: {prompt}"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


def ask(token, name, text, platform="telegram", account=None):
    """One message, handled by a new session manager as after a restart."""
    session = build_session_manager(BotConfig(token=token), platform)
    assert session._ingress_journal is not None
    session._account = account
    return asyncio.run(session.chat(
        EchoAgent(name), "42", text, chat_id="42", message_id="17", account=account or "",
    ))


@pytest.mark.parametrize("platform", ["telegram", "slack", "discord"])
def test_both_bots_answer_the_same_chat_and_message_number(platform):
    assert ask("token-1", "sales", "hello", platform) == "sales: hello"
    assert ask("token-2", "support", "help", platform) == "support: help"


def test_the_same_bot_still_ignores_a_repeated_message():
    assert ask("token-1", "sales", "hello") == "sales: hello"
    assert ask("token-1", "sales", "hello") == ""


def test_bots_without_a_token_keep_the_key_of_today():
    assert ask("", "one", "hello") == "one: hello"
    assert ask("", "two", "hello") == ""


def test_the_token_is_not_written_to_the_disk(tmp_path):
    ask("very-secret-token", "sales", "hello")
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert any(p.name.startswith("ingress.sqlite") for p in files)
    assert not any(b"very-secret-token" in p.read_bytes() for p in files)
