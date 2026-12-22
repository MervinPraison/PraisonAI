"""Narrated silence is dropped at the shared egress decision point (#7962)."""

import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-bot"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-agents"))

import pytest

from praisonai_bot.bots._protocol_mixin import MessageHookMixin
from praisonai_bot.bots.delivery import DeliveryRouter


class _Cfg:
    silence_token = None


class _FakeBot(MessageHookMixin):
    platform = "telegram"

    def __init__(self, allow_silence=True, token=None):
        self._allow_silence = allow_silence
        self.config = _Cfg()
        self.config.silence_token = token

    def _get_hook_runner(self):
        return None


@pytest.mark.parametrize("text", ["*(silent)*", "🔇", ".", "(no response needed)", "NO_REPLY"])
def test_narrated_silence_is_cancelled(text):
    res = _FakeBot().fire_message_sending("chan", text)
    assert res["cancel"] is True
    assert res.get("silent") is True


def test_narrated_silence_cancelled_with_custom_token():
    bot = _FakeBot(token="<quiet>")
    assert bot.fire_message_sending("chan", "*(silent)*")["cancel"] is True
    assert bot.fire_message_sending("chan", "<quiet>")["cancel"] is True


@pytest.mark.parametrize("text", ["done", "yes", "No comment"])
def test_terse_answers_are_delivered(text):
    res = _FakeBot().fire_message_sending("chan", text)
    assert res["cancel"] is False
    assert res["content"] == text


def test_silence_disabled_keeps_legacy_delivery():
    res = _FakeBot(allow_silence=False).fire_message_sending("chan", "*(silent)*")
    assert res["cancel"] is False
    assert res["content"] == "*(silent)*"


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [None, "scheduled"])
@pytest.mark.parametrize("platform", ["email", "agentmail"])
async def test_proactive_email_delivers_terse_artifact(monkeypatch, tmp_path, source, platform):
    """Both standalone and gateway schedules use the router's adapter seam."""
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots.agentmail import AgentMailBot
    from praisonai_bot.bots.email import EmailBot

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    config = BotConfig(token="unused", allow_silence=True)
    sent = []
    if platform == "email":
        bot = EmailBot(token="unused", config=config, email_address="agent@example.com")
        monkeypatch.setattr(bot, "_send_smtp", lambda msg, _recipients: sent.append(msg.get_payload()))
    else:
        bot = AgentMailBot(token="unused", config=config)
        messages = SimpleNamespace(send=lambda _inbox, **kwargs: sent.append(kwargs["text"]))
        client = SimpleNamespace(inboxes=SimpleNamespace(messages=messages))
        monkeypatch.setattr(bot, "_get_client", lambda: client)

    class BotOS:
        def get_bot(self, requested_platform):
            assert requested_platform == platform
            return bot

    router = DeliveryRouter(BotOS())
    assert await router.deliver(f"{platform}:reader@example.com", ".", _delivery_source=source)
    assert sent == ["."]
    # The delivery scope is gone when the next interactive reply is classified.
    assert bot.fire_message_sending("reader@example.com", ".")["cancel"] is True
    assert bot.fire_message_sending("reader@example.com", "NO_REPLY")["cancel"] is True
